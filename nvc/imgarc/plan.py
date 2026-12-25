"""Write path (spec 11) and repack (13.4): scan, candidates, trial coding, layout with a depth cap per picture, the order of
commits through the gate, and explain (the same planner without publishing). Floats occur only here, in choosing."""
import collections, heapq, io, json, os, re, stat, struct
import numpy as np, cv2
from . import fence, png, codec as C, settings
from .archive import sha, cpu, in_scope, linked, same, TimeCap
from .fence import ImgArcError, Refused
from .journal import folder, check_path
S_SIG = 1024; GOLD = 0x9E3779B97F4A7C15
LEVEL = ("fast", "normal", "exhaustive")
TH = struct.Struct("<4sBd")                    # trial cache file: magic, codec (0 = no edge), exact share of changed tiles; then the payload


class Changed(Exception):
    """A source that dropped out of the run: it cannot be read (io), or is no longer what was scanned."""
    def __init__(self, path, why="changed since it was scanned", io=False):
        self.path, self.why, self.io = path, why, io; super().__init__("%r: %s" % (path, why))


def lost(R, ex):
    """Books such a source: it is left out and listed, the others go on, the run exits 1 (14.1)."""
    R["failed"].append((ex.path, ex.why)) if ex.io else R["changed"].append(ex.path)


def natkey(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def features(a):
    """(sig, thumb): tile hashes at up to 1,024 positions fixed by the tile grid, and a 32 x 32 thumbnail. Cache only, not format."""
    H, W, Cn = a.shape; th, tw = -(-H // 16), -(-W // 16); n = th * tw
    if n <= S_SIG:
        sel = np.arange(n)
    else:
        k = (np.arange(n, dtype=np.uint64) + np.uint64(th * 65537 + tw)) * np.uint64(GOLD); sel = np.sort(np.argsort(k, kind="stable")[:S_SIG])
    ty, tx = np.divmod(sel, tw); ry = ty[:, None] * 16 + np.arange(16); cx = tx[:, None] * 16 + np.arange(16)
    blk = a[np.minimum(ry, H - 1)[:, :, None], np.minimum(cx, W - 1)[:, None, :]]
    if H % 16 or W % 16:
        blk = blk * ((ry < H)[:, :, None, None] & (cx < W)[:, None, :, None])
    t = np.ascontiguousarray(blk.astype("<u2" if a.dtype == np.uint16 else np.uint8)).reshape(len(sel), -1).view(np.uint8); L = -(-t.shape[1] // 8) * 8
    if t.shape[1] != L:
        t = np.concatenate([t, np.zeros((t.shape[0], L - t.shape[1]), np.uint8)], axis=1)
    w = np.ascontiguousarray(t).view("<u8"); k = (np.arange(w.shape[1], dtype=np.uint64) * np.uint64(2) + np.uint64(1)) * np.uint64(GOLD)
    h = (w * k).sum(axis=1, dtype=np.uint64); h ^= h >> np.uint64(29); h *= np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(32)
    s = a[::4, ::4] if H * W > 16_000_000 else a
    if Cn == 4:
        s = np.dstack([((s[..., :3].astype(np.uint16) * s[..., 3:4] + 127) // 255).astype(np.uint8), s[..., 3]])
    if s.dtype != np.uint8:
        s = (s >> 8).astype(np.uint8)
    tb = cv2.resize(np.ascontiguousarray(s), (32, 32), interpolation=cv2.INTER_AREA).reshape(32, 32, Cn)
    return (h & np.uint64(0xFFFFFFFF)).astype(np.uint32), tb


class Node:
    """One distinct picture (by samples id) in a bucket: new, being repacked (cur = its present representation), or a stored member (fixed).
    keep: a repacked picture of which only the header changes (dedup flag, a new base representation): its stored payload and base stay."""
    def __init__(self, oid, shape, size=0):
        self.id, self.shape, self.size = oid, tuple(shape), size; self.names = []; self.fixed = False; self.cur = None; self.feat = None; self.parent = None; self.depth = 0; self.rep = None; self.keep = False
        self.kind = "whole"; self.bytes = 0; self.est = False; self.failed = False; self.done = False; self.hits = []; self.todo = []; self.W = None; self.ek = ""; self.rawfn = None; self.repack = False; self.kids = 0

    @property
    def nbytes(self):
        h, w, c, b = self.shape
        return h * w * c * b // 8


def skey(it):
    return "%s|%d|%d" % (it["src"], it["sz"], it["mt"])


def forget(arc, it):
    """A scan entry that no longer describes its file leaves the scan cache, so the next run reads the file again."""
    if "src" in it and arc._scan is not None and arc._scan.pop(skey(it), None) is not None and arc.cache_ok and not arc.ro:
        fd = fence.open_append(os.path.join(arc.cachedir, "scan.jsonl"))
        try:
            os.write(fd, json.dumps(dict(k=skey(it), gone=1), ensure_ascii=True).encode() + b"\n")
        finally:
            os.close(fd)


def raw_of(arc, nm):
    """Source bytes of one name, re-read read-only; they must still have the scanned SHA-256."""
    if nm.get("data") is not None:
        return nm["data"]
    try:
        data = fence.read_source(nm["src"])[0]
    except OSError as e:
        raise Changed(nm["p"], "cannot be read (%s)" % (e.strerror or e), True)
    if sha(data) != nm["sc"]["sh"]:
        forget(arc, nm); raise Changed(nm["p"])
    return data


def load(arc, nd):
    if nd.cur is not None or nd.done:
        return arc._samples(nd.id, nd.cur or nd.rep)          # from the archive, id checked (a picture committed in this run: its new file)
    a = arc._hit(("src", nd.id))
    if a is None:
        nm = nd.names[0]; buf = raw_of(arc, nm)
        try:
            info = png.walk(buf); a = png.load1(buf, info["ct"], info["bd"])
        except png.NotCodable:
            a = None
        if a is None or png.sid(a) != nd.id:
            forget(arc, nm); raise Changed(nm["p"])
        arc._keep(("src", nd.id), a)
    return a


def save_feat(arc, oid, a):
    f = features(a); bio = io.BytesIO(); np.savez(bio, sig=f[0], thumb=f[1]); arc.cput("feat", oid + ".npz", bio.getvalue())
    return f


def feat(arc, nd):
    if nd.feat is None:
        b = arc.cget("feat", nd.id + ".npz")
        if b is not None:
            try:
                z = np.load(io.BytesIO(b)); nd.feat = (z["sig"], z["thumb"])
            except Exception:
                b = None
        if b is None:
            nd.feat = save_feat(arc, nd.id, load(arc, nd))
    return nd.feat


def scan(arc, it):
    """Type, hashes and, for a codable PNG, ids and features of one source; cached in cache/scan.jsonl by (path, size, mtime).
    None: the file changed while it was read. OSError: it cannot be read."""
    sp = os.path.join(arc.cachedir, "scan.jsonl")
    if arc._scan is None:
        arc._scan = {}
        try:
            for l in fence.read(sp).split(b"\n"):
                try:
                    r = json.loads(l); k = r.pop("k")
                    if r.get("gone"): arc._scan.pop(k, None)
                    else: arc._scan[k] = r
                except (ValueError, KeyError, AttributeError):
                    pass
        except OSError:
            pass
    key = None
    if it.get("data") is not None:
        data = it["data"]
    else:
        key = skey(it)
        if key in arc._scan:
            return arc._scan[key]
        data, s0, s1 = fence.read_source(it["src"])
        if (s0.st_size, s0.st_mtime_ns) != (s1.st_size, s1.st_mtime_ns) or (len(data), s0.st_mtime_ns) != (it["sz"], it["mt"]):
            return None
    e = dict(ty=png.sniff(data), sh=sha(data), sz=len(data))
    if e["ty"] == "png":
        try:
            info, skel, m, a = png.codable(data); oid = png.sid(a)
            e.update(id=oid, shape=[info["h"], info["w"], info["c"], 8], cvh=info["cvh"], m=sha(skel), skl=len(skel), skz=len(C.xz_pays(skel)))
            arc._keep(("src", oid), a)
            if arc.csize("feat", oid + ".npz") is None:
                save_feat(arc, oid, a)
        except png.NotCodable as ex:
            e["why"] = str(ex)
    if key is not None:
        arc._scan[key] = e
        if arc.cache_ok and not arc.ro:
            fence.mkdir(arc.cachedir); fd = fence.open_append(sp)
            try:
                os.write(fd, json.dumps(dict(e, k=key), ensure_ascii=True).encode() + b"\n")
            finally:
                os.close(fd)
    return e


def collect(sources, root=None):
    """-> ([dict(p archive path, src, sz, mt, mo)], number of links (to files and to folders) and special files skipped,
    [(folder or file, error)] that could not be listed: they are reported and make the run exit 1, never left out silently)."""
    root = os.path.abspath(os.fsdecode(root or fence.vault())); out = []; skipped = 0; bad = []

    def one(p):
        nonlocal skipped
        try:
            st = os.lstat(p)
        except OSError as e:
            bad.append((p, e.strerror or str(e))); return
        if not stat.S_ISREG(st.st_mode):
            skipped += 1; return
        rel = os.path.relpath(p, root)
        if rel == ".." or rel.startswith(".." + os.sep):
            raise Refused("source %s is outside --root %s" % (p, root))
        out.append(dict(p=check_path(rel), src=p, sz=st.st_size, mt=st.st_mtime_ns, mo=st.st_mode & 0o7777))
    for s in sources or [root]:
        s = os.path.abspath(os.fsdecode(s))
        if os.path.isdir(s) and not os.path.islink(s):
            for d, dirs, files in os.walk(s, onerror=lambda e: bad.append((os.fsdecode(e.filename) if e.filename else s, e.strerror or str(e)))):
                dirs.sort(); skipped += sum(1 for x in dirs if os.path.islink(os.path.join(d, x)))
                for f in sorted(files):
                    one(os.path.join(d, f))
        elif os.path.lexists(s):
            one(s)
        else:
            raise Refused("no such source: %s" % s)
    return out, skipped, bad


def report():
    return dict(files=0, src_bytes=0, stored=0, whole=0, ref=0, dups=0, deepest=0, skipped=[], changed=[], failed=[], unlistable=[], checked=0, png_as_bytes=[], gate_fail=0, unchanged=0, links=0, mp=0.0,
                cpu_png=0.0, big=[], total=0)


def prepare(arc, items, R, lib=False):
    """Scan; -> (nodes of codable PNGs by samples id, files stored as bytes)."""
    nodes = {}; files = []
    for i, it in enumerate(items):
        arc.tick(); s = arc.settings_for(it["p"])[0]
        if arc.progress and i % 250 == 249: arc.progress("scanned %d of %d sources" % (i + 1, len(items)))
        try:
            arc.free(it["p"]); e = scan(arc, it)
        except OSError as ex:
            R["failed"].append((it["p"], "cannot be read (%s)" % (ex.strerror or ex))); continue
        except Refused as ex:
            if lib: raise
            R["failed"].append((it["p"], str(ex))); continue
        if e is None:
            R["changed"].append(it["p"]); continue
        nm = dict(it, sets=s, sc=e)
        if e["ty"] == "other" and s["other"] == "skip" and not lib:
            R["skipped"].append((it["p"], e["sz"])); continue
        if e["ty"] == "png" and "id" in e and s["png"] == "pixels":
            nd = nodes.get(e["id"])
            if nd is None:
                nd = nodes[e["id"]] = Node(e["id"], e["shape"])
            nd.names.append(nm); nd.size = max(nd.size, e["sz"])
        else:
            if e["ty"] == "png":
                R["png_as_bytes"].append((it["p"], e.get("why", "png = keep")))
            files.append(nm)
    return list(nodes.values()), files


def S(nm, ov):
    return dict(nm["sets"], **ov) if ov else nm["sets"]


def dedup_rep(arc, oid, path, s, pins):
    """A shared stored representation of this picture that the path may use (depth within its chain, every link allowed)."""
    for r in sorted(arc.by_obj.get((1, oid), ())):
        e = arc.reps[(1, oid, r)]
        if e["st"] in ("present", "cond") and not e["rec"].get("f", 0) & 1 and e["rec"].get("d", 0) <= s["chain"] and all(arc.link_ok(path, s, b, pins) for b in arc.chain((1, oid, r))[1:]):
            return r
    return None


def members(arc, shape, pins, exclude):
    """Stored members of a bucket: representations that names pin (not condemned, not a wrapped PNG), as fixed nodes."""
    n0 = shape[0] * shape[1] * shape[2] * shape[3] // 8; out = []
    for key in sorted(k for k in pins if k[0] == 1 and k not in exclude):
        e = arc.reps.get(key)
        if not e or e["st"] != "present" or e["rec"]["c"] == C.PNG_FILE or e["rec"]["n0"] != n0 or arc.head(key[1], key[2]) != tuple(shape):
            continue
        nd = Node(key[1], shape, e["rec"]["sz"]); nd.cur = nd.rep = key[2]; nd.fixed = True; nd.depth = e["rec"].get("d", 0)
        nd.names = [dict(p=p, sets=arc.settings_for(p)[0]) for p in pins[key]]; out.append(nd)
    return out


def tname(a, b, kind=""):
    return "%s.%s.e%d.b%s%s" % (a.id, b.id, a.eff, a.band, kind)


def wname(a, effort=None):
    return "%s.e%d.b%s" % (a.id, a.eff if effort is None else effort, a.band)


def effok(rec, eff):
    """Was this stored stream chosen at effort eff: its JPEG XL effort, or for a form without JPEG XL the effort on its record (fe)."""
    return rec.get("e", 0) == eff or (not rec.get("e", 0) and rec.get("fe", eff) == eff)


def seed(arc, a, b):
    """A stored representation of picture a on (any representation of) picture b holds a payload for that edge: it goes back into
    the cache instead of being coded again (13.4 rebase by header). -> (file bytes, kind "" block map / ".d" whole difference) or None."""
    for r in sorted(arc.by_obj.get((1, a.id), ())):
        e = arc.reps[(1, a.id, r)]; rec = e["rec"]
        if rec.get("b") == b.id and rec["c"] in (2, 3, 5, 6) and effok(rec, a.eff) and e["st"] == "present":
            try:
                hd, pay = arc._load(1, a.id, r)
            except ImgArcError:
                continue
            kind = ".d" if hd["codec"] == C.REF_DIFF_JXL else ""; arc.cput("trial", tname(a, b, kind), TH.pack(b"NVT1", hd["codec"], 1.0 if kind else 0.0) + bytes(pay))
            return 160 + len(pay), kind
    return None


def trial(arc, a, b, xmax, code):
    """Picture a on base b by block map. -> (file bytes or None, exact share of changed tiles) or None when not coded and not cached."""
    nm = tname(a, b); n = arc.csize("trial", nm); hd = arc.chead("trial", nm, TH.size) if n is not None else None      # the header alone: the payload is not read to learn its length
    if hd is not None and len(hd) >= TH.size:
        _, cid, x = TH.unpack(hd)
        if cid or x > xmax:
            return (147 + n if cid else None), x
    if n is None:
        t = seed(arc, a, b)
        if t is not None and t[1] == "": return t[0], 0.0
    if not code:
        return None
    arc.tick(); A, B = load(arc, a), load(arc, b); tm, x = C.changed_share(A, B)
    cid, pay = C.enc_ref(A, B, a.eff, a.band) if x <= xmax else (0, b"")
    arc.cput("trial", nm, TH.pack(b"NVT1", cid, x) + pay)
    return (160 + len(pay) if cid else None), x


def screen(arc, a, cands, code):
    """Whole-difference screen (11.4): effort-1 sizes of a and of a - b for up to three bases; the best is coded as codec 2 if it beats a.
    -> (base node, file bytes) or None."""
    nm = "%s.scr.e%d.b%s" % (a.id, a.eff, a.band); hit = arc.cget("trial", nm); by = {c.id: c for c in cands}
    if hit is None:
        if not code:
            return None
        arc.tick(); A = load(arc, a); bands = C.bands_of(A.shape[0], A.shape[1], a.band); s0 = sum(len(C.cjxl(A[y0:y1], 1)) for y0, y1 in bands); best = None
        for b in cands[:3]:
            B = load(arc, b); s = sum(len(C.cjxl(A[y0:y1] - B[y0:y1], 1)) for y0, y1 in bands)
            if s < s0 and (best is None or s < best[0]): best = (s, b)
        if best is not None:
            cid, pay = C.enc_diff(A, load(arc, best[1]), a.eff, a.band); arc.cput("trial", tname(a, best[1], ".d"), TH.pack(b"NVT1", cid, 1.0) + pay)
        hit = json.dumps(dict(best=best[1].id if best else None, tried=[c.id for c in cands[:3]])).encode(); arc.cput("trial", nm, hit)
    j = json.loads(hit).get("best")
    if j in by:
        n = arc.csize("trial", tname(a, by[j], ".d"))
        if n: return by[j], 147 + n
    return None


def whole(arc, nd, code):
    """Bytes of the picture stored whole at its effort (measured), or None. A whole form already in obj/ at that effort is taken
    over (a repacked picture is not coded again for a size that is on disk)."""
    if nd.W is None:
        n = arc.csize("whole", wname(nd))
        if n is None and nd.cur is not None:
            for r in sorted(arc.by_obj.get((1, nd.id), ())):
                e = arc.reps[(1, nd.id, r)]; rec = e["rec"]
                if e["st"] == "present" and not rec.get("d") and rec["c"] in (C.WHOLE_JXL, C.WHOLE_XZ, C.BANDS) and effok(rec, nd.eff):
                    try:
                        hd, pay = arc._load(1, nd.id, r)
                    except ImgArcError:
                        continue
                    arc.cput("whole", wname(nd), bytes([hd["codec"]]) + bytes(pay)); n = 1 + len(pay); break
        if n is None and code:
            arc.tick(); cid, pay = C.enc_whole(load(arc, nd), nd.eff, nd.band); arc.cput("whole", wname(nd), bytes([cid]) + pay); n = 1 + len(pay)
        nd.W = None if n is None else 159 + n
    return nd.W


def forest(n, nn, big, edges, roots, cap, dfix, link=None):
    """parent[i] (index or None) and depth[i] for the nn new pictures; members nn..n-1 are fixed nodes of depth dfix (cost 0, never
    re-parented). Greedy growth by cheapest admissible edge under each picture's own depth cap, then local improvement.
    link[k][j]: may picture k have picture j on its chain (the cross_folder rule; for a stored member j also everything stored
    under it). It is asked for the WHOLE chain a picture would get, like the depth cap, never for the direct base alone."""
    parent = [None] * n; depth = [None] * nn + [int(d) for d in dfix[nn:]]; kids = [[] for _ in range(n)]; heap = []
    for i in range(nn):
        for j, c in edges[i].items():
            kids[j].append((c, i))

    def okc(k, par):
        while par is not None and link is not None:
            if not link[k][par]: return False
            par = parent[par] if par < nn else None
        return True

    def add(i, par):
        if i < nn:
            parent[i] = par; depth[i] = 0 if par is None else depth[par] + 1
        for c, k in kids[i]:
            if depth[k] is None and depth[i] + 1 <= cap[k] and okc(k, i):
                heapq.heappush(heap, (c, k, i))

    def grow():
        while heap:
            c, k, par = heapq.heappop(heap)
            if depth[k] is None and depth[par] + 1 <= cap[k] and okc(k, par):
                add(k, par)
    for j in range(nn, n):
        add(j, None)
    for r in roots:
        if depth[r] is None:
            add(r, None)
    grow()
    while any(d is None for d in depth[:nn]):
        r = max((i for i in range(nn) if depth[i] is None), key=lambda i: (sum(1 for c, k in kids[i] if depth[k] is None), -big[i], -i))
        add(r, None); grow()

    def cost(i):
        return big[i] if parent[i] is None else edges[i][parent[i]]

    def subtree(r):
        ch = collections.defaultdict(list)
        for i in range(nn):
            if parent[i] is not None: ch[parent[i]].append(i)
        out = {}; st = [(r, 0)]
        while st:
            v, d = st.pop(); out[v] = d; st.extend((w, d + 1) for w in ch[v])
        return out
    for _ in range(50):
        changed = False
        for i in sorted(range(nn), key=lambda i: (-cost(i), i)):
            cur = cost(i); best = (big[i], -1) if big[i] < cur else None; sub = None
            for j, c in sorted(edges[i].items(), key=lambda kv: (kv[1], kv[0])):
                if c < (best[0] if best else cur):
                    if sub is None: sub = subtree(i)
                    if j not in sub and all(depth[j] + 1 + rd <= cap[v] for v, rd in sub.items()) and all(okc(v, j) for v in sub): best = (c, j)
            if best is not None:
                if sub is None: sub = subtree(i)
                d0 = 0 if best[1] < 0 else depth[best[1]] + 1; parent[i] = None if best[1] < 0 else best[1]; changed = True
                for v, rd in sub.items(): depth[v] = d0 + rd
        if not changed:
            break
    for i in range(nn):                                   # final check: no cycle, depths consistent and within each cap
        seen = set(); v = i; d = 0
        while v < nn and parent[v] is not None:
            assert v not in seen; seen.add(v); v = parent[v]; d += 1
        assert d + (depth[v] if v >= nn else 0) == depth[i] <= cap[i], "layout broke a depth cap"
        assert okc(i, parent[i]), "layout broke the cross_folder rule"
    return parent, depth


def plan_bucket(arc, new, fixed, mode, ov, code, exact, pins):
    """Chooses, for every new picture of one bucket (same height, width, channels, bits), whole or a reference; sets nd.parent / kind / bytes / est."""
    new = sorted(new, key=lambda nd: natkey(nd.todo[0]["p"])); nodes = new + fixed; n = len(nodes); nn = len(new)
    for nd in nodes:
        ss = [S(nm, ov) for nm in (nd.names if nd.fixed else nd.todo)]
        nd.cap = min(s["chain"] for s in ss); nd.eff = max(s["effort"] for s in ss); nd.mg = max(s["min_gain"] for s in ss); nd.search = LEVEL[max(LEVEL.index(s["search"]) for s in ss)]
        nd.band = ss[0]["band_mp"]; nd.nc = [(folder(nm["p"]), s["cross_folder"] == "yes") for nm, s in zip(nd.names if nd.fixed else nd.todo, ss)]
        nd.big = 3 * nd.nbytes + 400e6 > arc.mem_mb * 1e6
        if not nd.fixed:
            nd.parent = None; nd.depth = 0; nd.kind = "whole"; nd.W = None; nd.est = False; nd.ek = ""; nd.kids = 0; nd.rep = None; nd.failed = False; nd.wb = 0
    if mode == "wrap":
        for nd in new:
            nd.kind = "wrap"; nd.bytes = 160 + nd.size
        return
    E = [dict() for _ in range(nn)]; KD = [dict() for _ in range(nn)]; XS = [dict() for _ in range(nn)]; hubs = []; A = None; LK = None
    if mode == "search" and n > 1 and any(nd.cap >= 1 and not nd.big for nd in new):
        fid = {}; F = np.array([fid.setdefault(nd.nc[0][0], len(fid)) for nd in nodes]); X = np.array([all(c for _, c in nd.nc) for nd in nodes])
        A = (F[:, None] == F[None, :]) | (X[:, None] & X[None, :])                    # linked() for pictures with one name, as arrays
        for i, nd in enumerate(nodes):
            if len(nd.nc) > 1:
                for j, md in enumerate(nodes):
                    A[i, j] = linked(nd.nc, md.nc); A[j, i] = linked(md.nc, nd.nc)
        for j in range(nn, n):                                                        # a stored member brings its stored chain: every file under it must be allowed as well
            for b in arc.chain((1, nodes[j].id, nodes[j].rep))[1:]:
                qn, hid = arc.base_names(b, pins, None, ov)
                for i in range(nn):
                    if A[i, j] and not linked(nodes[i].nc, qn, hid): A[i, j] = False
        LK = A[:nn].copy()
        ids = np.array([nd.id for nd in nodes]); big = np.array([nd.big for nd in nodes]); cap = np.array([nd.cap for nd in nodes]); dfix = np.array([nd.depth if nd.fixed else 0 for nd in nodes])
        A &= ids[:, None] != ids[None, :]; A[nn:, :] = False; A[:, big] = False; A[big, :] = False; A &= (dfix[None, :] + 1) <= cap[:, None]
        SIG = np.stack([feat(arc, nd)[0] for nd in nodes]); THB = np.stack([feat(arc, nd)[1].astype(np.int16).ravel() for nd in nodes])
        Sh = np.zeros((nn, n), np.float32)
        for i in range(nn):
            Sh[i] = (SIG == SIG[i]).mean(axis=1)
        gain = np.where((Sh >= 0.5) & A[:nn], Sh, 0.0); cur = np.zeros(nn); assign = np.full(nn, -1); isopen = np.zeros(nn, bool)   # hubs: greedy facility location
        for j in range(nn, n):
            b = gain[:, j] > cur; assign[b] = j; cur[b] = gain[b, j]
        while nn:
            imp = np.maximum(gain[:, :nn] - cur[:, None], 0.0); imp[isopen, :] = 0.0; tot = imp.sum(axis=0) - cur; tot[isopen] = -1e18; j = int(np.argmax(tot))
            if tot[j] <= 1e-6:
                break
            isopen[j] = True; cur[j] = 0.0; assign[j] = -1; b = (gain[:, j] > cur) & ~isopen; assign[b] = j; cur[b] = gain[b, j]
        hubs = [j for j in range(nn) if isopen[j]]; byfold = collections.defaultdict(list)
        for i, nd in enumerate(nodes):
            byfold[nd.nc[0][0]].append(i)
        for l in byfold.values():
            l.sort(key=lambda i: (natkey((nodes[i].names if nodes[i].fixed else nodes[i].todo)[0]["p"]), i))
        for i in range(nn):
            ok = A[i]; nd = nodes[i]
            if not ok.any():
                continue
            s = np.where(ok, Sh[i], -1.0); td = np.abs(THB - THB[i]).mean(axis=1); td[~ok] = 1e9; top = int(np.argmax(s)); thb = int(np.argmin(td)); seq = []
            c = ([int(assign[i])] if assign[i] >= 0 else []) + [top, thb]
            if nd.keep:                                        # only the header changes: the base it has, with the payload it has; no search
                rec = arc.reps[(1, nd.id, nd.cur)]["rec"]; c = sorted((j for j, md in enumerate(nodes) if md.id == rec.get("b")), key=lambda j: nodes[j].rep != rec.get("br"))
                for j in [j for j in c if ok[j]]:
                    t = seed(arc, nd, nodes[j])
                    if t is not None: E[i][j] = t[0]; KD[i][j] = t[1]; XS[i][j] = 0.0
                if E[i]: continue
            elif nd.search != "fast":
                l = byfold[nd.nc[0][0]]; k = l.index(i); seq = ([l[k - 1]] if k > 0 else []) + ([l[k + 1]] if k + 1 < len(l) else []) + ([l[0]] if k > 0 else []); c += seq
            if nd.search == "exhaustive" and not nd.keep:
                c += [int(j) for j in np.argsort(-s, kind="stable")[:16]]
            for j in [j for j in dict.fromkeys(c) if ok[j]]:
                t = trial(arc, nd, nodes[j], 0.5, code)
                if t is not None:
                    XS[i][j] = t[1]
                    if t[0]: E[i][j] = t[0]; KD[i][j] = ""
                elif not code:
                    nd.est = True
            if nd.search != "fast" and not E[i] and not nd.keep:
                sc = [j for j in dict.fromkeys(([top] if XS[i].get(top, 0) <= 0.9 else []) + [thb] + seq) if ok[j]]
                t = screen(arc, nd, [nodes[j] for j in sc], code) if sc else None
                if t is not None:
                    j = nodes.index(t[0]); E[i][j] = t[1]; KD[i][j] = ".d"
    for i, nd in enumerate(new):                           # whole sizes measured at once: no edge, hubs, best edge with a quarter or more changed; all with exhaustive / --exact
        if nd.keep and E[i] and "w" in arc.reps[(1, nd.id, nd.cur)]["rec"]:
            nd.W = arc.reps[(1, nd.id, nd.cur)]["rec"]["w"]                          # its whole size was measured when it was stored
        elif not E[i] or (not nd.keep and (i in hubs or exact or nd.search == "exhaustive" or XS[i].get(min(E[i], key=E[i].get), 1.0) >= 0.25)):
            whole(arc, nd, code)
        else:
            whole(arc, nd, False)
    capl = [nd.cap for nd in nodes]; dfl = [nd.depth if nd.fixed else 0 for nd in nodes]

    def layout():
        m = [(nd.W, nd.size) for nd in new if nd.W is not None]; r = sum(a for a, _ in m) / max(1, sum(b for _, b in m)) if m else 0.49
        bigs = [nd.W if nd.W is not None else int(nd.size * r) + 160 for nd in new]
        adm = [{j: b for j, b in E[i].items() if b <= (1 - new[i].mg / 100) * bigs[i]} for i in range(nn)]
        return forest(n, nn, bigs, adm, hubs, capl, dfl, LK) + (bigs,)
    parent, depth, bigs = layout()
    if A is not None:                                      # root round: up to two more trials for each picture the layout stores whole
        more = False
        for i in range(nn):
            nd = nodes[i]
            if parent[i] is None and nd.search != "fast" and A[i].any() and not nd.keep:
                sub = {i}; grew = True
                while grew:
                    grew = False
                    for k in range(nn):
                        if parent[k] in sub and k not in sub: sub.add(k); grew = True
                s = np.where(A[i], Sh[i], -1.0); lim = 0.3 if n >= 32 else 0.5
                for j in [int(j) for j in np.argsort(-s, kind="stable") if s[j] >= lim and int(j) not in XS[i] and int(j) not in sub][:2]:
                    t = trial(arc, nd, nodes[j], 1 - lim, code)
                    if t is None:
                        nd.est = True; continue
                    XS[i][j] = t[1]; more = True
                    if t[0]: E[i][j] = t[0]; KD[i][j] = ""
        if more:
            parent, depth, bigs = layout()
    for _ in range(3):                                     # roots whose whole size is still an estimate are coded, then the layout is repeated
        todo = [nd for i, nd in enumerate(new) if parent[i] is None and nd.W is None]
        if not todo or not code:
            break
        for nd in todo:
            whole(arc, nd, True)
        parent, depth, bigs = layout()
    for i, nd in enumerate(new):
        j = parent[i]; nd.parent = None if j is None else nodes[j]; nd.depth = depth[i]; nd.kind = "whole" if j is None else "ref"
        nd.bytes = bigs[i] if j is None else E[i][j]; nd.ek = "" if j is None else KD[i][j]; nd.est = nd.est or (j is None and nd.W is None)
    for nd in new:
        if nd.parent is not None: nd.parent.kids += 1
    for nd in new:                                          # floor: nothing is built on it and its form is larger than the source file -> the PNG as received
        if not nd.kids and not nd.est and nd.bytes - 160 > nd.size and (not nd.repack or nd.rawfn is not None):
            nd.wb = nd.bytes; nd.kind = "wrap"; nd.parent = None; nd.depth = 0; nd.bytes = 160 + nd.size


def known(arc, o):
    """What the records already say about the forms of a bytes object: j = payload bytes as JPEG XL, x = as xz (0: tried, does not pay)."""
    k = {}
    for r in arc.by_obj.get((2, o), ()):
        rec = arc.reps[(2, o, r)]["rec"]
        if rec["c"] == C.JPEG_JXL: k["j"] = rec["sz"] - 160
        elif "w" in rec: k.setdefault("j", rec["w"])
        if rec["c"] == C.BYTES_XZ: k["x"] = rec["sz"] - 160
        elif "x" in rec: k.setdefault("x", rec["x"])
    return k


def file_size(arc, f, s, code):
    """Stored bytes of a file kept as a bytes object under settings s -> (bytes, estimate?). From the cache, else from what the
    records of a stored copy say, else coded (code) or estimated."""
    e = f["sc"]; o, sz = e["sh"], e["sz"]; est = False; kn = known(arc, o)
    if e["ty"] == "jpeg" and s["jpeg"] == "jxl":
        nm = "%s.j%d" % (o, s["effort"]); j = arc.csize("whole", nm); j = kn.get("j") if j is None else j
        if j is None and code:
            arc.bytes_ladder(raw_of(arc, f), s, e["ty"], o); j = arc.csize("whole", nm)
        if j is None: return 160 + int(sz * 0.78), True
        if 0 < j < sz: return 160 + j, False
    if s["keep_xz"] == "yes":
        x = arc.csize("whole", o + ".xz"); x = kn.get("x") if x is None else x
        if x is None and code:
            arc.bytes_ladder(raw_of(arc, f), dict(s, jpeg="keep"), e["ty"], o); x = arc.csize("whole", o + ".xz")
        if x is None: est = True
        elif x: return 160 + x, est
    return 160 + sz, est


def plan_all(arc, nodes, files, mode, ov=None, code=True, exact=False, exclude=(), stored=False):
    """Plans everything; nothing is published. -> summary of what would be stored. A source that drops out while it is planned
    (unreadable, changed) loses its name here, for good, and is listed in T["lost"]; the rest is planned again without it.
    stored: the names are already in the archive (explain --repack), so "is in the archive" does not make them duplicates."""
    pins = arc._pins(); T = dict(bytes=0, est=False, forms=collections.Counter(), deepest=0, most_dependants=0, names=0, src=0, lost=[]); seen = set(); buckets = collections.defaultdict(list)
    for f in list(files):
        s = S(f, ov); dup = s["dedup"] == "yes" and (f["sc"]["sh"] in seen or (not stored and any(arc.reps[(2, f["sc"]["sh"], r)]["st"] == "present" for r in arc.by_obj.get((2, f["sc"]["sh"]), ()))))
        try:
            b, est = (0, False) if dup else file_size(arc, f, s, code)
        except Changed as ex:
            T["lost"].append(ex); files.remove(f); continue
        T["names"] += 1; T["src"] += f["sc"]["sz"]
        if dup:
            T["forms"]["duplicate"] += 1; continue
        seen.add(f["sc"]["sh"]); T["bytes"] += b; T["est"] = T["est"] or est
        T["forms"]["JPEG as JPEG XL" if f["sc"]["ty"] == "jpeg" and s["jpeg"] == "jxl" and b < 160 + f["sc"]["sz"] else "kept"] += 1
    for nd in nodes:
        nd.hits = []; nd.todo = []
        for nm in nd.names:
            s = S(nm, ov); r = dedup_rep(arc, nd.id, nm["p"], s, pins) if s["dedup"] == "yes" and not nd.repack else None
            if r: nd.hits.append((nm, r))
            else: nd.todo.append(nm)
        if nd.todo: buckets[nd.shape].append(nd)
    for shape in sorted(buckets):
        grp = buckets[shape]
        while grp:
            try:
                plan_bucket(arc, grp, members(arc, shape, pins, exclude) if mode == "search" else [], mode, ov, code, exact, pins); break
            except Changed as ex:
                if not any(nm["p"] == ex.path for nd in grp for nm in nd.names): raise ImgArcError("source %s" % ex)
                T["lost"].append(ex)
                for nd in grp:
                    nd.names = [nm for nm in nd.names if nm["p"] != ex.path]; nd.todo = [nm for nm in nd.todo if nm["p"] != ex.path]; nd.hits = [h for h in nd.hits if h[0]["p"] != ex.path]
                grp[:] = [nd for nd in grp if nd.todo]
        for nd in grp:
            priv = sum(1 for nm in nd.todo if S(nm, ov)["dedup"] == "no"); copies = max(1, priv + (1 if priv < len(nd.todo) else 0))
            T["bytes"] += nd.bytes * copies; T["est"] = T["est"] or nd.est; T["deepest"] = max(T["deepest"], nd.depth); T["most_dependants"] = max(T["most_dependants"], nd.kids)
            T["forms"]["PNG as received" if nd.kind == "wrap" else "whole" if nd.kind == "whole" else "reference"] += 1; T["forms"]["duplicate"] += len(nd.todo) - copies
    for nd in nodes:
        T["forms"]["duplicate"] += len(nd.hits)
        for nm in nd.names:
            s = S(nm, ov); T["names"] += 1; T["src"] += nm["sc"]["sz"] if "sc" in nm else nm["old"]["sz"]
            if "sc" in nm:
                mk = nm["sc"]["m"]
                if s["dedup"] == "no" or (mk not in seen and not arc.by_obj.get((2, mk))):
                    seen.add(mk); T["bytes"] += 160 + (nm["sc"]["skz"] if s["keep_xz"] == "yes" and nm["sc"]["skz"] else nm["sc"]["skl"])
    T["forms"] = dict(T["forms"]); T["buckets"] = buckets
    return T


def commit(arc, nd, R, mode, ov=None):
    """One picture through the gate (11.6): bases are committed before, so the reader takes them from obj/."""
    arc.tick(); todo = nd.todo; a = None
    if not nd.names:
        return
    try:
        a = load(arc, nd)                                                     # step 1: source re-read read-only, SHA-256 and id checked
    except Changed as ex:
        lost(R, ex); nd.failed = True; return
    shape, bits = nd.shape[:3], nd.shape[3]; rawc = {}

    def rawpng():
        if "b" not in rawc:
            rawc["b"] = bytes(nd.rawfn()) if nd.rawfn is not None else None if nd.repack else raw_of(arc, todo[0] if todo else nd.names[0])
        return rawc["b"]

    def ladder():
        par = nd.parent
        if nd.kind == "ref" and par is not None and par.rep is not None and not par.failed and par.depth + 1 <= nd.cap:
            t = arc.cget("trial", tname(nd, par, nd.ek))
            if t is not None and len(t) > TH.size and t[4]: yield t[4], memoryview(t)[TH.size:], (par.id, par.rep), par.depth + 1, nd.eff
        if nd.kind == "wrap" and rawpng() is not None: yield C.PNG_FILE, rawpng(), None, 0, nd.eff
        w = arc.cget("whole", wname(nd))
        if not w:
            cid, pay = C.enc_whole(a, nd.eff, nd.band); w = bytes([cid]) + pay; arc.cput("whole", wname(nd), w)
        # Retry after dependency planning. Never replace a reference, use a separate
        # cache key and retain the original as the next independently verified rung.
        if (arc.selective_jxl and nd.kind == 'whole' and nd.eff == 7 and w[0] == C.WHOLE_JXL
                and bits == 8 and shape[2] == 3 and (len(w)-1)*8 <= 2*shape[0]*shape[1]):
            alt = arc.cget('whole', wname(nd, 9))
            if not alt:
                arc.tick()
                cid, pay = C.enc_whole(a, 9, nd.band)
                alt = bytes([cid]) + pay
                arc.cput('whole', wname(nd, 9), alt)
            if alt[0] == C.WHOLE_JXL and len(alt) < len(w):
                nd.W = 159 + len(alt)
                yield alt[0], memoryview(alt)[1:], None, 0, 9
        nd.W = 159 + len(w); yield w[0], memoryview(w)[1:], None, 0, nd.eff
        for only in (C.WHOLE_JXL, C.WHOLE_XZ):
            cid, pay = C.enc_whole(a, nd.eff, nd.band, only)
            if pay != w[1:]: yield cid, pay, None, 0, nd.eff
        if nd.kind != "wrap" and rawpng() is not None: yield C.PNG_FILE, rawpng(), None, 0, nd.eff
    reps = {}; dec = res = None; put = set()
    try:
        if todo:
            shared = any(S(nm, ov)["dedup"] == "yes" for nm in todo); res = None
            for cid, pay, base, depth, effort in ladder():
                wv = nd.wb if cid == C.PNG_FILE else nd.W; extra = {"w": int(wv)} if wv and mode != "wrap" else {}
                if mode != "wrap" and not C.has_jxl(cid, pay): extra["fe"] = nd.eff       # a form without JPEG XL: the effort at which it was chosen (drift looks at it)
                res = arc.publish(1, cid, pay, nd.id, a, shape, bits, base, depth, private=not shared, effort=effort, extra=extra, path=todo[0]["p"])
                if res: break
                R["gate_fail"] += 1; arc.notes.append("gate: %r as %s did not decode to its source; next form" % (todo[0]["p"], C.NAMES.get(cid, cid)))
            if res is None:
                nd.failed = True
                for nm in todo:                                                   # last rung: the file itself as a bytes object
                    if nd.repack: raise ImgArcError("no form of %r passed the gate; the archive is unchanged for this name" % (nm["p"],))
                    buf = raw_of(arc, nm); R["stored"] += arc.put_file(nm["p"], buf, "png", S(nm, ov), nm["mt"], nm["mo"], cod=1)[0]; R["png_as_bytes"].append((nm["p"], "no pixel form passed the gate")); R["files"] += 1; R["src_bytes"] += len(buf)
                return
            rep, size, dec, isnew = res; nd.rep = rep; nd.depth = depth; R["checked"] += 1; R["stored"] += size if isnew else 0; R["deepest"] = max(R["deepest"], depth); R["ref" if depth else "whole"] += 1
            a = dec; nd.done = True; arc._drop(("src", nd.id))                    # equal element by element (the gate): the source array is let go, one copy of the picture stays
            first = True
            for nm in todo:
                if S(nm, ov)["dedup"] == "no" and not (first and not shared):
                    r2 = arc.publish(1, cid, pay, nd.id, a, shape, bits, base, depth, private=True, effort=effort, extra=extra, path=nm["p"])
                    if r2 is None: raise ImgArcError("a private copy of %r did not pass the gate" % (nm["p"],))
                    reps[nm["p"]] = r2[0]; R["stored"] += r2[1]; R["checked"] += 1
                else:
                    reps[nm["p"]] = rep
                    if S(nm, ov)["dedup"] == "no": first = False
            R["dups"] += sum(1 for nm in todo if reps[nm["p"]] == rep) - 1
        for nm, r in nd.hits:                                                     # step 2: a stored representation is used, after step 4 has been run on it
            try:
                d = arc._samples(nd.id, r, nm["p"]); ok = same(d, a)
            except ImgArcError:
                ok = False
            if not ok: raise ImgArcError("the stored representation %s.%s does not decode to %r; nothing was recorded for it (run verify)" % (nd.id, r, nm["p"]))
            if arc.reps[(1, nd.id, r)]["st"] == "cond": arc._rec("keep", k=1, o=nd.id, r=r)
            reps[nm["p"]] = r; dec = d if dec is None else dec; R["dups"] += 1; R["checked"] += 1
        last = [nm["p"] for nm in nd.names if nm["p"] in reps][-1:]
        for nm in nd.names:
            if nm["p"] not in reps: continue
            s = S(nm, ov); r = reps[nm["p"]]; d = dec if r == nd.rep or dec is None else arc._samples(nd.id, r, nm["p"])
            if [nm["p"]] == last and d.nbytes > arc.cache_mb * 1e6:
                d = [d]; a = dec = res = None                                     # a large picture's last name: the samples are handed over and let go once its file is built
            if nd.repack:
                old = nm["old"]
                if r == old["r"]:
                    put.add(nm["p"]); continue
                add = arc.put_png(nm["p"], s, nd.id, r, d, arc._bytes(old["m"], old["mr"], nm["p"]), None, {k: old.get(k) for k in ("sz", "sh", "mt", "mo")}, old=old)
                if add is None: raise ImgArcError("repack of %r would change what a read returns; the name still pins its old files" % (nm["p"],))
            else:
                try:
                    buf = raw_of(arc, nm); skel = png.skeleton(buf)[0]; n = len(buf); del buf
                    add = arc.put_png(nm["p"], s, nd.id, r, d, skel, nm["sc"]["cvh"], dict(sz=n, sh=nm["sc"]["sh"], mt=nm["mt"], mo=nm["mo"]))
                    if add is None:
                        R["png_as_bytes"].append((nm["p"], "the rebuilt PNG failed the test of section 7")); add = arc.put_file(nm["p"], raw_of(arc, nm), "png", s, nm["mt"], nm["mo"], cod=1)[0]
                except Changed as ex:                                             # this name's own file went away: it is left out and listed, the other names go on
                    lost(R, ex); put.add(nm["p"]); continue
                R["src_bytes"] += n
            R["files"] += 1; R["stored"] += add; R["mp"] += nd.shape[0] * nd.shape[1] / 1e6; put.add(nm["p"])
    except Changed as ex:                                                         # the file the samples were to come from went away under the commit: nothing half-done has a name
        lost(R, ex); R["failed"] += [(nm["p"], "left for the next run (%r, a source with the same pixels, dropped out)" % ex.path) for nm in nd.names if nm["p"] not in put and nm["p"] != ex.path and not nd.repack]
    arc.cdrop(nd.id)


def run(arc, items, mode="search", lib=False, R=None, dry=False, ov=None):
    """Scan, then files, then the pictures bucket by bucket (same height, width, channels): each bucket is planned and committed
    before the next is looked at, so names appear as the run goes and a stop at the time cap keeps them."""
    R = R if R is not None else report(); nodes, files = prepare(arc, items, R, lib); R["total"] += len(items); R.setdefault("plan_bytes", 0)
    if dry:
        T = plan_all(arc, nodes, files, mode, ov, True, False); R["plan_bytes"] = T["bytes"]; R["plan"] = {k: v for k, v in T.items() if k not in ("buckets", "lost")}
        for ex in T["lost"]: lost(R, ex)
        return R
    for f in files:
        arc.tick()
        try:
            buf = raw_of(arc, f)
        except Changed as ex:
            lost(R, ex); continue
        add, new = arc.put_file(f["p"], buf, f["sc"]["ty"], S(f, ov), f["mt"], f["mo"], cod=1 if f["sc"]["ty"] == "png" and "id" in f["sc"] else None)
        R["stored"] += add; R["plan_bytes"] += add; R["dups"] += not new; R["files"] += 1; R["src_bytes"] += len(buf); R["checked"] += 1
    by = collections.defaultdict(list)
    for nd in nodes: by[nd.shape].append(nd)
    for i, shape in enumerate(sorted(by)):
        t0 = cpu(); T = plan_all(arc, by[shape], [], mode, ov, True, False); R["plan_bytes"] += T["bytes"]; done = set(); n0 = R["files"]
        for ex in T["lost"]: lost(R, ex)
        for nd in sorted(T["buckets"].get(shape, ()), key=lambda nd: (nd.depth, natkey(nd.todo[0]["p"]))):
            if nd.big: R["big"].append(nd.todo[0]["p"])
            commit(arc, nd, R, mode, ov); done.add(nd.id)
        for nd in by[shape]:
            if nd.id not in done: commit(arc, nd, R, mode, ov)                # pictures that only needed a name on a stored object
        R["cpu_png"] += cpu() - t0
        if arc.progress: arc.progress("bucket %d of %d (%d x %d, %d channels): %d names stored, planned %d bytes; %d of %d sources done" % (i + 1, len(by), shape[1], shape[0], shape[2], R["files"] - n0, T["bytes"], R["files"], len(items)))
    return R


def unchanged(arc, it, rehash=False):
    """Is this source the one a name was stored from (size and mtime, with rehash also the SHA-256)."""
    put = arc.names.get(it["p"])
    try:
        return put is not None and put.get("sz") == it["sz"] and put.get("mt") == it["mt"] and (not rehash or sha(fence.read_source(it["src"])[0]) == put["sh"])
    except OSError:
        return False                                                          # the scan then reports it as unreadable


def pack(arc, sources=None, root=None, rehash=False, dry=False, exclude=()):
    """exclude: archive paths left out of this pack (nma: names the audio stage stores; they are not imgarc names)."""
    t0 = cpu(); items, links, bad = collect(sources, root); R = report(); R["links"] = links; R["unlistable"] = bad
    if exclude:
        ex = set(exclude); n = len(items); items = [it for it in items if it["p"] not in ex]; R["excluded"] = n - len(items)
    todo = [it for it in items if not unchanged(arc, it, rehash)]; R["unchanged"] = len(items) - len(todo)
    try:
        run(arc, todo, "search", R=R, dry=dry)
    except TimeCap as e:
        R["stopped"] = str(e)                                                 # the report so far is kept: what is stored stays stored
    finally:
        R["cpu"] = round(cpu() - t0, 1); R["notes"] = list(arc.notes)
        if not dry: arc.log("pack", R)
    return R


VARIANTS = (("chain", (0, 1, 2, 4, 8, settings.UNLIMITED)), ("cross_folder", ("yes", "no")), ("min_gain", (0, 10, 25, 50)), ("dedup", ("yes", "no")), ("search", ("fast",)),
            ("jpeg", ("jxl", "keep")), ("keep_xz", ("yes", "no")), ("png", ("pixels", "keep")))


def variants(arc, one, exact, skip=()):
    """One block per setting with the others unchanged, from the same streams (9 explain)."""
    vals = arc.settings_for(None)[0]; ruled = {k for _, _, kv in arc.cfg.rules for k in kv}
    return {key: [dict(one({key: v}, exact), value=settings.show(key, v), current=vals[key] == v and key not in ruled) for v in vs] for key, vs in VARIANTS if key not in skip}


def explain(arc, sources=None, root=None, exact=False):
    """The dry run: plans as pack would with real streams (kept in the cache), publishes nothing; then one block per setting.
    Sources that are already stored and unchanged are left out, as pack leaves them out (explain --repack is for those)."""
    t0 = cpu(); items, links, bad = collect(sources, root); R = report(); R["unlistable"] = bad
    todo = [it for it in items if not unchanged(arc, it)]; nodes, files = prepare(arc, todo, R)

    def one(ov, code):
        if ov and "png" in ov and ov["png"] == "keep":
            return dict(bytes=sum(160 + nm["sc"]["sz"] for nd in nodes for nm in nd.names) + plan_all(arc, [], files, "search", ov, code)["bytes"], est=False, deepest=0, most_dependants=0)
        T = plan_all(arc, nodes, files, "search", ov, code, exact)
        for ex in T["lost"]: lost(R, ex)
        return {k: v for k, v in T.items() if k not in ("buckets", "lost")}
    cur = one(None, True); out = dict(current=cur, variants=variants(arc, one, exact), skipped=R["skipped"], changed=R["changed"], failed=R["failed"], unlistable=bad, unchanged=len(items) - len(todo),
                                      png_as_bytes=R["png_as_bytes"], exact=exact)
    out["cpu"] = round(cpu() - t0, 1)
    return out


HEADER_ONLY = {"shared although dedup = no", "private copy although dedup = yes", "rebase"}


def renode(arc, nodes, p, why=()):
    """The node of a stored name that is planned again from the archive alone."""
    put = arc.names[p]; nd = nodes.get(put["o"]); e = arc.reps[(1, put["o"], put["r"])]
    if nd is None:
        sh = arc.head(put["o"], put["r"])
        if sh is None: raise ImgArcError("object file of %r is missing or damaged; run verify" % (p,))
        nd = nodes[put["o"]] = Node(put["o"], sh); nd.cur = put["r"]; nd.repack = True; nd.keep = True
        if e["rec"]["c"] == C.PNG_FILE: nd.rawfn = (lambda o=put["o"], r=put["r"]: arc._load(1, o, r)[1])
    nd.names.append(dict(p=p, sets=arc.settings_for(p)[0], old=put)); nd.size = max(nd.size, put.get("sz", 0)); nd.keep = nd.keep and bool(why) and set(why) <= HEADER_ONLY
    return nd


def what_if(arc, sel, exact=False):
    """explain --repack: what each setting would make of the names in scope after `set` and `repack --replan`: the planner on all
    of them, with the streams in the cache and in obj/. Nothing is coded unless exact; a size that was not coded is an estimate."""
    pins = arc._pins(); nodes = {}; files = []; skel = set(); png_ = set()
    for p in sel:
        put = arc.names[p]
        if put["k"] == "png":
            renode(arc, nodes, p); skel.add((2, put["m"], put["mr"])); png_.add(p)
        else:
            files.append(dict(p=p, sets=arc.settings_for(p)[0], sc=dict(ty=put["ty"], sh=put["o"], sz=put["len"])))
    exc = {k for k, ps in pins.items() if k[0] == 1 and all(q in png_ for q in ps)}; sk = sum(arc.reps[k]["rec"]["sz"] for k in skel if k in arc.reps)
    for nd in nodes.values(): nd.keep = False

    def one(ov, code):
        T = plan_all(arc, list(nodes.values()), files, "search", ov, code, exact, exclude=exc, stored=True)
        return dict({k: v for k, v in T.items() if k not in ("buckets", "lost")}, bytes=T["bytes"] + sk)
    return dict(current=one(None, exact), variants=variants(arc, one, exact, skip=("png",)), exact=exact)


def repack(arc, paths=None, only_required=False, replan=False, free_hidden=False, pixels=False, dry=False, explain=False, exact=False):
    """Makes stored pictures in scope what pack would produce under the settings now, from the archive alone (13.4).
    explain: nothing is written; the plan of this repack, and one block per setting for the names in scope (what_if)."""
    t0 = cpu(); pins = arc._pins(); need = arc._needed(); R = report(); R.update(required=0, smaller=0, replanned=0, cannot=[], plan_bytes=0); dry = dry or explain
    note = os.path.join(arc.root, "local", "replan.json"); key = sha(json.dumps([arc.cfg.dump(), sorted(arc.ov.items()), paths, replan, free_hidden], default=str).encode()); went = set()
    try:                                                    # a --replan that was stopped goes on where it stopped: the names it planned again under these settings and flags are noted in local/
        j = json.loads(fence.read(note)); went = set(j["done"]) if j["key"] == key and (replan or free_hidden) else set()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    R["before"] = sum(arc.reps[k]["rec"]["sz"] for k in need if k in arc.reps)
    sel = [p for p in sorted(arc.names) if in_scope(p, paths)]
    tp = {}; tf = []; px = []; ts = []
    for p in sel:
        put = arc.names[p]; req, sm, no = arc.drift(p, put, pins); R["cannot"] += [(p, x) for x in no]
        meta = [x for x in sm if x.startswith("metadata ")]; sm2 = [x for x in sm if "--pixels" not in x and x not in meta]; why = req + ([] if only_required else sm2)
        if put["k"] == "png" and not why and p not in went and (replan or (free_hidden and any(k not in pins for k in arc.chain(arc._okey(put))[1:]))): why = ["replan"]
        R["required"] += bool(req); R["smaller"] += bool(not req and (sm2 or meta) and not only_required); R["replanned"] += why == ["replan"]
        if pixels and any("--pixels" in x for x in sm): px.append(p)
        elif why and put["k"] == "png": tp[p] = why
        elif why: tf.append(p)
        if meta and not only_required: ts.append(p)                           # the metadata (skeleton) object alone is stored again
    while True:                                             # rebase: names built on a representation that is being replaced are planned again with it
        gone = {k for k, ps in pins.items() if k[0] == 1 and all(q in tp for q in ps)}
        add = [p for p in arc.names if p not in tp and arc.names[p]["k"] == "png" and any(k in gone for k in arc.chain(arc._okey(arc.names[p]))[1:])]
        if not add: break
        for p in add: tp[p] = ["rebase"]
    R["plan"] = dict(png=len(tp), files=len(tf), pixels=len(px), metadata=len(ts)); R["after_plan"] = R["before"]
    if explain: R["what_if"] = what_if(arc, sel, exact)
    if dry and not tp:
        R["cpu"] = round(cpu() - t0, 1); return R
    nodes = {}
    for p in tp: renode(arc, nodes, p, tp[p])
    by = collections.defaultdict(list)
    for nd in nodes.values(): by[nd.shape].append(nd)
    exc = {k for k, ps in pins.items() if k[0] == 1 and all(q in tp for q in ps)}
    if dry:
        T = plan_all(arc, list(nodes.values()), [], "search", None, True, False, exclude=exc); R["plan_bytes"] = T["bytes"]; kept = set()
        for q, put in arc.names.items():
            kept.update(([] if q in tp else arc.chain(arc._okey(put))) + ([(2, put["m"], put["mr"])] if put["k"] == "png" else []))
        R["after_plan"] = sum(arc.reps[k]["rec"]["sz"] for k in kept if k in arc.reps) + T["bytes"]; R["cpu"] = round(cpu() - t0, 1)
        return R
    try:
        for i, shape in enumerate(sorted(by)):              # bucket by bucket, as pack does
            T = plan_all(arc, by[shape], [], "search", None, True, False, exclude=exc); R["plan_bytes"] += T["bytes"]
            for nd in sorted(T["buckets"].get(shape, ()), key=lambda nd: (nd.depth, natkey(nd.todo[0]["p"]))):
                commit(arc, nd, R, "search"); went.update(nm["p"] for nm in nd.names)
            if arc.progress: arc.progress("bucket %d of %d (%d x %d): %d pictures planned again; %d names re-pinned so far" % (i + 1, len(by), shape[1], shape[0], len(by[shape]), R["files"]))
        for p in tf:
            arc.tick(); put = arc.names[p]; data = arc.read(p); s = arc.settings_for(p)[0]; o, r, sz, new = arc.store_bytes(data, s, put["ty"], p, fresh=True); R["stored"] += sz if new else 0; R["checked"] += 1
            if r != put["r"]:
                arc._rec("put", **dict({k: v for k, v in put.items() if k not in ("s", "n", "ts", "t")}, p=p, r=r)); R["files"] += 1
        for p in ts:
            arc.tick(); put = arc.names[p]; s = arc.settings_for(p)[0]; skel = arc._bytes(put["m"], put["mr"], p); m, mr, sz, new = arc.store_bytes(skel, s, "skel", p, fresh=True); R["stored"] += sz if new else 0
            if mr != put["mr"]:                               # another file for the metadata: the name is put again only after the rebuilt PNG gave the same rh (step 7)
                if arc.put_png(p, s, put["o"], put["r"], arc._samples(put["o"], put["r"], p), skel, None, {k: put.get(k) for k in ("sz", "sh", "mt", "mo")}, old=put, reskel=True) is None:
                    raise ImgArcError("repack of the metadata of %r would change what a read returns; the name still pins its old files" % (p,))
                R["files"] += 1; R["checked"] += 1
        for p in px:
            arc.tick(); put = arc.names[p]; run(arc, [dict(p=p, data=arc.read(p), sz=put["len"], mt=put.get("mt"), mo=put.get("mo"))], "search", R=R)
    except TimeCap as e:
        R["stopped"] = str(e)
    finally:
        R["after"] = sum(arc.reps[k]["rec"]["sz"] for k in arc._needed() if k in arc.reps); R["cpu"] = round(cpu() - t0, 1); R["notes"] = list(arc.notes); arc.log("repack", R)
        if R.get("stopped") and (replan or free_hidden): fence.write_file(note, json.dumps(dict(key=key, done=sorted(went))).encode(), sync=False)
        elif os.path.exists(note): fence.unlink(note)
    return R
