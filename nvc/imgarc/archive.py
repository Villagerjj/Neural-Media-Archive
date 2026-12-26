"""The archive (spec 2, 10-14): fold of the journals, read path, the gate, delete / rename, verify, stats, gc.
Planning and packing live in plan.py; every write goes through fence.py."""
import collections, hashlib, json, os, platform, resource, stat, sys, time, uuid, zlib
import numpy as np
from . import fence, png, codec as C, obj, journal, settings, kat
from .fence import ImgArcError, NotFound, Missing, Damaged, Refused
from .codec import Stage
from .journal import folder
_ST = {}                 # self-tests passed in this process (a failure is never remembered)
CMARK = "IMGARC-CACHE"   # marks a directory as an imgarc cache: gc --cache empties only such a directory, and only its own parts


class TimeCap(ImgArcError):
    """Stopped at the time cap or for lack of disk space; run again (exit code 3)."""


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cpu():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + u.ru_utime + u.ru_stime


def form(rec):
    c = rec["c"]
    if c == C.BANDS: return "reference (bands)" if rec.get("d") else "whole (bands)"
    return C.NAMES.get(c, "codec %d" % c)


def in_scope(p, paths):
    """Is the archive path p selected by a list of paths (names or folders; none, or "", selects everything)."""
    return not paths or any(q == "" or p == q or p.startswith(q.rstrip("/") + "/") for q in paths)


def linked(pn, qn, every=False):
    """The cross_folder rule of 8.3, the one function the planner and drift both use: may a picture with the names
    pn = [(folder, cross_folder yes?)] have on its chain a file that the names qn stand for. Each name of the picture needs a name
    of the base in its own folder, or yes on both ends. For a hidden base qn are the names built on it, and all of them must fit."""
    return all((all if every else any)(fp == fq or (cp and cq) for fq, cq in qn) for fp, cp in pn)


def same(a, b):
    """Element-by-element equality of two sample arrays, strip by strip (no boolean array of the whole picture)."""
    if a.shape != b.shape or a.dtype != b.dtype: return False
    step = max(1, (8 << 20) // max(1, a[:1].nbytes))
    return all(np.array_equal(a[y:y + step], b[y:y + step]) for y in range(0, len(a), step))


class _File:
    def __init__(self, arc, path):
        self.arc, self.path, self.pos, self.size = arc, path, 0, arc.stat(path)["size"]

    def read(self, n=-1):
        b = self.arc.read(self.path, self.pos, None if n is None or n < 0 else n); self.pos += len(b)
        return b

    def seek(self, o, whence=0):
        self.pos = max(0, o if whence == 0 else self.pos + o if whence == 1 else self.size + o)
        return self.pos

    def tell(self):
        return self.pos

    def close(self):
        pass


class Archive:
    @classmethod
    def create(cls, root, preset="balanced", sources=(), check_only=False, **kw):
        """check_only (init -n): every check of 14.1, nothing created -> the settings text that would be written."""
        rp = fence.allow(root, "archive root", sources)
        if os.path.exists(rp) and (not os.path.isdir(rp) or os.listdir(rp)):
            raise Refused("%s exists and is not an empty directory" % rp)
        s = settings.Settings("")
        for k, v in settings.preset(preset).items():
            s.d[k] = (v, "preset")
        if check_only:
            return s.dump()
        fence.mkdir(rp); fence.write_file(os.path.join(rp, "imgarc.toml"), s.dump().encode("utf-8", "surrogateescape"))
        fence.write_file(os.path.join(rp, "FORMAT"), ("imgarc 1\n%s\n" % uuid.uuid4().hex).encode())
        return cls(rp, write=True, sources=sources, **kw)

    def __init__(self, root, write=False, cache_mb=256, mem_mb=1200, jobs=1, cache=None, overrides=None, time_cap=None, sources=(), dry=False, keep_cache=False):
        """dry: nothing is published; journal records are folded in memory only (what -n shows). With write as well the cache may
        still be written (pack / repack -n, explain); without it nothing at all is written. jobs: accepted, one process is used."""
        self.root = os.path.realpath(root); self.J = None; self._lock = None
        try:
            f = fence.read(os.path.join(self.root, "FORMAT")).decode("ascii", "replace").split("\n")
        except OSError:
            raise Refused("%s is not an imgarc archive (no FORMAT file)" % self.root)
        if f[0] != "imgarc 1" or len(f) < 2 or len(f[1]) != 32:
            raise Refused("archive format %r is not 'imgarc 1'" % f[0])
        self.uuid = f[1]; self.mid = journal.machine(self.uuid); self.write_ok = write and not dry; self.dry = dry; self.cache_ok = write; self.ro = None; self.notes = []
        self.cache_mb, self.mem_mb, self.ov = cache_mb, mem_mb, dict(overrides or {}); self.progress = None; self.keep_cache = keep_cache
        self.selective_jxl = False
        self.t_end = time.time() + time_cap if time_cap else None
        self._lru = collections.OrderedDict(); self._lru_n = 0; self._built = None; self._skel = None; self._scan = None; self._shapes = {}; self._okb = set()
        self.cachedir = os.path.join(self.root, "cache"); self.own_cache = True; self.cfg_error = None; C.threads()
        try:
            if write:
                fence.allow(self.root, "archive root", sources)
                for d in ("cache", "local") if dry else ("journal", "obj", os.path.join("tmp", self.mid), "cache", "log", "local"):
                    fence.mkdir(os.path.join(self.root, d))
                self._lock = fence.lock(os.path.join(self.root, "local", "lock"))
                if cache:
                    self.cachedir = self._ext_cache(cache)
                if not os.path.exists(os.path.join(self.cachedir, CMARK)):
                    fence.write_file(os.path.join(self.cachedir, CMARK), b"imgarc cache: scan.jsonl, feat/, trial/ and whole/ here may be deleted at any time\n", sync=False)
            self.J = journal.Journal(self.root, self.uuid, self.mid); self._fold()
            try:
                text = fence.read(os.path.join(self.root, "imgarc.toml")).decode("utf-8", "surrogateescape")
            except OSError:
                text = ""
            try:
                self.cfg = settings.Settings(text)
            except Refused as e:                               # 2 / 8.1: reading never needs the settings file
                if write or dry:
                    raise Refused("%s; correct that line, or put imgarc.toml.bak back, or delete imgarc.toml (the built-in defaults then hold). Reading works without it" % e)
                self.cfg = settings.Settings(""); self.cfg_error = str(e); self.notes.append("imgarc.toml cannot be used (%s): the built-in defaults stand in; reading does not need the file" % e)
            if self.write_ok and not self.ro:
                self._start()
        except BaseException:
            self.close(); raise

    def _ext_cache(self, d):
        """A --cache directory (14.1 b): empty or new, or marked as an imgarc cache, or the cache/ of an imgarc archive; nothing else is used."""
        d = fence.allow(d, "--cache directory")
        if os.path.isdir(d) and os.listdir(d) and not os.path.exists(os.path.join(d, CMARK)):
            try:
                ours = os.path.basename(d) == "cache" and fence.read(os.path.join(os.path.dirname(d), "FORMAT")).startswith(b"imgarc ")
            except OSError:
                ours = False
            if not ours:
                raise Refused("--cache directory %s is not empty and was not made by imgarc (it holds no %s file)" % (d, CMARK))
        fence.mkdir(d); self.own_cache = False
        return d

    # ------------------------------------------------------------ journal fold
    def _fold(self):
        self.names = {}; self.reps = {}; self.by_obj = collections.defaultdict(set); self._tool = {}; self._dirs = None; self._usr = None
        for n, mid, s, rec in self.J.load():
            self._apply(rec, mid)
        if self.J.problems:
            self.ro = "the journal is damaged (%s)" % "; ".join(self.J.problems[:3])
        if self.ro:
            self.notes.append("archive opened READ-ONLY: " + self.ro)

    def _apply(self, rec, mid):
        t = rec["t"]; self._usr = None
        if t == "put":
            if rec["p"] not in self.names: self._dadd(rec["p"], 1)
            self.names[rec["p"]] = rec
        elif t == "rm":
            if self.names.pop(rec["p"], None) is not None: self._dadd(rec["p"], -1)
        elif t == "mv":
            p, q = rec["p"], rec["q"]; self._dirs = None
            if rec.get("dir"):                                 # 5.6: one simultaneous mapping: every moved name leaves before any arrives
                moved = [(k, self.names.pop(k)) for k in [k for k in self.names if k.startswith(p + "/")]]
                for k, v in moved:
                    self.names[q + k[len(p):]] = v
            elif p in self.names:
                self.names[q] = self.names.pop(p)
        elif t == "obj":
            key = (rec["k"], rec["o"], rec["r"])
            if rec["k"] not in (1, 2) or rec["c"] not in (C.SAMPLE if rec["k"] == 1 else C.BYTEC) or rec.get("f", 0) & 0xFE:
                self.ro = "it holds an object of unknown kind, codec or flag"; return
            e = self.reps.get(key)
            if e: e["rec"].update(rec); e["st"] = "present"
            else: self.reps[key] = dict(st="present", rec=dict(rec), mid=mid); self.by_obj[key[:2]].add(key[2])
        elif t in ("cond", "keep", "drop", "void"):
            e = self.reps.get((rec["k"], rec["o"], rec["r"]))
            if e:
                e["st"] = dict(cond="cond", keep="present", drop="drop", void="void")[t]
                if t == "cond": e["ct"] = rec["ts"]
        elif t == "tool":
            self._tool[mid] = {k: v for k, v in rec.items() if k not in ("s", "n", "ts", "t")}
        elif t != "hello":
            self.ro = "its journal holds the unknown record type %r" % t

    def _dadd(self, p, k):
        if self._dirs is not None:
            i = p.find("/")
            while i >= 0:
                n = self._dirs.get(p[:i], 0) + k
                if n: self._dirs[p[:i]] = n
                else: self._dirs.pop(p[:i], None)
                i = p.find("/", i + 1)

    def dirs(self):
        """folder path -> number of names under it (kept up to date by the fold)."""
        if self._dirs is None:
            self._dirs = {}
            for p in self.names: self._dadd(p, 1)
        return self._dirs

    def _w(self):
        if not (self.write_ok or self.dry): raise Refused("the archive was opened for reading only")
        if self.ro: raise Refused("the archive is read-only: " + self.ro)

    def _rec(self, t, **f):
        self._w()
        if self.dry:                                           # -n: the record is folded in memory and never written
            self.J.s += 1; self.J.n += 1; rec = dict(s=self.J.s, n=self.J.n, ts=int(time.time()), t=t, **f)
        else:
            rec = self.J.append(t, **f)
        self._apply(rec, self.mid)
        return rec

    def _start(self):
        if self.J.torn is not None:
            data = fence.read(self.J.file)
            fence.write_file(os.path.join(self.root, "log", "torn-tail-%d.txt" % time.time()), data[self.J.torn:]); fence.truncate(self.J.file, self.J.torn)
            self.notes.append("a torn last journal line was cut off and set aside in log/")
        tmp = os.path.join(self.root, "tmp", self.mid)
        for f in os.listdir(tmp):
            fence.unlink(os.path.join(tmp, f))
        if self.J.s == 0:
            self._rec("hello", arc=self.uuid, mid=self.mid, fmt=1)
        import PIL, cv2
        tc = dict(imgarc="1", cjxl=".".join(map(str, C.version("cjxl"))), djxl=".".join(map(str, C.version("djxl"))), py=platform.python_version(), np=np.__version__, pil=PIL.__version__,
                  cv=cv2.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION, plat="%s-%s-%s" % (sys.platform, platform.machine(), sys.byteorder))
        if self._tool.get(self.mid) != tc:
            self._rec("tool", **tc)
        need = self._needed()
        for key, e in list(self.reps.items()):
            if e["st"] == "present" and e["mid"] == self.mid and key not in need and not os.path.exists(self._file(key[1], key[2])):
                self._rec("void", k=key[0], o=key[1], r=key[2])

    def close(self):
        if self.J is not None: self.J.close()
        if self._lock is not None:
            os.close(self._lock); self._lock = None

    def tick(self):
        """Time cap and free space, checked between pictures and trials."""
        if self.t_end and time.time() > self.t_end:
            raise TimeCap("stopped at the time cap; run the command again to continue")
        st = os.statvfs(self.root)
        if st.f_bavail * st.f_frsize < (1 << 30):
            raise TimeCap("less than 1 GiB free on the archive's filesystem; stopped")

    def selftest_run(self, writer=False, force=False):
        """15.2, once per machine and build of the tool -> (passed, failures). Only a pass is remembered (in this process and in
        local/selftest.json, under this machine and the tool's full version line); a failure is run a second time at once and
        again at the next use, so one killed djxl never blocks reading."""
        tool = "cjxl" if writer else "djxl"; key = "%s %s %s" % (journal.machine(""), "writer" if writer else "reader", C.version_line(tool))
        if _ST.get(key) and not force: return True, []
        p = os.path.join(self.root, "local", "selftest.json"); st = {}
        try:
            st = {k: v for k, v in json.loads(fence.read(p)).items() if v is True}
        except (OSError, ValueError, AttributeError):
            pass
        if force or key not in st:
            if C.version(tool) == (0, 0, 0): raise Refused("%s is not installed on this machine" % tool)
            for _ in range(2):
                ok, bad = kat.writer_test() if writer else kat.reader_test()
                if ok: break
            if not ok: return False, bad
            if self.cache_ok and not self.ro: fence.write_file(p, json.dumps(dict(st, **{key: True})).encode(), sync=False)
        _ST[key] = True
        return True, []

    def selftest(self, writer=False, force=False):
        ok, bad = self.selftest_run(writer, force)
        if not ok:
            raise Refused("the JPEG XL %s self-test failed twice just now on this machine (%s); %s is refused, and the test runs again at the next use" % (
                "writer" if writer else "reader", "; ".join(bad[:2]), "coding" if writer else "decoding"))
        return True

    # ------------------------------------------------------------ settings
    def settings_for(self, path, ov=None):
        return self.cfg.for_path(path, dict(self.ov, **(ov or {})))

    def save_settings(self):
        self._w(); p = os.path.join(self.root, "imgarc.toml")
        if os.path.exists(p): fence.write_file(p + ".bak", fence.read(p))
        fence.write_file(p + ".tmp", self.cfg.dump().encode("utf-8", "surrogateescape")); fence.replace(p + ".tmp", p)
        self.cfg = settings.Settings(fence.read(p).decode("utf-8", "surrogateescape"))

    # ------------------------------------------------------------ cache of decoded pictures and of coded streams
    def _hit(self, key):
        a = self._lru.get(key)
        if a is not None: self._lru.move_to_end(key)
        return a

    def _keep(self, key, a):
        a.setflags(write=False)
        if a.nbytes > self.cache_mb * 1e6 or key in self._lru: return
        self._lru[key] = a; self._lru_n += a.nbytes
        while self._lru_n > self.cache_mb * 1e6 and len(self._lru) > 1:
            self._lru_n -= self._lru.popitem(last=False)[1].nbytes

    def _drop(self, key):
        a = self._lru.pop(key, None)
        if a is not None: self._lru_n -= a.nbytes

    def _cpath(self, kind, name):
        return os.path.join(self.cachedir, kind, name[:2], name)

    def cget(self, kind, name):
        try:
            return fence.read(self._cpath(kind, name))
        except OSError:
            return None

    def csize(self, kind, name):
        try:
            return os.path.getsize(self._cpath(kind, name))
        except OSError:
            return None

    def chead(self, kind, name, n):
        try:
            return fence.read_at(self._cpath(kind, name), 0, n)
        except OSError:
            return None

    def cput(self, kind, name, data):
        if self.cache_ok and not self.ro:
            p = self._cpath(kind, name); t = "%s.%d.tmp" % (p, os.getpid()); fence.mkdir(os.path.dirname(p)); fence.write_file(t, data, sync=False); fence.replace(t, p, sync=False)      # own tmp name: a --cache directory may be shared by two runs

    def cdrop(self, oid):
        """Coded streams of an object leave the archive's own cache once it is committed: the chosen one is in obj/, the others
        were not chosen (--keep-cache keeps them; a --cache directory is never thinned)."""
        if self.own_cache and self.write_ok and not self.keep_cache:
            for kind in ("trial", "whole"):
                d = os.path.join(self.cachedir, kind, oid[:2])
                for f in os.listdir(d) if os.path.isdir(d) else []:
                    if f.startswith(oid): fence.unlink(os.path.join(d, f))

    # ------------------------------------------------------------ read path (section 12)
    def _file(self, o, r):
        return os.path.join(self.root, obj.relpath(o, r))

    def _load(self, k, o, r, path=None, at=None):
        """An object file with every check of 4.3 -> (header, payload). Missing / Damaged otherwise."""
        try:
            head, pay = fence.read_split(at or self._file(o, r), 160)
        except FileNotFoundError:
            raise Missing(k, o, r, path)
        except OSError as e:
            raise Damaged(k, o, r, "length", path, str(e))
        try:
            return obj.check(head, k, o, r, pay)
        except Stage as e:
            raise Damaged(k, o, r, e.stage, path, e.why)

    def _dec1(self, key, hd, pay, base, path):
        o, r = key; dt = np.uint8 if hd["bits"] == 8 else np.uint16
        try:
            if C.has_jxl(hd["codec"], pay): self.selftest()
            a = C.decode(hd["codec"], pay, base, hd["h"], hd["w"], hd["c"], dt)
        except Stage as e:
            raise Damaged(1, o, r, e.stage, path, e.why)
        except (ImgArcError, MemoryError):
            raise
        except Exception as e:
            raise Damaged(1, o, r, "payload", path, repr(e)[:200])
        if a.shape != (hd["h"], hd["w"], hd["c"]) or a.dtype != dt:
            raise Damaged(1, o, r, "shape", path)
        if png.sid(a) != o:
            raise Damaged(1, o, r, "content-hash", path, "decoded samples do not have the object's id")
        a.setflags(write=False)                               # a verified array is handed out and cached read-only
        return a

    def _samples(self, o, r, path=None, at=None, keep=True):
        """Decoded and verified samples of one representation: walk down to the whole picture, decode upwards (iterative, any depth)."""
        key = (o, r); a = self._hit(key)
        if a is not None and at is None:
            return a
        chain = []; cur = key; want = None; a = None
        while True:
            if chain:
                a = self._hit(cur)
                if a is not None: break
            hd, pay = self._load(1, cur[0], cur[1], path, at if not chain else None)
            if want is not None and (hd["depth"] != want[0] or (hd["h"], hd["w"], hd["c"], hd["bits"]) != want[1]):
                raise Damaged(1, cur[0], cur[1], "header", path, "base has another depth or shape than its dependant says")
            chain.append((cur, hd, pay))
            if hd["base"] is None: break
            want = (hd["depth"] - 1, (hd["h"], hd["w"], hd["c"], hd["bits"])); cur = hd["base"]
        for cur, hd, pay in reversed(chain):
            a = self._dec1(cur, hd, pay, a, path)
            if keep or cur != key: self._keep(cur, a)
        return a

    def _bytes(self, o, r, path=None, at=None):
        hd, pay = self._load(2, o, r, path, at)
        try:
            if hd["codec"] == C.JPEG_JXL: self.selftest()
            out = C.decode_bytes(hd["codec"], pay, hd["n0"])
        except Stage as e:
            raise Damaged(2, o, r, e.stage, path, e.why)
        except (ImgArcError, MemoryError):
            raise
        except Exception as e:
            raise Damaged(2, o, r, "payload", path, repr(e)[:200])
        if sha(out) != o:
            raise Damaged(2, o, r, "content-hash", path)
        return out

    def _alt(self, fn, o, r, path):
        """12.5: if the pinned file fails, any other intact representation of the same object is the content."""
        try:
            return fn(o, r, path)
        except (Missing, Damaged) as e:
            d = os.path.dirname(self._file(o, r))
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.startswith(o + ".") and f.endswith(".nvsi") and f[65:81] != r:
                    try:
                        out = fn(o, f[65:81], path)
                    except ImgArcError:
                        continue
                    self.notes.append("%r: recovered from %s" % (path, f[65:81])); return out
            raise e

    def _get(self, path):
        try:
            return self.names[path]
        except (KeyError, TypeError):
            raise NotFound(path)

    def _build(self, path, put):
        key = (put["o"], put["r"], put.get("m"), put.get("mr"))
        if self._built is not None and self._built[0] == key:
            return self._built[1]
        if put["k"] == "png":
            skel = self._alt(self._bytes, put["m"], put["mr"], path); a = self._alt(self._samples, put["o"], put["r"], path)
            try:
                f = png.write1(skel, a)
            except Exception as e:
                raise Damaged(2, put["m"], put["mr"], "shape", path, "skeleton and samples do not fit: %s" % e)
            if len(f) != put["len"] or sha(f) != put["rh"]:
                raise Damaged(1, put["o"], put["r"], "content-hash", path, "the rebuilt PNG is not the recorded one")
        else:
            f = self._alt(self._bytes, put["o"], put["r"], path)
            if len(f) != put["len"]:
                raise Damaged(2, put["o"], put["r"], "content-hash", path)
        self._built = (key, f)
        return f

    def _inplace(self, put):
        """12.4: the file of a bytes object stored bare, after its length, header and payload hash were checked once in this open
        (in pieces, never loaded whole); None when it is not such a file or a check fails (the general path then names the error)."""
        key = (2, put["o"], put["r"]); e = self.reps.get(key)
        if e is None or e["rec"]["c"] != C.BYTES: return None
        f = self._file(put["o"], put["r"])
        if key not in self._okb:
            try:
                with open(f, "rb") as fh:
                    hd = obj.parse(fh.read(160), put["o"], put["r"]); h = hashlib.sha256(); n = 0
                    for b in iter(lambda: fh.read(1 << 22), b""):
                        h.update(b); n += len(b)
            except (OSError, Stage):
                return None
            if hd["kind"] != 2 or hd["codec"] != C.BYTES or n != hd["plen"] or n != put["len"] or h.digest() != hd["psha"] or h.hexdigest() != put["o"]: return None
            self._okb.add(key)
        return f

    def read(self, path, offset=0, length=None):
        put = self._get(path); end = put["len"] if length is None else min(put["len"], offset + max(0, length))
        if offset < 0: raise Refused("negative offset")
        if offset >= end:
            return b""
        if put["k"] != "png" and (self._built is None or self._built[0][:2] != (put["o"], put["r"])):
            f = self._inplace(put)
            try:
                b = fence.read_at(f, 160 + offset, end - offset) if f else b""
            except OSError:
                b = b""
            if len(b) == end - offset: return b
        if put["k"] == "png" and not (self._built is not None and self._built[0][:2] == (put["o"], put["r"])):
            sk = (put["m"], put["mr"])                         # bytes before the marker come from the skeleton, without decoding pixels
            if self._skel is None or self._skel[0] != sk:
                self._skel = (sk, self._alt(self._bytes, sk[0], sk[1], path))
            if end <= png.marker(self._skel[1]):
                return self._skel[1][offset:end]
        f = self._build(path, put)
        return f if type(f) is bytes and offset == 0 and end == len(f) else bytes(memoryview(f)[offset:end])

    def open(self, path):
        return _File(self, path)

    def pixels(self, path):
        put = self._get(path)
        if put["k"] != "png": raise Refused("%r is not stored as pixels" % (path,))
        return self._alt(self._samples, put["o"], put["r"], path), self._alt(self._bytes, put["m"], put["mr"], path)

    def export(self, path, level=None):
        """The picture as get writes it: stored form (level None) or the same file with deflated image data (6.2)."""
        if level is None or self._get(path)["k"] != "png":
            return self.read(path)
        a, skel = self.pixels(path)
        return png.write1(skel, a, level)

    def _okey(self, put):
        return (1 if put["k"] == "png" else 2, put["o"], put["r"])

    def stat(self, path):
        put = self._get(path); e = self.reps.get(self._okey(put)); rec = e["rec"] if e else {}
        m = self.reps.get((2, put.get("m"), put.get("mr")))
        return dict(kind=put["k"], type=put["ty"], size=put["len"], mtime_ns=put.get("mt"), mode=put.get("mo"), oid=put["o"], rep=put["r"], skel=put.get("m"),
                    stored_bytes=rec.get("sz", 0) + (m["rec"]["sz"] if m else 0), depth=rec.get("d", 0), codec=rec.get("c"), form=form(rec) if rec else "?")

    def exists(self, path):
        return path in self.names

    def isdir(self, path):
        return path == "" or path in self.dirs()

    def free(self, path):
        """Refused unless path can be a name: a name is never also a folder, and nothing is stored under a name."""
        if path in self.dirs(): raise Refused("%r is a folder of the archive; a name cannot also be a folder" % (path,))
        i = path.find("/")
        while i >= 0:
            if path[:i] in self.names: raise Refused("%r is a name of the archive, not a folder; nothing can be stored under it" % (path[:i],))
            i = path.find("/", i + 1)

    def walk(self, folder_=""):
        pre = folder_ + "/" if folder_ else ""
        return sorted(k for k in self.names if k.startswith(pre))

    def listdir(self, folder_=""):
        pre = folder_ + "/" if folder_ else ""; out = {}
        for k in self.names:
            if k.startswith(pre):
                head, sep, _ = k[len(pre):].partition("/"); out[head] = out.get(head, False) or bool(sep)
        if folder_ and not out:
            raise NotFound(folder_)
        return sorted(out.items())

    # ------------------------------------------------------------ dependency graph from the records alone
    def _base(self, key):
        e = self.reps.get(key); rec = e["rec"] if e else {}
        return (1, rec["b"], rec["br"]) if rec.get("b") else None

    def chain(self, key):
        out = [key]
        while len(out) <= 65536:
            b = self._base(out[-1])
            if b is None: break
            out.append(b)
        return out

    def _pins(self):
        """representation -> names that pin it."""
        pins = collections.defaultdict(list)
        for p, put in self.names.items():
            pins[self._okey(put)].append(p)
            if put["k"] == "png": pins[(2, put["m"], put["mr"])].append(p)
        return pins

    def users(self):
        """representation -> names that have it on their chain below their own file (the pictures built on it)."""
        if self._usr is None:
            self._usr = collections.defaultdict(list)
            for p, put in self.names.items():
                if put["k"] == "png":
                    for k in self.chain(self._okey(put))[1:]: self._usr[k].append(p)
        return self._usr

    def _needed(self):
        need = set()
        for put in self.names.values():
            need.update(self.chain(self._okey(put)))
            if put["k"] == "png": need.add((2, put["m"], put["mr"]))
        return need

    def dependants(self, need=None):
        """base representation -> representations built directly on it (present ones; with need: only those a name still needs)."""
        d = collections.defaultdict(list)
        for key, e in self.reps.items():
            if e["st"] in ("present", "cond") and e["rec"].get("b") and (need is None or key in need):
                d[(1, e["rec"]["b"], e["rec"]["br"])].append(key)
        return d

    def base_names(self, base, pins, path=None, ov=None):
        """([(folder, cross_folder yes?)] of the names that stand for a base, is it hidden): the names that pin it; for a hidden
        base (no name left, 13.1) the other names built on it."""
        qs = pins.get(base, ()); hid = not qs
        if hid: qs = [q for q in self.users().get(base, ()) if q != path]
        return [(folder(q), self.settings_for(q, ov)[0]["cross_folder"] == "yes") for q in qs], hid

    def link_ok(self, path, sets, base, pins, ov=None):
        """May a picture named path have this base anywhere on its chain (8.3; the rule itself is linked())."""
        qn, hid = self.base_names(base, pins, path, ov)
        return linked([(folder(path), sets["cross_folder"] == "yes")], qn, hid)

    def drift(self, path, put, pins=None):
        """(reasons the settings no longer ALLOW this name as stored, reasons a plain repack would store it again: smaller or in
        the form the settings ask for, what the settings ask for that cannot be done)."""
        pins = pins if pins is not None else self._pins(); s = self.settings_for(path)[0]; key = self._okey(put); e = self.reps.get(key); rec = e["rec"] if e else {}
        req = []; sm = []; no = []

        def xzd(r, what=""):
            if r.get("c") == C.BYTES and s["keep_xz"] == "yes" and "x" not in r: sm.append(what + "stored without the xz trial, keep_xz = yes")
            if r.get("c") == C.BYTES_XZ and s["keep_xz"] == "no": sm.append(what + "stored with the xz wrapper, keep_xz = no")
        if put["k"] == "png":
            if s["png"] == "keep": no.append("png = keep cannot be restored (the original stream is not stored)")
            if rec.get("d", 0) > s["chain"]: req.append("chain %d deeper than %s" % (rec["d"], settings.show("chain", s["chain"])))
            if any(not self.link_ok(path, s, b, pins) for b in self.chain(key)[1:]): req.append("cross-folder link")
            if rec.get("c") == C.PNG_FILE and "w" not in rec: sm.append("wrapped, waiting for repack")
            elif 0 < max(rec.get("e", 0), rec.get("fe", 0)) < s["effort"]: sm.append("coded at a lower effort")       # fe: the effort at which a form without JPEG XL was chosen
            m = self.reps.get((2, put["m"], put["mr"])); xzd(m["rec"] if m else {}, "metadata ")
        else:
            if put["ty"] == "jpeg" and rec.get("c") == C.JPEG_JXL and s["jpeg"] == "keep": req.append("jpeg = keep but stored as JPEG XL")
            if put["ty"] == "jpeg" and rec.get("c") in (C.BYTES, C.BYTES_XZ) and s["jpeg"] == "jxl" and "w" not in rec: sm.append("kept JPEG, jpeg = jxl")
            if put["ty"] == "png" and s["png"] == "pixels" and put.get("cod"): sm.append("codable PNG kept as a file (repack --pixels)")
            if rec.get("c") == C.JPEG_JXL and 0 < rec.get("e", 0) < s["effort"]: sm.append("coded at a lower effort")
            xzd(rec)
        if s["dedup"] == "no" and not rec.get("f", 0) & 1: req.append("shared although dedup = no")
        if s["dedup"] == "yes" and rec.get("f", 0) & 1: sm.append("private copy although dedup = yes")
        return req, sm, no

    # ------------------------------------------------------------ the gate, steps 3-5 (section 11.6)
    def publish(self, kind, cid, payload, oid, expect, shape=None, bits=0, base=None, depth=0, private=False, effort=0, extra=None, path=None):
        """Writes one object file to tmp, decodes it FROM DISK through the reader, compares with the source, and only then records and
        renames it. Returns (rep, file bytes, what the reader decoded) or None when the stream does not give back the source."""
        self._w(); eff = effort if C.has_jxl(cid, payload) else 0
        if self.dry: raise ImgArcError("a dry run publishes nothing")
        if eff: self.selftest(True)
        rep, head = obj.build(kind, cid, payload, oid, shape, bits, base, depth, private, eff, len(expect) if kind == 2 else 0)
        key = (kind, oid, rep); final = self._file(oid, rep); e = self.reps.get(key); tmp = None; t0 = cpu()

        def dec(at):
            try:
                d = self._samples(oid, rep, path, at=at, keep=False) if kind == 1 else self._bytes(oid, rep, path, at=at)
            except (Missing, Damaged) as ex:
                self.notes.append("gate: %s" % ex); return None
            if kind == 1: return d if same(d, expect) else None
            return d if d == expect else None
        d = dec(final) if e is not None and e["st"] in ("present", "cond") and os.path.exists(final) else None
        if d is None:
            tmp = os.path.join(self.root, "tmp", self.mid, "%s.%s.nvsi" % (oid, rep)); fence.write_file(tmp, (head, payload)); d = dec(tmp)
            if d is None:
                fence.unlink(tmp); return None
        if tmp is not None or e is None:
            rec = dict(k=kind, o=oid, r=rep, c=cid, d=depth, sz=160 + len(payload), n0=expect.nbytes if kind == 1 else len(expect), e=eff, f=int(private), td=round(cpu() - t0, 3))
            if base: rec.update(b=base[0], br=base[1])
            rec.update(extra or {}); self._rec("obj", **rec)                      # the record first, then the file (11.6 step 5)
            fence.mkdir(os.path.dirname(final)); fence.replace(tmp, final)
        else:
            if e["st"] == "cond": self._rec("keep", k=kind, o=oid, r=rep)
            if extra and any(e["rec"].get(k) != v for k, v in extra.items()): self._note_obj(e, extra)
        if kind == 1: self._keep((oid, rep), d)
        return rep, 160 + len(payload), d, tmp is not None

    def _note_obj(self, e, extra):
        rec = {k: v for k, v in e["rec"].items() if k not in ("s", "n", "ts", "t")}; rec.update(extra); self._rec("obj", **rec)

    def bytes_ladder(self, data, sets, ty, o=None, code=True):
        """Storage forms for a bytes object, best first: [(codec, payload)], plus what was tried (for the record)."""
        o = o or sha(data); out = []; tried = {}

        def have(cid, mark, eff=None):
            """This object's payload in that codec when a copy in obj/ holds it, b"" when a record says the trial did not pay: nothing
            is coded a second time for a form that is on disk (a repack with an emptied cache)."""
            for r in sorted(self.by_obj.get((2, o), ())):
                e = self.reps[(2, o, r)]; rec = e["rec"]
                if e["st"] == "present" and rec["c"] == cid and eff in (None, rec.get("e")):
                    try:
                        return bytes(self._load(2, o, r)[1])
                    except ImgArcError:
                        pass
                elif rec["c"] != cid and mark in rec and not 0 < rec[mark] < len(data) * (1 if mark == "w" else 0.95): return b""
            return None
        if ty == "jpeg" and sets["jpeg"] == "jxl":
            nm = "%s.j%d" % (o, sets["effort"]); j = self.cget("whole", nm); j = have(C.JPEG_JXL, "w", sets["effort"]) if j is None else j
            if j is None and code:
                self.selftest(True); j = C.jpeg_enc(data, sets["effort"]) or b""; self.cput("whole", nm, j)
            if j is not None:
                tried["w"] = len(j)
                if j and len(j) < len(data): out.append((C.JPEG_JXL, j))
        if sets["keep_xz"] == "yes" and not out:
            nm = o + ".xz"; x = self.cget("whole", nm); x = have(C.BYTES_XZ, "x") if x is None else x
            if x is None and code:
                x = C.xz_pays(data); self.cput("whole", nm, x)
            if x is not None: tried["x"] = len(x)               # on the record: the xz form was tried (0: it does not pay)
            if x: out.append((C.BYTES_XZ, x))
        out.append((C.BYTES, data))
        return out, tried

    def head(self, o, r):
        """(h, w, c, bits) of a stored samples representation, from its header alone."""
        if (o, r) not in self._shapes:
            try:
                with open(self._file(o, r), "rb") as f:
                    hd = obj.parse(f.read(160), o, r)
                self._shapes[(o, r)] = (hd["h"], hd["w"], hd["c"], hd["bits"])
            except (OSError, Stage):
                self._shapes[(o, r)] = None
        return self._shapes[(o, r)]

    def store_bytes(self, data, sets, ty, path=None, fresh=False):
        """A bytes object through the gate (compared byte for byte). -> (id, rep, file bytes, new?)."""
        o = sha(data)
        if sets["dedup"] == "yes" and not fresh:
            for r in sorted(self.by_obj.get((2, o), ())):
                e = self.reps[(2, o, r)]; rc = e["rec"]["c"]
                if ty == "jpeg" and sets["jpeg"] == "jxl" and rc != C.JPEG_JXL and "w" not in e["rec"]: continue      # a kept copy on which JPEG XL was never tried
                if (sets["keep_xz"] == "yes" and rc == C.BYTES and "x" not in e["rec"]) or (sets["keep_xz"] == "no" and rc == C.BYTES_XZ): continue     # nor xz; or xz not wanted
                if e["st"] in ("present", "cond") and not e["rec"].get("f", 0) & 1 and (e["rec"]["c"] != C.JPEG_JXL or sets["jpeg"] == "jxl"):
                    try:
                        ok = self._bytes(o, r, path) == data
                    except ImgArcError:
                        ok = False
                    if ok:
                        if e["st"] == "cond": self._rec("keep", k=2, o=o, r=r)
                        return o, r, e["rec"]["sz"], False
        lad, tried = self.bytes_ladder(data, sets, ty, o)
        for cid, pay in lad:
            res = self.publish(2, cid, pay, o, data, private=sets["dedup"] == "no", effort=sets["effort"] if cid == C.JPEG_JXL else 0, extra=tried, path=path)
            if res: return o, res[0], res[1], res[3]
            self.notes.append("gate: %r as %s did not come back identical; next form" % (path, C.NAMES[cid]))
        raise ImgArcError("no storage form of %r passed the gate; nothing was recorded" % (path,))

    def put_file(self, path, data, ty, sets, mt=None, mo=0o644, cod=None):
        """-> (bytes added to the archive, was a new file written; False = an object already stored was used)."""
        self.free(path); o, r, sz, new = self.store_bytes(data, sets, ty, path)
        rec = dict(p=path, k="file", ty=ty, o=o, r=r, len=len(data), sz=len(data), sh=o, mt=mt, mo=mo)
        if cod: rec["cod"] = 1
        self._rec("put", **rec); self.cdrop(o)
        return (sz if new else 0), new

    def put_png(self, path, sets, o, r, a, skel, cvh, meta, old=None, reskel=False):
        """Steps 6-8: skeleton object, the rebuilt-file test with both readers, then the put record. a = samples read back from disk
        (handed over in a one-element list when the caller is done with them: they are then let go as soon as the file is built, so
        that a large picture is not held beside the file and a reader's copy). reskel: the skeleton is stored again under the
        settings now (keep_xz), not taken over from the old put."""
        self.free(path); mk = (2, old["m"], old["mr"]) if old is not None and "m" in old else None
        if mk in self.reps and not reskel and (sets["dedup"] == "yes" or self.reps[mk]["rec"].get("f", 0) & 1):
            m, mr, msz, new = old["m"], old["mr"], 0, False
        else:
            m, mr, msz, new = self.store_bytes(skel, sets, "skel", path, fresh=reskel)
        back = self._bytes(m, mr, path); h, w, c, bd, ct, il = png.head(back); f = png.write1(back, a.pop() if isinstance(a, list) else a); del a; ok = len(f) == png.file_len(len(back), png.raw_len(h, w, c, bd, il))
        try:                                                  # reader 1 hashes strip by strip, so a large picture is held twice at most (samples, file) beside each reader's own copy
            ok = ok and png.skeleton(f)[0] == skel and png.sid1(f, ct, bd) == o and (cvh is None or png.cvh(png.load2(f)) == cvh)
        except png.NotCodable:
            ok = False
        rh = sha(f)
        if old is not None: ok = ok and rh == old["rh"] and len(f) == old["len"]
        if not ok:
            return None
        self._rec("put", p=path, k="png", ty="png", o=o, r=r, m=m, mr=mr, len=len(f), rh=rh, **meta); self.cdrop(m)
        return msz if new else 0

    # ------------------------------------------------------------ library operations by path (section 10)
    def write(self, path, data, mtime_ns=None, mode=0o644, on_write=None):
        from . import plan
        self._w(); journal.check_path(path); self.free(path); data = bytes(data)
        R = plan.run(self, [dict(p=path, data=data, sz=len(data), mt=mtime_ns if mtime_ns is not None else time.time_ns(), mo=mode)], mode=on_write or self.settings_for(path)[0]["on_write"], lib=True)
        if R["failed"] or R["changed"]: raise ImgArcError("write of %r was not done: %s" % (path, (R["failed"] + [(p, "changed") for p in R["changed"]])[0][1]))
        return self.stat(path)

    def delete(self, path, recursive=False):
        self._w()
        if path in self.names:
            self._rec("rm", p=path); return 1
        sub = self.walk(path) if path else []
        if not sub: raise NotFound(path)
        if not recursive: raise Refused("%r is a folder (use -r)" % (path,))
        for p in sub:
            self._rec("rm", p=p)
        return len(sub)

    def rename(self, old, new, force=False):
        """One mv record for a name or a whole folder (13.2) -> dict(moved=[(from, to)], replaced=[names that force replaced]).
        A folder move is one simultaneous mapping and never replaces a name, forced or not; a name never becomes a folder too."""
        self._w(); journal.check_path(new)
        isdir = old not in self.names
        if isdir and not (old and self.isdir(old)): raise NotFound(old)
        if isdir and (new == old or new.startswith(old + "/")): raise Refused("a folder cannot be moved into itself")
        if new == old: return dict(moved=[], replaced=[])
        mv = [(k, new + k[len(old):]) for k in sorted(self.names) if k.startswith(old + "/")] if isdir else [(old, new)]
        src = {k for k, _ in mv}; rest = {k for k in self.names if k not in src}; rd = set()
        for k in rest:
            i = k.find("/")
            while i >= 0:
                rd.add(k[:i]); i = k.find("/", i + 1)
        for _, d in mv:
            if d in rd: raise Refused("%r is a folder of the archive; a name cannot also be a folder" % (d,))
            i = d.find("/")
            while i >= 0:
                if d[:i] in rest: raise Refused("%r is a name of the archive, not a folder; nothing can be stored under it" % (d[:i],))
                i = d.find("/", i + 1)
        hit = sorted(d for _, d in mv if d in rest)
        if isdir and hit:
            raise Refused("%d name%s already exist%s at the destination (%s); a folder move never replaces names, with or without --force: move or remove them first" % (
                len(hit), "" if len(hit) == 1 else "s", "s" if len(hit) == 1 else "", ", ".join(repr(x) for x in hit[:5]) + (", ..." if len(hit) > 5 else "")))
        if not force and (hit or new in rd): raise Refused("%r exists (use --force)" % (new,))
        self._rec("mv", p=old, q=new, dir=int(isdir))
        return dict(moved=mv, replaced=hit)

    def pack(self, sources, root=None, **kw):
        from . import plan
        return plan.pack(self, sources, root, **kw)

    def explain(self, sources, root=None, **kw):
        from . import plan
        return plan.explain(self, sources, root, **kw)

    def repack(self, paths=None, **kw):
        from . import plan
        return plan.repack(self, paths, **kw)

    def log(self, cmd, report):
        if self.write_ok and not self.ro:
            fence.write_file(os.path.join(self.root, "log", "%s-%s.json" % (cmd, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))), json.dumps(report, default=str).encode(), sync=False)

    # ------------------------------------------------------------ verify
    def verify(self, level="full", paths=None, against=None, subset=False):
        """against: also every name against the file SRC/<path> (section 7), and the other way round: every picture of SRC (in the
        scope of paths) must have a name, and every folder of SRC must be listable; both count as failures unless subset says the
        archive holds only a part of SRC on purpose."""
        R = dict(level=level, names=0, failures=[], journal=list(self.J.problems), damaged={}, orphans=[], condemned=0, identical=0, differs=[], source_missing=[], source_changed=[], objects=0,
                 not_in_archive=[], source_unlistable=[])
        need = self._needed(); bad = {}
        for key, e in self.reps.items():
            if e["st"] in ("drop", "void"): continue
            R["condemned"] += e["st"] == "cond"
            try:
                hd, pay = self._load(*key); rec = e["rec"]; R["objects"] += 1
                if hd["depth"] != rec.get("d", 0) or hd["codec"] != rec["c"]: bad[key] = "record"
                b = self._base(key)
                if b is not None and (b not in self.reps or self.reps[b]["rec"].get("d", 0) != hd["depth"] - 1 or hd["base"] != b[1:]): bad[key] = "depth"
            except Missing:
                if key in need: bad[key] = "missing"
            except Damaged as ex:
                bad[key] = ex.stage
        od = os.path.join(self.root, "obj")
        for aa in sorted(os.listdir(od)) if os.path.isdir(od) else []:
            for f in sorted(os.listdir(os.path.join(od, aa))):
                if not any((k, f[:64], f[65:81]) in self.reps for k in (1, 2)): R["orphans"].append(f)
        sel = [p for p in self.names if in_scope(p, paths)]
        R["names"] = len(sel); lost = collections.defaultdict(list)
        for p in sel:
            put = self.names[p]; keys = self.chain(self._okey(put)) + ([(2, put["m"], put["mr"])] if put["k"] == "png" else [])
            for k in keys:
                if k in bad or k not in self.reps: lost[k].append(p)
        R["damaged"] = {"%s.%s" % k[1:]: dict(stage=bad.get(k, "no record"), names=sorted(v), needed=True) for k, v in lost.items()}
        for k, st in bad.items():
            R["damaged"].setdefault("%s.%s" % k[1:], dict(stage=st, names=[], needed=k in need))
        unread = {p for v in lost.values() for p in v}; R["failures"] = [(p, "a file of its chain is damaged or missing") for p in sorted(unread)]
        if level == "full":
            order = sorted(sel, key=lambda p: (self.chain(self._okey(self.names[p]))[-1][1:], self.reps.get(self._okey(self.names[p]), {}).get("rec", {}).get("d", 0), p))
            for p in order:
                try:
                    f = self._build(p, self.names[p]) if self.names[p]["k"] == "png" else self.read(p)       # the rebuilt file itself, no second copy of a large picture
                    if sha(f) != self.names[p].get("rh", self.names[p]["o"]): raise Damaged(0, self.names[p]["o"], self.names[p]["r"], "content-hash", p)
                except ImgArcError as ex:
                    if p not in unread: R["failures"].append((p, str(ex)))
                    continue
                if against is not None:
                    src = os.path.join(os.fsencode(against), os.fsencode(p))
                    if not os.path.isfile(src): R["source_missing"].append(p); continue
                    data = fence.read_source(src)[0]
                    if sha(data) != self.names[p]["sh"]: R["source_changed"].append(p); continue
                    same = png.same_picture(data, f)[0] if self.names[p]["k"] == "png" else data == f
                    if same: R["identical"] += 1
                    else: R["differs"].append(p)
        if against is not None and not subset:
            top = os.fsdecode(against)

            def unl(e):
                R["source_unlistable"].append((os.path.relpath(os.fsdecode(e.filename), top) if e.filename else "?", e.strerror or str(e)))
            for s in paths or [""]:                              # the scope of the check: the given names and folders of SRC (those that exist there), else all of it
                t0 = os.path.join(top, s)
                for d, dirs, fs in [(os.path.dirname(t0), [], [os.path.basename(t0)])] if os.path.isfile(t0) else os.walk(t0, onerror=unl) if os.path.isdir(t0) else ():
                    dirs.sort()
                    for f in sorted(fs):
                        q = os.path.join(d, f); p = os.path.relpath(q, top)
                        if p in self.names: continue
                        try:
                            if not stat.S_ISREG(os.lstat(q).st_mode): continue
                            ty = png.sniff(fence.read_head(q))
                        except OSError as e:
                            R["source_unlistable"].append((p, e.strerror or str(e))); continue
                        if ty != "other" or self.settings_for(p)[0]["other"] == "keep": R["not_in_archive"].append(p)
        conflicts = sorted(p for p in self.names if p in self.dirs())
        R["conflicts"] = conflicts
        R["integrity_ok"] = not (R["failures"] or R["journal"] or R["damaged"] or conflicts)
        R["source_ok"] = not (R["differs"] or R["not_in_archive"] or R["source_unlistable"] or R["source_missing"] or R["source_changed"])
        R["ok"] = R["integrity_ok"] and R["source_ok"]
        return R

    # ------------------------------------------------------------ stats (from the journal alone)
    def stats(self, path="", top=5):
        pins = self._pins(); need = self._needed(); dep = self.dependants(need); sel = [p for p in self.names if in_scope(p, [path])]
        R = dict(names=len(sel), original=sum(self.names[p].get("sz", 0) for p in sel), by_form=collections.Counter(), by_form_bytes=collections.Counter(), by_kind={}, depth=collections.Counter(), by_folder={},
                 drift_required=[], drift_smaller=[], drift_cannot=[], waiting=0, hidden=[], condemned_bytes=0, journal_bytes=sum(os.path.getsize(os.path.join(self.J.dir, f)) for f in self.J.files))
        files = set(); seen = set(); skel = set()
        for p in sorted(sel):
            put = self.names[p]; key = self._okey(put); rec = self.reps[key]["rec"] if key in self.reps else dict(c=0, sz=0)
            ch = self.chain(key) + ([(2, put["m"], put["mr"])] if put["k"] == "png" else []); new = [k for k in ch if k not in files]; files.update(ch); skel.update(ch[-1:] if put["k"] == "png" else ())
            b = sum(self.reps[k]["rec"]["sz"] for k in new if k in self.reps)
            for t in (R["by_folder"].setdefault(folder(p), [0, 0, 0]), R["by_kind"].setdefault(put["ty"], [0, 0, 0])):       # [names, source bytes, stored bytes first reached by these names]
                t[0] += 1; t[1] += put.get("sz", 0); t[2] += b
            f = "duplicate" if key in seen else form(rec); seen.add(key); R["by_form"][f] += 1; R["depth"][rec.get("d", 0)] += 1
            req, sm, no = self.drift(p, put, pins)
            if req: R["drift_required"].append((p, req))
            if sm: R["drift_smaller"].append((p, sm))
            if no: R["drift_cannot"].append((p, no))
            R["waiting"] += any("wrapped" in x for x in sm)
        for k in files:                                        # every stored file once, under its own form: the rows add up to the stored total
            if k in self.reps: R["by_form_bytes"]["metadata (skeletons)" if k in skel else form(self.reps[k]["rec"]) if k in pins else "hidden base"] += self.reps[k]["rec"]["sz"]
        R["stored"] = sum(R["by_form_bytes"].values()); R["skeleton_bytes"] = R["by_form_bytes"].get("metadata (skeletons)", 0)
        for k in need:
            if k[0] == 1 and k not in pins and k in self.reps and (not path or any(k in self.chain(self._okey(self.names[p])) for p in sel)):
                R["hidden"].append(dict(id=k[1][:12], rep=k[2], bytes=self.reps[k]["rec"]["sz"], dependants=len(dep.get(k, ()))))
        R["hidden_bytes"] = sum(h["bytes"] for h in R["hidden"])
        R["condemned_bytes"] = sum(e["rec"]["sz"] for e in self.reps.values() if e["st"] == "cond")
        sub = collections.Counter(); lostb = collections.Counter()
        for p in sel:
            for k in self.chain(self._okey(self.names[p])):
                sub[k] += 1; lostb[k] += self.names[p].get("sz", 0)
        R["most_dependants"] = [dict(id=k[1][:12], rep=k[2], names_lost=n, source_bytes_lost=lostb[k], direct=len(dep.get(k, ()))) for k, n in sub.most_common(top) if n > 1]      # direct: needed files only
        R["deepest"] = sorted(((self.reps[self._okey(self.names[p])]["rec"].get("d", 0), p) for p in sel if self._okey(self.names[p]) in self.reps), reverse=True)[:top]
        R["max_depth"] = max(R["depth"]) if R["depth"] else 0
        for k in ("by_form", "by_form_bytes", "depth"): R[k] = dict(R[k])
        return R

    # ------------------------------------------------------------ gc (13.3)
    def gc(self, grace_days=None, cache=False):
        """13.3. In a dry run the records are folded in memory and no file is touched: the report is what the real run would do."""
        self._w()
        if len(self.J.files) > 1 or (len(self.J.files) == 1 and self.J.files[0] != self.mid + ".nvj"):
            raise Refused("gc refused: more than one journal exists (the several-machine rules are not built)")
        q = self.verify("quick")
        if q["journal"] or q["failures"] or any(v["needed"] for v in q["damaged"].values()):        # damage in a file nothing needs does not stand in the way of its own removal
            raise Refused("gc refused: verify --quick fails")
        grace = (self.settings_for(None)[0]["gc_grace_days"] if grace_days is None else grace_days) * 86400; need = self._needed()
        R = dict(needed=len(need), needed_bytes=sum(self.reps[k]["rec"]["sz"] for k in need if k in self.reps), condemned=0, condemned_bytes=0, deleted=0, deleted_bytes=0, kept=0, waiting=[], cache_deleted=0)
        for key, e in list(self.reps.items()):
            if e["st"] == "present" and key not in need:
                self._rec("cond", k=key[0], o=key[1], r=key[2]); R["condemned"] += 1; R["condemned_bytes"] += e["rec"]["sz"]
            elif e["st"] == "cond" and key in need:
                self._rec("keep", k=key[0], o=key[1], r=key[2]); R["kept"] += 1
        now = time.time()                                      # after pass 1: a file condemned just now is as old as --grace 0 asks, also across a tick of the clock
        for key, e in list(self.reps.items()):
            if e["st"] == "cond" and key not in need:
                if now - e.get("ct", now) >= grace:
                    p = self._file(key[1], key[2])
                    if os.path.exists(p) and not self.dry: fence.unlink(p)
                    self._rec("drop", k=key[0], o=key[1], r=key[2]); R["deleted"] += 1; R["deleted_bytes"] += e["rec"]["sz"]; self._lru.pop(key[1:], None)
                else:
                    R["waiting"].append((key[1][:12], time.strftime("%Y-%m-%d", time.gmtime(e.get("ct", now) + grace))))
        if cache:                                              # only what imgarc keeps there: scan.jsonl and the trees feat/, trial/, whole/; anything else in the directory stays
            sp = os.path.join(self.cachedir, "scan.jsonl")
            if os.path.isfile(sp):
                R["cache_deleted"] += 1
                if not self.dry: fence.unlink(sp)
            for sub in ("feat", "trial", "whole"):
                for d, _, fs in os.walk(os.path.join(self.cachedir, sub), topdown=False):
                    R["cache_deleted"] += len(fs)
                    if not self.dry:
                        for f in fs: fence.unlink(os.path.join(d, f))
                        fence.rmdir(d)
            self._scan = None
        return R
