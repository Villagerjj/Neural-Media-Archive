#!/usr/bin/env python
"""Stand-alone, independent reader of an imgarc archive (specification 15.3). Imports nothing from nvc: stdlib, numpy and djxl
on PATH, nothing else. A picture stored as the PNG it was received as (codec 8) is decoded by the PNG reader in this file
(zlib inflate, the five row filters, Adam7); Pillow is used instead when it is installed, because it is faster (--own-png: never).
  usage: imgarc_check.py ARCHIVE [--out FILE] [--own-png]
Folds the journals, decodes every name's chain, checks every id, rebuilds every PNG and compares length and hash with the name
table, checks every bytes object against its id; once with 1 djxl thread and once with all cores. Exit 0 only if everything matches.
The across-machine test is: copy any archive directory plus this one file to another machine and run it."""
import hashlib, json, lzma, os, platform, struct, subprocess, sys, zlib
sys.dont_write_bytecode = True
import numpy as np
T = 16
HDR = struct.Struct("<4sBBBBBBHIIQQ32s32s8s8sB3s32s4xI")
BAND = struct.Struct("<BIIQ"); RECT = struct.Struct("<IIIIIIB")
MARK = b"\0\0\0\0IDAT\x35\xaf\x06\x1e"
ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
CH = {(0, 1): 1, (0, 8): 1, (2, 8): 3, (3, 8): 1, (4, 8): 2, (6, 8): 4}
THREADS = "1"; OWN = False


class Bad(Exception):
    pass


def djxl(buf, fmt="pam"):
    r = subprocess.run(["djxl", "-", "-", "--output_format", fmt, "--quiet", "--num_threads=" + THREADS], input=bytes(buf), capture_output=True)
    if r.returncode or not r.stdout: raise Bad("djxl failed")
    if fmt == "jpeg": return r.stdout
    out = r.stdout; i = out.index(b"ENDHDR\n"); kv = dict(l.split(None, 1) for l in out[:i].split(b"\n")[1:] if l.strip())
    w, h, c, mv = int(kv[b"WIDTH"]), int(kv[b"HEIGHT"]), int(kv[b"DEPTH"]), int(kv[b"MAXVAL"])
    a = np.frombuffer(out, np.uint8 if mv < 256 else ">u2", offset=i + 7).reshape(h, w, c)
    return a if mv < 256 else a.astype(np.uint16)


def unxz(b, n):
    out = lzma.decompress(bytes(b), format=lzma.FORMAT_XZ)
    if len(out) != n: raise Bad("xz length")
    return out


def bitmap(buf, th, tw):
    return np.unpackbits(np.frombuffer(zlib.decompress(bytes(buf)), np.uint8))[:th * tw].reshape(th, tw).astype(bool)


def unfilter(raw, o, rows, rb, bpp):
    """The PNG row filters 0-4 undone -> (rows x rb uint8, offset after them)."""
    out = np.zeros((rows, rb), np.uint8); prev = bytes(rb)
    for y in range(rows):
        if o + 1 + rb > len(raw): raise Bad("wrapped PNG: image data too short")
        ft = raw[o]; cur = raw[o + 1:o + 1 + rb]; o += 1 + rb
        if ft == 2: cur = (np.frombuffer(cur, np.uint8) + np.frombuffer(prev, np.uint8)).tobytes()
        elif ft == 1:
            n = -(-rb // bpp); pad = np.zeros(n * bpp, np.uint8); pad[:rb] = np.frombuffer(cur, np.uint8); cur = np.cumsum(pad.reshape(n, bpp), axis=0, dtype=np.uint8).reshape(-1)[:rb].tobytes()
        elif ft == 3:
            cur = bytearray(cur)
            for i in range(rb): cur[i] = (cur[i] + (((cur[i - bpp] if i >= bpp else 0) + prev[i]) >> 1)) & 255
        elif ft == 4:
            cur = bytearray(cur)
            for i in range(rb):
                a = cur[i - bpp] if i >= bpp else 0; b = prev[i]; c = prev[i - bpp] if i >= bpp else 0; p = a + b - c; pa = abs(p - a); pb = abs(p - b); pc = abs(p - c)
                cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        elif ft: raise Bad("wrapped PNG: row filter %d" % ft)
        cur = bytes(cur); out[y] = np.frombuffer(cur, np.uint8); prev = cur
    return out, o


def png_own(buf, rows, w, c):
    """A PNG of one of the six pixel-coded forms -> its own-form samples (index plane for palette, 0 / 1 for 1-bit), with the
    stdlib and numpy alone."""
    if buf[:8] != b"\x89PNG\r\n\x1a\n": raise Bad("wrapped PNG: signature")
    o = 8; idat = []; hd = None
    while o + 12 <= len(buf):
        n, t = struct.unpack_from(">I4s", buf, o)
        if t == b"IHDR": hd = struct.unpack_from(">IIBBBBB", buf, o + 8)
        elif t == b"IDAT": idat.append(buf[o + 8:o + 8 + n])
        elif t == b"IEND": break
        o += 12 + n
    if hd is None or CH.get((hd[3], hd[2])) != c or (hd[1], hd[0]) != (rows, w) or hd[4] or hd[5] or hd[6] > 1: raise Bad("wrapped PNG: header")
    bd = hd[2]; raw = zlib.decompress(b"".join(idat)); out = np.zeros((rows, w, c), np.uint8); o = 0

    def plane(ph, pw):
        nonlocal o
        rb = pw * c if bd == 8 else -(-pw // 8); x, o = unfilter(raw, o, ph, rb, c if bd == 8 else 1)
        return x.reshape(ph, pw, c) if bd == 8 else np.unpackbits(x, axis=1)[:, :pw].reshape(ph, pw, 1)
    if not hd[6]: out[...] = plane(rows, w)
    else:
        for x0, y0, dx, dy in ADAM7:
            pw = len(range(x0, w, dx)); ph = len(range(y0, rows, dy))
            if pw and ph: out[y0::dy, x0::dx] = plane(ph, pw)
    if o != len(raw): raise Bad("wrapped PNG: image data has another length")
    return out


def dec(codec, pay, r, rows, w, c, dt):
    le = np.uint8 if dt == np.uint8 else "<u2"; isz = np.dtype(dt).itemsize
    if codec == 6:
        n = struct.unpack_from("<H", pay, 0)[0]; o = 2 + n * BAND.size; out = []; y = 0
        for i in range(n):
            cc, y0, rr, ln = BAND.unpack_from(pay, 2 + i * BAND.size)
            if cc in (6, 8) or y0 != y: raise Bad("band table")
            out.append(dec(cc, pay[o:o + ln], None if r is None else r[y0:y0 + rr], rr, w, c, dt)); o += ln; y += rr
        if y != rows: raise Bad("bands do not cover the picture")
        return np.concatenate(out, axis=0)
    if codec == 1: return djxl(pay)
    if codec == 9: return np.frombuffer(unxz(pay, rows * w * c * isz), le).reshape(rows, w, c).astype(dt)
    if codec == 8:
        try:
            if OWN: raise ImportError
            import io
            from PIL import Image
        except ImportError:
            return png_own(bytes(pay), rows, w, c)
        Image.MAX_IMAGE_PIXELS = None; a = np.asarray(Image.open(io.BytesIO(bytes(pay))))
        return np.ascontiguousarray((a.astype(np.uint8) if a.dtype == bool else a).reshape(rows, w, c))
    if r is None: raise Bad("codec %d needs a base" % codec)
    if codec == 7: return r.copy()
    if codec == 2: return r + djxl(pay)
    if codec == 4: return r + np.frombuffer(unxz(pay, rows * w * c * isz), le).reshape(rows, w, c).astype(dt)
    if codec == 3:
        th, tw, nbm, nr = struct.unpack_from("<HHII", pay, 0); o = 12; tm = bitmap(pay[o:o + nbm], th, tw); o += nbm
        recs = [RECT.unpack_from(pay, o + i * RECT.size) for i in range(nr)]; o += nr * RECT.size; canvas = djxl(pay[o:]); a = r.copy()
        for x, y, rw, rh, cx, cy, mode in recs:
            if x + rw > w or y + rh > rows or cy + rh > canvas.shape[0] or cx + rw > canvas.shape[1] or mode > 1: raise Bad("rectangle")
            reg = canvas[cy:cy + rh, cx:cx + rw]
            if mode == 0: a[y:y + rh, x:x + rw] = r[y:y + rh, x:x + rw] + reg
            else:
                mk = np.repeat(np.repeat(tm[y // T:-(-(y + rh) // T), x // T:-(-(x + rw) // T)], T, axis=0), T, axis=1)[:rh, :rw]
                a[y:y + rh, x:x + rw] = np.where(mk[..., None], reg, r[y:y + rh, x:x + rw])
        return a
    if codec == 5:
        th, tw, nbm = struct.unpack_from("<HHI", pay, 0); tm = bitmap(pay[8:8 + nbm], th, tw); nt = int(tm.sum())
        d = np.zeros((th, tw, T, T, c), dt); d[tm] = np.frombuffer(unxz(pay[8 + nbm:], nt * T * T * c * isz), le).reshape(nt, T, T, c)
        return r + d.transpose(0, 2, 1, 3, 4).reshape(th * T, tw * T, c)[:rows, :w]
    raise Bad("unknown codec %d" % codec)


def sid(a):
    h = hashlib.sha256(b"%d %d %d %d\n" % (a.shape[0], a.shape[1], a.shape[2], a.dtype.itemsize * 8)); h.update(np.ascontiguousarray(a if a.dtype == np.uint8 else a.astype("<u2")).tobytes())
    return h.hexdigest()


class Arc:
    def __init__(self, root):
        self.root = root; self.cache = {}

    def obj(self, kind, o, r):
        try:
            buf = open(os.path.join(self.root, "obj", o[:2], "%s.%s.nvsi" % (o, r)), "rb").read()
        except OSError:
            raise Bad("missing %s.%s" % (o[:12], r))
        if len(buf) < 160: raise Bad("short file")
        magic, ver, k, codec, flags, c, bits, depth, w, h, plen, n0, oid, b, br, salt, eff, cver, psha, crc = HDR.unpack_from(buf, 0)
        if magic != b"NVSI" or ver != 2 or k != kind or crc != zlib.crc32(buf[:156]) or len(buf) != 160 + plen or oid.hex() != o or hashlib.sha256(buf[:160]).hexdigest()[:16] != r or hashlib.sha256(buf[160:]).digest() != psha:
            raise Bad("header or payload check failed for %s.%s" % (o[:12], r))
        return dict(codec=codec, c=c, bits=bits, depth=depth, w=w, h=h, n0=n0, base=None if depth == 0 else (b.hex(), br.hex())), memoryview(buf)[160:]

    def samples(self, o, r):
        chain = []; cur = (o, r)
        while True:
            if cur in self.cache and chain: break
            hd, pay = self.obj(1, *cur); chain.append((cur, hd, pay))
            if hd["base"] is None: break
            if len(chain) > 65536: raise Bad("chain too long")
            cur = hd["base"]
        a = self.cache.get(cur) if chain[-1][1]["base"] is not None else None
        for cur, hd, pay in reversed(chain):
            dt = np.uint8 if hd["bits"] == 8 else np.uint16; a = dec(hd["codec"], pay, a, hd["h"], hd["w"], hd["c"], dt)
            if a.shape != (hd["h"], hd["w"], hd["c"]) or a.dtype != dt or sid(a) != cur[0]: raise Bad("samples of %s.%s do not have their id" % (cur[0][:12], cur[1]))
            if hd["depth"] == 0:
                self.cache = {cur: a}                      # keep the last whole picture: its dependants usually follow
        return a

    def data(self, o, r):
        hd, pay = self.obj(2, o, r); out = bytes(pay) if hd["codec"] == 16 else unxz(pay, hd["n0"]) if hd["codec"] == 17 else djxl(pay, "jpeg") if hd["codec"] == 18 else None
        if out is None or hashlib.sha256(out).hexdigest() != o: raise Bad("bytes object %s.%s does not have its id" % (o[:12], r))
        return out


def rebuilt(skel, a):
    """(length, SHA-256) of the PNG a read returns (skeleton with the marker replaced by stored image data), hashed piece by piece:
    neither the scanlines nor the file are ever held whole."""
    o = 8
    while True:
        n, t = struct.unpack_from(">I4s", skel, o)
        if t == b"IDAT": break
        if t == b"IEND": raise Bad("skeleton without marker")
        o += 12 + n
    w, h, bd, ct, cm, fm, il = struct.unpack_from(">IIBBBBB", skel, 16)
    if a.shape != (h, w, CH[(ct, bd)]): raise Bad("skeleton and samples do not fit")
    planes = [x for x in ([a] if not il else [a[y0::dy, x0::dx] for x0, y0, dx, dy in ADAM7]) if x.shape[0] and x.shape[1]]; rb = lambda x: 1 + (x.shape[1] * x.shape[2] if bd == 8 else -(-x.shape[1] // 8))
    left = sum(x.shape[0] * rb(x) for x in planes); nb = max(1, -(-left // 65535)); hh = hashlib.sha256(skel[:o]); total = o; ad = 1; rbuf = bytearray(); zbuf = bytearray(b"\x78\x01"); i = 0; P = 1 << 20

    def idat(final):
        nonlocal total
        while len(zbuf) >= P or (final and zbuf):
            piece = bytes(zbuf[:P]); del zbuf[:P]; c = struct.pack(">I", len(piece)) + b"IDAT" + piece + struct.pack(">I", zlib.crc32(b"IDAT" + piece)); hh.update(c); total += len(c)

    def blocks(final):
        nonlocal i
        while len(rbuf) >= 65535 or (final and (rbuf or i < nb)):
            blk = bytes(rbuf[:65535]); del rbuf[:65535]; i += 1; zbuf.extend(struct.pack("<BHH", int(i == nb), len(blk), len(blk) ^ 0xFFFF)); zbuf.extend(blk); idat(False)
    for x in planes:
        hx, wx, c = x.shape; step = max(1, (4 << 20) // rb(x))
        for y in range(0, hx, step):
            s = x[y:y + step]; body = s.reshape(len(s), wx * c) if bd == 8 else np.packbits(s.reshape(len(s), wx), axis=1, bitorder="big"); r = np.zeros((len(s), 1 + body.shape[1]), np.uint8); r[:, 1:] = body
            r = r.tobytes(); ad = zlib.adler32(r, ad); rbuf.extend(r); blocks(False)
    blocks(True); zbuf.extend(struct.pack(">I", ad)); idat(True); hh.update(skel[o + 12:])
    return total + len(skel) - o - 12, hh.hexdigest()


def fold(root):
    recs = []; bad = []
    jd = os.path.join(root, "journal")
    for fn in sorted(os.listdir(jd)):
        if not fn.endswith(".nvj"): continue
        prev = "0" * 16
        for i, l in enumerate(open(os.path.join(jd, fn), "rb").read().split(b"\n")):
            if not l: continue
            if hashlib.sha256(prev.encode() + l[17:]).hexdigest()[:16] != l[:16].decode("ascii", "replace"): bad.append("%s line %d" % (fn, i + 1))
            else:
                r = json.loads(l[17:]); recs.append((r["n"], fn[:-4], r["s"], r))
            prev = l[:16].decode("ascii", "replace")
    names = {}
    for _, _, _, r in sorted(recs, key=lambda x: x[:3]):
        if r["t"] == "put": names[r["p"]] = r
        elif r["t"] == "rm": names.pop(r["p"], None)
        elif r["t"] == "mv":
            if r.get("dir"):                                  # one simultaneous mapping: all moved names leave before any arrives
                for k, v in [(k, names.pop(k)) for k in [k for k in names if k.startswith(r["p"] + "/")]]: names[r["q"] + k[len(r["p"]):]] = v
            elif r["p"] in names: names[r["q"]] = names.pop(r["p"])
    return names, bad


def main():
    global THREADS, OWN
    root = sys.argv[1]; out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None; OWN = "--own-png" in sys.argv
    fmt = open(os.path.join(root, "FORMAT")).read().split("\n")
    if fmt[0] != "imgarc 1": sys.exit("not an imgarc 1 archive")
    names, jbad = fold(root); runs = []; fails = []
    try:
        dj = subprocess.run(["djxl", "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    except OSError:
        sys.exit("djxl is not installed")
    for th in ("1", str(max(2, os.cpu_count() or 1))):       # two passes also on a machine with one CPU
        THREADS = th; arc = Arc(root); res = {}
        order = sorted(names, key=lambda p: (names[p]["o"] if names[p]["k"] != "png" else "", p))
        for p in order:
            put = names[p]
            try:
                if put["k"] == "png":
                    n, hsh = rebuilt(arc.data(put["m"], put["mr"]), arc.samples(put["o"], put["r"]))
                    if n != put["len"] or hsh != put["rh"]: raise Bad("rebuilt PNG is not the recorded one")
                else:
                    f = arc.data(put["o"], put["r"]); hsh = hashlib.sha256(f).hexdigest()
                    if len(f) != put["len"]: raise Bad("length")
                res[p] = hsh
            except Exception as e:
                fails.append((p, th, "%s: %s" % (type(e).__name__, e))); res[p] = None
        runs.append((th, res))
    a = runs[0][1]; same = all(res == a for _, res in runs)
    R = dict(archive=root, uuid=fmt[1], python=platform.python_version(), numpy=np.__version__, djxl=dj, machine=platform.node(), platform=platform.platform(), byteorder=sys.byteorder,
             threads=[th for th, _ in runs], names=a, n=len(names), failures=fails, journal_problems=jbad, same_with_all_threads=same, ok=not fails and not jbad and same)
    if out: json.dump(R, open(out, "w"))
    print("imgarc_check: python %s, numpy %s, %s, machine %s, %s-endian" % (R["python"], R["numpy"], dj, R["machine"], sys.byteorder))
    for f in fails[:20]: print("  FAILED %r (djxl threads %s): %s" % f)
    print("imgarc_check: %d names, %d failures, journal problems %d, same result with 1 and %s djxl threads: %s" % (len(names), len(fails), len(jbad), runs[-1][0], same))
    sys.exit(0 if R["ok"] else 1)


if __name__ == "__main__":
    main()
