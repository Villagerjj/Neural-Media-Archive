"""Coders and the one decoder (spec 4.4, 4.5). Payload layouts 1-7 are those of the research set codec, unchanged; between stored
bytes and samples there is only integer arithmetic (unsigned wrap-around add, copy) and stock decoders (djxl, zlib, xz)."""
import lzma, os, re, resource, struct, subprocess, zlib
import numpy as np
from .fence import Refused
T = 16
WHOLE_JXL, REF_DIFF_JXL, REF_RECT_JXL, REF_DIFF_XZ, REF_BLOCK_XZ, BANDS, REF_COPY, PNG_FILE, WHOLE_XZ = 1, 2, 3, 4, 5, 6, 7, 8, 9
BYTES, BYTES_XZ, JPEG_JXL = 16, 17, 18
SAMPLE = {1, 2, 3, 4, 5, 6, 8, 9}; BYTEC = {16, 17, 18}; IN_BAND = {1, 2, 3, 4, 5, 7, 9}; NEED = {2, 3, 4, 5, 7}; HAS_JXL = {1, 2, 3, 18}
NAMES = {1: "whole JPEG XL", 2: "reference, whole difference", 3: "reference, block map", 4: "reference, xz difference", 5: "reference, xz blocks", 6: "bands",
         8: "PNG as received", 9: "whole xz", 16: "kept", 17: "kept xz", 18: "JPEG as JPEG XL"}
BAND = struct.Struct("<BIIQ"); RECT = struct.Struct("<IIIIIIB")
XZ = dict(format=lzma.FORMAT_XZ, preset=6)
_TT = {1: b"GRAYSCALE", 2: b"GRAYSCALE_ALPHA", 3: b"RGB", 4: b"RGB_ALPHA"}
cpu_coder = 0.0          # CPU seconds spent in cjxl / djxl children (information only)


class Stage(Exception):
    """A failure between stored bytes and samples; the archive turns it into Damaged(stage)."""
    def __init__(self, stage, why=""):
        self.stage, self.why = stage, why; super().__init__("%s: %s" % (stage, why))


def _run(cmd, data):
    global cpu_coder
    u = resource.getrusage(resource.RUSAGE_CHILDREN); t = u.ru_utime + u.ru_stime
    try:
        r = subprocess.run(cmd, input=data, capture_output=True)
    except FileNotFoundError:
        raise Refused("%s is not installed on this machine" % cmd[0])
    u = resource.getrusage(resource.RUSAGE_CHILDREN); cpu_coder += u.ru_utime + u.ru_stime - t
    return r


_ver = {}


def _version(tool):
    if tool not in _ver:
        try:
            r = subprocess.run([tool, "--version"], capture_output=True); m = re.search(rb"v(\d+)\.(\d+)\.(\d+)", r.stdout + r.stderr)
            _ver[tool] = (tuple(int(x) for x in m.groups()) if m else (0, 0, 0), (r.stdout + r.stderr).split(b"\n")[0].decode("ascii", "replace").strip())
        except FileNotFoundError:
            _ver[tool] = ((0, 0, 0), "")
    return _ver[tool]


def version(tool):
    """(major, minor, patch) of cjxl / djxl; (0, 0, 0) if it cannot be run."""
    return _version(tool)[0]


def version_line(tool):
    """The first line of `tool --version`: version, build and the CPU targets it chose (names the self-test result of 15.2)."""
    return _version(tool)[1]


def threads():
    """$IMGARC_DJXL_THREADS as a djxl flag; anything but a whole number is refused (it is not damage)."""
    v = os.environ.get("IMGARC_DJXL_THREADS", "1")
    try:
        return "--num_threads=%d" % int(v)
    except ValueError:
        raise Refused("IMGARC_DJXL_THREADS=%r is not a whole number" % v)


def to_pam(x):
    h, w, c = x.shape; mv = 255 if x.dtype == np.uint8 else 65535
    head = b"P7\nWIDTH %d\nHEIGHT %d\nDEPTH %d\nMAXVAL %d\nTUPLTYPE %s\nENDHDR\n" % (w, h, c, mv, _TT[c])
    out = bytearray(len(head) + x.size * x.dtype.itemsize); out[:len(head)] = head
    np.frombuffer(out, dtype=np.uint8 if mv < 256 else ">u2", offset=len(head)).reshape(x.shape)[...] = x
    return out


def cjxl(x, effort):
    """Lossless JPEG XL of an integer array, every channel kept as it is."""
    r = _run(["cjxl", "-", "-", "-d", "0", "-e", str(int(effort)), "--quiet", "--num_threads=1", "--keep_invisible=1"], to_pam(x))
    if r.returncode or not r.stdout:
        raise RuntimeError("cjxl failed: %r" % r.stderr[:200])
    return r.stdout


def djxl(buf, shape, dt, c=None):
    """JPEG XL -> array. shape (h, w, c) must match the PAM header; shape None: any size with c channels."""
    r = _run(["djxl", "-", "-", "--output_format", "pam", "--quiet", threads()], bytes(buf))
    out = r.stdout
    if r.returncode or not out:
        raise Stage("decoder", "djxl failed: %r" % r.stderr[:120])
    try:
        i = out.index(b"ENDHDR\n", 0, 512); kv = dict(l.split(None, 1) for l in out[:i].split(b"\n")[1:] if l.strip())
        w, h, d, mv = int(kv[b"WIDTH"]), int(kv[b"HEIGHT"]), int(kv[b"DEPTH"]), int(kv[b"MAXVAL"])
    except Exception:
        raise Stage("decoder", "djxl output is not a PAM file")
    isz = np.dtype(dt).itemsize
    if out[:3] != b"P7\n" or mv != (255 if isz == 1 else 65535) or (shape is not None and (h, w, d) != tuple(shape)) or (c is not None and d != c) or len(out) - i - 7 != h * w * d * isz:
        raise Stage("decoder", "djxl output has an unexpected header")
    a = np.frombuffer(out, np.uint8 if isz == 1 else ">u2", offset=i + 7).reshape(h, w, d)
    return a if isz == 1 else a.astype(np.uint16)


def xz(data):
    return lzma.compress(data, **XZ)


def xz_pays(data):
    """The xz form of a bytes object if it saves at least 5 % (11.2), else b"". A file over 8 MiB is tried whole only if its
    first 4 MiB save 5 %, so a large compressed file (video, JPEG) costs one short trial."""
    if len(data) > 8 << 20 and len(xz(data[:4 << 20])) * 100 > (4 << 20) * 95:
        return b""
    x = xz(data)
    return x if len(x) * 100 <= len(data) * 95 else b""


def unxz(buf, n):
    """xz decode whose output must be exactly n bytes."""
    try:
        d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ); out = d.decompress(bytes(buf), max_length=n + 1)
    except Exception as e:
        raise Stage("decoder", "xz: %s" % e)
    if len(out) != n or not d.eof or d.unused_data:
        raise Stage("decoder", "xz output has another length")
    return out


def jpeg_enc(data, effort):
    """JPEG file -> JPEG XL with reconstruction data, or None if cjxl refuses it."""
    r = _run(["cjxl", "-", "-", "--lossless_jpeg=1", "-e", str(int(effort)), "--quiet", "--num_threads=1"], data)
    return r.stdout if r.returncode == 0 and r.stdout else None


def jpeg_dec(buf):
    r = _run(["djxl", "-", "-", "--output_format", "jpeg", "--quiet", threads()], bytes(buf))
    if r.returncode or not r.stdout:
        raise Stage("decoder", "djxl (JPEG reconstruction) failed: %r" % r.stderr[:120])
    return r.stdout


def decode_bytes(codec, pay, n0):
    if codec == BYTES: out = pay if isinstance(pay, bytes) else bytes(pay)
    elif codec == BYTES_XZ: out = unxz(pay, n0)
    elif codec == JPEG_JXL: out = jpeg_dec(pay)
    else: raise Stage("header", "codec %d is not a bytes codec" % codec)
    if len(out) != n0:
        raise Stage("shape", "content has another length")
    return out


# ---------------------------------------------------------------- tiles and rectangles (encoder side)
def changed_px(a, b):
    if a.shape[2] == 4 and a.dtype == np.uint8:
        return np.ascontiguousarray(a).view(np.uint32)[..., 0] != np.ascontiguousarray(b).view(np.uint32)[..., 0]
    if a.shape[2] == 1:
        return a[..., 0] != b[..., 0]
    return (a != b).any(axis=2)


def tile_any(m, t=T):
    H, W = m.shape; hh, ww = -(-H // t), -(-W // t)
    if hh * t != H or ww * t != W:
        p = np.zeros((hh * t, ww * t), dtype=bool); p[:H, :W] = m; m = p
    return m.reshape(hh, t, ww, t).any(axis=(1, 3))


def tile_rects(tm, max_rects=512):
    """Disjoint rectangles (tile units y0, x0, y1, x1) covering every True tile."""
    from scipy import ndimage
    st = np.ones((3, 3), bool); m = tm.copy()
    for it in range(200):
        lab, n = ndimage.label(m, structure=st); objs = ndimage.find_objects(lab)
        if n > max_rects:
            m = ndimage.binary_dilation(m, structure=st); continue
        m2 = np.zeros_like(m)
        for sl in objs:
            m2[sl] = True
        if np.array_equal(m2, m):
            break
        m = m2
    return [(sl[0].start, sl[1].start, sl[0].stop, sl[1].stop) for sl in objs]


def shelf_pack(sizes, wmax):
    area = sum(w * h for w, h in sizes)
    cw = max(max(w for w, _ in sizes), min(wmax, int(np.ceil(np.sqrt(area) * 1.25))))
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0], i))
    pos = [None] * len(sizes); x = y = sh = 0; W = 0
    for i in order:
        w, h = sizes[i]
        if x + w > cw:
            y += sh; x = 0; sh = 0
        pos[i] = (x, y); x += w; sh = max(sh, h); W = max(W, x)
    return pos, (W, y + sh)


def _ent_bits(x):
    """Zero-order entropy of the horizontal first difference: a cost proxy used only to choose a mode (floats never reach the stream)."""
    if x.shape[1] < 2:
        return float(x.size * 8)
    e = (x[:, 1:] - x[:, :-1]).reshape(-1, x.shape[2]); tot = 0.0
    for c in range(x.shape[2]):
        v = e[:, c]
        cnt = np.bincount(v if v.dtype == np.uint8 else (v & 255).astype(np.uint8) ^ (v >> 8).astype(np.uint8), minlength=256).astype(np.float64)
        p = cnt[cnt > 0] / v.size; tot += -(p * np.log2(p)).sum() * v.size
    return tot


def bitmap_pack(tm):
    return zlib.compress(np.packbits(tm).tobytes(), 9)


def bitmap(buf, th, tw):
    n = -(-th * tw // 8)
    try:
        d = zlib.decompressobj(); raw = d.decompress(bytes(buf), n + 1)
    except Exception as e:
        raise Stage("decoder", "block map: %s" % e)
    if len(raw) != n or not d.eof:
        raise Stage("payload", "block map has another size")
    return np.unpackbits(np.frombuffer(raw, np.uint8))[:th * tw].reshape(th, tw).astype(bool)


def enc_rect(b, a, effort, tm):
    """Codec 3: block map + rectangles + JPEG XL of the packed rectangles. b = picture, a = base."""
    H, W, C = b.shape; rects = tile_rects(tm)
    px = [(x0 * T, y0 * T, min(x1 * T, W) - x0 * T, min(y1 * T, H) - y0 * T) for y0, x0, y1, x1 in rects]
    pos, (cw, chh) = shelf_pack([(w, h) for _, _, w, h in px], W)
    canvas = np.zeros((chh, cw, C), b.dtype); recs = []
    for (x, y, w, h), (cx, cy), (ty0, tx0, ty1, tx1) in zip(px, pos, rects):
        rb = b[y:y + h, x:x + w]; d = rb - a[y:y + h, x:x + w]
        mk = np.repeat(np.repeat(tm[ty0:ty1, tx0:tx1], T, axis=0), T, axis=1)[:h, :w]
        rw = np.where(mk[..., None], rb, 0).astype(b.dtype); mode = int(_ent_bits(rw) < _ent_bits(d))
        canvas[cy:cy + h, cx:cx + w] = rw if mode else d; recs.append(RECT.pack(x, y, w, h, cx, cy, mode))
    bm = bitmap_pack(tm)
    return struct.pack("<HHII", tm.shape[0], tm.shape[1], len(bm), len(recs)) + bm + b"".join(recs) + cjxl(canvas, effort)


def enc_block_xz(b, a, tm):
    """Codec 5: block map + xz of the wrapped difference of the changed tiles (raster order)."""
    H, W, C = b.shape; hh, ww = tm.shape
    d = np.zeros((hh * T, ww * T, C), b.dtype); d[:H, :W] = b - a
    blocks = d.reshape(hh, T, ww, T, C).transpose(0, 2, 1, 3, 4)[tm]; bm = bitmap_pack(tm)
    return struct.pack("<HHI", hh, ww, len(bm)) + bm + xz(blocks.astype("<u2").tobytes() if b.dtype == np.uint16 else blocks.tobytes())


def _le(x):
    return x.astype("<u2").tobytes() if x.dtype == np.uint16 else x.tobytes()


def bands_of(H, W, band_mp):
    """Row ranges: pictures over band_mp * 21 / 17 megapixels are cut into bands of at most band_mp (boundaries on the tile grid)."""
    if not band_mp or H * W / 1e6 <= band_mp * 21 / 17:
        return [(0, H)]
    n = int(np.ceil(H * W / 1e6 / band_mp)); rows = -(-(-(-H // n)) // T) * T
    return [(y, min(H, y + rows)) for y in range(0, H, rows)]


def join_bands(parts):
    """parts [(codec, first row, rows, payload)] -> (codec, payload) of the picture."""
    if len(parts) == 1:
        return parts[0][0], parts[0][3]
    return BANDS, struct.pack("<H", len(parts)) + b"".join(BAND.pack(c, y0, rows, len(p)) for c, y0, rows, p in parts) + b"".join(p for _, _, _, p in parts)


def enc_whole(a, effort, band_mp, only=None):
    """Whole picture: JPEG XL per band; for 1-channel pictures also xz of the samples, the smaller. only = 1 or 9 forces one."""
    parts = []
    for y0, y1 in bands_of(a.shape[0], a.shape[1], band_mp):
        opts = []
        if only != WHOLE_XZ: opts.append((WHOLE_JXL, cjxl(a[y0:y1], effort)))
        if only == WHOLE_XZ or (only is None and a.shape[2] == 1): opts.append((WHOLE_XZ, xz(_le(a[y0:y1]))))
        c, p = min(opts, key=lambda o: len(o[1])); parts.append((c, y0, y1 - y0, p))
    return join_bands(parts)


def changed_share(b, a):
    tm = tile_any(changed_px(a, b))
    return tm, float(tm.mean())


def enc_ref(b, a, effort, band_mp):
    """Picture b on base a by block map (codec 3, also 5 when at most a quarter of the tiles changed; the smaller), per band."""
    parts = []
    for y0, y1 in bands_of(b.shape[0], b.shape[1], band_mp):
        bb, ab = b[y0:y1], a[y0:y1]; tm = tile_any(changed_px(ab, bb))
        if not tm.any():
            parts.append((REF_COPY, y0, y1 - y0, b"")); continue
        opts = [(REF_RECT_JXL, enc_rect(bb, ab, effort, tm))]
        if tm.mean() <= 0.25:
            opts.append((REF_BLOCK_XZ, enc_block_xz(bb, ab, tm)))
        c, p = min(opts, key=lambda o: len(o[1])); parts.append((c, y0, y1 - y0, p))
    return join_bands(parts)


def enc_diff(b, a, effort, band_mp):
    """Codec 2 per band: JPEG XL of the wrapped difference."""
    return join_bands([(REF_DIFF_JXL, y0, y1 - y0, cjxl(b[y0:y1] - a[y0:y1], effort)) for y0, y1 in bands_of(b.shape[0], b.shape[1], band_mp)])


# ---------------------------------------------------------------- the decoder
def need_base(codec, pay):
    if codec == BANDS:
        n = struct.unpack_from("<H", pay, 0)[0] if len(pay) >= 2 else 0
        if 2 + n * BAND.size > len(pay):
            raise Stage("payload", "band table beyond the payload")
        return any(BAND.unpack_from(pay, 2 + i * BAND.size)[0] in NEED for i in range(n))
    return codec in NEED


def has_jxl(codec, pay):
    """Does this payload hold a JPEG XL stream (then the header carries the effort and the cjxl version)."""
    if codec == BANDS:
        n = struct.unpack_from("<H", pay, 0)[0]
        return any(BAND.unpack_from(pay, 2 + i * BAND.size)[0] in HAS_JXL for i in range(n))
    return codec in HAS_JXL


def decode(codec, pay, base, rows, w, c, dt, inband=False):
    """One payload -> rows x w x c array of dt. base = the same rows of the decoded base (None when there is none).
    Every geometry number is read from the stream and checked before any array access."""
    pay = memoryview(pay); isz = np.dtype(dt).itemsize; le = np.uint8 if isz == 1 else "<u2"
    if codec == BANDS:
        if inband or len(pay) < 2: raise Stage("payload", "nested or empty band table")
        n = struct.unpack_from("<H", pay, 0)[0]; o = 2 + n * BAND.size
        if n < 1 or o > len(pay): raise Stage("payload", "band table beyond the payload")
        out = np.empty((rows, w, c), dt); y = 0
        for i in range(n):
            cc, y0, r, ln = BAND.unpack_from(pay, 2 + i * BAND.size)
            if cc not in IN_BAND or y0 != y or r < 1 or y + r > rows or o + ln > len(pay): raise Stage("payload", "band table inconsistent")
            out[y:y + r] = decode(cc, pay[o:o + ln], None if base is None else base[y:y + r], r, w, c, dt, True); y += r; o += ln
        if y != rows or o != len(pay): raise Stage("payload", "bands do not cover the picture")
        return out
    if codec == WHOLE_JXL:
        return djxl(pay, (rows, w, c), dt)
    if codec == WHOLE_XZ:
        return np.frombuffer(unxz(pay, rows * w * c * isz), le).reshape(rows, w, c).astype(dt)
    if codec == PNG_FILE:
        if inband: raise Stage("payload", "PNG inside bands")
        from . import png
        try:
            buf = bytes(pay); info = png.walk(buf); return png.load1(buf, info["ct"], info["bd"])
        except png.NotCodable as e:
            raise Stage("decoder", "wrapped PNG: %s" % e)
    if codec not in NEED:
        raise Stage("header", "unknown samples codec %d" % codec)
    if base is None or base.shape != (rows, w, c) or base.dtype != dt:
        raise Stage("payload", "codec %d needs its base" % codec)
    if codec == REF_COPY:
        if not inband or len(pay): raise Stage("payload", "copy outside bands")
        return base.copy()
    if codec == REF_DIFF_JXL:
        return base + djxl(pay, (rows, w, c), dt)
    if codec == REF_DIFF_XZ:
        return base + np.frombuffer(unxz(pay, rows * w * c * isz), le).reshape(rows, w, c).astype(dt)
    th0, tw0 = -(-rows // T), -(-w // T)
    if codec == REF_RECT_JXL:
        if len(pay) < 12: raise Stage("payload", "short")
        th, tw, nbm, nr = struct.unpack_from("<HHII", pay, 0); o = 12
        if (th, tw) != (th0, tw0) or o + nbm + nr * RECT.size > len(pay): raise Stage("payload", "block map size or rectangle table")
        tm = bitmap(pay[o:o + nbm], th, tw); o += nbm
        recs = [RECT.unpack_from(pay, o + i * RECT.size) for i in range(nr)]; o += nr * RECT.size
        canvas = djxl(pay[o:], None, dt, c); ch, cw = canvas.shape[:2]; a = base.copy()
        for x, y, rw, rh, cx, cy, mode in recs:
            if mode not in (0, 1) or rw < 1 or rh < 1 or x + rw > w or y + rh > rows or cx + rw > cw or cy + rh > ch: raise Stage("payload", "rectangle outside the picture or the canvas")
            reg = canvas[cy:cy + rh, cx:cx + rw]
            if mode == 0:
                a[y:y + rh, x:x + rw] = base[y:y + rh, x:x + rw] + reg          # unsigned wrap-around add
            else:
                mk = np.repeat(np.repeat(tm[y // T:-(-(y + rh) // T), x // T:-(-(x + rw) // T)], T, axis=0), T, axis=1)[:rh, :rw]
                a[y:y + rh, x:x + rw] = np.where(mk[..., None], reg, base[y:y + rh, x:x + rw])
        return a
    if len(pay) < 8: raise Stage("payload", "short")
    th, tw, nbm = struct.unpack_from("<HHI", pay, 0)                          # REF_BLOCK_XZ
    if (th, tw) != (th0, tw0) or 8 + nbm > len(pay): raise Stage("payload", "block map size")
    tm = bitmap(pay[8:8 + nbm], th, tw); nt = int(tm.sum())
    blocks = np.frombuffer(unxz(pay[8 + nbm:], nt * T * T * c * isz), le).reshape(nt, T, T, c)
    d = np.zeros((th, tw, T, T, c), dt); d[tm] = blocks
    return base + d.transpose(0, 2, 1, 3, 4).reshape(th * T, tw * T, c)[:rows, :w]
