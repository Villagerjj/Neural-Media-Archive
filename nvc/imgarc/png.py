"""PNG side: chunk walker, skeleton (the metadata, verbatim), the two source readers, writer 1 and the test of section 7."""
import hashlib, io, struct, zlib
import numpy as np, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
SIG = b"\x89PNG\r\n\x1a\n"
MARK = b"\0\0\0\0IDAT\x35\xaf\x06\x1e"            # an empty IDAT chunk: where the image data goes
ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
PROVEN = {(0, 1): ("1", 1), (0, 8): ("L", 1), (2, 8): ("RGB", 3), (3, 8): ("P", 1), (4, 8): ("LA", 2), (6, 8): ("RGBA", 4)}   # (colour type, bit depth): Pillow mode, channels
PIECE = 1 << 20
BIG = 64 << 20                                      # sample bytes above which reader 1 and writer 1 work strip by strip (same values, less memory)
STRIP = 8 << 20


class NotCodable(Exception):
    pass


def sniff(b):
    if b[:8] == SIG: return "png"
    if b[:3] == b"\xff\xd8\xff": return "jpeg"
    if b[:6] in (b"GIF87a", b"GIF89a"): return "gif"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP": return "webp"
    return "other"


def sid(a):
    """Samples id (3.1): SHA-256 of 'h w c bits\\n' + samples in C order, 16-bit little-endian."""
    h = hashlib.sha256(b"%d %d %d %d\n" % (a.shape[0], a.shape[1], a.shape[2], a.dtype.itemsize * 8))
    h.update(memoryview(np.ascontiguousarray(a if a.dtype == np.uint8 else a.astype("<u2"))).cast("B"))
    return h.hexdigest()


def walk(buf):
    """Chunk walker and the checks 3.4 a-d. Returns dict(w, h, bd, ct, il, c, chunks [(type, offset, n)], end, plte) or raises NotCodable."""
    if buf[:8] != SIG:
        raise NotCodable("no PNG signature")
    o = 8; ch = []; L = len(buf)
    while True:
        if o + 12 > L:
            raise NotCodable("cut before IEND")
        n, t = struct.unpack_from(">I4s", buf, o)
        if o + 12 + n > L:
            raise NotCodable("chunk %r reaches beyond the file" % t)
        if struct.unpack_from(">I", buf, o + 8 + n)[0] != zlib.crc32(memoryview(buf)[o + 4:o + 8 + n]):
            raise NotCodable("wrong CRC in chunk %s" % t.decode("latin1"))
        ch.append((t, o, n)); o += 12 + n
        if t == b"IEND":
            break
    if ch[0][0] != b"IHDR" or ch[0][2] != 13:
        raise NotCodable("first chunk is not a 13-byte IHDR")
    w, h, bd, ct, cm, fm, il = struct.unpack_from(">IIBBBBB", buf, 16)
    if cm or fm or il not in (0, 1) or w < 1 or h < 1:
        raise NotCodable("unusual IHDR")
    if (ct, bd) not in PROVEN:
        raise NotCodable("colour type %d with %d bits is not pixel-coded" % (ct, bd))
    runs = 0; prev = None; plte = None
    for t, co, n in ch:
        if t == b"IDAT" and prev != b"IDAT": runs += 1
        if t in (b"tRNS", b"acTL", b"fcTL", b"fdAT"):
            raise NotCodable("has a %s chunk" % t.decode())
        if not t[0] & 0x20 and t not in (b"IHDR", b"PLTE", b"IDAT", b"IEND"):
            raise NotCodable("unknown critical chunk %r" % t)
        if t == b"PLTE": plte = bytes(buf[co + 8:co + 8 + n])
        prev = t
    if runs != 1:
        raise NotCodable("%d runs of IDAT chunks" % runs)
    if ct == 3 and (plte is None or len(plte) % 3):
        raise NotCodable("palette picture without a usable PLTE")
    return dict(w=w, h=h, bd=bd, ct=ct, il=il, c=PROVEN[(ct, bd)][1], chunks=ch, end=o, plte=plte)


def skeleton(buf, info=None):
    """(skeleton bytes, marker offset): the file without its image data (3.3)."""
    info = info or walk(buf); out = [SIG]; pos = 8; m = None; prev = None
    for t, o, n in info["chunks"]:
        if t == b"IDAT":
            if prev != b"IDAT":
                m = pos; out.append(MARK); pos += 12
        else:
            out.append(bytes(buf[o:o + 12 + n])); pos += 12 + n
        prev = t
    out.append(bytes(buf[info["end"]:]))
    return b"".join(out), m


def marker(skel):
    """Offset of the marker in a skeleton, found by walking the chunks (never by a byte search)."""
    o = 8
    while o + 12 <= len(skel):
        n, t = struct.unpack_from(">I4s", skel, o)
        if t == b"IDAT":
            if skel[o:o + 12] != MARK: break
            return o
        if t == b"IEND": break
        o += 12 + n
    raise ValueError("skeleton without a marker")


class _Raw(io.RawIOBase):
    """A read-only file over any buffer, without the copy io.BytesIO makes of a bytearray."""
    def __init__(self, b):
        self.b = memoryview(b).cast("B"); self.p = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, out):
        n = max(0, min(len(out), len(self.b) - self.p)); out[:n] = self.b[self.p:self.p + n]; self.p += n
        return n

    def seek(self, o, whence=0):
        self.p = max(0, o if whence == 0 else self.p + o if whence == 1 else len(self.b) + o)
        return self.p

    def tell(self):
        return self.p


def _open1(buf, ct, bd):
    mode, c = PROVEN[(ct, bd)]; im = Image.open(io.BytesIO(buf) if isinstance(buf, bytes) else io.BufferedReader(_Raw(buf), 1 << 16))
    if im.format != "PNG" or im.mode != mode:
        raise NotCodable("reader 1 gives mode %s, expected %s" % (im.mode, mode))
    return im, c


def _strips(im, c):
    """Reader 1's samples as uint8 strips of about 8 MiB (rows x W x C), top to bottom."""
    w, h = im.size; im.load(); step = max(1, STRIP // (w * c))
    for y in range(0, h, step):
        s = np.asarray(im.crop((0, y, w, min(h, y + step))))
        if s.dtype == bool:
            s = s.astype(np.uint8)
        if s.dtype != np.uint8:
            raise NotCodable("reader 1 gives %s" % s.dtype)
        yield np.ascontiguousarray(s.reshape(s.shape[0], w, c))


def load1(buf, ct, bd):
    """Reader 1 (Pillow), own form: H x W x C uint8, nothing expanded."""
    try:
        im, c = _open1(buf, ct, bd); w, h = im.size
        if h * w * c > BIG:                         # a large picture is taken over strip by strip: Pillow's picture + ours, no third copy
            a = np.empty((h, w, c), np.uint8); y = 0
            for s in _strips(im, c):
                a[y:y + len(s)] = s; y += len(s)
            return a
        a = np.asarray(im)
    except NotCodable:
        raise
    except Exception as e:
        raise NotCodable("reader 1 cannot decode it (%s)" % type(e).__name__)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    if a.dtype != np.uint8 or a.ndim not in (2, 3):
        raise NotCodable("reader 1 gives %s" % a.dtype)
    return np.ascontiguousarray(a.reshape(a.shape[0], a.shape[1], c))


def sid1(buf, ct, bd):
    """The samples id (3.1) of what reader 1 sees in a file; a large picture is hashed strip by strip and never held whole."""
    try:
        im, c = _open1(buf, ct, bd); w, h = im.size
        if h * w * c <= BIG:
            return sid(load1(buf, ct, bd))
        hh = hashlib.sha256(b"%d %d %d 8\n" % (h, w, c))
        for s in _strips(im, c):
            hh.update(memoryview(s).cast("B"))
        return hh.hexdigest()
    except NotCodable:
        raise
    except Exception as e:
        raise NotCodable("reader 1 cannot decode it (%s)" % type(e).__name__)


def load2(buf):
    """Reader 2 (OpenCV), its own array form."""
    try:
        a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        a = None
    if a is None:
        raise NotCodable("reader 2 cannot decode it")
    return a


def cvh(a):
    h = hashlib.sha256(("%s %s\n" % (a.shape, a.dtype)).encode()); h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def agree(s, v, ct, bd, plte):
    """Reader 2's array against reader 1's samples (3.6), in strips of at most 16 MP."""
    H, W, C = s.shape
    if v.dtype != np.uint8 or v.shape != ((H, W) if ct == 0 else (H, W, 3) if ct in (2, 3) else (H, W, 4)):
        return False
    pal = np.frombuffer(plte, np.uint8).reshape(-1, 3) if ct == 3 else None
    step = max(1, 16_000_000 // W)
    for y in range(0, H, step):
        a = s[y:y + step]; b = v[y:y + step]
        if ct == 0: ok = np.array_equal(b, a[..., 0] * 255 if bd == 1 else a[..., 0])
        elif ct == 2: ok = np.array_equal(b, a[..., ::-1])
        elif ct == 6: ok = np.array_equal(b, a[..., [2, 1, 0, 3]])
        elif ct == 4: ok = np.array_equal(b[..., 3], a[..., 1]) and all(np.array_equal(b[..., k], a[..., 0]) for k in range(3))
        else: ok = int(a.max()) < len(pal) and np.array_equal(b, pal[a[..., 0]][..., ::-1])
        if not ok:
            return False
    return True


def codable(buf):
    """3.4 a-e. Returns (info, skeleton, marker offset, samples); info also gets 'cvh'. Raises NotCodable with the reason."""
    info = walk(buf); skel, m = skeleton(buf, info); s = load1(buf, info["ct"], info["bd"])
    if s.shape != (info["h"], info["w"], info["c"]):
        raise NotCodable("reader 1 gives another size")
    v = load2(buf)
    if not agree(s, v, info["ct"], info["bd"], info["plte"]):
        raise NotCodable("the two readers disagree")
    info["cvh"] = cvh(v)
    return info, skel, m, s


# ---------------------------------------------------------------- writer 1 (section 6)
def rowbytes(w, c, bd):
    return w * c if bd == 8 else -(-w // 8)


def raw_len(h, w, c, bd, il):
    if not il:
        return h * (1 + rowbytes(w, c, bd))
    n = 0
    for x0, y0, dx, dy in ADAM7:
        pw = -(-(w - x0) // dx) if w > x0 else 0; ph = -(-(h - y0) // dy) if h > y0 else 0
        if pw and ph:
            n += ph * (1 + rowbytes(pw, c, bd))
    return n


def file_len(skel_len, r):
    z = 2 + 5 * max(1, -(-r // 65535)) + r + 4
    return skel_len - 12 + z + 12 * -(-z // PIECE)


def _rows(x, bd):
    h, w, c = x.shape
    if h == 0 or w == 0:
        return np.zeros((0, 1), np.uint8)
    body = x.reshape(h, w * c) if bd == 8 else np.packbits(x.reshape(h, w), axis=1, bitorder="big")
    out = np.zeros((h, 1 + body.shape[1]), np.uint8); out[:, 1:] = body
    return out


def raw(a, bd, il):
    """R of 6.1 as a run of buffers of a few MiB (never whole): filter byte 0 + the row, pass by pass when interlaced."""
    for x in ([a[y0::dy, x0::dx] for x0, y0, dx, dy in ADAM7] if il else [a]):
        h, w, c = x.shape; step = max(1, STRIP // (1 + rowbytes(max(w, 1), c, bd)))
        for y in range(0, h if w else 0, step):
            yield memoryview(_rows(x[y:y + step], bd)).cast("B")


def stored(pieces, n):
    """Z of 6.1 over R (n bytes, given in pieces): the zlib stream of stored blocks, as a run of small buffers."""
    nb = max(1, -(-n // 65535)); i = 0; left = n; room = 0; ad = 1
    yield b"\x78\x01"
    if not n:
        yield struct.pack("<BHH", 1, 0, 0xFFFF)
    for p in pieces:
        ad = zlib.adler32(p, ad); o = 0
        while o < len(p):
            if not room:
                room = min(65535, left); left -= room; i += 1
                yield struct.pack("<BHH", int(i == nb), room, room ^ 0xFFFF)
            k = min(room, len(p) - o)
            yield p[o:o + k]
            o += k; room -= k
    yield struct.pack(">I", ad)


def head(skel):
    """(h, w, c, bd, ct, il) from a skeleton's IHDR."""
    w, h, bd, ct, cm, fm, il = struct.unpack_from(">IIBBBBB", skel, 16)
    return h, w, PROVEN[(ct, bd)][1], bd, ct, il


def write1(skel, a, level=None):
    """The PNG a read returns: skeleton with the marker replaced by IDAT chunks of stored (level None) or deflated image data.
    Built in place, piece by piece: the samples and the file (a bytearray) are all that is held."""
    m = marker(skel); h, w, c, bd, ct, il = head(skel)
    if a.shape != (h, w, c) or a.dtype != np.uint8:
        raise ValueError("samples do not fit the skeleton")
    r = raw_len(h, w, c, bd, il)
    if level is None:
        n = 2 + 5 * max(1, -(-r // 65535)) + r + 4; segs = stored(raw(a, bd, il), r)
    else:
        co = zlib.compressobj(level); segs = [co.compress(p) for p in raw(a, bd, il)] + [co.flush()]; n = sum(map(len, segs))
    out = bytearray(len(skel) - 12 + n + 12 * -(-n // PIECE)); out[:m] = skel[:m]; o = m; room = 0; left = n; crc = 0
    for s in segs:
        s = memoryview(s); q = 0
        while q < len(s):
            if not room:
                room = min(PIECE, left); struct.pack_into(">I4s", out, o, room, b"IDAT"); o += 8; crc = zlib.crc32(b"IDAT")
            k = min(room, len(s) - q); out[o:o + k] = s[q:q + k]; crc = zlib.crc32(s[q:q + k], crc); o += k; q += k; room -= k; left -= k
            if not room:
                struct.pack_into(">I", out, o, crc); o += 4
    if left or room or o + len(skel) - m - 12 != len(out):
        raise ValueError("image data has another length than its formula")
    out[o:] = skel[m + 12:]
    return out


def same_picture(A, B):
    """Section 7: (identical?, what was compared or the first difference)."""
    try:
        ia = walk(A); ib = walk(B)
    except NotCodable as e:
        return A == B, "compared as bytes (%s)" % e
    if skeleton(A, ia)[0] != skeleton(B, ib)[0]:
        return False, "the metadata (skeleton) differs"
    def eq(a, b):                                   # element by element, a strip at a time (no boolean array of the whole picture)
        step = max(1, STRIP // max(1, a[:1].nbytes))
        return a.shape == b.shape and a.dtype == b.dtype and all(np.array_equal(a[y:y + step], b[y:y + step]) for y in range(0, len(a), step))
    try:
        sa, sb = load1(A, ia["ct"], ia["bd"]), load1(B, ib["ct"], ib["bd"])
        if not eq(sa, sb):
            return False, "reader 1 sees other samples"
        del sa, sb
        va, vb = load2(A), load2(B)
    except NotCodable as e:
        return A == B, "compared as bytes (%s)" % e
    if not eq(va, vb):
        return False, "reader 2 sees other samples"
    return True, "skeleton and both readers' samples are equal"
