"""Object files (spec 4): obj/<aa>/<id>.<rep>.nvsi = 160-byte header + payload, one immutable representation of one object."""
import hashlib, os, struct, zlib
from . import codec as C
from .codec import Stage
HDR = struct.Struct("<4sBBBBBBHIIQQ32s32s8s8sB3s32s4x")
assert HDR.size == 156
Z32 = bytes(32); Z8 = bytes(8)


def build(kind, cid, payload, oid, shape=None, bits=0, base=None, depth=0, private=False, effort=0, n0=0):
    """-> (rep, 160 header bytes). base = (base id, base rep) or None."""
    h, w, c = shape or (0, 0, 0)
    ver = C.version("cjxl") if effort else (0, 0, 0)
    head = HDR.pack(b"NVSI", 2, kind, cid, 1 if private else 0, c, bits, depth, w, h, len(payload), h * w * c * bits // 8 if kind == 1 else n0, bytes.fromhex(oid),
                    bytes.fromhex(base[0]) if base else Z32, bytes.fromhex(base[1]) if base else Z8, os.urandom(8) if private else Z8, effort, bytes(ver), hashlib.sha256(payload).digest())
    head += struct.pack("<I", zlib.crc32(head))
    return hashlib.sha256(head).hexdigest()[:16], head


def parse(head, oid=None, rep=None):
    """Header checks of 4.3 that need no payload. Returns a dict; raises Stage(stage)."""
    if len(head) < 160: raise Stage("length", "shorter than a header")
    head = bytes(head[:160])
    if head[:4] != b"NVSI": raise Stage("header", "magic")
    if struct.unpack_from("<I", head, 156)[0] != zlib.crc32(head[:156]): raise Stage("header", "header checksum")
    magic, ver, kind, cid, flags, c, bits, depth, w, h, plen, n0, o, b, br, salt, effort, cver, psha = HDR.unpack_from(head, 0)
    if (oid is not None and o.hex() != oid) or (rep is not None and hashlib.sha256(head).hexdigest()[:16] != rep): raise Stage("name", "file name does not match its header")
    if ver != 2: raise Stage("header", "unknown version %d" % ver)
    if kind not in (1, 2) or cid not in (C.SAMPLE if kind == 1 else C.BYTEC): raise Stage("header", "unknown kind %d / codec %d" % (kind, cid))
    if flags & 0xFE or head[152:156] != b"\0\0\0\0": raise Stage("header", "unknown flag or reserved byte")
    if kind == 1 and (bits not in (8, 16) or not 1 <= c <= 4 or w < 1 or h < 1 or n0 != h * w * c * bits // 8): raise Stage("header", "sample geometry")
    if kind == 2 and (c or bits or w or h): raise Stage("header", "geometry on a bytes object")
    nob = b == Z32 and br == Z8
    if (depth == 0) != nob or (b == Z32) != (br == Z8) or (kind == 2 and depth) or (not flags & 1 and salt != Z8): raise Stage("header", "depth and base fields disagree")
    return dict(kind=kind, codec=cid, flags=flags, c=c, bits=bits, depth=depth, w=w, h=h, plen=plen, n0=n0, oid=o.hex(), base=None if nob else (b.hex(), br.hex()),
                effort=effort, cver=tuple(cver), psha=psha, rep=hashlib.sha256(head).hexdigest()[:16])


def check(buf, kind=None, oid=None, rep=None, pay=None):
    """All checks of 4.3 on a whole file, without decoding (pay: the payload when it was read apart from the 160 header bytes, so
    that no second copy of a large file is made). Returns (header dict, payload)."""
    hd = parse(buf, oid, rep)
    if kind is not None and hd["kind"] != kind: raise Stage("header", "another kind than expected")
    if len(buf if pay is None else pay) != hd["plen"] + (160 if pay is None else 0): raise Stage("length", "file length is not 160 + payload length")
    if pay is None: pay = memoryview(buf)[160:]
    if hashlib.sha256(pay).digest() != hd["psha"]: raise Stage("payload-hash", "payload hash")
    if hd["kind"] == 1 and C.need_base(hd["codec"], pay) != (hd["depth"] > 0): raise Stage("header", "codec and depth disagree about a base")
    return hd, pay


def relpath(oid, rep):
    return os.path.join("obj", oid[:2], "%s.%s.nvsi" % (oid, rep))
