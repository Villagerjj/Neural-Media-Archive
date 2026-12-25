#!/usr/bin/env python
"""Acceptance tests of the imgarc specification (section 16).
  capped python -W ignore -u scripts/imgarc_test.py [--unit | --real] [--only ID[,ID]] [--time-cap S]
Unit tests T01-T19 and F01-F23 (one per finding of the three reviews; F23 for one found later) use synthetic pictures and a fake vault under arc/test/;
real-data tests R* read the Vault read-only and write under arc/build/. C01-C04 run with the unit tests on arc/test/realcorpus/, a seeded
sample of real Vault pictures that  --make-corpus  copies once (read-only, local only; see make_corpus). One line per test, results in arc/test/report.json
(unit) or arc/build/report.json (real). $IMGARC_TEST_REPORT names another report file (used to run the tests on another build)."""
import contextlib, hashlib, io, json, os, shutil, struct, subprocess, sys, time, zlib
sys.dont_write_bytecode = True
_WORK = os.environ.get("NVC_WORK") or os.path.expanduser("~/nvc-work")
ARC = os.environ.get("IMGARC_TEST_DIR") or os.path.join(_WORK, "research", "img", "arc"); TD = ARC + "/test"; FV = TD + "/fakevault"; BUILD = ARC + "/build"
REAL = "--real" in sys.argv
if not REAL:
    os.environ["NVC_VAULT"] = FV
os.makedirs(FV, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
from PIL import Image, PngImagePlugin, ImageCms
import imgarc as cli
from nvc.imgarc import Archive, ImgArcError, NotFound, Missing, Damaged, Refused, TimeCap, fence, png, obj, kat, settings, plan, codec as C
PY = [sys.executable, "-W", "ignore", "-u"]
sha = lambda b: hashlib.sha256(b).hexdigest()


def J(*argv):
    """One command in this process -> (exit code, its JSON report)."""
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        try:
            rc = cli.main(["--json"] + [str(x) for x in argv])
        except SystemExit as e:
            rc = e.code
    try:
        return rc, json.loads(b.getvalue().strip().split("\n")[-1])
    except ValueError:
        return rc, b.getvalue()


def fresh(*names):
    for n in names:
        shutil.rmtree(os.path.join(TD, n), ignore_errors=True)
    return [os.path.join(TD, n) for n in names] if len(names) > 1 else os.path.join(TD, names[0])


def noise(n, seed):
    return (kat._mix(n, seed) >> np.uint64(17) & np.uint64(255)).astype(np.uint8)


def draw(seed, h=120, w=160):
    yy, xx = np.mgrid[0:h, 0:w]; a = np.zeros((h, w, 4), np.uint8)
    a[..., 0] = (xx * (seed + 2) + yy) & 255; a[..., 1] = (yy * 3 + seed * 40) & 255; a[..., 2] = ((xx // 8 + yy // 8) * 37 * (seed + 1)) & 255
    a[..., :3] ^= noise(h * w * 3, 1000 + seed).reshape(h, w, 3) & 15; a[..., 3] = 255; a[10:30, 20:90, 3] = 0; a[40:50, :, 3] = (xx[40:50] * 2) & 255      # alpha 0 over colour, soft alpha
    return a


def edit(a, k):
    b = a.copy(); h, w = a.shape[:2]; y = (8 + 16 * (k % 6)) % (h - 12); x = (16 * (k * 7 % 9)) % (w - 20); b[y:y + 12, x:x + 20, :3] = noise(720, 77 + k).reshape(12, 20, 3)
    return b


def P(a, mode=None, **kw):
    b = io.BytesIO(); Image.fromarray(a if a.ndim == 3 and a.shape[2] > 1 else a.reshape(a.shape[:2]), mode).save(b, "PNG", **kw)
    return b.getvalue()


def ck(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))


def mkpng(w, h, bd, ct, raw, extra=b"", il=0):
    return png.SIG + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, bd, ct, 0, 0, il)) + extra + ck(b"IDAT", zlib.compress(raw)) + ck(b"IEND", b"")


def put(root, rel, data):
    p = os.path.join(os.fsencode(root), os.fsencode(rel)); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def objbytes(root):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(root, "obj")) for f in fs)


def objfiles(root):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(os.path.join(root, "obj")) for f in fs)


def tree05():
    """The T05 tree in the fake vault (made once)."""
    root = FV + "/t05"
    if os.path.exists(root + "/.done"):
        return root
    shutil.rmtree(root, ignore_errors=True); D = [draw(s) for s in (1, 2, 3)]; pics = {}
    for d in range(3):
        for k in range(4):
            a = D[d] if k == 0 else edit(D[d], d * 10 + k); pics["set a/d%d_%d.png" % (d + 1, k)] = a; put(root, "set a/d%d_%d.png" % (d + 1, k), P(a, "RGBA"))
    for i, nm in enumerate(("set a/d1_1.png", "set a/d2_2.png", "set a/d3_0.png", "set a/d1_3.png")):
        put(root, "set b/x_%d.png" % i, P(edit(pics[nm], 50 + i), "RGBA"))
    f0 = P(D[0], "RGBA"); put(root, "c/copy.png", f0)
    pi = PngImagePlugin.PngInfo(); pi.add_text("Comment", "another skeleton"); put(root, "c/copy_text.png", P(D[0], "RGBA", pnginfo=pi))
    put(root, "ünï 絵/pic.png", P(draw(4), "RGBA")); put(root, "new\nline/pic.png", P(draw(5)[..., :3].copy(), "RGB")); put(root, "a b #1.png", P(draw(6), "RGBA"))
    rgb = cv2.resize(draw(7)[..., :3], (320, 240), interpolation=cv2.INTER_CUBIC); jb = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    put(root, "j/one.jpg", jb); put(root, "j/two.jpg", cv2.imencode(".jpg", rgb[::-1].copy(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()); put(root, "j/really_jpeg.png", jb)
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "WEBP", lossless=True); put(root, "o/pic.webp", b.getvalue())
    b = io.BytesIO(); Image.fromarray(rgb).convert("P").save(b, "GIF"); put(root, "o/pic.gif", b.getvalue())
    put(root, "o/notes.txt", b"just text\n" * 30); put(root, "o/empty.bin", b""); put(root, "big/banded.png", P(draw(8, 256, 256), "RGBA")); put(root, ".done", b"")
    os.remove(root + "/.done"); open(root + "/.done", "w").close()
    return root


SKIP05 = {".done", "o/notes.txt", "o/empty.bin"}


def pack05(name, *opts, cache=True):
    root = tree05(); a = fresh(name); os.remove(root + "/.done")
    try:
        rc, R = J("-a", a, *(["--cache", TD + "/cache05"] if cache else []), "-o", "band_mp=0.05", *opts, "pack", root, "--root", root)
    finally:
        open(root + "/.done", "w").close()
    return a, rc, R


def against(a, root):
    rc, R = J("-a", a, "verify", "--against", root)
    return rc == 0 and R["identical"] == R["names"] and not R["differs"] and not R["source_missing"], R


def depths(a):
    A = Archive(a)
    return {p: A.stat(p)["depth"] for p in A.names}


# ================================================================ unit tests
def T01():
    a = fresh("t01"); A = Archive.create(a); im = draw(1); A.write("w.png", P(im, "RGBA"), on_write="whole"); A.write("r.png", P(edit(im, 1), "RGBA"), on_write="search"); A.write("f.bin", b"x" * 3000); A.write("j.jpg", cv2.imencode(".jpg", im[..., :3].copy())[1].tobytes())
    A.write("p.png", P(im[:40], "RGBA")); cods = sorted(e["rec"]["c"] for e in A.reps.values()); ok = all(sha(A.read(p)) == A.names[p].get("rh", A.names[p]["o"]) for p in A.names); A.close()
    key = A._okey(A.names["w.png"]); f = A._file(key[1], key[2]); good = open(f, "rb").read(); res = []

    def stage(buf, name=f):
        open(name, "wb").write(buf); B = Archive(a)
        try:
            B.read("w.png"); return "returned data"
        except (Damaged, Missing, Refused) as e:
            return getattr(e, "stage", type(e).__name__)
        finally:
            if name != f: os.remove(name)
            open(f, "wb").write(good)

    def hdr(i, v):
        h = bytearray(good[:156]); h[i] = v; h += struct.pack("<I", zlib.crc32(bytes(h)))
        try:
            obj.parse(bytes(h)); return "accepted"
        except C.Stage as e:
            return e.stage
    res.append(("magic", stage(b"XVSI" + good[4:]), "header")); res.append(("version 3", hdr(4, 3), "header")); res.append(("kind 3", hdr(5, 3), "header")); res.append(("codec 99", hdr(6, 99), "header"))
    res.append(("flag bit 1", hdr(7, 2), "header")); res.append(("reserved", hdr(153, 1), "header")); res.append(("crc", stage(good[:156] + bytes([good[156] ^ 1]) + good[157:]), "header"))
    res.append(("payload bit", stage(good[:200] + bytes([good[200] ^ 4]) + good[201:]), "payload-hash")); res.append(("cut", stage(good[:-1]), "length")); res.append(("appended", stage(good + b"\0"), "length"))
    other = A._okey(A.names["p.png"]); g2 = open(A._file(other[1], other[2]), "rb").read(); res.append(("renamed", stage(g2), "name"))
    bad = [r for r in res if r[1] != r[2]]
    return ok and not bad and {1, 3, 8, 17, 18} <= set(cods) | {3, 5}, "codecs written and read %s; 11 damages -> %s" % (cods, "all the expected stage" if not bad else bad)


def T02():
    n = 0; bad = []

    def rt(name, cid, pay, base, a):
        nonlocal n
        n += 1
        try:
            d = C.decode(cid, pay, base, a.shape[0], a.shape[1], a.shape[2], a.dtype)
            if d.dtype != a.dtype or not np.array_equal(d, a): bad.append((name, cid, "differs"))
        except Exception as e:
            bad.append((name, cid, repr(e)[:80]))
    for name, a in kat.pictures().items():
        mp = a.shape[0] * a.shape[1] / 1e6; b3 = mp / 2.6
        rt(name, *C.enc_whole(a, 4, 0, C.WHOLE_JXL), None, a); rt(name, *C.enc_whole(a, 4, 0, C.WHOLE_XZ), None, a); rt(name, *C.enc_whole(a, 4, b3), None, a)
        b = a.copy(); h, w = a.shape[:2]; b[h // 2:h // 2 + 5, w // 3:w // 3 + 9] += 3                # a locally edited copy; a is the picture, b the base
        rt(name, *C.enc_diff(a, b, 4, 0), b, a); rt(name, *C.enc_ref(a, b, 4, 0), b, a); rt(name, C.REF_DIFF_XZ, C.xz(C._le(a - b)), b, a)
        tm = C.tile_any(C.changed_px(b, a)); rt(name, C.REF_BLOCK_XZ, C.enc_block_xz(a, b, tm), b, a); rt(name, C.REF_RECT_JXL, C.enc_rect(a, b, 4, tm), b, a)
        cid, pay = C.enc_ref(a, b, 4, b3); rt(name, cid, pay, b, a)
        if cid == C.BANDS and not any(C.BAND.unpack_from(pay, 2 + i * 17)[0] == C.REF_COPY for i in range(struct.unpack_from("<H", pay, 0)[0])): bad.append((name, "no REF_COPY band"))
    return not bad, "%d round trips over 11 pictures, codecs 1 2 3 4 5 6 7 9: %s" % (n, "all identical" if not bad else bad[:5])


# Pillow 13 picks the PNG bit depth of a "P" picture from its palette length (bits= only lowers it): a palette of 7 entries
# comes out as 4-bit. PAL8 has the 7 colours of the tests plus 10 unused entries, so that Pillow writes the 8-bit palette PNG the tests mean.
PAL8 = [(i * 37) & 255 for i in range(21)] + [0] * 30


def forms03():
    """(name, file) for every PROVEN form and the oddities of T03."""
    yy, xx = np.mgrid[0:37, 0:53]; pi = PngImagePlugin.PngInfo(); pi.add_text("Comment", "hello"); pi.add_itxt("Title", "tést"); pi.add_text("Late", "z" * 40, zip=True, )
    pi.add(b"prVt", b"before" + png.MARK + b"x"); pi.add(b"prVt", b"after", after_idat=True); pi.add(b"gAMA", struct.pack(">I", 45455)); pi.add(b"tIME", struct.pack(">HBBBBB", 2026, 10, 8, 1, 2, 3)); pi.add(b"tEXt", b"After\0late text", after_idat=True)
    kw = dict(pnginfo=pi, dpi=(300, 300), exif=b"Exif\0\0II*\0\x08\0\0\0\0\0\0\0\0\0", icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()); A = {}
    A["grey1"] = (((xx * 3 + yy * 5) % 7 < 3), None, 1); A["grey8"] = (((xx * 5 + yy) & 255).astype(np.uint8), "L", 1); A["greyA"] = (np.dstack([(xx * 4) & 255, (yy * 6) & 255]).astype(np.uint8), "LA", 2)
    A["rgb"] = (np.dstack([xx, yy, xx ^ yy]).astype(np.uint8), "RGB", 3); A["rgba"] = (np.dstack([xx, yy, xx ^ yy, (xx * yy) & 255]).astype(np.uint8), "RGBA", 4); out = []
    for k, (a, mode, c) in A.items():
        f = Image.fromarray(a, mode); b = io.BytesIO(); f.save(b, "PNG", **kw); out.append((k, b.getvalue()))
        for nm, sl in (("1x1", (slice(0, 1), slice(0, 1))), ("1x17", (slice(0, 1), slice(0, 17))), ("17x1", (slice(0, 17), slice(0, 1)))):
            b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(a[sl]), mode).save(b, "PNG"); out.append((k + "_" + nm, b.getvalue()))
    p = Image.fromarray(((xx + yy) % 7).astype(np.uint8), "P"); p.putpalette(PAL8); b = io.BytesIO(); p.save(b, "PNG", bits=8, **kw); out.append(("pal8", b.getvalue()))
    big = np.dstack([noise(700 * 600, 5).reshape(700, 600)] * 3 + [noise(700 * 600, 6).reshape(700, 600)]); out.append(("big_rgba_over_1MiB", P(big, "RGBA")))
    out.append(("tail1", out[4][1] + b"Z")); out.append(("tail70000", out[0][1] + noise(70000, 9).tobytes()))
    for k, f in list(out[:21:4]) + [out[-4]]:                 # interlaced versions built by writer 1, accepted only if both libraries read the source from them
        info = png.walk(f); skel, m = png.skeleton(f, info); ih = bytearray(skel[8:33]); ih[20] = 1; ih[21:25] = struct.pack(">I", zlib.crc32(bytes(ih[4:21]))); s = png.load1(f, info["ct"], info["bd"])
        g = png.write1(skel[:8] + bytes(ih) + skel[33:], s); out.append((k + "_interlaced", g))
        assert np.array_equal(png.load1(g, info["ct"], info["bd"]), s) and png.agree(s, png.load2(g), info["ct"], info["bd"], info["plte"]), "interlaced writer rejected by a reader: " + k
    return out


def T03():
    a = fresh("t03"); A = Archive.create(a); A.cfg.set("dedup", "no"); A.save_settings(); bad = []; n = 0        # dedup off: same pixels recur on purpose (tails, interlaced twins)
    for name, f in forms03():
        for how in ("wrap", "whole", "coded"):
            n += 1; p = "%s/%s.png" % (how, name)
            try:
                if how == "coded":                            # the pixel coders for this form, whatever the floor of 11.4 would choose
                    info, sk, m, smp = png.codable(f); cid, pay = C.enc_whole(smp, 7, 0, C.WHOLE_JXL if n % 2 else None); pr = A.publish(1, cid, pay, png.sid(smp), smp, smp.shape, 8, effort=7)
                    assert A.put_png(p, A.settings_for(p)[0], png.sid(smp), pr[0], pr[2], sk, info["cvh"], dict(sz=len(f), sh=sha(f), mt=1, mo=0o644)) is not None; st = A.stat(p)
                else:
                    st = A.write(p, f, on_write=how)
                r = A.read(p); info = png.walk(f); sk = png.skeleton(f, info)[0]
                if st["kind"] != "png": bad.append((p, "stored as a file")); continue
                ok = [png.skeleton(r)[0] == sk, png.same_picture(f, r)[0], len(r) == png.file_len(len(sk), png.raw_len(info["h"], info["w"], info["c"], info["bd"], info["il"])) == st["size"],
                      png.same_picture(f, A.export(p, 6))[0], (st["codec"] == 8) if how == "wrap" else (st["codec"] in (1, 9)) if how == "coded" else True]
                if not all(ok): bad.append((p, ok, st["codec"]))
            except Exception as e:
                bad.append((p, repr(e)[:100]))
    A.close()
    return not bad, "%d writes (wrapped, on_write=whole, and forced through the pixel coders) of %d files over the 6 proven forms, interlaced, chunks before and after, marker bytes in a chunk, bytes after IEND: %s" % (n, n // 3, "all identical, lengths by formula" if not bad else bad[:6])


def T04():
    root = FV + "/t04"; shutil.rmtree(root, ignore_errors=True); a = fresh("t04"); yy, xx = np.mgrid[0:20, 0:24]; rgb = np.dstack([xx * 9, yy * 11, xx + yy]).astype(np.uint8); good = P(rgb, "RGB"); F = {}
    F["rgb16.png"] = mkpng(24, 20, 16, 2, b"".join(b"\0" + (rgb[y].astype(">u2") * 257).tobytes() for y in range(20))); F["grey2.png"] = mkpng(24, 20, 2, 0, b"".join(b"\0" + bytes([(y * 37 + i) & 255 for i in range(6)]) for y in range(20)))
    p = Image.fromarray(((xx + yy) % 7).astype(np.uint8), "P"); p.putpalette([(i * 37) & 255 for i in range(21)]); b = io.BytesIO(); p.save(b, "PNG", bits=4); F["pal4.png"] = b.getvalue()
    F["rgb_trns.png"] = P(rgb, "RGB", transparency=(0, 0, 0)); p8 = p.copy(); p8.putpalette(PAL8); b = io.BytesIO(); p8.save(b, "PNG", bits=8, transparency=0); F["pal_trns.png"] = b.getvalue()
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG", save_all=True, append_images=[Image.fromarray(rgb[::-1].copy())]); F["animated.png"] = b.getvalue()
    pi = PngImagePlugin.PngInfo(); pi.add_text("k", "v"); g = P(rgb, "RGB", pnginfo=pi); i = g.index(b"tEXt"); F["bad_crc.png"] = g[:i + 8] + bytes([g[i + 8] ^ 1]) + g[i + 9:]
    i = good.index(b"IDAT"); bz = bytearray(good); bz[i + 10] ^= 0x55; bz[i + 4 + struct.unpack(">I", good[i - 4:i])[0]:i + 8 + struct.unpack(">I", good[i - 4:i])[0]] = struct.pack(">I", zlib.crc32(bytes(bz[i:i + 4 + struct.unpack(">I", good[i - 4:i])[0]])))
    F["bad_idat.png"] = bytes(bz); F["cut.png"] = good[:-12]; F["text.png"] = b"this is text, not a picture\n"; F["jpeg.png"] = cv2.imencode(".jpg", rgb)[1].tobytes()
    for k, v in F.items(): put(root, k, v)
    rc, R = J("-a", a, "-o", "other=keep", "pack", root, "--root", root); A = Archive(a); why = dict(R["png_as_bytes"]); bad = []
    for k, v in F.items():
        if k not in A.names or A.names[k]["k"] != "file" or A.read(k) != v: bad.append(k)
        elif k not in ("text.png", "jpeg.png") and k not in why: bad.append(k + ": no reason listed")
    return rc == 0 and not bad and len(A.names) == 11, "11 files that must not be pixel-coded: %s; reasons: %s" % ("all stored as files and returned byte-identical" if not bad else bad, "; ".join("%s: %s" % kv for kv in sorted(why.items())))


def T05():
    root = tree05(); a, rc, R = pack05("t05"); A = Archive(a); ok, V = against(a, root); rcv, _ = J("-a", a, "verify"); d = depths(a); notes = []
    g = fresh("t05get"); rcg, G = J("-a", a, "get", "", "--to", g); cmpbad = [p for p in A.names if J("cmp", os.path.join(root, p), os.path.join(g, p))[0] != 0]; shutil.rmtree(g, ignore_errors=True)
    stat_ok = all(A.stat(p)["size"] == len(A.read(p)) and sha(A.read(p)) == A.names[p].get("rh", A.names[p]["o"]) for p in A.names)
    same = [A.names[p] for p in ("set a/d1_0.png", "c/copy.png", "c/copy_text.png")]; share = len({(x["o"], x["r"]) for x in same}) == 1 and len({x["m"] for x in same}) == 2
    skipped = sorted(p for p, _ in R["skipped"]); seta = sum(A.stat(p)["stored_bytes"] for p in A.names if p.startswith("set a/"))
    b, rc0, R0 = pack05("t05c0", "-o", "chain=0"); B = Archive(b); seta0 = sum(B.stat(p)["stored_bytes"] for p in B.names if p.startswith("set a/"))
    banded = A.reps[A._okey(A.names["big/banded.png"])]["rec"]["c"] == 6
    crit = dict(pack_exit0=rc == 0, verify_full=rcv == 0, against=ok, get_cmp=not cmpbad and rcg == 0, stat_len_rh=stat_ok, depth1_and_no_more=max(d.values()) == 1, three_names_one_object_two_skeletons=share,
                text_file_skipped="o/notes.txt" in skipped, set_a_under_60pct=seta < 0.6 * seta0, banded_picture=banded)
    return all(crit.values()), "%d names, %s; set a %d bytes against %d at chain 0 (%.0f %%); forms %s" % (len(A.names), crit if not all(crit.values()) else "all 10 criteria hold", seta, seta0, 100 * seta / seta0, Archive(a).stats()["by_form"])


def tree06():
    """The T06 chain set in the fake vault: picture k = picture k - 1 plus one noise patch."""
    root = FV + "/t06"; shutil.rmtree(root, ignore_errors=True); a = draw(9, 160, 208)
    for k in range(12):
        a = a.copy(); y, x = 8 + 12 * k, 4 + 16 * k; a[y:y + 10, x:x + 14, :3] = noise(420, 300 + k).reshape(10, 14, 3); put(root, "s/p%02d.png" % k, P(a, "RGBA"))
    return root


def T06():
    root = tree06(); res = {}
    for ch in (0, 1, 3, "unlimited"):
        arc = fresh("t06_%s" % ch); rc, R = J("-a", arc, "--cache", TD + "/cache06", "-o", "chain=%s" % ch, "pack", root, "--root", root); ok, V = against(arc, root); res[ch] = (rc == 0 and ok, max(depths(arc).values()), objbytes(arc))
    crit = all(r[0] for r in res.values()) and res[0][1] == 0 and res[1][1] <= 1 and res[3][1] <= 3 and res[0][2] > res[1][2] > res["unlimited"][2] and res[3][2] <= res[1][2]
    return crit, "chain 0 / 1 / 3 / unlimited: deepest %s, bytes %s, all four identical against the source: %s" % ([res[k][1] for k in res], [res[k][2] for k in res], all(r[0] for r in res.values()))


def xlinks(a):
    """Own fold of the archive: files whose base is pinned only by names of another folder."""
    A = Archive(a); pins = A._pins(); n = 0
    for p, put_ in A.names.items():
        if put_["k"] != "png": continue
        for b in A.chain(A._okey(put_))[1:]:
            n += all(os.path.dirname(q) != os.path.dirname(p) for q in pins.get(b, ["\0/x"]))
    return n


def T07():
    root = tree05(); a, rc1, _ = pack05("t07no", "-o", "cross_folder=no"); b, rc2, _ = pack05("t07yes"); ok1, _ = against(a, root); ok2, _ = against(b, root); x1, x2 = xlinks(a), xlinks(b)
    return rc1 == rc2 == 0 and ok1 and ok2 and x1 == 0 and x2 >= 1 and objbytes(b) < objbytes(a), "cross_folder no: %d links across folders, %d bytes; yes: %d links, %d bytes; both identical against the source: %s" % (x1, objbytes(a), x2, objbytes(b), ok1 and ok2)


def T08():
    root = tree05(); a = fresh("t08"); J("-a", a, "init"); J("-a", a, "set", "dedup=no", "--for", "c/copy.png"); os.remove(root + "/.done")
    try:
        rc, R = J("-a", a, "--cache", TD + "/cache05", "-o", "band_mp=0.05", "pack", root, "--root", root)
    finally:
        open(root + "/.done", "w").close()
    A = Archive(a); pc = A.names["c/copy.png"]; o1 = A.names["set a/d1_0.png"]; e = A.reps[(1, pc["o"], pc["r"])]; pins = A._pins(); files = [f for f in objfiles(a) if os.path.basename(f).startswith(pc["o"])]
    ok = rc == 0 and e["rec"]["f"] & 1 == 1 and pc["o"] == o1["o"] and pc["r"] != o1["r"] and len(files) == 2 and pins[(1, pc["o"], pc["r"])] == ["c/copy.png"] and A.read("c/copy.png") == open(root + "/c/copy.png", "rb").read() != b"" or False
    same = png.same_picture(A.read("c/copy.png"), A.read("set a/d1_0.png"))[0]; ok2, _ = against(a, root)
    return rc == 0 and e["rec"]["f"] & 1 == 1 and pc["o"] == o1["o"] and pc["r"] != o1["r"] and len(files) == 2 and pins[(1, pc["o"], pc["r"])] == ["c/copy.png"] and same and ok2, \
        "dedup=no on c/copy.png: private flag %d, %d files of the same id, pinned only by %s, both read identical: %s" % (e["rec"]["f"], len(files), pins[(1, pc["o"], pc["r"])], same)


def T09():
    root = tree05(); out = {}; ok = True
    a, rc, _ = pack05("t09mg", "-o", "min_gain=100"); ok &= rc == 0 and max(depths(a).values()) == 0; out["min_gain=100 deepest"] = max(depths(a).values())
    sz = {}
    for e in (1, 7):
        a, rc, _ = pack05("t09e%d" % e, "-o", "effort=%d" % e); A = Archive(a); effs = {x["rec"]["e"] for x in A.reps.values() if x["rec"]["e"]}; hd = all(obj.parse(open(f, "rb").read(160))["effort"] in (0, e) for f in objfiles(a))
        ok &= rc == 0 and effs == {e} and hd; sz[e] = objbytes(a)
    ok &= sz[7] <= sz[1]; out["bytes effort 1 / 7"] = (sz[1], sz[7])
    for s in ("fast", "normal", "exhaustive"):
        a, rc, _ = pack05("t09s_" + s, "-o", "search=" + s); g, _ = against(a, root); ok &= rc == 0 and g; out["search " + s] = objbytes(a)
    a, rc, _ = pack05("t09jk", "-o", "jpeg=keep"); A = Archive(a); jk = {A.stat(p)["codec"] for p in A.names if A.names[p]["ty"] == "jpeg"}; B = Archive(TD + "/t09s_normal"); jx = {B.stat(p)["codec"] for p in B.names if B.names[p]["ty"] == "jpeg"}
    same = all(B.read(p) == open(os.path.join(root, p), "rb").read() for p in B.names if B.names[p]["ty"] == "jpeg"); ok &= jk <= {16, 17} and jx == {18} and same; out["jpeg keep / jxl codecs"] = (sorted(jk), sorted(jx))
    return bool(ok), str(out)


def T10():
    root = tree05(); a = fresh("t10"); J("-a", a, "init"); toml = open(a + "/imgarc.toml").read() + '\n[[rule]]\nmatch = "set a/**"\nchain = 0\n\n[[rule]]\nmatch = "**/*.jpg"\njpeg = "keep"\n\n[[rule]]\nmatch = "set */d1_?.png"\neffort = 3\n\n[[rule]]\nmatch = "*.png"\neffort = 2\n'
    open(a + "/imgarc.toml", "w").write(toml); c = {p: J("-a", a, "config", p)[1] for p in ("set a/d1_0.png", "j/one.jpg", "set b/x_0.png", "a b #1.png")}
    cfg = c["set a/d1_0.png"]["values"]["chain"] == 0 and "line" in c["set a/d1_0.png"]["sources"]["chain"] and c["j/one.jpg"]["values"]["jpeg"] == "keep" and c["set b/x_0.png"]["values"]["chain"] == 1 and c["set a/d1_0.png"]["values"]["effort"] == 3 \
        and c["set b/x_0.png"]["values"]["effort"] == 7 and c["a b #1.png"]["values"]["effort"] == 2                         # '*' does not cross '/', '**' does, the later rule wins
    os.remove(root + "/.done")
    try:
        rc, R = J("-a", a, "--cache", TD + "/cache05", "-o", "band_mp=0.05", "pack", root, "--root", root)
    finally:
        open(root + "/.done", "w").close()
    A = Archive(a); d = depths(a); noref = all(v == 0 for p, v in d.items() if p.startswith("set a/")); jpg = {p: A.stat(p)["codec"] for p in A.names if A.names[p]["ty"] == "jpeg"}; ok, _ = against(a, root)
    open(a + "/imgarc.toml", "w").write(toml + "\n[[rule]]\nmatch = \"x\"\nchian = 3\n"); rcu, U = J("-a", a, "config", "x"); open(a + "/imgarc.toml", "w").write(toml)
    return cfg and rc == 0 and noref and jpg["j/one.jpg"] in (16, 17) and jpg["j/really_jpeg.png"] == 18 and max(d.values()) == 1 and ok and rcu == 2, \
        "config shows value and line for 4 paths: %s; no reference inside set a: %s; .jpg kept, JPEG named .png as JPEG XL: %s; unknown key refused (exit %d: %s)" % (cfg, noref, jpg, rcu, str(U)[:90])


def T11():
    root = tree05(); a, rc, _ = pack05("t11"); A = Archive(a); dep = A.dependants(); pins = A._pins(); base = next(k for k in dep if len(pins.get(k, ())) == 1 and len(dep[k]) >= 2); bp = pins[base][0]
    rc1, R1 = J("-a", a, "rm", bp); rcv, V = J("-a", a, "verify"); S = Archive(a).stats(); hid = len(S["hidden"]) >= 1 and R1[0]["hidden"] >= 1
    leaf = next(p for p in sorted(Archive(a).names) if p.startswith("set a/") and Archive(a).stat(p)["depth"] == 1); A = Archive(a); lk = A._okey(A.names[leaf]); lf = A._file(lk[1], lk[2])
    J("-a", a, "rm", leaf); rcg0, G0 = J("-a", a, "gc"); still = os.path.exists(lf) and G0["condemned"] >= 1 and G0["deleted"] == 0
    rcg, G = J("-a", a, "gc", "--grace", "0"); gone = not os.path.exists(lf); rcv2, V2 = J("-a", a, "verify")
    A = Archive(a); nrec = lambda: sum(1 for _ in open(os.path.join(a, "journal", os.listdir(a + "/journal")[0]))); before = (objfiles(a), [os.path.getmtime(f) for f in objfiles(a)]); n0 = nrec(); mf = sorted(p for p in A.names if p.startswith("set a/"))[0]; md = sorted(p for p in A.names if p.startswith("set b/"))[0]; rh = A.names[mf]["rh"]; rhf = A.names[md]["rh"]
    J("-a", a, "mv", mf, "set a/renamed é.png"); n1 = nrec(); J("-a", a, "mv", "set b", "フォルダ/b"); n2 = nrec(); A = Archive(a)
    mv = sha(A.read("set a/renamed é.png")) == rh and sha(A.read("フォルダ/b/" + md[6:])) == rhf and n1 == n0 + 1 and n2 == n1 + 1 and before == (objfiles(a), [os.path.getmtime(f) for f in objfiles(a)])
    try:
        A.read(mf); nf = False
    except NotFound:
        nf = True
    two_ = sorted(p for p in A.names if p.startswith("set a/d"))[:2]; rcf, _ = J("-a", a, "mv", two_[0], two_[1]); os.environ["IMGARC_MACHINE"] = "0123456789ab"
    try:
        B = Archive(a, write=True); B.delete("a b #1.png"); B.close(); n = len(objfiles(a)); rc2, G2 = J("-a", a, "gc", "--grace", "0")
    finally:
        del os.environ["IMGARC_MACHINE"]
    two = rc2 == 2 and n == len(objfiles(a))
    crit = dict(rm_base_dependants_verify=rc1 == 0 and rcv == 0, hidden_base_listed=hid, default_grace_condemns_only=still, grace0_deletes_leaf=gone and rcv2 == 0, mv_file_and_folder=mv, old_path_notfound=nf, mv_onto_existing_refused=rcf == 2, gc_refused_with_second_journal=two)
    return all(crit.values()), str(crit) if not all(crit.values()) else "all 8 criteria hold: rm of a base keeps %d hidden base(s), gc deleted %d file(s), mv = one record each, gc exit 2 with a second journal" % (len(S["hidden"]), G["deleted"])


def T12():
    root = tree05(); src6 = tree06(); a = fresh("t12"); rc, _ = J("-a", a, "--cache", TD + "/cache06", "-o", "chain=4", "pack", src6, "--root", src6); J("-a", a, "set", "chain=4"); d0 = max(depths(a).values()); rhs = {p: v["rh"] for p, v in Archive(a).names.items()}
    J("-a", a, "set", "chain=1"); S = Archive(a).stats(); rcr, R = J("-a", a, "--cache", TD + "/cache06", "repack", "--only-required"); d1 = max(depths(a).values()); ok, _ = against(a, src6); same = rhs == {p: v["rh"] for p, v in Archive(a).names.items()}
    rcg, G = J("-a", a, "gc", "--grace", "0"); rcv, _ = J("-a", a, "verify"); c1 = dict(packed_deeper_than_1=d0 > 1, stats_reports_not_allowed=len(S["drift_required"]) >= 1, repack_depth1=rcr == 0 and d1 == 1, against=ok, rh_unchanged=same, gc_verify=rcg == 0 and rcv == 0 and G["deleted"] >= 1)
    b, rcb, _ = pack05("t12e", "-o", "effort=1", cache=False); J("-a", b, "set", "effort=1"); b0 = objbytes(b); J("-a", b, "set", "effort=7"); rct, Rt = J("-a", b, "--time-cap", "0.25", "-o", "band_mp=0.05", "repack"); rcv1, _ = J("-a", b, "verify")
    n = 0
    while n < 40:
        rc2, R2 = J("-a", b, "--time-cap", "100", "-o", "band_mp=0.05", "repack"); n += 1
        if rc2 != 3: break
    J("-a", b, "gc", "--grace", "0"); B = Archive(b); effs = {e["rec"]["e"] for k, e in B.reps.items() if e["st"] == "present" and e["rec"]["e"]}; okb, _ = against(b, root)
    c2 = dict(time_cap_stops_cleanly=rct in (0, 3) and rcv1 == 0, second_run_completes=rc2 == 0, all_jxl_effort7=effs == {7}, not_larger=objbytes(b) <= b0, against=okb)
    c = fresh("t12w"); W = Archive.create(c); fs = [P(edit(draw(11), k), "RGBA") for k in range(5)]
    for k, f in enumerate(fs): W.write("w/p%d.png" % k, f)
    wait0 = W.stats()["waiting"]; cod0 = {W.stat(p)["codec"] for p in W.names}; rh0 = {p: v["rh"] for p, v in W.names.items()}; W.close(); rcw, Rw = J("-a", c, "repack"); W = Archive(c)
    c3 = dict(five_wrapped_waiting=wait0 == 5 and cod0 == {8}, none_waiting_after=rcw == 0 and W.stats()["waiting"] == 0, rh_unchanged=rh0 == {p: v["rh"] for p, v in W.names.items()}, reads=all(png.same_picture(fs[k], W.read("w/p%d.png" % k))[0] for k in range(5)), now_references=max(depths(c).values()) >= 1)
    allc = {**{"A " + k: v for k, v in c1.items()}, **{"B " + k: v for k, v in c2.items()}, **{"C " + k: v for k, v in c3.items()}}
    return all(allc.values()), ("all %d criteria hold" % len(allc) if all(allc.values()) else str({k: v for k, v in allc.items() if not v})) + "; chain 4 -> 1: deepest %d -> %d; effort 1 -> 7: %d -> %d bytes; time-capped repack exit %d, then %d more run(s)" % (d0, d1, b0, objbytes(b), rct, n)


def T13():
    src, rc, _ = pack05("t13src"); a = fresh("t13"); shutil.copytree(src, a); A = Archive(a); names = dict(A.names); chains = {p: set(A.chain(A._okey(v)) + ([(2, v["m"], v["mr"])] if v["k"] == "png" else [])) for p, v in names.items()}
    files = {(k, o, r): A._file(o, r) for (k, o, r), e in A.reps.items() if e["st"] == "present"}; kinds = {}
    for key in files: kinds.setdefault((key[0], A.reps[key]["rec"]["d"] > 0, A.reps[key]["rec"]["c"]), []).append(key)
    groups = [sorted(v) for _, v in sorted(kinds.items())]; wrong = other = unflagged = n = 0; stages = {}

    def probe(key, quick=True):
        nonlocal wrong, other, unflagged
        B = Archive(a); hit = [p for p in names if key in chains[p]][:3]
        for p in hit + sorted(names)[:1]:
            try:
                if sha(B.read(p)) != names[p].get("rh", names[p]["o"]): wrong += 1
            except (Missing, Damaged) as e:
                stages[getattr(e, "stage", "missing")] = stages.get(getattr(e, "stage", "missing"), 0) + 1
            except Exception as e:
                other += 1
        if quick and "%s.%s" % key[1:] not in Archive(a).verify("quick")["damaged"]: unflagged += 1
    for i in range(200):
        g = groups[i % len(groups)]; key = g[(i // len(groups)) % len(g)]; f = files[key]; good = open(f, "rb").read(); pos = (i * 7919) % 160 if i % 3 == 0 else 160 + (i * 104729) % max(1, len(good) - 160)
        if pos >= len(good): pos = len(good) - 1
        bad = bytearray(good); bad[pos] ^= 1 << (i % 8); open(f, "wb").write(bad); probe(key); open(f, "wb").write(good); n += 1
    key = groups[0][0]; f = files[key]; good = open(f, "rb").read()
    for label, data in (("truncated", good[:len(good) // 2]), ("appended", good + b"\x01")):
        open(f, "wb").write(data); probe(key); open(f, "wb").write(good)
    dep = A.dependants(); base = next(k for k in dep if dep[k]); fb = files[base]; os.rename(fb, fb + ".away"); probe(base); os.rename(fb + ".away", fb)
    k2 = groups[-1][0]; f2 = files[k2]; g2 = open(f2, "rb").read(); open(f, "wb").write(g2); open(f2, "wb").write(good); probe(key); probe(k2); open(f, "wb").write(good); open(f2, "wb").write(g2)
    clean = Archive(a).verify("full")["ok"]; jf = os.path.join(a, "journal", os.listdir(a + "/journal")[0]); jd = bytearray(open(jf, "rb").read()); jd[len(jd) // 3] ^= 0x20; open(jf, "wb").write(jd)
    try:
        W = Archive(a, write=True); W.delete(sorted(names)[0]); jw = "a write was accepted"
    except Refused:
        jw = "refused"
    except Exception as e:
        jw = repr(e)
    try:
        for p in sorted(names)[:5]:
            if sha(Archive(a).read(p)) != names[p].get("rh", names[p]["o"]): wrong += 1
    except ImgArcError:
        pass
    ok = wrong == 0 and other == 0 and unflagged == 0 and clean and jw == "refused"
    return ok, "%d single-bit flips over %d kinds of object file, truncation, append, a deleted base, two files swapped: %d reads returned wrong bytes, %d untyped exceptions, %d damages not flagged by verify --quick; stages seen %s; archive verifies again after restoring: %s; with a damaged journal line a write is %s" % (n, len(groups), wrong, other, unflagged, stages, clean, jw)


def T14():
    root = tree05(); a, g = fresh("t14", "t14get"); calls = []; ro = []; before = sorted((os.path.join(d, f), os.path.getsize(os.path.join(d, f)), os.stat(os.path.join(d, f)).st_mtime_ns) for d, _, fs in os.walk(FV) for f in fs)
    import builtins
    orig = {(m, n): getattr(m, n) for m, n in [(builtins, "open"), (os, "open"), (os, "replace"), (os, "rename"), (os, "unlink"), (os, "remove"), (os, "mkdir"), (os, "makedirs"), (os, "truncate"), (os, "utime"), (os, "rmdir"), (shutil, "rmtree"), (shutil, "copyfile"), (shutil, "move"), (shutil, "copy")]}

    def wrap(m, n):
        f = orig[(m, n)]

        def w(*x, **k):
            p = os.fsdecode(x[0]) if isinstance(x[0], (str, bytes, os.PathLike)) else None
            if p is not None:
                wr = True
                if n == "open" and m is builtins: wr = any(ch in (x[1] if len(x) > 1 else k.get("mode", "r")) for ch in "wax+")
                if n == "open" and m is os:
                    wr = bool(x[1] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
                    if os.path.realpath(p).startswith(FV): ro.append(x[1])
                if wr: calls.append((n, os.path.realpath(p)))
                if n in ("replace", "rename"): calls.append((n, os.path.realpath(os.fsdecode(x[1]))))
            return f(*x, **k)
        return w
    for (m, n) in orig: setattr(m, n, wrap(m, n))
    try:
        os.remove(root + "/.done"); calls.clear()
        r = [J("-a", a, "init")[0], J("-a", a, "-o", "band_mp=0.05", "-o", "chain=3", "pack", root, "--root", root)[0], J("-a", a, "set", "chain=1")[0], J("-a", a, "repack")[0], J("-a", a, "rm", "set b", "-r")[0], J("-a", a, "mv", "c", "cc")[0],
             J("-a", a, "gc", "--grace", "0", "--cache")[0], J("-a", a, "get", "set a", "--to", g)[0]]
        ref = [J("-a", os.path.expanduser("~/Sync/imgarc-refused-test"), "init")[0], J("-a", FV + "/arc-in-vault", "init")[0], J("-a", root + "/inside", "pack", root, "--root", root)[0], J("-a", TD, "pack", root, "--root", root)[0],
               J("-a", a, "get", "set a", "--to", os.path.expanduser("~/Sync/imgarc-refused-get"))[0], J("-a", a, "get", "set a", "--to", FV + "/got")[0]]
    finally:
        for (m, n), f in orig.items(): setattr(m, n, f)
        open(root + "/.done", "w").close()
    out = [c for c in calls if not (c[1] == a or c[1].startswith(a + "/") or c[1] == g or c[1].startswith(g + "/")) and c[1] != root + "/.done"]
    made = [p for p in (os.path.expanduser("~/Sync/imgarc-refused-test"), FV + "/arc-in-vault", root + "/inside", os.path.expanduser("~/Sync/imgarc-refused-get"), FV + "/got", TD + "/FORMAT") if os.path.exists(p)]
    after = sorted((os.path.join(d, f), os.path.getsize(os.path.join(d, f)), os.stat(os.path.join(d, f)).st_mtime_ns) for d, _, fs in os.walk(FV) for f in fs)
    ok = r == [0] * 8 and ref == [2] * 6 and not out and not made and all(f & 3 == os.O_RDONLY for f in ro) and len(ro) > 20 and [x for x in before if not x[0].endswith(".done")] == [x for x in after if not x[0].endswith(".done")]
    return ok, "init, pack, set, repack, rm, mv, gc, get: exits %s; %d write-type calls, %d outside the archive and the get target %s; %d source opens, all O_RDONLY; fake vault listing unchanged; 6 forbidden targets: exits %s, created %s" % (r, len(calls), len(out), out[:3], len(ro), ref, made)


def T15():
    root = tree05(); a = fresh("t15full"); os.remove(root + "/.done"); n0 = fence._ops
    try:
        J("-a", a, "-o", "band_mp=0.05", "pack", root, "--root", root); total = fence._ops - n0; res = []
        for i in range(10):
            k = max(3, int(total * (0.03, 0.2, 0.45, 0.62, 0.7, 0.76, 0.82, 0.88, 0.93, 0.98)[i])); b = fresh("t15_%d" % i); env = dict(os.environ, IMGARC_TEST="1", IMGARC_CRASH_AT=str(k))
            r = subprocess.run(PY + [os.path.join(HERE, "imgarc.py"), "-a", b, "-o", "band_mp=0.05", "pack", root, "--root", root], env=env, capture_output=True)
            if not os.path.exists(b + "/FORMAT"):
                res.append((k, r.returncode, "died before the archive existed", True)); shutil.rmtree(b, ignore_errors=True); continue
            v = Archive(b).verify("full"); W = Archive(b, write=True); tmp = [f for d, _, fs in os.walk(b + "/tmp") for f in fs]; W.close(); present = len(Archive(b).names)
            rc2, R2 = J("-a", b, "-o", "band_mp=0.05", "pack", root, "--root", root); ok, V = against(b, root)
            res.append((k, r.returncode, present, v["ok"] and not tmp and rc2 == 0 and ok and V["names"] == len(Archive(a).names))); shutil.rmtree(b, ignore_errors=True)
    finally:
        open(root + "/.done", "w").close()
    return all(x[3] for x in res) and all(x[1] == 9 for x in res), "a full pack makes %d fence operations; killed at %s (exit codes %s); names present after the kill %s; after each: verify --full ok, tmp/ empty, re-run completes, all identical: %s" % (
        total, [x[0] for x in res], sorted({x[1] for x in res}), [x[2] for x in res], [x[3] for x in res])


def T16():
    a = TD + "/t07yes"
    if not os.path.exists(a + "/FORMAT"): pack05("t07yes")
    A = Archive(a); want = {p: v.get("rh", v["o"]) for p, v in A.names.items()}; res = {}
    code = "import sys, json, hashlib; sys.dont_write_bytecode = True; sys.path.insert(0, %r); from nvc.imgarc import Archive; A = Archive(%r); print(json.dumps({p: hashlib.sha256(A.read(p)).hexdigest() for p in A.names}))" % (os.path.dirname(HERE), a)
    for th in ("1", "4"):
        r = subprocess.run(PY + ["-c", code], env=dict(os.environ, IMGARC_DJXL_THREADS=th), capture_output=True, text=True); res[th] = r.returncode == 0 and json.loads(r.stdout.strip().split("\n")[-1]) == want
    o = TD + "/t16_check.json"; r = subprocess.run(PY + [os.path.join(HERE, "imgarc_check.py"), a, "--out", o], capture_output=True, text=True); chk = json.load(open(o))["names"] == want if os.path.exists(o) else False
    rcv, V = J("-a", a, "verify", "--independent")
    return all(res.values()) and r.returncode == 0 and chk and rcv == 0, "%d names: fresh process with 1 djxl thread %s, with 4 threads %s; imgarc_check.py exit %d, same hashes %s; verify --independent exit %d. %s" % (len(want), res["1"], res["4"], r.returncode, chk, rcv, r.stdout.strip().split("\n")[0])


def T17():
    r1, R1 = J("selftest"); r2, R2 = J("selftest", "--writer"); k = next(iter(kat.STREAMS)); good = kat.STREAMS[k]; import base64
    raw = bytearray(base64.b64decode(good)); raw[len(raw) // 2] ^= 0x10; kat.STREAMS[k] = base64.b64encode(bytes(raw)).decode()
    try:
        r3, R3 = J("selftest")
    finally:
        kat.STREAMS[k] = good
    r4, _ = J("selftest")
    return r1 == 0 and r2 == 0 and r3 == 1 and r4 == 0, "selftest exit %d (%d embedded cjxl 0.12.0 streams), --writer exit %d (11 pictures x efforts 1 4 7), with one embedded stream corrupted exit %d (%s)" % (r1, len(kat.STREAMS), r2, r3, str(R3["reader"]["failures"])[:80])


def T18():
    a = fresh("t18"); A = Archive.create(a); f = forms03()[4][1]; st = A.write("d/x.png", f, mtime_ns=123456789, mode=0o600); full = A.read("d/x.png"); m = png.marker(png.skeleton(f)[0]); n = len(full); bad = []
    for off, ln in [(0, 8), (0, m), (5, m - 5), (m - 3, 3), (m - 3, 10), (m, 12), (m + 1, 100), (0, n), (0, None), (n - 5, 5), (n - 5, 50), (n, 10), (n + 7, 3), (10, 0), (33, 1), (m - 1, 2), (100, n), (n // 2, n // 2), (1, 1), (n - 1, 1)]:
        for B in (A, Archive(a)):
            if B.read("d/x.png", off, ln) != full[off:(n if ln is None else off + ln)]: bad.append((off, ln))
    fo = A.open("d/x.png"); fo.seek(m - 4); ok = fo.read(16) == full[m - 4:m + 12] and fo.tell() == m + 12 and fo.size == n and st["size"] == n == A.stat("d/x.png")["size"] and st["mtime_ns"] == 123456789 and st["mode"] == 0o600
    g = P(draw(3), "RGBA"); A.write("d/x.png", g); ok = ok and png.same_picture(g, A.read("d/x.png"))[0]; A.write("d/y.bin", b"abc" * 99); A.write("d/sub/z.png", f, on_write="search")
    ok = ok and A.listdir("") == [("d", True)] and A.listdir("d") == [("sub", True), ("x.png", False), ("y.bin", False)] and A.exists("d/y.bin") and A.read("d/y.bin", 3, 4) == b"abca"
    A.rename("d/y.bin", "d/y2.bin"); A.rename("d/sub", "e/s"); ok = ok and A.walk() == ["d/x.png", "d/y2.bin", "e/s/z.png"] and png.same_picture(f, A.read("e/s/z.png"))[0]; A.delete("d/y2.bin"); errs = []
    for fn, exc in ((lambda: A.read("d/y2.bin"), NotFound), (lambda: A.stat("nope"), NotFound), (lambda: A.listdir("nope"), NotFound), (lambda: A.rename("nope", "x"), NotFound), (lambda: A.delete("nope"), NotFound), (lambda: A.rename("d/x.png", "e/s/z.png"), Refused),
                    (lambda: A.delete("e"), Refused)) + tuple((lambda q=q: A.write(q, b"x"), Refused) for q in ("", "/a", "a/../b", "a//b", "a\0b", "a/./b", "a/")):
        try:
            fn(); errs.append("no error")
        except exc:
            pass
        except Exception as e:
            errs.append(repr(e))
    sf = A.settings_for("d/x.png"); ok = ok and sf[0]["chain"] == 1 and "default" in sf[1]["chain"]; A.close()
    return ok and not bad and not errs, "write / stat / 20 ranges x 2 archive objects (inside the skeleton prefix, across the image-data boundary, at and beyond the end) / overwrite / delete / rename of file and folder / listdir / settings_for: %s; ranges wrong %s; 14 error cases %s" % (ok, bad, errs or "as specified")


def T19():
    root = tree05(); a = fresh("t19"); os.remove(root + "/.done")
    try:
        rc, E = J("-a", a, "-o", "band_mp=0.05", "explain", root, "--root", root); A = Archive(a); pub = len(A.names) + len(objfiles(a)) + sum(1 for e in A.reps); est = E["current"]["bytes"]
        rcp, R = J("-a", a, "-o", "band_mp=0.05", "pack", root, "--root", root); real = objbytes(a); rcx, X = J("-a", a + "x", "--cache", a + "/cache", "-o", "band_mp=0.05", "explain", root, "--root", root, "--exact"); rows = {r["value"]: r["bytes"] for r in X["variants"]["chain"]}; got = {}
        for ch in ("0", "1", "unlimited"):
            b = fresh("t19_" + ch); J("-a", b, "--cache", a + "/cache", "-o", "band_mp=0.05", "-o", "chain=" + ch, "pack", root, "--root", root); got[ch] = objbytes(b)
    finally:
        open(root + "/.done", "w").close()
    d1 = abs(est - real) / real; dx = {ch: abs(rows[ch] - got[ch]) / got[ch] for ch in got}
    return rc == 0 and pub == 0 and d1 <= 0.01 and all(v <= 0.01 for v in dx.values()), "explain published %d names / objects; its total %d against %d written by the following pack (%.2f %% off); --exact rows chain 0 / 1 / unlimited %s against real archives %s (%s %% off)" % (
        pub, est, real, 100 * d1, [rows[c] for c in got], [got[c] for c in got], ["%.2f" % (100 * v) for v in dx.values()])


def Tgate():
    """Extra: the decode-and-compare gate. A coder that produces a stream for OTHER pixels must never get a name."""
    a = fresh("tgate"); A = Archive.create(a); A.selftest(True); im = draw(12); f = P(im, "RGBA"); real = C.cjxl; C.cjxl = lambda x, e: real(np.ascontiguousarray(x[::-1]), e)     # the writer self-test passes first: the gate is what is tested here
    try:
        st = A.write("g/bad_coder.png", f, on_write="whole"); notes = len(A.notes)
    finally:
        C.cjxl = real
    ok = st["codec"] not in (1, 2, 3) and png.same_picture(f, A.read("g/bad_coder.png"))[0] and notes >= 1; A.close(); v = Archive(a).verify("full")["ok"]
    return ok and v, "with cjxl replaced by a coder of flipped pictures: the JPEG XL stream was rejected by the gate (%d notes), the picture was stored as %r and reads back identical; verify %s" % (notes, st["form"], v)


# ================================================================ tests added with the fixes of the three reviews (F01-F22): each fails on the build that was reviewed
def X(*argv):
    """One command in this process, text output -> (exit code, what it printed)."""
    b = io.StringIO()
    with contextlib.redirect_stdout(b), contextlib.redirect_stderr(io.StringIO()):
        try:
            rc = cli.main([str(x) for x in argv])
        except SystemExit as e:
            rc = e.code
    return rc, b.getvalue()


def snap(root, skip=()):
    return {os.path.relpath(os.path.join(d, f), root): (os.path.getsize(os.path.join(d, f)), sha(open(os.path.join(d, f), "rb").read())) for d, _, fs in os.walk(root) for f in fs
            if not any(os.path.relpath(d, root).split(os.sep)[0] == s for s in skip)}


def needed(a):
    A = Archive(a)
    return sum(os.path.getsize(A._file(k[1], k[2])) for k in A._needed())


def clean(src):
    for d, ds, fs in os.walk(src):
        for x in ds + fs:
            if not os.path.islink(os.path.join(d, x)): os.chmod(os.path.join(d, x), 0o755)
    shutil.rmtree(src, ignore_errors=True)
    return src


def grad(seed, n=0):
    """A 256 x 256 gradient picture with n noise patches (the kind whose effort-1 JPEG XL is larger than its PNG)."""
    y, x = np.mgrid[0:256, 0:256]; a = np.zeros((256, 256, 4), np.uint8); a[..., 0] = (x + seed * 37) % 256; a[..., 1] = (y * 2 + seed * 11) % 256; a[..., 2] = ((x + y) // 2 + seed * 5) % 256; a[..., 3] = 255
    for k in range(n): a[16 + 32 * k:64 + 32 * k, 16 + 32 * k:64 + 32 * k, :3] = noise(48 * 48 * 3, 900 + seed * 10 + k).reshape(48, 48, 3)
    return a


def crit_line(c, more=""):
    return all(c.values()), ("all %d criteria hold" % len(c) if all(c.values()) else "NOT: %s" % sorted(k for k, v in c.items() if not v)) + (" - " + more if more else "")


def F01():
    """-n writes nothing (loss 1, control 1): rm, mv, set, gc, get, init, verify, repack, pack."""
    a = fresh("f01"); A = Archive.create(a); base = draw(21)
    for k in range(4): A.write("s/p%d.png" % k, P(edit(base, k) if k else base, "RGBA"), on_write="search")
    A.write("gone.png", P(draw(22), "RGBA"), on_write="whole"); A.delete("gone.png"); A.close(); n0 = sorted(Archive(a).names); s0 = snap(a); sx = snap(a, ("cache", "local")); g, new = fresh("f01get", "f01new"); res = {}
    for name, argv in (("rm", ("rm", "-r", "s")), ("mv", ("mv", "s/p1.png", "s/moved.png")), ("mv folder", ("mv", "s", "t")), ("set", ("set", "chain=0", "effort=3")), ("set rule", ("set", "dedup=no", "--for", "s/**")),
                       ("gc", ("gc", "--grace", "0", "--cache")), ("get", ("get", "s", "--to", g)), ("verify", ("verify", "--independent")), ("repack", ("repack", "--replan"))):
        rc, R = J("-a", a, "-n", *argv); res[name] = (rc, snap(a, ("cache", "local")) == sx if name == "repack" else snap(a) == s0, R)
    said = res["rm"][2][0]["names"] == 4 and res["mv folder"][2]["moved"] == 4 and res["gc"][2]["deleted"] >= 1 and len(res["get"][2]) == 4 and res["set"][2]["drift"] >= 1 and res["repack"][2]["plan"]["png"] == 4
    rci, _ = J("-a", new, "-n", "init"); noinit = not os.path.exists(new); src = FV + "/t06" if os.path.exists(FV + "/t06") else tree06()
    rcp, Rp = X("-a", new, "-n", "pack", src, "--root", src); made = sorted(os.listdir(new)) if os.path.exists(new) else None
    c = dict(exits_0=all(r[0] == 0 for r in res.values()) and rci == 0 and rcp == 0, nothing_changed={k for k, r in res.items() if not r[1]} == set(), names_unchanged=sorted(Archive(a).names) == n0, reports_say_what_would_happen=said,
             get_wrote_no_file=not os.path.exists(g), init_created_nothing=noinit, dry_pack_on_a_missing_archive_has_settings_and_cache_only=made is not None and "journal" not in made and "obj" not in made and "was created" in Rp)
    rc, R = J("-a", a, "rm", "-r", "s"); c["the_real_command_still_acts"] = rc == 0 and Archive(a).names == {}
    return crit_line(c, "9 commands with -n on an archive of 4 names, then -n init and -n pack on a missing one")


def F02():
    """A folder move is one simultaneous mapping and never replaces names (loss 2)."""
    a = fresh("f02"); A = Archive.create(a); d = [P(draw(30 + i), "RGBA") for i in range(4)]
    A.write("a/b/b/x.png", d[0]); A.write("a/b/x.png", d[1]); A.write("a/b/y.png", d[2]); before = {p: sha(A.read(p)) for p in A.names}; A.close()
    rc, R = J("-a", a, "mv", "--force", "a/b", "a"); B = Archive(a); after = {p: sha(B.read(p)) for p in B.names}; want = {"a/b/x.png": before["a/b/b/x.png"], "a/x.png": before["a/b/x.png"], "a/y.png": before["a/b/y.png"]}
    o = TD + "/f02_check.json"; r = subprocess.run(PY + [os.path.join(HERE, "imgarc_check.py"), a, "--out", o], capture_output=True, text=True); chk = json.load(open(o))["names"] if os.path.exists(o) else {}
    rcg, G = J("-a", a, "gc", "--grace", "0"); b = fresh("f02b"); A = Archive.create(b); A.write("a/b/x.png", d[0]); A.write("a/x.png", d[1]); A.close()
    rc2, R2 = J("-a", b, "mv", "--force", "a/b", "a"); n2 = sorted(Archive(b).names); rc3, R3 = J("-a", b, "mv", "--force", "a/b/x.png", "a/x.png"); n3 = sorted(Archive(b).names)
    c = dict(mv_exit_0=rc == 0, every_picture_keeps_a_name=after == want, checker_folds_the_same=r.returncode == 0 and chk == want, gc_deletes_nothing=rcg == 0 and G.get("deleted") == 0,
             folder_onto_existing_names_refused_even_forced=rc2 == 2 and n2 == ["a/b/x.png", "a/x.png"], name_onto_name_with_force_says_what_it_replaces=rc3 == 0 and n3 == ["a/x.png"] and R3.get("replaced") == ["a/x.png"])
    return crit_line(c, "mv --force a/b a with a/b/b/x.png, a/b/x.png, a/b/y.png: names after %s" % sorted(after))


def F03():
    """A source folder that cannot be listed is reported by pack and by verify --against, never left out silently (loss 3)."""
    src = clean(FV + "/f03"); a = fresh("f03"); put(src, "ok/a.png", P(draw(31), "RGBA")); put(src, "locked/b.png", P(draw(32), "RGBA")); put(src, "locked/c.png", P(draw(33), "RGBA")); os.chmod(src + "/locked", 0)
    try:
        rc, R = J("-a", a, "-o", "effort=1", "pack", src, "--root", src); rcv, V = J("-a", a, "verify", "--against", src)
    finally:
        os.chmod(src + "/locked", 0o755)
    n1 = sorted(Archive(a).names); rcv2, V2 = J("-a", a, "verify", "--against", src); rcs, _ = J("-a", a, "verify", "--against", src, "--subset"); rc3, R3 = J("-a", a, "-o", "effort=1", "pack", src, "--root", src); rcv3, V3 = J("-a", a, "verify", "--against", src)
    c = dict(pack_exit_1_and_names_the_folder=rc == 1 and len(R.get("unlistable", [])) == 1 and n1 == ["ok/a.png"], verify_against_fails_on_the_unlistable_folder=rcv == 1 and len(V.get("source_unlistable", [])) == 1,
             verify_against_lists_pictures_without_a_name=rcv2 == 1 and sorted(V2.get("not_in_archive", [])) == ["locked/b.png", "locked/c.png"], subset_flag_accepts_a_partial_archive=rcs == 0, complete_after_a_second_pack=rc3 == 0 and rcv3 == 0 and V3["identical"] == 3)
    return crit_line(c, "a tree with a folder of mode 000 holding 2 of its 3 pictures")


def F04():
    """One unreadable or changed source is left out and listed; the rest is stored; exit 1 (loss 4)."""
    src = clean(FV + "/f04"); a, b = fresh("f04", "f04b"); put(src, "d/a.png", P(draw(41), "RGBA") + b"\0" * 3000); put(src, "d/b.png", P(edit(draw(41), 3), "RGBA")); put(src, "d/c.png", P(draw(42), "RGBA")); os.chmod(src + "/d/b.png", 0)
    try:
        rc, R = J("-a", a, "-o", "effort=1", "pack", src, "--root", src)
    finally:
        os.chmod(src + "/d/b.png", 0o644)
    n1 = sorted(Archive(a).names); rc2, R2 = J("-a", a, "-o", "effort=1", "pack", src, "--root", src); n2 = len(Archive(a).names)
    J("-a", b, "-o", "effort=1", "-n", "pack", src, "--root", src); f = src + "/d/a.png"; st = os.stat(f); old = open(f, "rb").read(); new = P(edit(draw(41), 9), "RGBA"); new += b"\0" * (len(old) - len(new)); assert len(new) == len(old)
    open(f, "wb").write(new); os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))                                     # other content, same size and mtime: the scan cache still describes the old file
    for sub in ("whole", "trial", "feat"): shutil.rmtree(os.path.join(b, "cache", sub), ignore_errors=True)
    rc3, R3 = J("-a", b, "-o", "effort=1", "pack", src, "--root", src); n3 = sorted(Archive(b).names); rc4, R4 = J("-a", b, "-o", "effort=1", "pack", src, "--root", src); ok4, V = against(b, src)
    c = dict(unreadable_file_listed_others_stored=rc == 1 and n1 == ["d/a.png", "d/c.png"] and [x[0] for x in R.get("failed", [])] == ["d/b.png"], next_run_takes_it=rc2 == 0 and n2 == 3,
             changed_file_listed_others_stored=rc3 == 1 and n3 == ["d/b.png", "d/c.png"] and R3.get("changed") == ["d/a.png"], next_run_scans_it_again=rc4 == 0 and ok4 and V["identical"] == 3)
    return crit_line(c, "3 pictures; one with mode 000; then one replaced behind the scan cache")


def F05():
    """A failed JPEG XL self-test is not remembered, and a result that came with a copied archive is not trusted (loss 5, exact 4)."""
    from nvc.imgarc import archive as AR
    a = fresh("f05"); A = Archive.create(a); st0 = A.write("p.png", P(draw(50), "RGBA"), on_write="whole"); want = sha(A.read("p.png")); A.close(); st = a + "/local/selftest.json"; real = kat.reader_test; calls = []

    def flaky():
        calls.append(1)
        return (False, ["djxl was killed"]) if len(calls) <= 2 else real()
    AR._ST.clear(); os.path.exists(st) and os.remove(st); kat.reader_test = flaky
    try:
        B = Archive(a, write=True)
        try:
            B.read("p.png"); first = "read"
        except Refused:
            first = "refused"
        try:
            second = sha(B.read("p.png")) == want
        except Refused:
            second = False
        B.close(); kept = json.load(open(st)) if os.path.exists(st) else {}
        AR._ST.clear(); n = len(calls); json.dump({"r0.12.0": False, "feedfeedfeed reader " + C.version_line("djxl"): True}, open(st, "w")); third = sha(Archive(a).read("p.png")) == want; ran = len(calls) - n
    finally:
        kat.reader_test = real; AR._ST.clear()
    c = dict(stored_as_jpeg_xl=st0["codec"] == 1, a_failure_refuses_now_but_is_not_remembered=first == "refused" and second, only_passes_are_stored=bool(kept) and all(v is True for v in kept.values()),
             another_machines_entry_and_an_old_failure_are_ignored=third and ran == 1)
    return crit_line(c, "reader test made to fail twice, then to work; selftest.json %s" % sorted(kept))


def F06():
    """A damaged imgarc.toml does not stand in the way of reading (loss 6, control 11)."""
    a = fresh("f06"); A = Archive.create(a); A.write("d/p.png", P(draw(60), "RGBA")); want = sha(A.read("d/p.png")); A.close(); t = open(a + "/imgarc.toml").read(); res = {}
    for name, bad in (("unknown key", t + "\nchian = 4\n"), ("damaged byte", t.replace("effort = 7", "effort = \0"))):
        open(a + "/imgarc.toml", "w").write(bad); g = fresh("f06get")
        try:
            lib = sha(Archive(a).read("d/p.png")) == want
        except ImgArcError:
            lib = False
        res[name] = (lib, J("-a", a, "ls")[0], J("-a", a, "get", "d/p.png", "--to", g)[0], J("-a", a, "verify", "--quick")[0], J("-a", a, "set", "chain=2"), J("-a", a, "config")[0])
    open(a + "/imgarc.toml", "w").write(t); rc, _ = J("-a", a, "set", "chain=2")
    c = dict(library_read=all(r[0] for r in res.values()), ls_get_verify_exit_0=all(r[1] == r[2] == r[3] == 0 for r in res.values()), set_refused_naming_the_way_back=all(r[4][0] == 2 and "imgarc.toml.bak" in str(r[4][1]) for r in res.values()),
             config_refused=all(r[5] == 2 for r in res.values()), works_again_after_repair=rc == 0)
    return crit_line(c, "an unknown key and a NUL byte in imgarc.toml")


def F07():
    """A journal that ends before the last record this machine wrote is not accepted quietly (loss 7)."""
    def mk(name):
        a = fresh(name); A = Archive.create(a); base = draw(70)
        for k in range(4): A.write("s/p%d.png" % k, P(edit(base, k) if k else base, "RGBA"))
        A.close()
        return a, os.path.join(a, "journal", os.listdir(a + "/journal")[0])
    a, jf = mk("f07a"); lines = open(jf, "rb").read().split(b"\n"); open(jf, "wb").write(b"\n".join(lines[:-6]) + b"\n"); nobj = len(objfiles(a)); rcv, V = J("-a", a, "verify", "--quick"); rcg, G = J("-a", a, "gc", "--grace", "0")
    c = dict(cut_at_a_line_boundary_fails_verify=rcv == 1 and bool(V.get("journal")), gc_refused=rcg == 2 and len(objfiles(a)) == nobj, still_readable=1 <= len(Archive(a).names) < 4)
    os.remove(a + "/local/" + [f for f in os.listdir(a + "/local") if f.startswith("head.")][0]); c["accepted_again_once_the_note_is_deleted_on_purpose"] = J("-a", a, "verify", "--quick")[0] == 0
    b, jf = mk("f07b"); data = bytearray(open(jf, "rb").read()); data[-20] ^= 1; open(jf, "wb").write(data)
    try:
        W = Archive(b, write=True); W.delete("s/p0.png"); W.close(); wrote = True
    except Refused:
        wrote = False
    c.update(flipped_bit_in_the_last_line_is_not_cut_off=open(jf, "rb").read() == bytes(data) and not wrote, and_fails_verify=J("-a", b, "verify", "--quick")[0] == 1)
    d, jf = mk("f07c"); good = open(jf, "rb").read(); open(jf, "ab").write(b'0123456789abcdef {"s":99,"t":"pu'); W = Archive(d, write=True)
    c["a_real_torn_tail_is_still_cut"] = open(jf, "rb").read() == good and len(W.names) == 4 and any("torn" in n for n in W.notes) and W.delete("s/p3.png") == 1; W.close(); c["and_verifies"] = J("-a", d, "verify", "--quick")[0] == 0
    return crit_line(c, "journal cut by 5 whole lines; one bit flipped in the last line; a half-written last line")


def F08():
    """gc --cache empties only an imgarc cache, and only imgarc's parts of it (loss 8)."""
    a = fresh("f08"); A = Archive.create(a); A.write("p.png", P(draw(80), "RGBA"), on_write="whole"); A.close(); d, e = fresh("f08_notacache", "f08_new"); put(d, "holiday.png", b"x" * 100); put(d, "sub/notes.txt", b"y")
    rc, R = J("-a", a, "--cache", d, "gc", "--cache"); left = sorted(os.path.relpath(os.path.join(x, f), d) for x, _, fs in os.walk(d) for f in fs)
    put(a, "cache/mine.txt", b"keep me"); had = sorted(os.listdir(a + "/cache")); rc2, R2 = J("-a", a, "gc", "--cache"); left2 = sorted(os.listdir(a + "/cache"))
    rc3, _ = J("-a", a, "--cache", e, "gc"); marked = os.path.exists(e + "/IMGARC-CACHE"); rc4, _ = J("-a", a, "--cache", e, "gc", "--cache")
    c = dict(foreign_directory_refused_and_untouched=rc == 2 and left == ["holiday.png", "sub/notes.txt"], own_cache_emptied=rc2 == 0 and "feat" in had and not {"feat", "trial", "whole", "scan.jsonl"} & set(left2), other_file_in_it_kept="mine.txt" in left2,
             a_new_directory_is_taken_and_marked=rc3 == 0 and marked and rc4 == 0)
    return crit_line(c, "left in the foreign directory: %s" % left)


def ref_write1(skel, a):
    """Writer 1 by the text of 6.1, the plain way (R and Z whole in memory): what the streamed writer is held against."""
    m = png.marker(skel); h, w, c, bd, ct, il = png.head(skel)

    def rows(x):
        if x.shape[0] == 0 or x.shape[1] == 0: return b""
        body = x.reshape(x.shape[0], -1) if bd == 8 else np.packbits(x.reshape(x.shape[:2]), axis=1, bitorder="big")
        return b"".join(b"\0" + body[y].tobytes() for y in range(len(body)))
    R = rows(a) if not il else b"".join(rows(a[y0::dy, x0::dx]) for x0, y0, dx, dy in png.ADAM7); nb = max(1, -(-len(R) // 65535)); blk = [R[i * 65535:(i + 1) * 65535] for i in range(nb)]
    Z = b"\x78\x01" + b"".join(struct.pack("<BHH", int(i == nb - 1), len(x), len(x) ^ 0xFFFF) + x for i, x in enumerate(blk)) + struct.pack(">I", zlib.adler32(R))
    return skel[:m] + b"".join(ck(b"IDAT", Z[i:i + (1 << 20)]) for i in range(0, len(Z), 1 << 20)) + skel[m + 12:]


def F09():
    """Memory per picture (loss 9): the streamed writer and the strip reader give the same bytes and samples; peak memory of a library
    write and read of a 75 MB picture, measured in a fresh process."""
    bad = []; n = 0; keep = (png.BIG, png.STRIP) if hasattr(png, "BIG") else None
    try:
        for name, f in forms03():
            info, sk, m, s = png.codable(f); whole = png.load1(f, info["ct"], info["bd"]); png.BIG, png.STRIP = 0, 4096; n += 1
            if bytes(png.write1(sk, s)) != ref_write1(sk, s) or not np.array_equal(png.load1(f, info["ct"], info["bd"]), whole) or png.sid1(f, info["ct"], info["bd"]) != png.sid(s) or png.sid1(bytearray(f), info["ct"], info["bd"]) != png.sid(s): bad.append(name)
            png.BIG, png.STRIP = keep
    finally:
        if keep: png.BIG, png.STRIP = keep
    src = TD + "/f09_big.png"; a = fresh("f09"); H = W = 5000; yy, xx = np.mgrid[0:H, 0:W].astype(np.uint16); im = np.dstack([(xx >> 3) & 255, (yy >> 3) & 255, ((xx + yy) >> 4) & 255]).astype(np.uint8); im[::7, ::5, 0] ^= 3; del yy, xx
    Image.fromarray(im).save(src, compress_level=1); nb = im.nbytes; del im; Archive.create(a).close()
    code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, %r); from nvc.imgarc import Archive; hwm = lambda: int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0]); A = Archive(%r, write=True); base = hwm()\n"
            "d = open(%r, 'rb').read(); A.write('big/a.png', d); del d; w = hwm(); A.close(); A = Archive(%r); r = A.read('big/a.png'); print(len(r), base, w, hwm())") % (os.path.dirname(HERE), a, src, a)      # VmHWM: this process's own peak (kB)
    r = subprocess.run(PY + ["-c", code], capture_output=True, text=True); v = [int(x) for x in r.stdout.split()] if r.returncode == 0 else [0, 0, 1 << 40, 1 << 40]; os.remove(src)
    ok = Archive(a).verify("full")["ok"]; x = (v[3] - v[1]) * 1024 / nb; shutil.rmtree(a, ignore_errors=True)
    c = dict(streamed_writer_and_strip_reader_equal_the_plain_ones=not bad and n >= 30, child_ok=r.returncode == 0, archive_verifies=ok, peak_of_write_then_read_at_most_5_times_the_samples=x <= 5.0)
    return crit_line(c, "%d PNG forms compared (%s); 5000 x 5000 RGB = %.0f MB of samples: process before %d MB, peak after the write %d MB, after the read %d MB = %.1f times the samples above the start" % (n, bad or "all equal", nb / 1e6, v[1] // 1024, v[2] // 1024, v[3] // 1024, x))


def F10():
    """A name is never also a folder (loss 10)."""
    a = fresh("f10"); A = Archive.create(a); f = [P(draw(100 + i), "RGBA") for i in range(3)]; A.write("x/pic.png", f[0]); A.write("x/two.png", f[2]); A.write("y.png", f[1]); res = []
    for fn in (lambda: A.write("x", f[1]), lambda: A.write("x/pic.png/deeper.png", f[2]), lambda: A.rename("x/pic.png", "x"), lambda: A.rename("y.png", "x/pic.png/z.png"), lambda: A.rename("x", "y.png/sub")):
        try:
            fn(); res.append("accepted")
        except Refused:
            res.append("refused")
    ls = A.listdir(""); A.close(); src = clean(FV + "/f10"); put(src, "x", f[1]); put(src, "ok.png", f[2]); rc, R = J("-a", a, "pack", src, "--root", src); n = sorted(Archive(a).names)
    c = dict(five_clashes_refused=res == ["refused"] * 5, listdir_shows_both=ls == [("x", True), ("y.png", False)], pack_leaves_the_clash_out_lists_it_and_goes_on=rc == 1 and n == ["ok.png", "x/pic.png", "x/two.png", "y.png"] and [x[0] for x in R.get("failed", [])] == ["x"])
    return crit_line(c, str(res))


def F11():
    """cross_folder = no holds along the whole chain, in the planner as in drift; a hidden base is not a cross-folder link (loss 11, control 9 and 10)."""
    src = clean(FV + "/f11"); base = draw(110); b1 = edit(base, 1); b2 = edit(b1, 2); F = {"X/a.png": P(base, "RGBA"), "Y/b.png": P(b1, "RGBA"), "Y/c.png": P(b2, "RGBA")}; a, b, d = fresh("f11", "f11b", "f11c")
    for k, v in F.items(): put(src, k, v)
    J("-a", a, "init"); J("-a", a, "set", "effort=1", "chain=4", "min_gain=0"); J("-a", a, "set", "cross_folder=no", "--for", "Y/c.png")
    for f in F: J("-a", a, "pack", os.path.join(src, f), "--root", src)
    A = Archive(a); pins = A._pins(); chains = {p: [sorted(pins.get(k, ["(hidden)"]))[0] for k in A.chain(A._okey(A.names[p]))[1:]] for p in A.names}; d1 = A.stats()["drift_required"]; ok1, _ = against(a, src)
    J("-a", b, "init"); J("-a", b, "set", "effort=1", "chain=4", "min_gain=0"); J("-a", b, "set", "cross_folder=no", "--for", "Y/c.png"); J("-a", b, "set", "chain=0", "--for", "X/a.png"); J("-a", b, "pack", src, "--root", src)
    B = Archive(b); pb = B._pins(); chb = {p: [sorted(pb.get(k, ["(hidden)"]))[0] for k in B.chain(B._okey(B.names[p]))[1:]] for p in B.names}; d2 = B.stats()["drift_required"]; rcr, Rr = J("-a", b, "repack"); ok2, _ = against(b, src)
    J("-a", d, "init"); J("-a", d, "set", "effort=1", "min_gain=0", "cross_folder=no"); J("-a", d, "pack", src, "--root", src); D = Archive(d); pd = D._pins(); dep = D.dependants(); hb = [pd[k][0] for k in dep if len(pd.get(k, ())) == 1]
    rcm, _ = J("-a", d, "rm", hb[0]) if hb else (9, None); S3 = Archive(d).stats()
    c = dict(the_link_across_folders_exists=chains.get("Y/b.png") == ["X/a.png"], no_chain_of_the_fenced_picture_leaves_its_folder=not any(x.startswith("X/") for x in chains.get("Y/c.png", ["X/"])) and d1 == [] and ok1,
             same_in_one_pack_with_mixed_rules=not any(x.startswith("X/") for x in chb.get("Y/c.png", ["X/"])) and d2 == [] and ok2, repack_has_nothing_to_do=rcr == 0 and Rr["plan"]["png"] == 0,
             a_hidden_base_is_no_cross_folder_link=rcm == 0 and len(S3["hidden"]) == 1 and S3["drift_required"] == [])
    return crit_line(c, "chains %s; one pack with a chain = 0 rule on X/a.png: %s" % (chains, chb))


def F12():
    """Smaller points of the loss review (12-15): a name starting with two dots, a link to a folder, a name that is not UTF-8 in ls, a damaged file that nothing needs."""
    src = clean(FV + "/f12"); other = clean(FV + "/f12_elsewhere"); put(src, "..dots.png", P(draw(120), "RGBA")); put(src, os.fsdecode(b"latin1-\xe9\xff.png"), P(draw(121), "RGBA")); put(other, "inside/pic.png", P(draw(122), "RGBA"))
    put(src, "real/pic.png", P(draw(123), "RGBA")); os.symlink(other + "/inside", src + "/linked_folder"); os.symlink(other + "/inside/pic.png", src + "/linked_file.png"); a, b = fresh("f12", "f12b")
    rc, R = J("-a", a, "-o", "effort=1", "pack", src, "--root", src); names = sorted(Archive(a).names) if os.path.exists(a + "/FORMAT") else []; r = subprocess.run(PY + [os.path.join(HERE, "imgarc.py"), "-a", a, "ls", "-R"], capture_output=True)
    A = Archive.create(b); A.write("p0.png", P(draw(124), "RGBA"), on_write="whole"); A.write("p1.png", P(draw(125), "RGBA"), on_write="whole"); A.delete("p1.png"); need = A._needed(); un = [k for k, e in A.reps.items() if k not in need and e["st"] == "present"]
    f = A._file(un[0][1], un[0][2]); A.close(); x = bytearray(open(f, "rb").read()); x[-1] ^= 1; open(f, "wb").write(x); rcg, G = J("-a", b, "gc", "--grace", "0"); rcv, _ = J("-a", b, "verify")
    d = fresh("f12c"); A = Archive.create(d); A.write("p0.png", P(draw(126), "RGBA"), on_write="whole"); A.write("p1.png", P(draw(127), "RGBA"), on_write="whole"); A.delete("p1.png"); real = time.time; t = [real()]

    def clock():                                          # every look at the clock is a second later: the condemn record falls into the next second
        t[0] += 1.0
        return t[0]
    time.time = clock
    try:
        G2 = A.gc(0)
    finally:
        time.time = real
    A.close()
    c = dict(a_name_with_two_dots_is_packed=rc == 0 and "..dots.png" in names, links_to_a_file_and_to_a_folder_both_counted=isinstance(R, dict) and R.get("links") == 2 and len(names) == 3,
             ls_prints_a_name_that_is_not_utf8=r.returncode == 0 and b"latin1-\xe9\xff.png" in r.stdout, gc_removes_a_damaged_file_nothing_needs=rcg == 0 and not os.path.exists(f) and rcv == 0,
             gc_grace_0_deletes_at_once_also_when_the_second_changes=G2["deleted"] >= 1 and not G2["waiting"])
    return crit_line(c)


def F13():
    """The stand-alone checker needs python, numpy and djxl only, and runs on a machine with one CPU (exact 1 and 2)."""
    a = fresh("f13"); A = Archive.create(a)
    for name, f in forms03(): A.write("w/%s.png" % name, f)
    want = {p: v["rh"] for p, v in A.names.items()}; cods = {A.stat(p)["codec"] for p in A.names}; A.close(); o = TD + "/f13_check.json"; chk = os.path.join(HERE, "imgarc_check.py"); os.path.exists(o) and os.remove(o)
    hide = "import sys, runpy; sys.dont_write_bytecode = True; sys.modules['PIL'] = None; sys.modules['cv2'] = None; sys.argv = %r; runpy.run_path(%r, run_name='__main__')" % ([chk, a, "--out", o], chk)
    r = subprocess.run(PY + ["-c", hide], capture_output=True, text=True, env=dict(os.environ, PYTHON_CPU_COUNT="1")); got = json.load(open(o)) if os.path.exists(o) else {}
    c = dict(all_stored_as_the_png_received=cods == {8}, exit_0_without_pillow_or_opencv=r.returncode == 0, same_hash_for_every_name=got.get("names") == want, two_passes_on_one_cpu=got.get("threads") == ["1", "2"] and got.get("same_with_all_threads") is True)
    return crit_line(c, "%d names of the 6 forms (interlaced, 1-bit, palette, real row filters) with PIL and cv2 made unimportable and PYTHON_CPU_COUNT=1: %s" % (len(want), (r.stdout.strip().split("\n") or [""])[-1][:160]))


def F14():
    """What the library hands out cannot change what it returns next; a bad thread setting is a refusal, not damage (exact 3 and 5)."""
    a = fresh("f14"); A = Archive.create(a); A.write("p.png", P(draw(140), "RGBA"), on_write="whole"); A.write("q.png", P(edit(draw(140), 3), "RGBA"), on_write="search"); want = {p: sha(A.read(p)) for p in A.names}; dq = A.stat("q.png")["depth"]; A.close()
    B = Archive(a); px, sk = B.pixels("q.png"); ro = not px.flags.writeable
    try:
        px[0, 0, 0] ^= 1; wrote = True
    except ValueError:
        wrote = False
    same = all(sha(B.read(p)) == want[p] for p in want) and np.array_equal(B.pixels("q.png")[0], Archive(a).pixels("q.png")[0]); os.environ["IMGARC_DJXL_THREADS"] = "x"
    try:
        try:
            Archive(a).read("p.png"); th = "read"
        except Refused:
            th = "refused"
        except Damaged:
            th = "damaged"
        rct, T = J("-a", a, "verify")
    finally:
        del os.environ["IMGARC_DJXL_THREADS"]
    c = dict(q_is_a_reference=dq >= 1, handed_out_array_is_read_only=ro and not wrote, reads_unchanged=same, bad_thread_setting_refused=th == "refused" and rct == 2 and "IMGARC_DJXL_THREADS" in str(T))
    return crit_line(c)


def F15():
    """stats: the by-form bytes add up to the stored total (control 2); by kind (control 17.7)."""
    root = tree06(); a = fresh("f15"); J("-a", a, "-o", "chain=4", "pack", root, "--root", root); A = Archive(a); S_ = A.stats(); disk = needed(a); rc, txt = X("-a", a, "stats")
    c = dict(rows_add_up=sum(S_["by_form_bytes"].values()) == S_["stored"] == disk, deeper_than_1=S_["max_depth"] > 1, by_kind_adds_up="by_kind" in S_ and sum(v[2] for v in S_["by_kind"].values()) == S_["stored"] and sum(v[0] for v in S_["by_kind"].values()) == S_["names"],
             names_per_form=sum(S_["by_form"].values()) == S_["names"], text_has_the_rows=rc == 0 and "metadata (skeletons)" in txt and "\n  png " in txt)
    return crit_line(c, "stored %d bytes; by form %s" % (S_["stored"], S_["by_form_bytes"]))


def F16():
    """set --preset --for writes a rule, a preset leaves archive-wide keys alone, a refusal says what is allowed, rules give feedback and can be unset (control 3, 15, 16)."""
    a = fresh("f16"); J("-a", a, "init"); J("-a", a, "set", "gc_grace_days=7", "min_gain=25"); rc, R = J("-a", a, "set", "--preset", "independent", "--for", "setA/**"); rd = lambda: settings.Settings(open(a + "/imgarc.toml").read())
    S1 = rd(); d1 = {k: v for k, (v, _) in S1.d.items()}; r1 = [(pat, {k: v for k, (v, _) in kv.items()}) for pat, _, kv in S1.rules]; J("-a", a, "set", "--preset", "smallest"); d2 = {k: v for k, (v, _) in rd().d.items()}
    rc3, R3 = J("-a", a, "set", "search=hard"); J("-a", a, "set", "chain=4", "--for", "**/*.png"); rc5, t5 = X("-a", a, "set", "chain=2", "--for", "setA/**"); rc6, t6 = X("-a", a, "set", "--unset", "chain", "--for", "**/*.png"); r6 = [pat for pat, _, kv in rd().rules if "chain" in kv]
    rc7, t7 = X("-a", a, "config", "--keys")
    c = dict(preset_for_a_pattern_is_a_rule=rc == 0 and (d1["chain"], d1["min_gain"], d1["gc_grace_days"]) == (1, 25, 7) and r1 == [("setA/**", {"chain": 0, "cross_folder": "no"})], preset_keeps_gc_grace_days=d2["gc_grace_days"] == 7 and (d2["chain"], d2["effort"]) == (8, 9),
             refusal_says_what_is_allowed=rc3 == 2 and "fast | normal | exhaustive" in str(R3), later_rule_pointed_out=rc5 == 0 and "later rule" in t5 and "matches 0 stored names" in t5, unset_takes_the_key_out=rc6 == 0 and r6 == ["setA/**"],
             config_keys_lists_values=rc7 == 0 and "0 | 1 | N | unlimited" in t7)
    return crit_line(c)


def F17():
    """repack applies keep_xz, a raised effort to pictures floored to the PNG as received, and dedup switched back to yes (control 4, 5, 6)."""
    src = clean(FV + "/f17"); a, b, d = fresh("f17", "f17b", "f17c"); put(src, "o/notes.txt", b"a text file\n" * 400); put(src, "s/p.png", P(draw(170), "RGBA"))
    J("-a", a, "-o", "keep_xz=no", "-o", "other=keep", "pack", src, "--root", src); A = Archive(a); c0 = A.stat("o/notes.txt")["codec"]; sm0 = [p for p, _ in A.stats()["drift_smaller"]]; rh = {p: sha(A.read(p)) for p in A.names}
    J("-a", a, "repack"); A = Archive(a); c1 = A.stat("o/notes.txt")["codec"]; sm1 = A.stats()["drift_smaller"]; J("-a", a, "set", "keep_xz=no"); n2 = len(Archive(a).stats()["drift_smaller"]); J("-a", a, "repack"); A = Archive(a); c2 = A.stat("o/notes.txt")["codec"]
    same = rh == {p: sha(A.read(p)) for p in A.names}; kx = dict(xz_drift_seen_and_applied=c0 == 16 and "o/notes.txt" in sm0 and c1 == 17 and sm1 == [], and_taken_back=n2 >= 1 and c2 == 16 and Archive(a).stats()["drift_smaller"] == [], reads_unchanged=same)
    gs = clean(FV + "/f17g")
    for k in range(6): put(gs, "g/p%d.png" % k, P(grad(k + 1, k % 3), "RGBA"))
    J("-a", b, "init"); J("-a", b, "set", "effort=1", "chain=0"); J("-a", b, "pack", gs, "--root", gs); B = Archive(b); fl = [p for p in B.names if B.stat(p)["codec"] == 8]; b0 = needed(b); rcs, Rs = J("-a", b, "set", "effort=7"); sm = len(Archive(b).stats()["drift_smaller"])
    J("-a", b, "repack"); J("-a", b, "gc", "--grace", "0"); B = Archive(b); eff = {max(B.reps[B._okey(v)]["rec"].get("e", 0), B.reps[B._okey(v)]["rec"].get("fe", 0)) for v in B.names.values()}; b1 = needed(b); okb, _ = against(b, gs)
    e = fresh("f17e"); J("-a", e, "init"); J("-a", e, "set", "chain=0"); J("-a", e, "pack", gs, "--root", gs); b7 = needed(e)
    fe = dict(some_floored_at_effort_1=len(fl) >= 1, they_count_as_could_be_smaller=sm >= len(fl) and Rs.get("smaller", 0) >= len(fl), repack_brings_them_to_effort_7=eff == {7} and b1 <= b0 and b1 <= 1.01 * b7, identical=okb)
    ds = clean(FV + "/f17d"); jb = cv2.imencode(".jpg", draw(171)[..., :3].copy())[1].tobytes(); f0 = P(draw(172), "RGBA"); put(ds, "d/one.jpg", jb); put(ds, "d/copy.jpg", jb); put(ds, "d/a.png", f0); put(ds, "d/a_copy.png", f0)
    J("-a", d, "pack", ds, "--root", ds); D = Archive(d); rh = {p: sha(D.read(p)) for p in D.names}; J("-a", d, "set", "dedup=no"); J("-a", d, "repack"); D = Archive(d); pr = sum(D.reps[D._okey(v)]["rec"].get("f", 0) & 1 for v in D.names.values())
    J("-a", d, "set", "dedup=yes"); sm = len(Archive(d).stats()["drift_smaller"]); J("-a", d, "repack"); D = Archive(d); pr2 = sum(D.reps[D._okey(v)]["rec"].get("f", 0) & 1 for v in D.names.values()); keys = {p: D._okey(v) for p, v in D.names.items()}
    dd = dict(private_copies_made=pr == 4, seen_as_could_be_smaller=sm == 4, merged_again_by_a_plain_repack=pr2 == 0 and keys["d/one.jpg"] == keys["d/copy.jpg"] and keys["d/a.png"] == keys["d/a_copy.png"], reads_unchanged=rh == {p: sha(D.read(p)) for p in D.names})
    c = {**{"keep_xz " + k: v for k, v in kx.items()}, **{"effort " + k: v for k, v in fe.items()}, **{"dedup " + k: v for k, v in dd.items()}}
    return crit_line(c, "keep_xz codec %d -> %d -> %d; %d pictures floored at effort 1, %d -> %d bytes after set effort=7 + repack (a fresh effort-7 pack: %d); private copies %d -> %d" % (c0, c1, c2, len(fl), b0, b1, b7, pr, pr2))


def F18():
    """What is said when a setting is loosened, and the planned size of a dry repack (control 7)."""
    root = tree06(); a = fresh("f18"); J("-a", a, "pack", root, "--root", root); rc1, t1 = X("-a", a, "set", "chain=4"); rc2, t2 = X("-a", a, "repack"); rc3, R3 = J("-a", a, "-n", "repack", "--replan"); rc3t, t3 = X("-a", a, "-n", "repack", "--replan")
    rc4, R4 = J("-a", a, "repack", "--replan"); J("-a", a, "gc", "--grace", "0"); after = needed(a); rc5, t5 = X("-a", a, "-o", "chain=0", "repack", "s")
    c = dict(set_says_which_repack=rc1 == 0 and "repack --replan" in t1 and "chain: 1 -> 4" in t1, a_repack_with_nothing_to_do_says_it="nothing to do" in t2 and "repack --replan" in t2,
             dry_replan_gives_the_planned_size=rc3 == 0 and R3.get("after_plan", 1 << 60) < R3["before"] and abs(R3.get("after_plan", 0) - after) <= 0.02 * after and cli.mb(R3.get("after_plan", 0)) in t3,
             run_note_says_how_to_get_back=rc5 == 0 and "chain=0 for this run" in t5 and "repack --replan" in t5)
    return crit_line(c, "dry repack --replan: stored %d, planned %s, real result %d" % (R3["before"], R3.get("after_plan"), after))


def F19():
    """explain --repack: one block per setting for pictures already stored; explain SRC on stored sources points to it (control 8)."""
    root = tree06(); a = fresh("f19"); J("-a", a, "pack", root, "--root", root); st = Archive(a).stats()["stored"]; s0 = snap(a, ("cache", "local"))
    rc, E = J("-a", a, "explain", "--repack", "--exact"); rows = {r["value"]: r["bytes"] for r in E["what_if"]["variants"]["chain"]} if isinstance(E, dict) and "what_if" in E else {}
    rc2, E2 = J("-a", a, "explain", "--repack", "--replan", "s"); rc3, E3 = J("-a", a, "explain", root, "--root", root); rc4, t4 = X("-a", a, "explain", "--repack"); real = {}
    for ch in ("0", "4"):
        b = fresh("f19_" + ch); J("-a", b, "-o", "chain=" + ch, "pack", root, "--root", root); real[ch] = Archive(b).stats()["stored"]
    c = dict(rows_exist_for_stored_pictures=rc == 0 and set(rows) >= {"0", "1", "4"}, current_row_is_what_is_stored=abs(rows.get("1", 0) - st) <= 0.02 * st, rows_equal_real_archives=all(abs(rows.get(k, 0) - real[k]) <= 0.02 * real[k] for k in real),
             nothing_published=snap(a, ("cache", "local")) == s0, repack_flags_and_a_path_accepted=rc2 == 0 and isinstance(E2, dict) and E2.get("replanned") == 12,
             explain_of_stored_sources_says_so=rc3 == 0 and E3.get("unchanged") == 12 and E3["current"]["names"] == 0, text_has_the_blocks=rc4 == 0 and "\nchain\n" in t4 and "min_gain" in t4)
    return crit_line(c, "stored at chain 1: %d; explain --repack rows chain 0 / 1 / 4: %s; real archives at chain 0 / 4: %s" % (st, [rows.get(k) for k in ("0", "1", "4")], [real[k] for k in ("0", "4")]))


def F20():
    """pack commits bucket by bucket and thins its cache; a header-only repack codes nothing, also with an empty cache (control 12, 13)."""
    root = tree05(); a = fresh("f20"); os.remove(root + "/.done"); seen = []
    try:
        A = Archive.create(a, overrides=dict(band_mp=0.05))

        def stop(m):
            seen.append(m)
            if m.startswith("bucket 1 of"): raise TimeCap("stopped by the test after the first bucket")
        A.progress = stop; R1 = A.pack([root], root); n1 = len(A.names); A.progress = seen.append; R2 = A.pack([root], root); n2 = len(A.names); A.close()
    finally:
        open(root + "/.done", "w").close()
    left = sum(len(fs) for sub in ("trial", "whole") for _, _, fs in os.walk(os.path.join(a, "cache", sub))); J("-a", a, "gc", "--cache"); J("-a", a, "set", "dedup=no"); calls = []; real = (C.cjxl, C.jpeg_enc)
    C.cjxl = lambda x, e: (calls.append("cjxl"), real[0](x, e))[1]; C.jpeg_enc = lambda x, e: (calls.append("jpeg"), real[1](x, e))[1]
    try:
        rc, R3 = J("-a", a, "-o", "band_mp=0.05", "repack")
    finally:
        C.cjxl, C.jpeg_enc = real
    A = Archive(a); priv = all(A.reps[A._okey(v)]["rec"].get("f", 0) & 1 for v in A.names.values()); ok, V = against(a, root)
    c = dict(a_stop_after_the_first_bucket_keeps_its_names=bool(R1.get("stopped")) and 0 < n1 < n2, the_next_run_completes=not R2.get("stopped") and n2 == 27, progress_per_bucket=sum(1 for m in seen if m.startswith("bucket ")) >= 3,
             cache_thinned_after_commit=left == 0, header_only_repack_codes_nothing=rc == 0 and priv and not calls and R3["plan"]["png"] >= 20, identical=ok)
    return crit_line(c, "names after the stopped run %d, after the next %d; trial and whole streams left in the cache %d; coder calls in the dedup = no repack: %d" % (n1, n2, left, len(calls)))


def F21():
    """A large file stored as bytes: the xz trial runs on a sample, and a range is read in place (control 14)."""
    a = fresh("f21"); A = Archive.create(a); A.cfg.set("other", "keep"); A.save_settings(); big = noise(12 << 20, 7).tobytes(); sizes = []; real = C.xz; C.xz = lambda x: (sizes.append(len(x)), real(x))[1]
    try:
        st = A.write("v/clip.bin", big)
    finally:
        C.xz = real
    A.close(); A = Archive(a); calls = []; rb = A._bytes; A._bytes = lambda *x, **k: (calls.append(1), rb(*x, **k))[1]; part = A.read("v/clip.bin", 5 << 20, 1000); f = A._file(st["oid"], st["rep"])
    x = bytearray(open(f, "rb").read()); x[1000] ^= 1; open(f, "wb").write(x)
    try:
        Archive(a).read("v/clip.bin", 5 << 20, 1000); dmg = "returned data"
    except Damaged as e:
        dmg = e.stage
    c = dict(stored_bare=st["codec"] == 16, xz_tried_on_the_first_4_MiB_only=bool(sizes) and max(sizes) <= 4 << 20, range_read_in_place=part == big[5 << 20:(5 << 20) + 1000] and not calls, a_damaged_file_is_still_an_error=dmg == "payload-hash")
    return crit_line(c, "12 MiB of noise: xz saw %s bytes" % sizes)


def F22():
    """Small wrong outputs (control 17): s/MP, duplicates among files, what cannot be done as its own class, a dry repack with nothing to do."""
    root = tree05(); a, b = fresh("f22", "f22b"); rc, t = X("-a", a, "-o", "png=keep", "-o", "band_mp=0.05", "pack", root, "--root", root); rcj, _ = J("-a", a, "verify"); R = json.load(open(os.path.join(a, "log", sorted(os.listdir(a + "/log"))[0])))
    J("-a", b, "-o", "band_mp=0.05", "pack", root, "--root", root); J("-a", b, "set", "png=keep"); S_ = Archive(b).stats(); rc2, R2 = J("-a", b, "-n", "repack"); rc3, t3 = X("-a", b, "pack", root, "--root", root)
    c = dict(no_seconds_per_megapixel_without_megapixels=rc == 0 and "s/MP" not in t and rcj == 0, file_duplicates_counted=R["dups"] >= 2 and "%d duplicates" % R["dups"] in t, with_pictures_it_is_given="s/MP for the pictures coded as pixels" in X("-a", fresh("f22c"), "pack", root + "/set a", "--root", root)[1],
             cannot_be_done_is_its_own_class=len(S_.get("drift_cannot", [])) >= 1 and not any("png = keep" in str(x) for x in S_["drift_smaller"]), dry_repack_with_nothing_to_do_shows_the_stored_size=rc2 == 0 and R2["before"] > 0 and R2["before"] == needed(b),
             unchanged_run=rc3 == 0 and "unchanged" in t3)
    return crit_line(c, t.split("\n")[0][:200])


def F23():
    """Found while the real-data tests were run again: a repack --replan that was stopped at the time cap goes on where it stopped
    instead of planning every picture again (with a cap it otherwise never ends on a large archive)."""
    root = tree05(); a, rc, _ = pack05("f23"); J("-a", a, "set", "chain=4"); A = Archive(a, write=True, overrides=dict(band_mp=0.05)); n = sum(1 for v in A.names.values() if v["k"] == "png"); rh = {p: v.get("rh") for p, v in A.names.items()}

    def stop(m):
        if m.startswith("bucket 1 of"): raise TimeCap("stopped by the test after the first bucket")
    A.progress = stop; R1 = A.repack(replan=True); note = os.path.exists(a + "/local/replan.json"); A.progress = None; R2 = A.repack(replan=True); gone = not os.path.exists(a + "/local/replan.json"); R3 = A.repack(replan=True, dry=True); A.close(); ok, V = against(a, root)
    c = dict(first_run_stopped_after_a_bucket=bool(R1.get("stopped")) and R1["replanned"] == n and note, second_run_plans_only_the_rest=not R2.get("stopped") and 0 < R2["replanned"] < n, note_removed_when_done=gone,
             a_new_replan_starts_over=R3["replanned"] == n, reads_unchanged=rh == {p: v.get("rh") for p, v in Archive(a).names.items()} and ok)
    return crit_line(c, "%d pictures: planned again in the stopped run %d, in the next run %d" % (n, R1["replanned"], R2["replanned"]))


# ================================================================ real-picture corpus (C01-C04)
# A fixed, seeded sample of real Vault pictures, copied once (read-only, local only) by  imgarc_test.py --make-corpus  into
# arc/test/realcorpus/. Classes come from the file headers alone (kind by magic bytes; PNG colour type / bit depth / interlace /
# tRNS / animation / chunks after the image data / bytes after IEND; JPEG frame type and components; GIF version; WebP chunk;
# a name whose extension is another kind's). Up to 3 files per class of at most 6 MB, one picture of 8-20 MP, one small set of
# related pictures from sets/plan.json, and up to 3 groups of byte-identical copies. The tests read only hashes, headers,
# sizes and the readers' arrays; nobody looks at the pictures. Forms the Vault lacks (low-bit, 16-bit, tRNS, damage) are
# derived from corpus pictures at test time, and the synthetic tests above keep the remaining edge cases.
REALVAULT = os.environ.get("NVC_VAULT") or os.path.expanduser("~/Vault"); CORPUS = TD + "/realcorpus"; CSEED = 20261128; CMAX = 6 << 20
SOF = {0xC0: "base", 0xC1: "ext", 0xC2: "prog", 0xC3: "lossless", 0xC5: "dhier", 0xC6: "dprog", 0xC7: "dlossless", 0xC9: "arith", 0xCA: "arith-prog", 0xCB: "arith-lossless", 0xCD: "arith-dhier", 0xCE: "arith-dprog", 0xCF: "arith-dlossless"}
EXT = dict(png=(".png",), jpeg=(".jpg", ".jpeg", ".jpe", ".jfif"), gif=(".gif",), webp=(".webp",))


def _png_head(f, size):
    """IHDR and the chunk sequence (types only: the reader seeks over every chunk's data)."""
    o = 8; seq = []; ihdr = None
    while o + 8 <= size and len(seq) < 200000:
        f.seek(o); h = f.read(8)
        if len(h) < 8: break
        n, t = struct.unpack(">I4s", h)
        if t == b"IHDR" and n == 13: ihdr = f.read(13)
        seq.append(t); o += 12 + n
        if t == b"IEND": break
    if not ihdr: return None
    w, h, bd, ct, cm, fm, il = struct.unpack(">IIBBBBB", ihdr); idat = [i for i, t in enumerate(seq) if t == b"IDAT"]; ty = set(seq)
    runs = sum(1 for i in idat if i == 0 or seq[i - 1] != b"IDAT")
    late = bool(idat) and any(t not in (b"IDAT", b"IEND") for t in seq[idat[-1] + 1:])
    return dict(w=w, h=h, ct=ct, bd=bd, il=il, trns=b"tRNS" in ty, anim=b"acTL" in ty, runs=runs, late=late, tail=o < size, end=seq[-1:] == [b"IEND"])


def _jpeg_head(f):
    """(frame type, components) from the first SOF marker; the reader skips every segment by its length."""
    f.seek(2)
    for _ in range(400):
        b = f.read(2)
        if len(b) < 2 or b[0] != 0xFF: return "nosof", 0
        while b[1] == 0xFF:
            b = b[:1] + f.read(1)
        m = b[1]
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7: continue
        if m == 0xD9 or m == 0xDA: return "nosof", 0
        n = struct.unpack(">H", f.read(2))[0]
        if m in SOF:
            d = f.read(6); return SOF[m], d[5] if len(d) == 6 else 0
        f.seek(n - 2, 1)
    return "nosof", 0


def census(top):
    """Header-only records of every picture under top: dict(p, sz, ty, cls, w, h)."""
    out = []
    for d, dirs, fs in os.walk(top):
        dirs.sort()
        for nm in sorted(fs):
            q = os.path.join(d, nm)
            try:
                st = os.lstat(q)
                if not stat_isreg(st) or st.st_size == 0: continue
                fd = os.open(q, os.O_RDONLY)
                with os.fdopen(fd, "rb") as f:
                    b = f.read(32); ty = png.sniff(b); r = dict(p=os.path.relpath(q, top), sz=st.st_size, ty=ty)
                    if ty == "png":
                        h = _png_head(f, st.st_size)
                        if h is None: r["cls"] = "png damaged"
                        else:
                            r.update(w=h["w"], h=h["h"])
                            r["cls"] = "png ct%d bd%d" % (h["ct"], h["bd"]) + "".join(" " + k for k, v in (("interlaced", h["il"]), ("tRNS", h["trns"]), ("animated", h["anim"]), ("late-chunks", h["late"]),
                                                                                                        ("after-IEND", h["tail"]), ("split-IDAT", h["runs"] != 1), ("no-IEND", not h["end"])) if v)
                    elif ty == "jpeg": r["cls"] = "jpeg %s c%d" % _jpeg_head(f)
                    elif ty == "gif": r["cls"] = "gif " + b[3:6].decode("latin1")
                    elif ty == "webp": r["cls"] = "webp " + b[12:16].decode("latin1").strip()
                    else: continue
                    if not os.path.splitext(nm)[1].lower() in EXT[ty]: r["cls"] += " named " + (os.path.splitext(nm)[1].lower() or "(none)")
            except (OSError, struct.error):
                continue
            out.append(r)
    return out


def stat_isreg(st):
    return st.st_mode & 0o170000 == 0o100000


def _vread(rel):
    fd = os.open(os.path.join(REALVAULT, rel), os.O_RDONLY)
    with os.fdopen(fd, "rb") as f:
        return f.read()


def make_corpus():
    """Builds arc/test/realcorpus/ from the real Vault (read only, O_RDONLY). Deterministic for a given Vault: seeded choices over sorted lists."""
    import random
    assert fence.forbidden(CORPUS, around=True) is None and not fence.inside(CORPUS, REALVAULT), "the corpus must lie outside the Vault and ~/Sync"
    t0 = time.time(); recs = census(REALVAULT); rng = random.Random(CSEED); by = {}
    for r in recs: by.setdefault(r["cls"], []).append(r)
    pick = {}                                                       # rel -> roles

    def take(r, role):
        pick.setdefault(r["p"], set()).add(role)
    for c in sorted(by):
        small = [r for r in by[c] if r["sz"] <= CMAX] or [min(by[c], key=lambda r: (r["sz"], r["p"]))]
        for r in rng.sample(small, min(3, len(small))): take(r, "class")
    big = [r for r in recs if r["ty"] == "png" and r["cls"] in ("png ct2 bd8", "png ct6 bd8") and 8e6 <= r.get("w", 0) * r.get("h", 0) <= 20e6 and r["sz"] <= 48 << 20]
    if big: take(rng.choice(big), "big")
    known = {r["p"] for r in recs}; sets = []
    try:
        for s in json.load(open(ARC + "/../sets/plan.json"))["sets"]:
            rel = [os.path.relpath(x["p"], REALVAULT) for x in s["pics"]]
            if 3 <= len(rel) <= 6 and sum(x["sz"] for x in s["pics"]) <= 24 << 20 and all(x in known for x in rel): sets.append(rel)
    except (OSError, ValueError, KeyError):
        pass
    setrel = rng.choice(sorted(sets)) if sets else []
    for x in setrel: take(dict(p=x), "set")
    groups = {}
    for r in recs:
        if r["sz"] <= 4 << 20: groups.setdefault((r["ty"], r["sz"]), []).append(r["p"])
    cand = sorted(g for g in groups.values() if len(g) > 1); rng.shuffle(cand); dups = []; seen_ty = set()
    for g in cand[:400]:
        hs = {}
        for x in sorted(g): hs.setdefault(sha(_vread(x)), []).append(x)
        same = next((v for v in hs.values() if len(v) > 1), None); ty = png.sniff(_vread(g[0])[:16])
        if same and (ty not in seen_ty or len(dups) < 1):
            dups.append(same[:3]); seen_ty.add(ty)
            for x in same[:3]: take(dict(p=x), "dup%d" % len(dups))
        if len(dups) >= 3: break
    shutil.rmtree(CORPUS, ignore_errors=True); os.makedirs(CORPUS + "/files"); cls = {r["p"]: r["cls"] for r in recs}; man = []
    for rel in sorted(pick):
        b = _vread(rel); dst = os.path.join(CORPUS, "files", rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f: f.write(b)
        os.chmod(dst, 0o444); man.append(dict(p=rel, cls=cls[rel], roles=sorted(pick[rel]), sz=len(b), sh=sha(b)))
    counts = {c: len(v) for c, v in sorted(by.items())}
    json.dump(dict(made=time.strftime("%Y-%m-%d %H:%M:%S"), seed=CSEED, vault_pictures=len(recs), classes=counts, set=setrel, dups=dups, files=man), open(CORPUS + "/manifest.json", "w"), indent=1, ensure_ascii=False)
    print("corpus: %d files, %.1f MB, %d classes over %d Vault pictures, set of %d, %d duplicate groups [%.0f s]" % (len(man), sum(m["sz"] for m in man) / 1e6, len(counts), len(recs), len(setrel), len(dups), time.time() - t0))
    for c, n in counts.items(): print("  %6d  %s" % (n, c))


def manifest():
    return json.load(open(CORPUS + "/manifest.json"))


def C01():
    """The corpus is whole: every file has its recorded hash, is read-only, and every class the Vault census found has a file."""
    if not os.path.exists(CORPUS + "/manifest.json"):
        return False, "no corpus: run imgarc_test.py --make-corpus first (reads the Vault once, read-only)"
    M = manifest(); bad = []; ro = []
    for m in M["files"]:
        f = os.path.join(CORPUS, "files", m["p"])
        try:
            b = open(f, "rb").read()
        except OSError:
            bad.append(m["p"]); continue
        if sha(b) != m["sh"] or len(b) != m["sz"]: bad.append(m["p"])
        if os.stat(f).st_mode & 0o222: ro.append(m["p"])
    have = {m["cls"] for m in M["files"]}; lack = sorted(set(M["classes"]) - have)
    c = dict(hashes_and_sizes_match=not bad, files_read_only=not ro, every_census_class_has_a_file=not lack, a_set_of_related_pictures=len(M["set"]) >= 3, a_group_of_identical_copies=len(M["dups"]) >= 1)
    return crit_line(c, "%d files (%.1f MB) from %d Vault pictures in %d classes, made %s: %s" % (len(M["files"]), sum(m["sz"] for m in M["files"]) / 1e6, M["vault_pictures"], len(M["classes"]), M["made"],
                                                                                              "; ".join("%s %d" % kv for kv in M["classes"].items())))


CS = TD + "/c_src"; _cpack = {}


def _derived(M):
    """Files made from corpus pictures (their arrays, never looked at): {rel: (bytes, what is expected)}."""
    import random
    rng = random.Random(CSEED + 1); F = {}
    codable = []
    for m in M["files"]:
        if m["cls"] in ("png ct2 bd8", "png ct6 bd8") and "class" in m["roles"] and m["sz"] <= 4 << 20: codable.append(m)
    codable.sort(key=lambda m: m["p"]); jp = sorted((m for m in M["files"] if m["cls"].startswith("jpeg ") and " named " not in m["cls"]), key=lambda m: m["p"])
    base = rng.choice(codable); src = open(os.path.join(CORPUS, "files", base["p"]), "rb").read(); info, skel, mk, s = png.codable(src); F["_base"] = base["p"]
    i = len(src) - 12; assert src[i + 4:i + 8] == b"IEND"
    F["derived/meta.png"] = (src[:i] + ck(b"tEXt", b"Comment\0added by the test") + src[i:], "same samples, other skeleton")
    F["derived/rezip.png"] = (bytes(png.write1(skel, s, 1)), "same samples, same skeleton")
    e = s.copy(); h, w = e.shape[:2]; y, x = h // 2, w // 2; e[y:y + 24, x:x + 24, :3] ^= 0x5A; F["derived/edit.png"] = (bytes(png.write1(skel, e, 6)), "reference")
    F["derived/cut.png"] = (src[:len(src) // 2], ""); b = bytearray(src); n = struct.unpack(">I", src[8:12])[0]; b[8 + 8 + n] ^= 1; F["derived/bad_crc.png"] = (bytes(b), "wrong CRC")
    F["derived/png_named.jpg"] = (src, "png")
    crop = np.ascontiguousarray(s[:160, :192, :3]); g = np.ascontiguousarray(crop.mean(axis=2).astype(np.uint8))
    bq = io.BytesIO(); Image.fromarray(crop).quantize(16).save(bq, "PNG"); F["derived/pal4.png"] = (bq.getvalue(), "colour type 3 with 4 bits")
    bq = io.BytesIO(); Image.fromarray(crop).quantize(4).save(bq, "PNG"); F["derived/pal2.png"] = (bq.getvalue(), "colour type 3 with 2 bits")
    v = np.pad(g >> 6, ((0, 0), (0, -g.shape[1] % 4))); v = (v[:, 0::4] << 6) | (v[:, 1::4] << 4) | (v[:, 2::4] << 2) | v[:, 3::4]      # 2-bit grey, 4 pixels a byte
    rows = b"".join(b"\0" + v[r].tobytes() for r in range(len(v)))
    F["derived/grey2.png"] = (mkpng(g.shape[1], g.shape[0], 2, 0, rows), "colour type 0 with 2 bits")
    F["derived/rgb16.png"] = (mkpng(crop.shape[1], crop.shape[0], 16, 2, b"".join(b"\0" + (crop[r].astype(">u2") * 257).tobytes() for r in range(crop.shape[0]))), "colour type 2 with 16 bits")
    F["derived/trns.png"] = (P(crop, "RGB", transparency=(0, 0, 0)), "tRNS")
    j = open(os.path.join(CORPUS, "files", rng.choice(jp)["p"]), "rb").read()
    F["derived/jpeg_cut.jpg"] = (j[:len(j) * 3 // 5], "bytes"); F["derived/jpeg_tail.jpg"] = (j + noise(1000, 31).tobytes(), "bytes")
    return F


def _c_src():
    """arc/test/c_src: the corpus (hard links of the read-only files) under real/, the derived files under derived/."""
    M = manifest(); shutil.rmtree(CS, ignore_errors=True)
    for m in M["files"]:
        d = os.path.join(CS, "real", m["p"]); os.makedirs(os.path.dirname(d), exist_ok=True); os.link(os.path.join(CORPUS, "files", m["p"]), d)
    F = _derived(M)
    for k, v in F.items():
        if k != "_base": put(CS, k, v[0])
    return M, F


def cpack():
    """The corpus packed once per process (effort 3: sizes do not matter here, identity does)."""
    if not _cpack:
        M, F = _c_src(); a = fresh("c_arc"); t0 = time.time()
        rc, R = J("-a", a, "--cache", TD + "/c_cache", "-o", "effort=3", "pack", CS, "--root", CS); _cpack.update(M=M, F=F, a=a, rc=rc, R=R, t=time.time() - t0)
    return _cpack


def codable_cls(cls):
    """A census class that 3.4 a-d accepts (from the header facts alone)."""
    w = cls.split(" named ")[0].split()
    return w[0] == "png" and len(w) >= 3 and (int(w[1][2:]), int(w[2][2:])) in png.PROVEN and not {"tRNS", "animated", "split-IDAT", "no-IEND"} & set(w[3:])


def C02():
    """Every corpus picture round-trips: byte-identical for everything stored as bytes (JPEG through JPEG XL included), same picture (section 7)
    for pixel-coded PNGs, also through get --png zlib:6 and the stand-alone checker; every codable real PNG is pixel-coded."""
    if not os.path.exists(CORPUS + "/manifest.json"): return False, "no corpus"
    import collections
    X = cpack(); a = X["a"]; A = Archive(a); rcv, V = J("-a", a, "verify", "--full", "--against", CS); bad = []; kinds = {}; notpix = []
    for m in X["M"]["files"]:
        p = "real/" + m["p"]; src = open(os.path.join(CS, p), "rb").read()
        if p not in A.names: bad.append((m["p"], "no name")); continue
        st = A.stat(p); r = A.read(p); kinds.setdefault(m["cls"], collections.Counter())["%s c%s" % (st["kind"], st["codec"])] += 1
        if st["kind"] == "png":
            if not png.same_picture(src, r)[0] or sha(r) != A.names[p]["rh"] or A.names[p]["sh"] != m["sh"]: bad.append((m["p"], "png differs"))
        elif r != src: bad.append((m["p"], "bytes differ"))
        if codable_cls(m["cls"]) and st["kind"] != "png": notpix.append(m["p"])
    g = fresh("c_get"); rcg, G = J("-a", a, "get", "real", "--to", g); exp = []
    for m in X["M"]["files"]:
        p = "real/" + m["p"]; src = open(os.path.join(CS, p), "rb").read(); out = open(os.path.join(g, p), "rb").read()
        if not (png.same_picture(src, out)[0] if A.names[p]["k"] == "png" else out == src): exp.append(m["p"])
    shutil.rmtree(g, ignore_errors=True); r = subprocess.run(PY + [os.path.join(HERE, "imgarc_check.py"), a], capture_output=True, text=True)
    jx = [A.stat("real/" + m["p"])["codec"] for m in X["M"]["files"] if m["cls"].startswith("jpeg ")]
    c = dict(pack_exit0=X["rc"] == 0, verify_full_against_exit0=rcv == 0 and V["identical"] == V["names"] and not V["differs"], every_corpus_file_identical=not bad, every_get_identical=rcg == 0 and not exp,
             every_codable_real_png_pixel_coded=not notpix, checker_exit0=r.returncode == 0, most_jpegs_as_jpeg_xl=jx.count(18) * 10 >= len(jx) * 9)
    st = Archive(a).stats(); n = len(X["M"]["files"])
    return crit_line(c, "%d real files (+%d derived) packed in %.0f s, %.1f -> %.1f MB; %d of %d JPEG as JPEG XL; by class: %s; bad %s %s %s" % (
        n, len(X["F"]) - 1, X["t"], st["original"] / 1e6, objbytes(a) / 1e6, jx.count(18), len(jx), "; ".join("%s: %s" % (k, ", ".join("%s x%d" % kv for kv in sorted(v.items()))) for k, v in sorted(kinds.items())), bad[:4], notpix[:4], exp[:4]))


def C03():
    """Dedup and references on real pictures: identical copies share one object; a copy with another text chunk shares the samples but not the skeleton;
    a re-deflated copy shares both; an edited copy is stored as a small difference from its original; a real set costs no more with references than without."""
    if not os.path.exists(CORPUS + "/manifest.json"): return False, "no corpus"
    X = cpack(); A = Archive(X["a"]); M = X["M"]; o = "real/" + X["F"]["_base"]; nm = A.names; out = {}
    dup_ok = all(len({(nm["real/" + p]["k"], nm["real/" + p]["o"], nm["real/" + p]["r"]) for p in g}) == 1 for g in M["dups"])
    meta = nm["derived/meta.png"]; rez = nm["derived/rezip.png"]; ed = A.stat("derived/edit.png"); ob = A.stat(o)
    meta_ok = meta["k"] == "png" and meta["o"] == nm[o]["o"] and meta["m"] != nm[o]["m"]; rez_ok = rez["k"] == "png" and (rez["o"], rez["r"], rez["m"]) == (nm[o]["o"], nm[o]["r"], nm[o]["m"])
    ke, ko = A._okey(nm["derived/edit.png"]), A._okey(nm[o]); ce, co = A.chain(ke), A.chain(ko)            # the planner picks the direction: either one may be the base
    dep, top = (ke, ko) if ko in ce[1:] else (ko, ke) if ke in co[1:] else (None, None)
    ref_ok = dep is not None and A.reps[dep]["rec"]["sz"] * 4 < A.reps[top]["rec"]["sz"]; chain = [dep or ke]
    sa = [fresh("c_set%d" % ch) for ch in (0, 1)]; sz = []
    for ch, a in zip((0, 1), sa):
        rc, R = J("-a", a, "--cache", TD + "/c_cache", "-o", "effort=3", "-o", "chain=%d" % ch, "pack", *[os.path.join(CS, "real", p) for p in M["set"]], "--root", CS); ok = J("-a", a, "verify", "--against", CS, "--subset")[0] == 0
        sz.append((rc == 0 and ok, objbytes(a), max(depths(a).values()) if Archive(a).names else -1))
    set_ok = sz[0][0] and sz[1][0] and sz[0][2] == 0 and sz[1][1] <= sz[0][1]
    c = dict(identical_copies_one_object=dup_ok, other_text_chunk_same_samples_other_skeleton=meta_ok, redeflated_same_samples_same_skeleton=rez_ok, edited_copy_a_small_reference=ref_ok, real_set_not_larger_with_references=set_ok)
    return crit_line(c, "%d groups of identical copies; edited copy and original: %s stored on the other, %d bytes against %d for the whole; real set of %d: chain 0 %d bytes, chain 1 %d bytes (deepest %d)" % (
        len(M["dups"]), "none" if dep is None else "the edit" if dep == ke else "the original", A.reps[chain[0]]["rec"]["sz"], A.reps[top or ko]["rec"]["sz"], len(M["set"]), sz[0][1], sz[1][1], sz[1][2]))


def C04():
    """Refusals on real data: damaged, low-bit, 16-bit and tRNS PNGs made from a corpus picture are stored as files, byte-identical, with their reason;
    damaged JPEGs come back byte-identical; a PNG named .jpg is still pixel-coded; an archive inside the source tree is refused and writes nothing."""
    if not os.path.exists(CORPUS + "/manifest.json"): return False, "no corpus"
    X = cpack(); A = Archive(X["a"]); why = dict(X["R"]["png_as_bytes"]); bad = []; hdr = {}
    for k, (b, want) in ((k, v) for k, v in X["F"].items() if k != "_base"):
        if want in ("same samples, other skeleton", "same samples, same skeleton", "reference"): continue
        st = A.stat(k); r = A.read(k)
        if want == "png":
            if st["kind"] != "png" or not png.same_picture(b, r)[0]: bad.append(k)
        elif want == "bytes":
            if r != b: bad.append(k)
        else:
            if b[:8] == png.SIG: hdr[k] = "ct%d bd%d" % (b[25], b[24])
            if st["kind"] != "file" or r != b or k not in why or want not in why[k]: bad.append((k, st["kind"], why.get(k)))
    fix = dict(pal4="ct3 bd4", pal2="ct3 bd2", grey2="ct0 bd2", rgb16="ct2 bd16")
    fixtures = all(hdr.get("derived/%s.png" % k) == v for k, v in fix.items())
    inner = CS + "/inner_arc"; rc, R = J("-a", inner, "pack", CS, "--root", CS)
    c = dict(refused_forms_stored_as_files_with_reason=not bad, fixtures_have_the_intended_header=fixtures, archive_inside_source_refused=rc != 0 and not os.path.exists(inner))
    return crit_line(c, "derived files %s; reasons %s; archive inside the source: exit %s %s" % (hdr, {k: v for k, v in why.items() if k.startswith("derived/")}, rc, str(R)[:120] if rc else "", ) + (" bad %s" % bad if bad else ""))


CORPUS_TESTS = [("C01", C01), ("C02", C02), ("C03", C03), ("C04", C04)]


FIXES = [("F%02d" % i, globals()["F%02d" % i]) for i in range(1, 24)]


UNIT = [("T01", T01), ("T02", T02), ("T03", T03), ("T04", T04), ("T05", T05), ("T06", T06), ("T07", T07), ("T08", T08), ("T09", T09), ("T10", T10), ("T11", T11), ("T12", T12), ("T13", T13), ("T14", T14), ("T15", T15), ("T16", T16), ("T17", T17),
        ("T18", T18), ("T19", T19), ("TG", Tgate)] + FIXES + CORPUS_TESTS


def main():
    if "--make-corpus" in sys.argv:
        make_corpus(); return 0
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None; tests = UNIT
    if REAL:
        import imgarc_real
        tests = imgarc_real.TESTS
    rep = os.environ.get("IMGARC_TEST_REPORT") or os.path.join(BUILD if REAL else TD, "report.json"); os.makedirs(os.path.dirname(rep), exist_ok=True)
    try:
        done = json.load(open(rep))
    except (OSError, ValueError):
        done = {}
    rc = 0
    for name, fn in tests:
        if only and name not in only: continue
        t0 = time.time()
        try:
            ok, detail = fn()
        except Exception as e:
            import traceback
            ok, detail = False, "EXCEPTION %s\n%s" % (repr(e)[:300], traceback.format_exc()[-1500:])
        print("%s %s%s %s  [%.0f s]" % (name, "PASS" if ok else "FAIL", "" if ok else ":", detail, time.time() - t0), flush=True)
        done[name] = dict(result="PASS" if ok else "FAIL", detail=detail, seconds=round(time.time() - t0, 1), at=time.strftime("%Y-%m-%d %H:%M:%S")); json.dump(done, open(rep, "w"), indent=1); rc = rc or (0 if ok else 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
