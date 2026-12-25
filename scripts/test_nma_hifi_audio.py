#!/usr/bin/env python3
"""Self-contained end-to-end test for the .nms / .nms3 Hi-Fi Lossless Audio Archive Engine.

Tests:
  1. Pure-Python FLAC metadata parsing, PICTURE album art dedup (.pic and .pic.xz), and zero-decode splice.
  2. Binary loop coding: SEG_FLAC, SEG_LOOP_COPY, SEG_LOOP_DELTA.
  3. Diverse synthetic multi-format music library covering:
       - 16-bit 44.1 kHz stereo dithered loop (SEG_LOOP_DELTA + .pic.xz art)
       - 16-bit 32 kHz stereo exact verbatim loop (SEG_LOOP_COPY + shared cover art)
       - 16-bit 22.05 kHz mono exact verbatim loop (SEG_LOOP_COPY + shared cover art)
       - 24-bit 96 kHz stereo Hi-Res track (shared cover art)
       - Cross-track exact PCM duplicate with different Vorbis tags and cover art (pcm_ref)
  4. Full mount.View FUSE interface verification (getattr, readdir, open, read) + flac -t + metaflac + ffprobe!
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from PIL import Image  # noqa: E402
from nvc.imgarc import Archive as ImgArchive  # noqa: E402
from nvc.nma import hifi_audio as H  # noqa: E402
from nvc.nma import mount as nma_mount  # noqa: E402


def run(cmd, check=True):
    r = subprocess.run(cmd, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {cmd}\nstderr={r.stderr.decode(errors='replace')[:400]}")
    return r


def get_vorbis_tags(flac_path: str) -> list:
    r = run(["metaflac", "--export-tags-to=-", flac_path])
    return sorted(r.stdout.decode("utf-8", errors="replace").splitlines())


def _save_flac(path: str, pcm: np.ndarray, sr: int, bits: int, title: str, album: str, art_spec: str | None = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw_flac = H.encode_pcm_flac(pcm, sr, bits, level=5, strip=False)
    with open(path, "wb") as f:
        f.write(raw_flac)
    cmd = ["metaflac", f"--set-tag=TITLE={title}", f"--set-tag=ALBUM={album}", "--set-tag=ARTIST=NMA Test Suite"]
    if art_spec:
        cmd.append(f"--import-picture-from={art_spec}")
    cmd.append(path)
    run(cmd)
    return path


def make_synthetic_delta_and_xz_art(work_dir: str):
    """Create a synthetic 16-bit stereo track with a slight dithered loop (SEG_LOOP_DELTA)
    and embed compressible BMP cover art (.pic.xz compression)."""
    sr = 44100
    rng = np.random.default_rng(42)
    n_loop = sr * 12
    raw_l = rng.integers(-18000, 18000, size=n_loop, dtype=np.int32)
    raw_r = rng.integers(-18000, 18000, size=n_loop, dtype=np.int32)
    t = np.arange(n_loop, dtype=np.float64) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 0.65 * t) * np.cos(2 * np.pi * 1.9 * t)
    k = np.array([0.25, 0.5, 0.25])
    a = np.stack([
        (np.convolve(raw_l, k, mode="same") * env).astype(np.int32),
        (np.convolve(raw_r, k, mode="same") * env).astype(np.int32),
    ], axis=1)
    noise = rng.integers(-1, 2, size=a.shape, dtype=np.int32)
    intro = (rng.integers(-12000, 12000, size=(sr * 2, 2), dtype=np.int32) // 2)
    outro = (rng.integers(-12000, 12000, size=(sr * 2, 2), dtype=np.int32) // 3)
    pcm = np.concatenate([intro, a, a + noise, outro], axis=0)

    im = Image.new("RGB", (128, 128), (24, 90, 210))
    bmp_path = os.path.join(work_dir, "cover.bmp")
    im.save(bmp_path, format="BMP")
    return _save_flac(
        os.path.join(work_dir, "synth_delta.flac"),
        pcm, sr, 16,
        title="Synthetic Delta Loop Test",
        album="Synthetic Suite",
        art_spec=f"3|image/bmp|Cover Art|128x128x24|{bmp_path}",
    )


def make_synthetic_music_library(lib_dir: str) -> list[str]:
    """Create a diverse 5-track synthetic FLAC library covering loops, mono, 96k/24b, shared art, and pcm_ref."""
    rng = np.random.default_rng(123)
    art_jpg = os.path.join(lib_dir, "_shared_cover.jpg")
    art_img = Image.fromarray(rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8))
    art_img.save(art_jpg, format="JPEG", quality=92)
    art_spec = f"3|image/jpeg|Shared Album Art|256x256x24|{art_jpg}"

    rels = []

    # 1. 32 kHz 16-bit stereo exact loop with realistic amplitude envelope (SEG_LOOP_COPY)
    sr1 = 32000
    t1 = np.arange(sr1 * 8, dtype=np.float64) / sr1
    env1 = 0.50 + 0.50 * np.sin(2 * np.pi * 0.75 * t1) * np.cos(2 * np.pi * 1.6 * t1)
    loop1 = (rng.integers(-15000, 15000, size=(sr1 * 8, 2), dtype=np.int32) * env1[:, None]).astype(np.int32)
    intro1 = rng.integers(-8000, 8000, size=(sr1 * 2, 2), dtype=np.int32)
    pcm1 = np.concatenate([intro1, loop1, loop1], axis=0)
    r1 = "AlbumA/01_stereo_loop.flac"
    _save_flac(os.path.join(lib_dir, r1), pcm1, sr1, 16, "Stereo Loop", "Album A", art_spec)
    rels.append(r1)

    # 2. 22.05 kHz 16-bit mono exact loop with amplitude envelope (SEG_LOOP_COPY + shared art)
    sr2 = 22050
    t2 = np.arange(sr2 * 8, dtype=np.float64) / sr2
    env2 = 0.55 + 0.45 * np.sin(2 * np.pi * 0.9 * t2)
    loop2 = (rng.integers(-14000, 14000, size=(sr2 * 8, 1), dtype=np.int32) * env2[:, None]).astype(np.int32)
    pcm2 = np.concatenate([loop2, loop2], axis=0)
    r2 = "AlbumA/02_mono_loop.flac"
    _save_flac(os.path.join(lib_dir, r2), pcm2, sr2, 16, "Mono Loop", "Album A", art_spec)
    rels.append(r2)

    # 3. 96 kHz 24-bit stereo Hi-Res track (shared art)
    sr3 = 96000
    t3 = np.arange(sr3 * 2, dtype=np.float64) / sr3
    sig_l = (np.sin(2 * np.pi * 440.0 * t3) * 3_500_000 + rng.integers(-4000, 4000, size=t3.size)).astype(np.int32)
    sig_r = (np.cos(2 * np.pi * 554.37 * t3) * 3_200_000 + rng.integers(-4000, 4000, size=t3.size)).astype(np.int32)
    pcm3 = np.stack([sig_l, sig_r], axis=1)
    r3 = "HiRes/01_hires_96k24b.flac"
    _save_flac(os.path.join(lib_dir, r3), pcm3, sr3, 24, "Hi-Res 96k/24b", "Hi-Res Master", art_spec)
    rels.append(r3)

    # 4 & 5. Cross-track exact PCM duplicate pair with different tags & album names (triggers pcm_ref!)
    sr4 = 44100
    t4 = np.arange(sr4 * 4, dtype=np.float64) / sr4
    pcm4 = np.stack([
        (np.sin(2 * np.pi * 220.0 * t4) * 14000 + rng.integers(-500, 500, size=t4.size)).astype(np.int32),
        (np.sin(2 * np.pi * 330.0 * t4) * 14000 + rng.integers(-500, 500, size=t4.size)).astype(np.int32),
    ], axis=1)
    r4 = "AlbumA/03_original_mix.flac"
    r5 = "Compilation/01_compilation_retag.flac"
    _save_flac(os.path.join(lib_dir, r4), pcm4, sr4, 16, "Original Mix", "Album A", art_spec)
    _save_flac(os.path.join(lib_dir, r5), pcm4, sr4, 16, "Compilation Version", "Greatest Hits", None)
    rels.extend([r4, r5])

    os.unlink(art_jpg)
    return rels


def verify_rebuilt_flac_full(orig_path: str, rebuilt_path: str, label: str):
    """Verify flac -t, 100% bit-exact PCM SHA-256, STREAMINFO MD5, Vorbis tags, PICTURE blocks, ffprobe."""
    run(["flac", "-t", "--silent", rebuilt_path])
    _, orig_raw, orig_hdr = H.decode_flac_file_pcm(orig_path)
    _, reb_raw, reb_hdr = H.decode_flac_file_pcm(rebuilt_path)
    assert H.sha256_bytes(orig_raw) == H.sha256_bytes(reb_raw), f"{label}: PCM SHA-256 mismatch!"
    assert reb_hdr["streaminfo"]["pcm_md5"] == H.md5_bytes(orig_raw), f"{label}: STREAMINFO MD5 mismatch!"
    assert reb_hdr["streaminfo"]["sr"] == orig_hdr["streaminfo"]["sr"]
    assert reb_hdr["streaminfo"]["ch"] == orig_hdr["streaminfo"]["ch"]
    assert reb_hdr["streaminfo"]["bits"] == orig_hdr["streaminfo"]["bits"]
    assert reb_hdr["streaminfo"]["total_samples"] == orig_hdr["streaminfo"]["total_samples"]
    assert reb_hdr["preserved"] == orig_hdr["preserved"], f"{label}: preserved metadata blocks differ!"
    assert get_vorbis_tags(rebuilt_path) == get_vorbis_tags(orig_path), f"{label}: Vorbis tags mismatch!"
    p_orig = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", orig_path]).stdout)
    p_reb = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", rebuilt_path]).stdout)
    assert len(p_reb["streams"]) == len(p_orig["streams"]), f"{label}: ffprobe stream count mismatch!"


def main():
    with tempfile.TemporaryDirectory(prefix="test_nms_py_") as tmp:
        plain = os.path.join(tmp, "plain")
        cache = os.path.join(tmp, "cache")
        synth_dir = os.path.join(tmp, "synth")
        lib_dir = os.path.join(tmp, "library")
        reb_dir = os.path.join(tmp, "rebuilt")
        for d in (plain, cache, synth_dir, lib_dir, reb_dir):
            os.makedirs(d, exist_ok=True)

        arc = ImgArchive.create(plain)
        arc.close()

        store = H.AudioNmsStore(plain, cache=cache)

        # 1. Test synthetic SEG_LOOP_DELTA + .pic.xz album art + cross-track pcm_ref with different tags
        print("=== 1. Testing synthetic SEG_LOOP_DELTA + .pic.xz art + pcm_ref ===", flush=True)
        synth_flac = make_synthetic_delta_and_xz_art(synth_dir)
        m_synth = store.store_flac("Synth/delta_loop.flac", synth_flac, verify=True)
        assert m_synth["audio_mode"] == "nms_loop", f"expected nms_loop, got {m_synth['audio_mode']}"
        pic_blks = [b for b in m_synth["meta_blocks"] if b["type"] == H.FLAC_META_PICTURE]
        assert len(pic_blks) == 1 and pic_blks[0]["art_xz"] is True, f"expected .pic.xz compression, got {pic_blks}"

        synth_copy = os.path.join(synth_dir, "synth_delta_retag.flac")
        shutil.copyfile(synth_flac, synth_copy)
        run(["metaflac", "--remove", "--block-type=PICTURE", synth_copy])
        run(["metaflac", "--remove-tag=TITLE", "--set-tag=TITLE=Alternate Tag Copy", synth_copy])
        m_synth_ref = store.store_flac("Synth/delta_loop_retag.flac", synth_copy, verify=True)
        assert m_synth_ref["audio_mode"] == "pcm_ref" and m_synth_ref["obj_ext"] == "nms"
        assert m_synth_ref["stored_bytes"] == 0
        assert m_synth_ref["obj_sha"] == m_synth["obj_sha"]

        for rel, orig in [("Synth/delta_loop.flac", synth_flac), ("Synth/delta_loop_retag.flac", synth_copy)]:
            out_f = os.path.join(reb_dir, os.path.basename(rel))
            store.rebuild_to_file(rel, out_f, verify=True)
            verify_rebuilt_flac_full(orig, out_f, rel)
        print("  [OK] SEG_LOOP_DELTA + .pic.xz art + pcm_ref->.nms passed 100% bit-exact!", flush=True)

        # 2. Test parallel batch encoder on diverse synthetic multi-format music library
        print("\n=== 2. Testing parallel pack_music_folder on synthetic multi-format library ===", flush=True)
        sample_rels = make_synthetic_music_library(lib_dir)
        lib_plain = os.path.join(tmp, "lib_plain")
        lib_cache = os.path.join(tmp, "lib_cache")
        os.makedirs(lib_plain, exist_ok=True)
        os.makedirs(lib_cache, exist_ok=True)
        arc2 = ImgArchive.create(lib_plain)
        arc2.close()

        sstore = H.AudioNmsStore(lib_plain, cache=lib_cache)
        stats = sstore.pack_music_folder(lib_dir, workers=2, only_paths=sample_rels, verify=True)
        print(json.dumps(stats, indent=2), flush=True)

        assert stats["tracks"] == len(sample_rels)
        assert stats["nms_loop_count"] >= 2, f"expected >= 2 nms_loop tracks, got {stats['nms_loop_count']}"
        assert stats["pcm_ref_count"] >= 1, f"expected >= 1 cross-track pcm_ref, got {stats['pcm_ref_count']}"
        assert stats["art_saved_bytes"] > 0, "expected album art deduplication savings"

        # 3. Verify EVERY track served via mount.View (getattr, readdir, open, read)
        print("\n=== 3. Verifying mount.View FUSE serving for all library tracks ===", flush=True)
        view = nma_mount.View(lib_plain, cache=lib_cache)
        try:
            for rel in sample_rels:
                orig = os.path.join(lib_dir, rel)
                st = view.getattr("/" + rel)
                assert stat.S_ISREG(st["st_mode"])
                fh = view.open("/" + rel, os.O_RDONLY)
                assert isinstance(fh, int) and fh >= 0
                sz = st["st_size"]
                out_f = os.path.join(reb_dir, hashlib.sha256(rel.encode()).hexdigest()[:12] + ".flac")
                try:
                    with open(out_f, "wb") as fo:
                        off = 0
                        while off < sz:
                            chunk = view.read("/" + rel, 1 << 20, off, fh)
                            if not chunk:
                                break
                            fo.write(chunk)
                            off += len(chunk)
                finally:
                    view.release("/" + rel, fh)
                assert os.path.getsize(out_f) == sz, f"mount.View size mismatch on {rel}"
                verify_rebuilt_flac_full(orig, out_f, rel)
        finally:
            view.destroy("/")

        saved_mb = (stats["orig_bytes"] - stats["total_stored_bytes"]) / 1e6
        pct = 100.0 * saved_mb / max(stats["orig_bytes"] / 1e6, 1e-9)
        print(
            f"\n[ALL PYTHON NMS TESTS PASSED!] "
            f"{len(sample_rels)} tracks: {stats['orig_bytes']/1e6:.2f} MB -> {stats['total_stored_bytes']/1e6:.2f} MB "
            f"(saved {saved_mb:.2f} MB / {pct:.1f}%! art_saved={stats['art_saved_bytes']/1e6:.2f} MB, "
            f"loop_saved={stats['loop_saved_bytes']/1e6:.2f} MB, pcm_ref_saved={stats['pcm_ref_saved_bytes']/1e6:.2f} MB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
