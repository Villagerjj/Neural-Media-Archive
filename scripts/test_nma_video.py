#!/usr/bin/env python3
"""Self-contained tests for nvc.nma.video: NVBV seekable container, remux-twin
packet dedup, variant-pair detection, and FUSE View integration."""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc.imgarc import Archive
from nvc.nma import mount as nma_mount
from nvc.nma import video as V


def make_synth_video(out_path, duration=6, extra_vf=None, audio_freq=440, container_extra=()):
    vf = "testsrc2=size=320x180:rate=30" + ("," + extra_vf if extra_vf else "")
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", vf,
        "-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=44100",
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        *container_extra, out_path,
    ]
    subprocess.run(cmd, check=True)


def run_tests():
    tmp = tempfile.mkdtemp(prefix="nma_video_test_")
    try:
        # 1. NVBV seekable container round-trip & random seek
        nvbv = os.path.join(tmp, "clip.nvbv")
        frames = [
            dict(data=b"BLK_KEY_0_" + bytes(range(64)), disp=0, key=True, show=True),
            dict(data=b"BLK_FRM_1_" + b"a" * 33, disp=4, key=False, show=True),
            dict(data=b"BLK_FRM_2_" + b"b" * 21, disp=2, key=False, show=True, xref=True),
            dict(data=b"BLK_KEY_3_" + b"c" * 77, disp=16, key=True, show=True),
            dict(data=b"BLK_FRM_4_" + b"d" * 19, disp=18, key=False, show=False),
        ]
        aud = b"FAKE_M4A_AUDIO_STREAM_BYTES" * 10
        info = V.write_nvbv(nvbv, dict(w=1280, h=720, row="M2s3vk0x2wtp7+fm", struct="G16q2ETK4DV"), frames, audio_bytes=aud)
        assert info["frames"] == 5 and info["keyframes"] == 2
        with V.NVBVReader(nvbv) as r:
            assert len(r.entries) == 5
            assert r.keyframe_for_disp(0) == 0
            assert r.keyframe_for_disp(5) == 0
            assert r.keyframe_for_disp(16) == 3
            assert r.keyframe_for_disp(20) == 3
            for i, fr in enumerate(frames):
                assert r.frame_bytes(i) == fr["data"]
            assert r.entries[2]["xref"] is True
            assert r.entries[4]["show"] is False
            assert r.audio_bytes() == aud
        print("PASS 1/4: NVBV seekable container pack / seek / read")

        # 2. Remux-twin packet dedup + variant-pair scanner
        src = os.path.join(tmp, "src")
        os.makedirs(os.path.join(src, "ArtistA"), exist_ok=True)
        os.makedirs(os.path.join(src, "ArtistB"), exist_ok=True)
        v1 = os.path.join(src, "ArtistA", "anim.mp4")
        v1_twin = os.path.join(src, "ArtistA", "anim-Fixed.mov")
        v1_variant = os.path.join(src, "ArtistA", "anim-mus.mp4")
        v2_other = os.path.join(src, "ArtistB", "other.mp4")

        make_synth_video(v1, duration=6, audio_freq=440)
        # Remux twin: exact same H.264 + AAC packets in a .mov container with metadata
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", v1, "-c", "copy", "-metadata", "comment=remux-twin", v1_twin],
            check=True,
        )
        assert V.sha256_file(v1) != V.sha256_file(v1_twin), "containers must differ in bytes"
        assert V.video_stream_packet_hash(v1) == V.video_stream_packet_hash(v1_twin), "coded video packets must match"

        # Variant pair: tiny corner box added + different audio (different file & packets, same visual frames)
        make_synth_video(v1_variant, duration=6, extra_vf="drawbox=x=0:y=0:w=24:h=16:color=white@0.8:t=fill", audio_freq=660)
        # Different video in another folder
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "lavfi", "-i", "mandelbrot=size=320x180:rate=30",
                "-t", "6", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", v2_other,
            ],
            check=True,
        )

        scan = V.scan_video_dedup_candidates(src, same_folder_only=True, min_match_frac=0.65)
        assert len(scan["remux_twins"]) == 1, scan
        assert len(scan["variant_pairs"]) == 1, scan
        vp = scan["variant_pairs"][0]
        assert {vp["provider"], vp["leecher"]} == {"ArtistA/anim.mp4", "ArtistA/anim-mus.mp4"} or \
               {vp["provider"], vp["leecher"]} == {"ArtistA/anim-Fixed.mov", "ArtistA/anim-mus.mp4"}, vp
        print(f"PASS 2/4: dedup scanner (remux_twins=1, variant_pairs=1, match_frac={vp['match_frac']}, rmse={vp['mean_rmse']})")

        # 3. Store both remux twins in VideoStore -> single coded video stream stored once
        plain = os.path.join(tmp, "plain")
        cache = os.path.join(tmp, "cache")
        Archive.create(plain, "balanced").close()
        vs = V.VideoStore(plain, cache)
        m1 = vs.store_remux_twin("ArtistA/anim.mp4", v1)
        m2 = vs.store_remux_twin("ArtistA/anim-Fixed.mov", v1_twin)
        assert m1["video_sha"] == m2["video_sha"]
        objs = list(vs.objects())
        v_objs = [o for o in objs if o[0].endswith((".mp4", ".mkv"))]
        assert len(v_objs) == 1 and v_objs[0][1] == "provider", objs
        rebuilt_twin = vs.built("ArtistA/anim-Fixed.mov")
        assert V.video_stream_packet_hash(rebuilt_twin) == V.video_stream_packet_hash(v1_twin)
        assert V.audio_stream_packet_hash(rebuilt_twin) == V.audio_stream_packet_hash(v1_twin)
        print("PASS 3/4: remux-twin VideoStore deduplicates coded stream & rebuilds packet-identically")

        # 4. FUSE View integration (getattr / readdir / open / read without kernel mount)
        view = nma_mount.View(plain, cache=cache)
        try:
            root_entries = view.readdir("/", 0)
            assert "ArtistA" in root_entries, root_entries
            sub_entries = view.readdir("/ArtistA", 0)
            assert "anim.mp4" in sub_entries and "anim-Fixed.mov" in sub_entries, sub_entries
            st = view.getattr("/ArtistA/anim-Fixed.mov")
            assert st["st_size"] == m2["size"]
            head = view.read("/ArtistA/anim-Fixed.mov", 32, 0, 0)
            assert len(head) == 32
        finally:
            view.destroy("/")
        print("PASS 4/4: nma.mount.View serves VideoStore entries cleanly alongside imgarc")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
