#!/usr/bin/env python3
"""Verify parallel whole-Vault encoder (nvc.nma.vault_encode) end-to-end:
  - 2 unique providers encoded in parallel workers (BLKC_THREADS=1, BLK_WAVEPAR=0)
  - 1 byte-identical duplicate + 1 remux twin linked at zero encode cost
  - 1 variant pair encoded as LOAD_FILE cross-file delta against its provider
  - Resumability check (second run skips 100% of already-encoded videos)
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc.imgarc import Archive
from nvc.nma import config as nma_cfg
from nvc.nma import mount as nma_mount
from nvc.nma import vault_encode as VE
from nvc.nma import video as V


def make_clip(out_path, src_expr="testsrc2=size=160x128:rate=30", extra_vf=None, audio_freq=440, dur=5):
    vf = src_expr + ("," + extra_vf if extra_vf else "")
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", vf,
        "-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=44100",
        "-t", str(dur),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", out_path,
    ], check=True)


def run_test():
    tmp = tempfile.mkdtemp(prefix="nma_vault_enc_")
    try:
        src = os.path.join(tmp, "src")
        plain = os.path.join(tmp, "plain")
        cache = os.path.join(tmp, "cache")
        os.makedirs(os.path.join(src, "ArtistA"), exist_ok=True)
        os.makedirs(os.path.join(src, "ArtistB"), exist_ok=True)
        os.makedirs(os.path.join(src, "Favs"), exist_ok=True)
        Archive.create(plain, "balanced").close()

        v_a = os.path.join(src, "ArtistA", "anim.mp4")
        v_a_dup = os.path.join(src, "Favs", "anim.mp4")
        v_a_twin = os.path.join(src, "ArtistA", "anim-Fixed.mov")
        v_a_var = os.path.join(src, "ArtistA", "anim-mus.mp4")
        v_b = os.path.join(src, "ArtistB", "other.mp4")

        make_clip(v_a, src_expr="testsrc2=size=160x128:rate=30", audio_freq=440, dur=5)
        shutil.copy2(v_a, v_a_dup)
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", v_a, "-c", "copy", "-metadata", "title=twin", v_a_twin], check=True)
        make_clip(v_a_var, src_expr="testsrc2=size=160x128:rate=30", extra_vf="drawbox=x=4:y=100:w=40:h=16:color=white@0.9:t=fill", audio_freq=660, dur=5)
        make_clip(v_b, src_expr="mandelbrot=size=160x128:rate=30", audio_freq=520, dur=5)

        cfg = dict(nma_cfg.DEFAULT, video_mode="unified_blk", video_step=27.25, shared_pnet_id=17)
        rep1 = VE.encode_folder_parallel(src, plain, cache, cfg=cfg, workers=2, prior_name="evolved_turbo", max_frames=6)
        assert rep1["encoded"] == 3, rep1      # anim + other + anim-mus (variant delta)
        assert rep1["linked"] == 2, rep1       # Favs/anim.mp4 (dup) + ArtistA/anim-Fixed.mov (remux twin)
        assert rep1["skipped"] == 0, rep1

        vs = V.VideoStore(plain, cache)
        assert len(vs.maps) == 5
        # Verify exact dup & remux twin point to the same NVBV object as ArtistA/anim.mp4
        assert vs.maps["Favs/anim.mp4"]["nvbv_sha"] == vs.maps["ArtistA/anim.mp4"]["nvbv_sha"]
        assert vs.maps["ArtistA/anim-Fixed.mov"]["nvbv_sha"] == vs.maps["ArtistA/anim.mp4"]["nvbv_sha"]
        # Verify variant pair used LOAD_FILE against provider!
        assert vs.maps["ArtistA/anim-mus.mp4"]["ext_refs_used"] == 6, vs.maps["ArtistA/anim-mus.mp4"]
        assert vs.maps["ArtistA/anim-mus.mp4"]["provider_nvbv_sha"] == vs.maps["ArtistA/anim.mp4"]["nvbv_sha"]

        # Second run MUST resume/skip all 5 videos in ~0.2s!
        rep2 = VE.encode_folder_parallel(src, plain, cache, cfg=cfg, workers=2, prior_name="evolved_turbo", max_frames=6)
        assert rep2["encoded"] == 0 and rep2["skipped"] == 5, rep2

        # Identical coded pictures with a different soundtrack must never
        # inherit the canonical bundle's audio. Keep mtime to exercise resume.
        old_time = os.stat(v_a_dup).st_mtime_ns
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", v_a, "-i", v_a_var,
                        "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", v_a_dup], check=True)
        os.utime(v_a_dup, ns=(old_time, old_time))
        assert V.video_stream_packet_hash(v_a_dup) == V.video_stream_packet_hash(v_a)
        assert V.bundle_key(v_a_dup) != V.bundle_key(v_a)
        rep3 = VE.encode_folder_parallel(src, plain, cache, cfg=cfg, workers=1, max_frames=6)
        assert rep3["encoded"] == 1 and rep3["skipped"] == 4, rep3
        vs.load()
        assert V.audio_stream_packet_hash(vs.built("Favs/anim.mp4")) == V.audio_stream_packet_hash(v_a_var)
        assert not VE._complete(vs, "ArtistA/anim.mp4", os.stat(v_a), V.bundle_key(v_a))

        # Verify FUSE mount serves all 5 videos cleanly
        view = nma_mount.View(plain, cache=cache)
        try:
            for p in ("/ArtistA/anim.mp4", "/Favs/anim.mp4", "/ArtistA/anim-Fixed.mov", "/ArtistA/anim-mus.mp4", "/ArtistB/other.mp4"):
                st = view.getattr(p)
                assert st["st_size"] > 1000, (p, st)
        finally:
            view.destroy("/")
        print(
            f"PASS vault_encode parallel test: 5 videos -> 3 encoded ({rep1['fps']:.2f} fps on 2w), "
            f"2 dup/remux linked at 0 cost, 1 LOAD_FILE delta (6/6), resume skipped 5/5!"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_test()
