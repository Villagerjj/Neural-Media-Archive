#!/usr/bin/env python3
"""End-to-end test of unified nma video compression + cross-file LOAD_FILE variant-pair delta
coding + seekable NVBV storage + FUSE View playback + Syncthing pull-order classification."""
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
from nvc.nma import video as V


def make_clip(out_path, extra_vf=None, audio_freq=440):
    vf = "testsrc2=size=160x128:rate=30" + ("," + extra_vf if extra_vf else "")
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", vf,
        "-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=44100",
        "-frames:v", "6",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", out_path,
    ], check=True)


def run_test():
    tmp = tempfile.mkdtemp(prefix="nma_unified_e2e_")
    try:
        src = os.path.join(tmp, "src")
        plain = os.path.join(tmp, "plain")
        cache = os.path.join(tmp, "cache")
        os.makedirs(os.path.join(src, "ArtistA"), exist_ok=True)
        Archive.create(plain, "balanced").close()

        v_prov = os.path.join(src, "ArtistA", "scene.mp4")
        v_var = os.path.join(src, "ArtistA", "scene-mus.mp4")
        make_clip(v_prov, audio_freq=440)
        # Variant pair: same animation with small overlay box + different soundtrack
        make_clip(v_var, extra_vf="drawbox=x=4:y=100:w=44:h=18:color=yellow@0.9:t=fill", audio_freq=660)

        cfg = dict(
            nma_cfg.DEFAULT,
            video_mode="unified_blk",
            video_step=24.0,
            video_speed="fast1",
            video_threads=4,
            video_scene_cuts=True,
            video_cross_file_refs=True,
        )
        vs = V.VideoStore(plain, cache)

        # 1. Encode provider video into NVBV (with shared Set 14 unified pnet active!)
        m_prov = vs.store_nvbv("ArtistA/scene.mp4", v_prov, cfg, max_frames=6)
        assert m_prov["mode"] == "nvbv" and m_prov["stored_bytes"] > 0
        print(
            f"PASS 1/4: provider encoded to NVBV ({m_prov['stored_bytes']} B, mean_psnr={m_prov['mean_psnr']} dB, "
            f"pnet14_frames={m_prov['pnet_used_frames']}, pnet14_saved={m_prov['pnet_saved_bytes']} B)"
        )

        # 2. Encode variant video as LOAD_FILE delta referencing provider NVBV
        m_var = vs.store_nvbv("ArtistA/scene-mus.mp4", v_var, cfg, provider_rel="ArtistA/scene.mp4", max_frames=6)
        assert m_var["provider_nvbv_sha"] == m_prov["nvbv_sha"], m_var
        assert m_var["ext_refs_used"] == 6, m_var
        # Also encode variant standalone to measure exact delta savings!
        m_var_solo = vs.store_nvbv("ArtistA/scene-mus-solo.mp4", v_var, cfg, provider_rel=None, max_frames=6)
        pct = 100.0 * m_var["stored_bytes"] / m_var_solo["stored_bytes"]
        print(
            f"PASS 2/4: variant encoded via LOAD_FILE delta ({m_var['stored_bytes']} B vs solo {m_var_solo['stored_bytes']} B = "
            f"{pct:.1f}% of solo, mean_psnr={m_var['mean_psnr']} vs {m_var_solo['mean_psnr']} dB, ext_refs={m_var['ext_refs_used']}/6)"
        )

        # 3. Verify Syncthing sync-order classes (provider -> standalone -> leecher)
        objs = {os.path.basename(p): cl for p, cl, _ in vs.objects()}
        assert objs[m_prov["nvbv_sha"] + ".nvbv"] == "provider", objs
        assert objs[m_var["nvbv_sha"] + ".nvbv"] == "leecher", objs
        assert objs[m_var_solo["nvbv_sha"] + ".nvbv"] == "standalone", objs
        print("PASS 3/4: sync classes accurate (provider / standalone / leecher)")

        # 4. Evict cache & verify cold rebuild + playback through nma.mount.View (resolves LOAD_FILE provider!)
        shutil.rmtree(cache, ignore_errors=True)
        view = nma_mount.View(plain, cache=cache)
        try:
            st = view.getattr("/ArtistA/scene-mus.mp4")
            assert st["st_size"] == m_var["size"]
            data = view.read("/ArtistA/scene-mus.mp4", st["st_size"], 0, 0)
            assert len(data) == m_var["size"]
            out_mp4 = os.path.join(tmp, "mounted_var.mp4")
            open(out_mp4, "wb").write(data)
            info = V.ffprobe_info(out_mp4)
            types = {s["codec_type"] for s in info.get("streams", [])}
            assert "video" in types and "audio" in types, info
            assert V.audio_stream_packet_hash(out_mp4) == V.audio_stream_packet_hash(v_var)
        finally:
            view.destroy("/")
        print("PASS 4/4: cold cache NVBV decode + LOAD_FILE resolution + FUSE mount MP4 playback + exact AAC audio verified!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_test()
