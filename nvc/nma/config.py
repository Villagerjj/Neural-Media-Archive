"""Shared configuration, defaults, and status inspection for nma (CLI + GUI).

All settings live in ~/.config/nma/config.json (or $NMA_CONFIG). Image-level
settings are synced with <plain>/imgarc.toml when the store is unlocked.
"""
import collections
import glob
import json
import os
import subprocess

H = os.path.expanduser("~")
CFG_PATH = lambda: os.environ.get("NMA_CONFIG") or os.path.join(H, ".config", "nma", "config.json")

ANDROID_AUDIO_WARNING = (
    "Audio dedup stage is currently supported by desktop `nma mount` only. "
    "DroidFS NMA on Android does not yet read <plain>/audio/ maps (~4.5–20 MB "
    "saved on this Vault). Keep OFF to maintain full Android compatibility."
)

KEYFRAME_COST_NOTE = (
    "Improves playback when seeking at the expense of ~1.5–3% more bytes "
    "(measured +1–1.5% at 10 s, +2–3% at 5 s). Scene-cut keyframes are always on (free)."
)

UNIFIED_VIDEO_ANDROID_NOTE = (
    "Joint neural+block media (.nmb with Set 17 SNN-Coeff + LOAD_FILE delta) is supported "
    "on desktop `nma mount` AND Android `DroidFS-v2.3.2-nma5` (native C11/C++17 libblkdec)."
)

EDGE_SR_WARNING = (
    "Edge-device decode warning: 0.5× storage + NRef v2 Omni 2× super-resolution runs a 2.60 MB "
    "94 GMAC neural upscaler at decode time (~54 ms/f on RX 7900 XTX GPU, ~2.7–3.9 s/f on CPU/phones). "
    "Benchmarks show Native 1× wins at Economy/Good video & photos; 0.5× + SR only beats Native 1× "
    "on ultra-low-bitrate still photos (< 0.22 bpp / S2 < 54)."
)

EDGE_DEJPEG_WARNING = (
    "Edge-device decode warning: 1× neural JPEG de-artifacting runs a 2.60 MB neural pass on decode "
    "to suppress legacy JPEG blocking (~54 ms on desktop GPU, ~1–4 s on CPU/mobile devices)."
)

PROFILES = {
    "hybrid_vault": dict(
        label="Hybrid Vault (Recommended — Bit-Exact .nml Images + Set 19 .nmb Videos)",
        description="Bit-exact lossless .nml images + Set 19 SNN-Coeff Tiny .nmb videos (2.82× faster ARM64 decode) + .nms v3 audio + .nmp Krita dedup. DroidFS NMA ready.",
        overrides=dict(
            image_mode="lossless", img_preset="balanced", img_chain=1, img_cross_folder=True,
            img_effort=7, img_downscale_sr=False, img_dejpeg_decode=False,
            video_mode="unified_blk", video_quality="economy", video_step=27.25,
            video_speed="evolved_turbo_fast", video_resolution="native", video_source_hints=True,
            video_delta_dedup=True, video_cross_file_refs=True, video_auto_mode=True,
            video_nref3_sr=False,
            shared_model_enabled=True, shared_pnet_id=19,
            nms_enabled=True, nms_album_art_dedup=True, nms_loop_dedup=True, nms_cross_track_dedup=True,
            unpack_kra=True, audio_enabled=False,
        ),
    ),
    "lossless_master": dict(
        label="Lossless Master (100% Bit-Exact .nml + .nms v3 + Pass-Through MP4)",
        description="Zero generation loss on anything: bit-exact .nml images, .nms v3 Hi-Fi lossless FLACs with deduplicated album art, and exact SHA-256 MP4 dedup.",
        overrides=dict(
            image_mode="lossless", img_preset="balanced", img_chain=1, img_cross_folder=True,
            img_effort=7, img_downscale_sr=False, img_dejpeg_decode=False,
            video_mode="passthrough", video_resolution="native", video_delta_dedup=True,
            video_nref3_sr=False,
            nms_enabled=True, nms_album_art_dedup=True, nms_loop_dedup=True, nms_cross_track_dedup=True,
            unpack_kra=True, audio_enabled=False,
        ),
    ),
    "hifi_music": dict(
        label="Hi-Fi Music Archive (.nms v3 Bit-Exact Audio + Deduplicated Album Art)",
        description="Purpose-built for FLAC/OST collections: pure-C11 .nms v3 bit-exact PCM (beats FLAC-8 & WavPack), intra-track BGM loops, stem/warp dedup, and deduplicated album art.",
        overrides=dict(
            image_mode="lossless", img_preset="balanced", img_downscale_sr=False, img_dejpeg_decode=False,
            video_mode="unified_blk", video_quality="economy", video_step=27.25,
            video_speed="evolved_turbo_fast", video_resolution="native", video_source_hints=True,
            video_nref3_sr=False,
            shared_model_enabled=True, shared_pnet_id=19,
            nms_enabled=True, nms_album_art_dedup=True, nms_loop_dedup=True, nms_cross_track_dedup=True,
            unpack_kra=True, audio_enabled=False,
        ),
    ),
    "portable_phone": dict(
        label="Portable / Smallest (540p Set 19 .nmb + 14 KB NRef v3 RE2 2× SR)",
        description="Maximum space savings for portable copies (~6–20% of raw): stores 1080p video at 540p + 14 KB pure-integer NRef v3 W4A8 + RE2-Interlace (38.8–59 fps on SD695!).",
        overrides=dict(
            image_mode="unified_lossy", img_downscale_sr=True, img_sr_scope="orphans_hd", img_sr_min_px=1200,
            img_dejpeg_decode=False,
            video_mode="unified_blk", video_quality="economy", video_step=22.0,
            video_speed="evolved_turbo_fast", video_resolution="540p_cap", video_sr_min_h=1080,
            video_nref3_sr=True, video_sr_model="nref3/nref3_dualmoe32.nref3",
            video_source_hints=True, video_delta_dedup=True, video_cross_file_refs=True,
            shared_model_enabled=True, shared_pnet_id=19,
            nms_enabled=True, nms_album_art_dedup=True, nms_loop_dedup=True, nms_cross_track_dedup=True,
            unpack_kra=True, audio_enabled=False,
        ),
    ),
}

DEFAULT = dict(
    # Paths
    cipher=os.path.join(H, "Sync", "Neural-Media-Archive", "store"),
    plain=os.path.join(H, ".local", "share", "nma", "plain"),
    view=os.path.join(H, "Media-Archive"),
    cache=os.path.join(H, ".cache", "nma"),
    sources=[],
    audio_research=os.path.join(H, "nvc-work", "research", "audio"),
    audio_tool=os.path.join(H, "nvc-work", "research", "audio", "audiodedup.py"),
    blk_root=os.path.join(H, "nvc-work", "research", "blk", "unified", "wt"),
    nref_registry=os.path.join(H, "nvc-work", "research", "blk", "train1", "reg", "registry.json"),
    # Profile selection ("hybrid_vault" | "lossless_master" | "hifi_music" | "portable_phone" | "custom")
    profile="custom",
    # Image compression & delta dedup (.nml lossless / .nmb lossy)
    image_mode="lossless",          # "lossless" (.nml delta JXL) | "unified_lossy" (.nmb shared blk+SNN+NRef)
    img_preset="balanced",          # "independent" | "balanced" | "smallest" | "custom"
    img_chain=1,                    # 0, 1, 4, 8, or "unlimited"
    img_cross_folder=True,          # cross-folder delta references
    img_search="normal",            # "fast" | "normal" | "exhaustive"
    img_effort=7,                   # 1..9
    img_min_gain=10,                # 0..100 (%)
    img_png="pixels",               # "pixels" | "keep"
    img_jpeg="jxl",                 # "jxl" | "keep"
    img_dedup=True,                 # whole-file SHA-256 dedup
    img_keep_xz=True,               # xz wrapper for bytes when >=5% smaller
    img_downscale_sr=False,         # store high-res images at 0.5x res and 2x super-res with NRef v2 on decode (lossy)
    img_sr_scope="orphans_hd",      # "orphans_hd" | "hd_only" | "all"
    img_sr_min_px=1200,             # min longest edge in px to apply 0.5x + NRef v2 SR
    img_dejpeg_decode=False,        # run NRef v2 1x JPEG de-artifacting pass on decode (edge-heavy)
    # Video compression, shared models & delta dedup (.nmb)
    video_mode="passthrough",       # "passthrough" (raw mp4 + SHA-256 dedup) | "unified_blk" (.nmb shared neural+block codec)
    video_auto_mode=True,           # auto-detect lossless/raw vs transcode vs already-tiny passthrough
    video_quality="economy",        # "good" | "economy" | "custom"
    video_step=27.25,               # quantization step (12.375 good, 27.25 economy)
    video_speed="evolved_turbo",    # "evolved_turbo" (All-Rounder) | "evolved_ultra" (Fast Learner) | "evolved_balanced" (Slow & Steady) | "fast1" | "exhaustive"
    video_threads=12,               # parallel worker processes for whole-Vault encoding
    video_scene_cuts=True,          # always insert keyframe at detected scene cuts (free)
    video_periodic_keyframes=False, # user toggle, default OFF
    video_keyframe_sec=10,          # periodic keyframe interval in seconds
    video_wiener=False,             # RST FORM 2 Wiener restoration (+fmw)
    video_delta_dedup=True,         # SHA-256 whole-file + remux-twin + variant-pair delta dedup
    video_cross_file_refs=True,     # allow cross-file / variant-pair reference slots
    video_source_hints=True,        # reuse source codec (H.264/HEVC/VP9/AV1) SKIP/partition hints to speed up .nmb encoding
    video_resolution="native",      # "native" | "720p_upscale_1080p" | "540p_cap" | "half_res_nref_sr"
    video_sr_min_h=1080,            # minimum source height (px) for 0.5x + NRef SR
    video_nref3_sr=False,           # enable 14 KB pure-integer NRef v3 W4A8 + RE2-Interlace 2x SR on decode
    video_sr_model="nref3/nref3_dualmoe32.nref3",
    video_search_oracle=False,      # optional encoder-side Neural Search Oracle (0 decoder cost)
    # Shared neural models (joint image + video)
    shared_model_enabled=True,      # use shared prediction + spiking probability models
    shared_pnet_id=19,              # Set 19 SNN-Coeff Tiny (82.3 KB coef / 262.7 KB total, 2.82x faster ARM64; Set 17 = 367.8 KB; 0 = off)
    shared_model_id="",             # NRef prediction network registry id or "" for off/auto
    per_folder_lora=False,          # per-folder LoRA adapters (stored as cargo sync class)
    # Compound containers & non-media files (.nmp)
    non_media_codec="xz",           # "xz" | "raw" (non-multimedia files)
    unpack_kra=True,                # unpack Krita .kra saves for cross-revision layer dedup + lossless preview compression
    unpack_pdf=False,               # unpack embedded raster images inside PDFs (planned)
    iso_unpack_depth=0,             # 0 = store ISO raw/xz, 1 = unpack ISO media, 2 = recursive nested archives
    # Hi-Fi Lossless Audio Archive (.nms v3 — Android DroidFS nma5 native!)
    nms_enabled=True,               # pack FLAC/WAV into bit-exact .nms (NAA0002 / NAA0003)
    nms_v3_codec=True,              # pure-C11 .nms v3 core (LPC-48 + SILK gliding pitch + NLMS + Context rANS; beats FLAC-8 & WavPack)
    nms_album_art_dedup=True,       # preserve, deduplicate & compress embedded FLAC album art (PICTURE blocks)
    nms_loop_dedup=True,            # detect exact/dithered long-range intra-track BGM loops (verified bit-exact PCM)
    nms_cross_track_dedup=True,     # deduplicate identical decoded PCM masters across albums/compilations
    nms_stem_remaster_dedup=True,   # cross-track FIR-9 delta for Vocal-over-Instrumental pairs & remasters (73–82% of FLAC-8, bit-exact)
    nms_warp_remix_dedup=True,      # parametric sinc speed/pitch warp for Nightcore / Slowed / Speed Shoes / CD drift (~35% of FLAC-8, bit-exact)
    # Video soundtrack dedup (default OFF for Android safety; compatible with scripts/nma.py)
    audio_enabled=False,
    audio_splice=False,
    audio_lowq_match=False,
    audio_exclude=[],
)


def load_cfg(path=None):
    p = path or CFG_PATH()
    try:
        with open(p, "r", encoding="utf-8") as f:
            c = json.load(f)
    except (FileNotFoundError, ValueError):
        c = {}
    return {**DEFAULT, **c}


def save_cfg(c, path=None):
    p = path or CFG_PATH()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=1)
    os.replace(tmp, p)


def is_mounted(d):
    if not d or not os.path.exists(d):
        return False
    return subprocess.run(["mountpoint", "-q", d]).returncode == 0


def store_initialized(c):
    return os.path.exists(os.path.join(c["cipher"], "gocryptfs.conf"))


def archive_initialized(c):
    return os.path.exists(os.path.join(c["plain"], "FORMAT"))


def list_shared_models(c):
    """Discover registered NRef shared models and pnet probability weight packs."""
    models = []
    reg_path = c.get("nref_registry") or DEFAULT["nref_registry"]
    if os.path.exists(reg_path):
        try:
            reg = json.load(open(reg_path, "r", encoding="utf-8"))
            for mid, e in sorted(reg.items(), key=lambda kv: str(kv[0])):
                fp = e.get("file", "")
                if fp and not os.path.isabs(fp):
                    fp = os.path.join(os.path.dirname(reg_path), fp)
                sz = os.path.getsize(fp) if fp and os.path.exists(fp) else 0
                models.append(dict(
                    kind="NRef (image+video predictor)",
                    id=str(mid),
                    file=fp,
                    size_bytes=sz,
                    sha256=(e.get("sha256") or "")[:12],
                    note=e.get("note", ""),
                ))
        except Exception:
            pass
    blk_base = os.path.dirname(os.path.dirname(c.get("blk_root") or DEFAULT["blk_root"]))
    for pat, label in (
        (os.path.join(blk_base, "pnet", "nets", "uni_*.npz"), "pnet unified (image+video, Set 13/14)"),
        (os.path.join(blk_base, "pnet2", "reg", "*.npz"), "pnet2 (picture/coeff probability)"),
        (os.path.join(blk_base, "pnet", "reg", "*.npz"), "pnet (probability network)"),
        (os.path.join(blk_base, "tables", "*.npz"), "blk pattern tables"),
    ):
        for fp in sorted(glob.glob(pat))[:8]:
            try:
                sz = os.path.getsize(fp)
            except OSError:
                sz = 0
            models.append(dict(
                kind=label,
                id=os.path.basename(fp),
                file=fp,
                size_bytes=sz,
                sha256="",
                note="",
            ))
    return models


def imgarc_kv_args(c):
    """Build key=value list for `imgarc set ...` from nma config."""
    return [
        f"chain={c.get('img_chain', 1)}",
        f"cross_folder={'yes' if c.get('img_cross_folder', True) else 'no'}",
        f"search={c.get('img_search', 'normal')}",
        f"effort={int(c.get('img_effort', 7))}",
        f"min_gain={int(c.get('img_min_gain', 10))}",
        f"png={c.get('img_png', 'pixels')}",
        f"jpeg={c.get('img_jpeg', 'jxl')}",
        f"dedup={'yes' if c.get('img_dedup', True) else 'no'}",
        f"keep_xz={'yes' if c.get('img_keep_xz', True) else 'no'}",
        "other=keep",
    ]


def apply_profile(c, profile_id):
    """Return a copy of config `c` with a named profile's overrides applied."""
    out = dict(c)
    p = PROFILES.get(profile_id)
    if p:
        out.update(p["overrides"])
        out["profile"] = profile_id
    else:
        out["profile"] = "custom"
    return out


def estimate_config_impact(c):
    """Estimate compression ratio, encode time, desktop/Android decode speed, and
    edge-device warnings live from the current config (calibrated to measured benchmarks).
    """
    # --- 1. Image tier estimate (reference: 35 GB raw Vault images -> ~22 GB AVIF lossless / ~1.5 GB AVIF lossy) ---
    img_mode = c.get("image_mode", "lossless")
    img_chain = c.get("img_chain", 1)
    img_effort = int(c.get("img_effort", 7))
    img_sr = bool(c.get("img_downscale_sr", False))
    img_dejpeg = bool(c.get("img_dejpeg_decode", False))

    if img_mode == "lossless":
        # Measured .nml: ~10.9 GB on balanced (chain=1, effort=7), ~9.9 GB on smallest (chain=8, effort=9), ~13.5 GB independent
        base_img_gb = 10.9
        if str(img_chain) == "0":
            base_img_gb *= 1.24
        elif str(img_chain) in ("4", "8", "unlimited"):
            base_img_gb *= 0.93
        if not c.get("img_cross_folder", True):
            base_img_gb *= 1.07
        if img_effort <= 4:
            base_img_gb *= 1.06
        elif img_effort >= 9:
            base_img_gb *= 0.97
        if img_sr:
            # 0.5x lossless JXL + NRef v2 SR on scoped images (~34% on affected subset)
            scope_frac = {"orphans_hd": 0.45, "hd_only": 0.65, "all": 0.95}.get(c.get("img_sr_scope", "orphans_hd"), 0.45)
            base_img_gb *= (1.0 - scope_frac * 0.60)
        img_ref_avif_gb = 22.0
    else:
        # Lossy .nmb images with Set 17 SNN-Coeff
        pnet = int(c.get("shared_pnet_id", 17) or 0) if c.get("shared_model_enabled", True) else 0
        pnet_mult = {17: 0.896, 16: 0.941, 14: 0.937, 0: 1.00}.get(pnet, 0.95)
        base_img_gb = 1.32 * pnet_mult
        if img_sr:
            scope_frac = {"orphans_hd": 0.45, "hd_only": 0.65, "all": 0.95}.get(c.get("img_sr_scope", "orphans_hd"), 0.45)
            base_img_gb *= (1.0 - scope_frac * 0.58)
        img_ref_avif_gb = 1.50

    # --- 2. Video tier estimate (reference: 53 GB raw Vault MP4 -> 4.2 GB AV1, ~275K frames est.) ---
    vid_mode = c.get("video_mode", "passthrough")
    vid_speed = c.get("video_speed", "evolved_turbo")
    vid_res = c.get("video_resolution", "native")
    threads = max(1, int(c.get("video_threads", 12)))
    pnet = int(c.get("shared_pnet_id", 17) or 0) if c.get("shared_model_enabled", True) else 0
    hints = bool(c.get("video_source_hints", True))

    if vid_mode == "passthrough":
        vid_gb = 44.0 if c.get("video_delta_dedup", True) else 53.0
        vid_ref_av1_gb = 4.2
        enc_fps = 120.0 * min(threads / 4.0, 3.0)
        enc_hours = 0.25
        dec_desk_fps = 120.0
        dec_phone_fps = 60.0
    else:
        # Measured 720p fps at 14 threads (scaled by threads/14) & relative bitrate vs AV1
        speed_table = {
            "evolved_ultra":    (3.80, 1.15),
            "evolved_turbo":    (3.35, 1.04),   # SNES v2 All-Rounder (evolved_quality_v2): beats v1 turbo on BOTH speed & size!
            "evolved_turbo_v2": (3.50, 1.10),
            "evolved_balanced": (3.10, 1.05),
            "fast1":            (1.45, 1.02),
            "fast0":            (0.85, 1.01),
            "exhaustive":       (0.22, 1.00),
        }
        fps14, rate_pen = speed_table.get(vid_speed, (3.24, 1.11))
        step = float(c.get("video_step", 27.25))
        # Good (12.375) is ~2.1x larger & ~1.5x slower than Economy (27.25)
        step_size_mult = max(0.55, min(2.4, (27.25 / max(step, 4.0)) ** 0.90))
        step_fps_mult = 0.68 if step < 18.0 else 1.0

        pnet_vid_mult = {17: 0.925, 16: 0.966, 14: 0.962, 0: 1.00}.get(pnet, 0.96)
        dedup_mult = 0.801 if (c.get("video_delta_dedup", True) and c.get("video_cross_file_refs", True)) else (0.838 if c.get("video_delta_dedup", True) else 1.0)
        kf_mult = 1.015 if c.get("video_periodic_keyframes", False) else 1.0
        res_size_mult = {"native": 1.0, "720p_upscale_1080p": 0.72, "half_res_nref_sr": 0.42}.get(vid_res, 1.0)
        res_fps_mult = {"native": 1.0, "720p_upscale_1080p": 1.45, "half_res_nref_sr": 3.40}.get(vid_res, 1.0)
        hint_fps_mult = 1.55 if (hints and vid_speed != "exhaustive") else 1.0

        vid_ref_av1_gb = 4.2
        vid_gb = 4.2 * 1.15 * rate_pen * step_size_mult * pnet_vid_mult * dedup_mult * kf_mult * res_size_mult
        enc_fps = fps14 * (threads / 14.0) * step_fps_mult * res_fps_mult * hint_fps_mult
        # ~180,000 effective video frames in an 88 GB Vault after exact/remux dedup
        enc_hours = (180000.0 / max(enc_fps, 0.05)) / 3600.0

        # Measured C++ libblkdec 720p decode speed (8 threads desktop, projected ARM64 midrange phone)
        dec_desk_base = {17: (3.4 if step < 18.0 else 8.4), 16: (9.5 if step < 18.0 else 13.7), 14: 3.1, 0: 16.0}.get(pnet, 10.0)
        dec_phone_base = {17: (2.0 if step < 18.0 else 5.0), 16: (5.8 if step < 18.0 else 8.2), 14: 1.4, 0: 10.0}.get(pnet, 6.0)
        if vid_res == "half_res_nref_sr":
            # 360p decode is ~4x faster (~40-195 ms/f), but NRef v2 Omni 2x SR adds ~54 ms/f on GPU (~2.7-3.9 s/f CPU)!
            dec_desk_fps = min(dec_desk_base * 1.15, 14.0)
            dec_phone_fps = min(dec_phone_base * 0.12, 0.4)  # CPU-only neural SR on mobile is ~2.7-4.0 s/f
        elif vid_res == "720p_upscale_1080p":
            dec_desk_fps = dec_desk_base * 0.85
            dec_phone_fps = min(dec_phone_base * 0.55, 3.2)
        else:
            dec_desk_fps = dec_desk_base
            dec_phone_fps = dec_phone_base

    # Total Vault comparison
    total_gb = base_img_gb + vid_gb
    raw_vault_gb = 88.0
    ref_total_gb = img_ref_avif_gb + vid_ref_av1_gb
    pct_of_ref = 100.0 * total_gb / max(ref_total_gb, 0.1)
    pct_of_raw = 100.0 * total_gb / raw_vault_gb

    # Hi-Fi Audio (.nms) estimate for a 16 GB FLAC OST library
    if c.get("nms_enabled", True):
        nms_pct = 98.5
        if c.get("nms_v3_codec", True):
            nms_pct -= 2.8  # pure-C11 Variant B v2 + SILK pitch/rANS beats FLAC-8 across all tracks
        if c.get("nms_album_art_dedup", True):
            nms_pct -= 1.0  # ~1% typical album art dedup savings across multi-track albums
        if c.get("nms_loop_dedup", True):
            nms_pct -= 15.0  # long-range BGM loops on game OSTs
        if c.get("nms_cross_track_dedup", True):
            nms_pct -= 5.0  # exact compilation / shared masters
        if c.get("nms_stem_remaster_dedup", True):
            nms_pct -= 2.5  # Vocal-over-Instrumental + remaster FIR-9 delta
        if c.get("nms_warp_remix_dedup", True):
            nms_pct -= 1.0  # Speed Shoes / Nightcore / CD-drift sinc warp
        ver = "v3" if c.get("nms_v3_codec", True) else "v2"
        nms_summary = f"~{nms_pct:.0f}% of source FLAC (.nms {ver}, bit-exact + deduped art)"
    else:
        nms_summary = "Pass-through FLAC (100%)"

    # Edge-device & compatibility warnings
    edge_warnings = []
    edge_level = "ok"  # "ok" | "warn" | "error"
    if img_sr or vid_res in ("half_res_nref_sr", "720p_upscale_1080p"):
        edge_warnings.append(EDGE_SR_WARNING)
        edge_level = "warn"
    if img_dejpeg:
        edge_warnings.append(EDGE_DEJPEG_WARNING)
        edge_level = "warn"
    if vid_mode == "unified_blk" and pnet == 14:
        edge_warnings.append("Set 14 uses dense Python/float MLP (3–10× slower decode on phones). Use Set 17 (SNN-Coeff) instead!")
        edge_level = "error"
    if vid_mode == "unified_blk" and dec_phone_fps < 3.0:
        edge_warnings.append(
            f"Low-end mobile decode alert: est. {dec_phone_fps:.1f} fps on budget Android CPUs with current upscaling/model stack."
        )
        edge_level = "error" if edge_level != "ok" else "warn"
    if c.get("audio_enabled", False):
        edge_warnings.append(ANDROID_AUDIO_WARNING)
        edge_level = "warn" if edge_level == "ok" else edge_level

    return dict(
        total_gb=round(total_gb, 1),
        img_gb=round(base_img_gb, 1),
        vid_gb=round(vid_gb, 1),
        pct_of_raw=round(pct_of_raw, 1),
        pct_of_ref=round(pct_of_ref, 1),
        ref_label="AV1 + Lossless AVIF" if img_mode == "lossless" else "AV1 + Lossy AVIF",
        enc_fps=round(enc_fps, 2),
        enc_hours=round(enc_hours, 1),
        dec_desk_fps=round(dec_desk_fps, 1),
        dec_phone_fps=round(dec_phone_fps, 1),
        nms_summary=nms_summary,
        edge_level=edge_level,
        edge_warnings=edge_warnings,
    )


def preflight_warnings(c):
    """Collect active user-facing warnings and blocking checks before encode."""
    from nvc.nma import audio as A

    warnings = []
    blocking = []
    if c.get("video_mode") == "unified_blk":
        warnings.append(UNIFIED_VIDEO_ANDROID_NOTE)
    if c.get("video_periodic_keyframes"):
        warnings.append(
            f"Periodic keyframes ON (every {c.get('video_keyframe_sec', 10)} s): "
            "improves seeking at ~1–3% extra video bytes."
        )
    if c.get("img_downscale_sr") or c.get("video_resolution") in ("720p_upscale_1080p", "half_res_nref_sr"):
        warnings.append(EDGE_SR_WARNING)
    if c.get("img_dejpeg_decode"):
        warnings.append(EDGE_DEJPEG_WARNING)
    if c.get("audio_enabled"):
        warnings.append(ANDROID_AUDIO_WARNING)
        if c.get("audio_splice"):
            warnings.append(A.SPLICE_WARNING)
        if c.get("audio_lowq_match"):
            warnings.append(A.LOWQ_WARNING)
        pf = os.path.join(c["plain"], "local", "audio-plan.json")
        okf = os.path.join(c["plain"], "local", "audio-review-ok.json")
        if os.path.exists(pf):
            try:
                P = json.load(open(pf, "r", encoding="utf-8"))
                sets = A.settings(c)
                items = A.review_items(P, sets)
                if items:
                    fp = A.fingerprint(items)
                    confirmed = False
                    if os.path.exists(okf):
                        try:
                            confirmed = json.load(open(okf, "r", encoding="utf-8")).get("fingerprint") == fp
                        except Exception:
                            confirmed = False
                    if not confirmed:
                        blocking.append(
                            f"Audio review required for {len(items)} name(s) before encoding "
                            "(open the Audio tab, inspect clips, and Confirm Review)."
                        )
            except Exception as ex:
                warnings.append(f"Could not inspect audio plan: {ex}")
    return warnings, blocking


def archive_snapshot(c):
    """Inspect current store/mount/archive/classes/audio status without mutating anything."""
    snap = dict(
        store_init=store_initialized(c),
        store_open=is_mounted(c["plain"]),
        view_mounted=is_mounted(c["view"]),
        archive_ready=False,
        stats=None,
        classes_text="",
        class_rows=[],
        audio_status="",
        audio_plan_exists=False,
        review_data=None,
        imgarc_defaults={},
        error="",
    )
    if not snap["store_open"]:
        return snap

    from nvc.nma import audio as A

    pf = os.path.join(c["plain"], "local", "audio-plan.json")
    snap["audio_plan_exists"] = os.path.exists(pf)
    rf = os.path.join(c["plain"], "local", "audio-review", "review.json")
    if os.path.exists(rf):
        try:
            snap["review_data"] = json.load(open(rf, "r", encoding="utf-8"))
        except Exception:
            pass

    try:
        st = A.Store(c["plain"], c["cache"])
        P = json.load(open(pf, "r", encoding="utf-8")) if snap["audio_plan_exists"] else None
        snap["audio_status"] = A.status(st, P, A.settings(c))
    except Exception as ex:
        snap["audio_status"] = f"(audio status unavailable: {ex})"

    if not archive_initialized(c):
        return snap

    snap["archive_ready"] = True
    try:
        from nvc.imgarc import Archive
        from nvc.nma import classes, models, video

        ar = Archive(c["plain"])
        try:
            snap["stats"] = ar.stats()
            snap["classes_text"] = classes.report(ar)
            cls, links = classes.classify(ar)
            n = collections.Counter()
            b = collections.Counter()
            for k, cl in cls.items():
                n[cl] += 1
                b[cl] += classes.present_size(ar, k)
            for _, cl, sz in models.ModelStore(c["plain"]).objects():
                n[cl] += 1
                b[cl] += sz
            for _, cl, sz in video.VideoStore(c["plain"], c["cache"]).objects():
                n[cl] += 1
                b[cl] += sz
            rows = [(cl, n[cl], b[cl]) for cl in classes.ORDER]
            rows.append(("link", links, 0))
            snap["class_rows"] = rows
            snap["imgarc_defaults"] = dict(ar.cfg.for_path(None)[0])
        finally:
            ar.close()
    except Exception as ex:
        snap["error"] = str(ex)
    return snap
