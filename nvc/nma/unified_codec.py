"""Bridge between nma (Neural Media Archive) and the unified neural+block codec.

Supports:
  - Encoding any video file into a single seekable NVBV bundle (with scene cuts,
    optional periodic keyframes, fast/exhaustive search, optional Wiener filter,
    optional NRef neural predictor slot load, optional NRef v3 decode-time 2x SR
    metadata, and optional cross-file LOAD_FILE variant-pair delta references!)
    while stream-copying the original audio track.
  - Decoding NVBV bundles (including random GOP seeking, decode-time NRef v3
    W4A8 + RE2-Interlace 2x SR, and recursive external LOAD_FILE provider
    resolution) back into RGB frames or a playable MP4/MKV for `nma mount` and
    `nma export`.
"""
import contextlib
import ctypes
import fractions
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

from nvc.nma import video as V

_BLKDEC_CACHE = {}
_NREF3_CACHE = {}


def default_blk_root():
    """Locate the unified blk codec worktree without hardcoded user home paths."""
    if os.environ.get("NMA_BLK_ROOT"):
        return os.environ["NMA_BLK_ROOT"]
    work = os.environ.get("NVC_WORK") or os.path.expanduser("~/nvc-work")
    return os.path.join(work, "research", "blk", "unified", "wt")


def _load_nref3_lib(blk_root):
    """Lazily load pure-integer libnref3.so (W4A8 Dual-MoE 2x SR + RE2-Interlace)."""
    if os.environ.get("NMA_NO_NREF3") in ("1", "true", "yes"):
        return None
    blk_base = os.path.dirname(os.path.dirname(os.path.abspath(blk_root)))
    _repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cands = [
        os.environ.get("NMA_NREF3_LIB"),
        os.path.join(_repo, "native", "build", "libnref3.so"),
        os.path.join(blk_base, "nref3", "libnref3.so"),
    ]
    lib_path = next((p for p in cands if p and os.path.isfile(p)), "")
    key = (lib_path, blk_base)
    if key in _NREF3_CACHE:
        return _NREF3_CACHE[key]
    if not os.path.isfile(lib_path):
        _NREF3_CACHE[key] = None
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        c_void_p, c_int, c_size_t = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        lib.nref3_load_mem.argtypes = [c_void_p, c_size_t]
        lib.nref3_load_mem.restype = c_void_p
        lib.nref3_free.argtypes = [c_void_p]
        lib.nref3_free.restype = None
        lib.nref3_session_create.argtypes = [c_void_p, c_int, c_int, c_int, c_int]
        lib.nref3_session_create.restype = c_void_p
        lib.nref3_session_reset.argtypes = [c_void_p]
        lib.nref3_session_reset.restype = None
        lib.nref3_session_destroy.argtypes = [c_void_p]
        lib.nref3_session_destroy.restype = None
        lib.nref3_session_upscale.argtypes = [c_void_p, c_void_p, c_void_p]
        lib.nref3_session_upscale.restype = c_int
        res = (lib, blk_base)
        _NREF3_CACHE[key] = res
        return res
    except OSError:
        _NREF3_CACHE[key] = None
        return None


class _CppNRef3:
    """Managed pure-integer NRef v3 W4A8 + RE2-Interlace 2x upscaler session (bit-exact with DroidFS NMA)."""

    def __init__(self, blk_root, model_rel, lr_w, lr_h, mode=1, threads=8):
        self._lib = None
        self._mod = None
        self._sess = None
        self.lr_w = int(lr_w)
        self.lr_h = int(lr_h)
        loaded = _load_nref3_lib(blk_root)
        if loaded is None or not model_rel:
            return
        lib, blk_base = loaded
        mpath = model_rel if os.path.isabs(model_rel) else os.path.join(blk_base, model_rel)
        if not os.path.isfile(mpath):
            return
        mbytes = open(mpath, "rb").read()
        mod = lib.nref3_load_mem(mbytes, len(mbytes))
        if not mod:
            return
        env_mode = os.environ.get("NMA_NREF3_MODE")
        if env_mode is not None and env_mode.isdigit():
            mode = int(env_mode)
        sess = lib.nref3_session_create(mod, self.lr_w, self.lr_h, int(mode), max(1, int(threads)))
        if not sess:
            lib.nref3_free(mod)
            return
        self._lib = lib
        self._mod = mod
        self._sess = sess

    @property
    def ok(self):
        return self._sess is not None

    def close(self):
        if self._sess is not None and self._lib is not None:
            self._lib.nref3_session_destroy(self._sess)
            self._sess = None
        if self._mod is not None and self._lib is not None:
            self._lib.nref3_free(self._mod)
            self._mod = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def upscale(self, lr_rgb):
        arr = np.ascontiguousarray(lr_rgb, dtype=np.uint8)
        out = np.empty((self.lr_h * 2, self.lr_w * 2, 3), dtype=np.uint8)
        rc = self._lib.nref3_session_upscale(self._sess, arr.ctypes.data, out.ctypes.data)
        if rc < 0:
            raise RuntimeError(f"nref3_session_upscale failed ({rc})")
        return out


def _load_blkdec_lib(blk_root):
    """Lazily load standalone C++17 libblkdec.so (same decoder as DroidFS NMA) if present."""
    if os.environ.get("NMA_NO_CPP_DEC") in ("1", "true", "yes"):
        return None
    blk_base = os.path.dirname(os.path.dirname(os.path.abspath(blk_root)))
    lib_path = os.environ.get("NMA_BLKDEC_LIB") or os.path.join(blk_base, "cdec", "build", "libblkdec.so")
    key = (lib_path, blk_base)
    if key in _BLKDEC_CACHE:
        return _BLKDEC_CACHE[key]
    if not os.path.isfile(lib_path):
        _BLKDEC_CACHE[key] = None
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        c_void_p, c_char_p, c_int, c_size_t = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_int_p = ctypes.POINTER(c_int)
        lib.blk_dec_create.argtypes = [c_void_p, c_void_p]
        lib.blk_dec_create.restype = c_void_p
        lib.blk_dec_destroy.argtypes = [c_void_p]
        lib.blk_dec_destroy.restype = None
        lib.blk_dec_reset.argtypes = [c_void_p]
        lib.blk_dec_reset.restype = None
        lib.blk_dec_set_threads.argtypes = [c_int]
        lib.blk_dec_set_threads.restype = c_int
        lib.blk_dec_free_buf.argtypes = [c_void_p]
        lib.blk_dec_free_buf.restype = None
        lib.blk_dec_frame.argtypes = [
            c_void_p, c_void_p, c_size_t, c_void_p, c_void_p,
            ctypes.POINTER(c_u8_p), c_int_p, c_int_p, c_int_p, c_int_p, c_char_p, c_size_t,
        ]
        lib.blk_dec_frame.restype = c_int
        nvbv_cb_t = ctypes.CFUNCTYPE(c_int, c_int, c_u8_p, c_int, c_int, c_void_p)
        lib.blk_dec_nvbv_file.argtypes = [
            c_void_p, c_char_p, c_void_p, c_void_p, nvbv_cb_t, c_void_p,
            c_int, c_int, c_int_p, c_char_p, c_size_t,
        ]
        lib.blk_dec_nvbv_file.restype = c_int
        fs_loader_ptr = ctypes.cast(lib.blk_fs_asset_loader, c_void_p)
        res = (lib, fs_loader_ptr, blk_base.encode("utf-8"), nvbv_cb_t)
        _BLKDEC_CACHE[key] = res
        return res
    except OSError:
        _BLKDEC_CACHE[key] = None
        return None


class _CppBlkDec:
    """Managed C++ libblkdec decoder context (5-7x faster than Python refstore.decode)."""

    def __init__(self, blk_root, threads=1):
        loaded = _load_blkdec_lib(blk_root)
        self._lib = None
        self._ctx = None
        if loaded is None:
            return
        lib, fs_loader_ptr, root_b, cb_t = loaded
        self._root_buf = ctypes.create_string_buffer(root_b)
        lib.blk_dec_set_threads(max(1, int(threads)))
        ctx = lib.blk_dec_create(fs_loader_ptr, ctypes.cast(self._root_buf, ctypes.c_void_p))
        if not ctx:
            return
        self._lib = lib
        self._ctx = ctx
        self._cb_t = cb_t

    @property
    def ok(self):
        return self._ctx is not None

    def close(self):
        if self._ctx is not None and self._lib is not None:
            self._lib.blk_dec_destroy(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def decode_frame(self, data):
        buf = bytes(data)
        out_p = ctypes.POINTER(ctypes.c_uint8)()
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        disp = ctypes.c_int(0)
        show = ctypes.c_int(0)
        err = ctypes.create_string_buffer(256)
        rc = self._lib.blk_dec_frame(
            self._ctx, buf, len(buf), None, None,
            ctypes.byref(out_p), ctypes.byref(w), ctypes.byref(h),
            ctypes.byref(disp), ctypes.byref(show), err, 256,
        )
        if rc != 0:
            raise RuntimeError(f"libblkdec frame error ({rc}): {err.value.decode(errors='replace')}")
        nbytes = w.value * h.value * 3
        try:
            arr = np.ctypeslib.as_array(out_p, shape=(nbytes,)).copy().reshape(h.value, w.value, 3)
        finally:
            self._lib.blk_dec_free_buf(out_p)
        return arr

    def decode_nvbv_file(self, nvbv_path, start_disp=0, max_frames=0, on_frame=None):
        frames = [] if on_frame is None else None
        cb_err = [None]

        def _cb(disp_idx, rgb_p, w, h, _user):
            try:
                arr = np.ctypeslib.as_array(rgb_p, shape=(w * h * 3,)).copy().reshape(h, w, 3)
                if on_frame is not None:
                    on_frame(int(disp_idx), arr)
                else:
                    frames.append(arr)
                return 0
            except Exception as ex:
                cb_err[0] = ex
                return 1

        cb = self._cb_t(_cb)
        decoded = ctypes.c_int(0)
        err = ctypes.create_string_buffer(256)
        rc = self._lib.blk_dec_nvbv_file(
            self._ctx, os.fsencode(nvbv_path), None, None, cb, None,
            int(start_disp), int(max_frames or 0), ctypes.byref(decoded), err, 256,
        )
        if cb_err[0] is not None:
            raise cb_err[0]
        if rc != 0:
            raise RuntimeError(f"libblkdec nvbv error ({rc}): {err.value.decode(errors='replace')}")
        return frames, int(decoded.value)


def _load_blk_modules(blk_root):
    code_dir = os.path.join(blk_root, "code", "blk")
    if not os.path.isdir(code_dir):
        raise RuntimeError(f"unified blk codec not found at {code_dir}")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import bchain
    import defs
    import lrows
    import mchain
    import picture
    import refstore
    import search
    import stream
    import vrows
    return dict(
        bchain=bchain, defs=defs, lrows=lrows, mchain=mchain, picture=picture,
        refstore=refstore, search=search, stream=stream, vrows=vrows,
    )


def _apply_unified_pnet(data, pnet_id, B, sfields=None, allow_ext=False):
    """Re-code a sealed blk stream with unified probability network set `pnet_id` (e.g. 14).

    Exact same pixels (0.00 dB loss). Keeps the smaller of original vs re-coded stream.
    """
    if not pnet_id:
        return data, False
    stream, defs = B["stream"], B["defs"]
    try:
        rec = stream.read(data, sfields=sfields, allow_ext=allow_ext)
        rec.hd.tools |= defs.T_PNET
        rec.hd.pnet = int(pnet_id)
        d2, _ = stream.write(rec)
        d2 = stream.seal(d2)
        if len(d2) < len(data):
            return d2, True
        return data, False
    except Exception:
        return data, False


def _probe_video_meta(src_video):
    info = V.ffprobe_info(src_video)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"no video stream in {src_video}")
    w = int(vstream["width"])
    h = int(vstream["height"])
    rate_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
    if rate_str in ("0/0", "0"):
        rate_str = "30/1"
    fps = fractions.Fraction(rate_str)
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return dict(w=w, h=h, fps_num=fps.numerator, fps_den=fps.denominator, fps=float(fps), has_audio=has_audio)


def _rgb_command(src_video, max_frames, target_h):
    meta = _probe_video_meta(src_video)
    w, h = meta["w"], meta["h"]
    vf = []
    meta["fps_filtered"] = meta["fps"] > 31.0
    if meta["fps_filtered"]:
        vf.append("fps=30")
        meta["fps_num"], meta["fps_den"], meta["fps"] = 30, 1, 30.0
    if target_h and h > target_h:
        nw = int(round(w * (target_h / float(h))))
        nw = max(16, (nw // 2) * 2)
        nh = (target_h // 2) * 2
        vf.append(f"scale={nw}:{nh}:flags=bicubic")
        w, h = nw, nh
    vf.append("format=rgb24")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-threads", "1", "-filter_threads", "1", "-i", src_video, "-vf", ",".join(vf)]
    if max_frames:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += ["-map", "0:v:0", "-an", "-sn", "-threads", "1", "-f", "rawvideo", "-"]
    meta["coded_w"], meta["coded_h"] = w, h
    return cmd, meta


def _rgb_batches(cmd, meta, count):
    h, w = meta["coded_h"], meta["coded_w"]
    stride = h * w * 3
    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            while raw := proc.stdout.read(count * stride):
                if len(raw) % stride:
                    raise RuntimeError("truncated RGB frame from ffmpeg")
                yield np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
            if proc.wait():
                err.seek(0)
                raise RuntimeError(f"ffmpeg decode failed: {err.read(200).decode(errors='replace')}")
        finally:
            if proc.poll() is None:
                proc.kill()


def read_video_rgb(src_video, max_frames=None, target_h=None):
    """Decode video frames to uint8 [N, H, W, 3] RGB via ffmpeg."""
    cmd, meta = _rgb_command(src_video, max_frames, target_h)
    batches = list(_rgb_batches(cmd, meta, 16))
    if not batches:
        raise RuntimeError(f"decoded 0 frames from {src_video}")
    frames = np.concatenate(batches)
    meta["frames"] = len(frames)
    return frames, meta


class _GopInput:
    """Count frames and detect cuts in short batches, then read in GOP order.

    Counting actual FFmpeg output handles VFR and the 30 fps filter. Avoid
    storing a full-length RGB movie in RAM or writing plaintext to disk.
    """
    def __init__(self, cmd, meta, scene_cuts):
        self.cuts = []
        n = 0
        prev = None
        for batch in _rgb_batches(cmd, meta, 8):
            if scene_cuts:
                window = batch if prev is None else np.concatenate((prev, batch))
                base = n - int(prev is not None)
                self.cuts.extend(base + i for i in scene_cuts(window))
                prev = batch[-1:].copy()
            n += len(batch)
        if not n:
            raise RuntimeError("ffmpeg decoded no frames")
        meta["frames"] = n
        self.batches = _rgb_batches(cmd, meta, 1)
        self.pending = {}
        self.next_disp = 0

    def __getitem__(self, disp):
        while self.next_disp <= disp:
            batch = next(self.batches, None)
            if batch is None:
                raise RuntimeError("video shortened between scan and encode")
            self.pending[self.next_disp] = batch[0]
            self.next_disp += 1
        return self.pending.pop(disp)

    def finish(self):
        if self.pending or next(self.batches, None) is not None:
            raise RuntimeError("frame count changed between scan and encode")

    def close(self):
        self.batches.close()


def extract_audio_copy(src_video):
    """Stream-copy primary audio track into raw M4A bytes (never re-encoded)."""
    with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tf:
        tmp = tf.name
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src_video, "-map", "0:a:0", "-c:a", "copy", *V.FF_EXACT, tmp],
            capture_output=True, timeout=600,
        )
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            return open(tmp, "rb").read(), "m4a"
        raise RuntimeError(f"cannot copy primary audio to M4A: {r.stderr.decode(errors='replace')[:200]}")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def blk_row_and_struct(cfg, nframes):
    """Build canonical unified blk row & struct strings from nma config."""
    row = "M2s3vk0x2wtp7+fm"
    if cfg.get("video_wiener"):
        row += "w"
    if cfg.get("video_scene_cuts", True):
        row += "c"
    if cfg.get("video_periodic_keyframes"):
        row += f"T{int(cfg.get('video_keyframe_sec', 10))}"

    g = 16 if nframes >= 16 else (8 if nframes >= 8 else (4 if nframes >= 4 else 2))
    sname = f"G{g}q2ETK4DV"
    if cfg.get("shared_model_enabled") and cfg.get("shared_model_id"):
        sname += f"N{cfg['shared_model_id']}"
    return row, sname


def encode_video_nvbv(src_video, out_nvbv, cfg, provider_info=None, max_frames=None, log=None):
    """Encode src_video into a seekable NVBV bundle using unified/wt.

    provider_info (optional, for cross-file variant-pair delta dedup):
      dict(provider_sha=bytes32, provider_frames=np.ndarray [M, H, W, 3], frame_offset=0, max_delta_rmse=18.0)
    """
    blk_root = cfg.get("blk_root") or default_blk_root()
    speed = cfg.get("video_speed", "fast1")
    if speed == "exhaustive":
        for ek in ("BLK_FAST", "BLK_FAST_KEY", "BLK_FAST_L0", "BLK_FAST_L1", "BLK_FAST_L2", "BLK_FAST_L3"):
            os.environ.pop(ek, None)
    elif speed:
        # Support both single presets (fast1/fast2) and per-level evolved priors (vault_turbo/evolved_*)
        from nvc.nma import vault_encode as VE
        pr = VE.load_prior(speed)
        if pr:
            VE.apply_prior_env(pr)
        else:
            os.environ["BLK_FAST"] = speed
    os.environ["BLKC_THREADS"] = str(int(cfg.get("video_threads", 4)))
    os.environ.setdefault("NREF_DEVICE", "cpu")

    B = _load_blk_modules(blk_root)
    res_mode = cfg.get("video_resolution", "native")
    target_h = 720 if res_mode == "720p_upscale_1080p" else (540 if res_mode == "540p_cap" else None)
    cmd, meta = _rgb_command(src_video, max_frames, target_h)
    cuts = B["bchain"].scene_cuts if cfg.get("video_scene_cuts", True) else None
    with contextlib.closing(_GopInput(cmd, meta, cuts)) as fr:
        return _encode_rgb(src_video, out_nvbv, cfg, provider_info, log, B, fr, meta)


def _encode_rgb(src_video, out_nvbv, cfg, provider_info, log, B, fr, meta):
    bchain, lrows, mchain, picture, refstore, search, stream, vrows = (
        B["bchain"], B["lrows"], B["mchain"], B["picture"], B["refstore"], B["search"], B["stream"], B["vrows"],
    )
    speed = cfg.get("video_speed", "fast1")
    nf = meta["frames"]
    step = float(cfg.get("video_step", 27.25))
    # Snap step to nearest 1/16 as blk requires
    step = round(step * 16.0) / 16.0
    row, sname = blk_row_and_struct(cfg, nf)
    S = bchain.parse_struct(sname)
    lfr = lrows.parse(row)
    cfg1 = mchain.row_cfg(lfr["base"] if lfr else row)
    post = lfr["post"] if lfr else None

    # Check if variant-pair provider covers this video with cross-file LOAD_FILE delta frames
    prov_frames = provider_info.get("provider_frames") if provider_info else None
    prov_sha = provider_info.get("provider_sha") if provider_info else None
    prov_off = int(provider_info.get("frame_offset", 0)) if provider_info else 0
    max_rmse = float(provider_info.get("max_delta_rmse", 20.0)) if provider_info else 20.0
    use_xfile = (
        prov_frames is not None
        and prov_sha is not None
        and prov_frames.shape[1:] == (meta["coded_h"], meta["coded_w"], 3)
        and cfg.get("video_cross_file_refs", True)
    )

    coded_frames = []
    ext_refs_used = 0
    pnet_id = int(cfg.get("shared_pnet_id", 17)) if cfg.get("shared_model_enabled", True) else 0
    pnet_used_frames = 0
    pnet_saved_bytes = 0
    psnrs = []
    src_hints = None
    if cfg.get("video_source_hints", True) and speed != "exhaustive" and not meta["fps_filtered"] and not use_xfile:
        try:
            import h264seeds
            src_hints = h264seeds.extract_source_hints(src_video, max_frames=nf, target_wh=(meta["coded_w"], meta["coded_h"]))
        except Exception:
            src_hints = None
    search_oracle = None
    oracle_tau = float(cfg.get("video_search_oracle_tau", 0.72))
    if src_hints is None and cfg.get("video_search_oracle") and speed != "exhaustive" and not use_xfile:
        from nvc.nma import search_oracle as SO
        search_oracle = SO.SearchOracle.load(cfg.get("video_search_oracle_path"))
    store = refstore.Store(
        ext_loader=(lambda k, s, f_idx: prov_frames[f_idx] if (k == refstore.LOAD_FILE and s == prov_sha and 0 <= f_idx < len(prov_frames)) else None)
        if use_xfile else None
    )

    if use_xfile:
        # Variant-pair cross-file delta mode: every frame matching its aligned provider frame
        # is coded as a direct LOAD_FILE delta against that decoded provider frame!
        cfg_key = dict(mchain.BASE, **mchain.tools_of(cfg1))
        cfg_key["_skip_write"] = True
        cfg_key["_is_key"] = True
        cfg_key["_lev"] = 0
        for disp in range(nf):
            tg = fr[disp]
            pf_idx = disp + prov_off
            use_this_xf = False
            if 0 <= pf_idx < len(prov_frames):
                diff = np.abs(tg.astype(np.int16) - prov_frames[pf_idx].astype(np.int16))
                match_share = float((diff <= 16).mean())
                rmse = float(np.sqrt(np.mean(diff.astype(np.float32) ** 2)))
                use_this_xf = (match_share >= 0.55) or (rmse <= max_rmse)
            if use_this_xf:
                ref_rgb = prov_frames[pf_idx]
                fcfg = vrows.frame_cfg(dict(cfg1), False, step)
                fcfg["_skip_write"] = True
                fcfg["_is_key"] = False
                fcfg["_lev"] = 1
                fcfg["ref"] = {
                    "show": True,
                    "disp": disp,
                    "refresh": 255,
                    "ent": [(0, 1)],
                    "loads": [{"slot": 0, "kind": refstore.LOAD_FILE, "file": prov_sha, "frame": pf_idx}],
                }
                e = search.encode(tg, step, fcfg, src1_rgb=ref_rgb)
                data, rgb, _ = picture.finish(tg, e["rec"], post, src1_rgb=ref_rgb)
                data = stream.seal(data)
                b_before = len(data)
                data, used_pn = _apply_unified_pnet(data, pnet_id, B, sfields=[None], allow_ext=True)
                if used_pn:
                    pnet_used_frames += 1
                    pnet_saved_bytes += b_before - len(data)
                rgb2, _ = refstore.decode(store, data)
                if not np.array_equal(rgb2, rgb):
                    md = int(np.abs(rgb2.astype(np.int32) - rgb.astype(np.int32)).max())
                    raise AssertionError(f"LOAD_FILE decode mismatch at frame {disp} (max_diff={md})")
                coded_frames.append(dict(data=data, disp=disp, key=True, show=True, xref=True))
                ext_refs_used += 1
            else:
                e = search.encode(tg, step, cfg_key)
                if pnet_id:
                    data, rgb, _ = picture.finish(tg, e["rec"], post, pnet_id=pnet_id)
                    data = stream.seal(data)
                    pnet_used_frames += 1
                else:
                    data, rgb, _ = picture.finish(tg, e["rec"], post)
                    data = stream.seal(data)
                rgb2, _ = refstore.decode(store, data)
                if not np.array_equal(rgb2, rgb):
                    md = int(np.abs(rgb2.astype(np.int32) - rgb.astype(np.int32)).max())
                    raise AssertionError(f"key decode mismatch at frame {disp} (max_diff={md})")
                coded_frames.append(dict(data=data, disp=disp, key=True, show=True, xref=False))
            mse = float(np.mean((tg.astype(np.float64) - rgb.astype(np.float64)) ** 2))
            psnrs.append(99.0 if mse < 1e-9 else 10.0 * np.log10((255.0 ** 2) / mse))
            if log:
                log(f"nvbv-xf frame {disp + 1}/{nf}: {len(data)} B, psnr={psnrs[-1]:.2f} dB, xref={use_this_xf}")
    else:
        # Standard unified store pyramid with scene cuts & optional periodic keyframes / NRef
        keys = [0]
        if lfr and lfr.get("c") and nf > 1:
            keys = sorted(set([0] + fr.cuts))
        if lfr and lfr.get("K"):
            K_per = int(lfr["K"])
            out_k = []
            for a, b in zip(keys, keys[1:] + [nf]):
                out_k.append(a)
                t = a + K_per
                while t < b:
                    out_k.append(t)
                    t += K_per
            keys = sorted(set(out_k))

        P = bchain.plan(nf, S["G"], S["a2"], 0, None, keys)
        P = bchain.slots_k(P, S["K"]) if S.get("K", 2) > 2 else bchain.slots_of(P)
        sch = bchain.SCHED[S["q"]]
        cfg_key = dict(mchain.BASE, **mchain.tools_of(cfg1))
        cfg_key["_skip_write"] = True
        cfg_key["_is_key"] = True
        cfg_key["_lev"] = 0

        blk_root_eff = cfg.get("blk_root") or default_blk_root()
        use_cpp_verify = (
            not cfg.get("shared_model_id")
            and int(pnet_id or 0) in (0, 15, 16, 17, 18, 19)
        )
        cpp_dec = _CppBlkDec(blk_root_eff, threads=max(1, int(cfg.get("video_threads", 1)))) if use_cpp_verify else None
        if cpp_dec is not None and not cpp_dec.ok:
            cpp_dec = None

        try:
            for i, f in enumerate(P):
                disp = f["disp"]
                lev = f["level"]
                fst = round(step * sch[min(lev, len(sch) - 1)] * 16.0) / 16.0
                tg = fr[disp]
                sfl_used = None
                if f["key"]:
                    e = search.encode(tg, fst, cfg_key)
                    if pnet_id:
                        data, rgb, _ = picture.finish(tg, e["rec"], post, pnet_id=pnet_id)
                    else:
                        data, rgb, _ = picture.finish(tg, e["rec"], post)
                else:
                    src = [store.slots[s][0] for s in f["ent_slots"]]
                    sfl = [store.slots[s][2] for s in f["ent_slots"]]
                    dist = [disp - bchain.disp_of(r) for r in f["refs"]]
                    two = len(src) >= 2 and bool(cfg1.get("bl"))
                    fcfg = vrows.frame_cfg(dict(cfg1), two, fst) if (cfg1.get("bl") or cfg1.get("v2t")) else dict(cfg1)
                    fcfg["_skip_write"] = True
                    fcfg["_is_key"] = False
                    fcfg["_lev"] = lev
                    n_e = len(src) if two else 1
                    if src_hints is not None and 0 <= disp < len(src_hints):
                        fcfg["_src_hints"] = src_hints[disp]
                    elif search_oracle is not None:
                        fcfg["_src_hints"] = search_oracle.predict_hints(tg, src[:n_e], fst, lev, tau=oracle_tau)
                    shot0 = bchain.shot_of(keys, nf, disp)[0]
                    fcfg["ref"] = {
                        "show": not f["hidden"],
                        "disp": disp - shot0,
                        "refresh": f["refresh"],
                        "ent": [(f["ent_slots"][k], dist[k]) for k in range(n_e)],
                        "loads": [],
                    }
                    tmv = S.get("T") and any(x is not None for x in sfl[:n_e])
                    for k_flag, on in (("ent_first", S.get("E")), ("tmv", tmv), ("dir", S.get("D") and two)):
                        if on:
                            fcfg["ref"][k_flag] = True
                    if S.get("V"):
                        fcfg = bchain.level_tables(fcfg, lev, two, fst, False)
                    sfl_used = sfl[:n_e]
                    e = search.encode(
                        tg, fst, fcfg,
                        src1_rgb=src[0],
                        src2_rgb=src[1] if two else None,
                        srcs=src[:n_e] if two else None,
                        sfields=sfl_used,
                    )
                    bl_ = e["rec"].hd.bl
                    if pnet_id:
                        data, rgb, _ = picture.finish(
                            tg, e["rec"], post, src[0], None,
                            src[1] if bl_ else None,
                            src[: len(e["rec"].hd.ref["ent"])] if bl_ else None,
                            pnet_id=pnet_id,
                        )
                    else:
                        data, rgb, _ = picture.finish(
                            tg, e["rec"], post, src[0], None,
                            src[1] if bl_ else None,
                            src[: len(e["rec"].hd.ref["ent"])] if bl_ else None,
                        )
                data = stream.seal(data)
                if pnet_id:
                    pnet_used_frames += 1
                if cpp_dec is not None:
                    # Verify bit-exact with standalone C++ libblkdec (same engine as DroidFS NMA, 5x faster than Python!)
                    rgb2 = cpp_dec.decode_frame(data)
                    if not np.array_equal(rgb2, rgb):
                        md = int(np.abs(rgb2.astype(np.int32) - rgb.astype(np.int32)).max())
                        raise AssertionError(f"C++ libblkdec decode mismatch at coded frame {i} (disp {disp}, max_diff={md})")
                    if f["key"]:
                        store.key(rgb)
                    else:
                        store.put(rgb, e["rec"].hd.ref, refstore.field_of(e["rec"]))
                else:
                    rgb2, _ = refstore.decode(store, data)
                    if not np.array_equal(rgb2, rgb):
                        md = int(np.abs(rgb2.astype(np.int32) - rgb.astype(np.int32)).max())
                        raise AssertionError(f"decode mismatch at coded frame {i} (disp {disp}, max_diff={md})")
                coded_frames.append(dict(data=data, disp=disp, key=bool(f["key"]), show=not bool(f["hidden"]), xref=False))
                mse = float(np.mean((tg.astype(np.float64) - rgb.astype(np.float64)) ** 2))
                psnrs.append(99.0 if mse < 1e-9 else 10.0 * np.log10((255.0 ** 2) / mse))
                if log:
                    log(f"nvbv frame {i + 1}/{len(P)} (disp {disp}, key={f['key']}): {len(data)} B, psnr={psnrs[-1]:.2f} dB")
        finally:
            if cpp_dec is not None:
                cpp_dec.close()

    fr.finish()
    audio_bytes, audio_ext = extract_audio_copy(src_video) if meta["has_audio"] else (b"", "")
    sr_scale = 2 if (cfg.get("video_nref3_sr") or cfg.get("video_sr_mode") == "nref3") else 1
    sr_model = cfg.get("video_sr_model") or ("nref3/nref3_dualmoe32.nref3" if sr_scale == 2 else "")
    nvbv_meta = dict(
        w=meta["coded_w"],
        h=meta["coded_h"],
        orig_w=meta["w"],
        orig_h=meta["h"],
        fps_num=meta["fps_num"],
        fps_den=meta["fps_den"],
        row=row,
        struct=sname,
        step=step,
        speed=speed,
        frame_count=len(coded_frames),
        pnet_id=pnet_id if pnet_used_frames > 0 else 0,
        pnet_used_frames=pnet_used_frames,
        pnet_saved_bytes=pnet_saved_bytes,
        audio_ext=audio_ext,
        mean_psnr=round(float(np.mean(psnrs)), 3),
        provider_sha=prov_sha.hex() if (use_xfile and ext_refs_used > 0) else None,
        ext_refs_used=ext_refs_used,
        sr_scale=sr_scale,
        sr_model=sr_model,
    )
    info = V.write_nvbv(out_nvbv, nvbv_meta, coded_frames, audio_bytes=audio_bytes)
    info["mean_psnr"] = nvbv_meta["mean_psnr"]
    info["ext_refs_used"] = ext_refs_used
    info["pnet_used_frames"] = pnet_used_frames
    info["pnet_saved_bytes"] = pnet_saved_bytes
    info["meta"] = nvbv_meta
    return info


def decode_nvbv_frames(nvbv_path, blk_root, ext_loader=None, start_disp=0, max_frames=None, apply_sr=True):
    """Decode shown frames of an NVBV file in display order -> (frames [N, H, W, 3] uint8, meta)."""
    os.environ.setdefault("NREF_DEVICE", "cpu")
    with V.NVBVReader(nvbv_path) as r:
        meta = dict(r.meta)
        has_xref = any(e["xref"] for e in r.entries)
        pid = int(meta.get("pnet_id", 0) or 0)

    def _maybe_upscale(arr):
        if apply_sr and int(meta.get("sr_scale", 1) or 1) == 2 and meta.get("sr_model"):
            with _CppNRef3(blk_root, meta["sr_model"], arr.shape[2], arr.shape[1], threads=min(8, max(1, os.cpu_count() or 1))) as sr:
                if sr.ok:
                    return np.stack([sr.upscale(arr[i]) for i in range(len(arr))], axis=0)
        return arr

    if ext_loader is None and not has_xref and pid in (0, 15, 16, 17, 18, 19):
        with _CppBlkDec(blk_root, threads=min(4, max(1, os.cpu_count() or 1))) as cdec:
            if cdec.ok:
                try:
                    frames, _ = cdec.decode_nvbv_file(nvbv_path, start_disp=start_disp, max_frames=max_frames or 0)
                    if frames:
                        return _maybe_upscale(np.stack(frames, axis=0)), meta
                except Exception:
                    pass

    B = _load_blk_modules(blk_root)
    refstore = B["refstore"]

    with V.NVBVReader(nvbv_path) as r:
        meta = dict(r.meta)
        start_i = r.keyframe_for_disp(start_disp) if start_disp > 0 else 0
        store = refstore.Store(ext_loader=ext_loader)
        shown = {}
        for i in range(start_i, len(r.entries)):
            e = r.entries[i]
            rgb, _ = refstore.decode(store, r.frame_bytes(i))
            if e["show"] and e["disp"] >= start_disp:
                shown[e["disp"]] = rgb
                if max_frames and len(shown) >= max_frames:
                    # Continue decoding until any pending out-of-order display indices < max are filled
                    keys_sorted = sorted(shown)
                    if len(keys_sorted) >= max_frames and keys_sorted[max_frames - 1] == start_disp + max_frames - 1:
                        break
        order = sorted(shown)
        if max_frames:
            order = order[:max_frames]
        arr = np.stack([shown[d] for d in order], axis=0)
        return _maybe_upscale(arr), meta


def _display_frames(reader, blk_root, ext_loader):
    """Reorder a pyramid as it decodes; keep only frames ahead of display."""
    refstore = _load_blk_modules(blk_root)["refstore"]
    store = refstore.Store(ext_loader=ext_loader)
    pending = {}
    disp = 0
    for i, entry in enumerate(reader.entries):
        rgb, _ = refstore.decode(store, reader.frame_bytes(i))
        if entry["show"]:
            index = entry["disp"]
            if index < disp or index in pending:
                raise ValueError("duplicate NVBV display index")
            pending[index] = rgb
            while disp in pending:
                yield pending.pop(disp)
                disp += 1
    if not disp or pending:
        raise ValueError("missing NVBV display frames")


def decode_nvbv_to_mp4(nvbv_path, out_mp4, blk_root, ext_loader=None, apply_sr=True):
    """Decode NVBV to a standard seekable MP4 (fast high-quality wrap + original audio copy)."""
    with V.NVBVReader(nvbv_path) as r:
        meta = r.meta
        H, W = meta["h"], meta["w"]
        fps = f"{meta['fps_num']}/{meta['fps_den']}"
        aud = r.audio_bytes()
        has_xref = any(e["xref"] for e in r.entries)
        pid = int(meta.get("pnet_id", 0) or 0)
        want_sr = bool(apply_sr and int(meta.get("sr_scale", 1) or 1) == 2 and meta.get("sr_model"))
    sr_ctx = _CppNRef3(blk_root, meta.get("sr_model"), W, H, threads=min(8, max(1, os.cpu_count() or 1))) if want_sr else None
    if sr_ctx is not None and not sr_ctx.ok:
        sr_ctx.close()
        sr_ctx = None
    out_W = W * 2 if sr_ctx is not None else W
    out_H = H * 2 if sr_ctx is not None else H
    tmp_aud = None
    try:
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_W}x{out_H}", "-r", fps, "-i", "-",
        ]
        if aud:
            with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tf:
                tf.write(aud)
                tmp_aud = tf.name
            cmd += ["-i", tmp_aud, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        else:
            cmd += ["-map", "0:v:0"]
        # Visually lossless fast wrap for desktop FUSE playback
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", *V.FF_EXACT, out_mp4]

        # Fast C++ libblkdec streaming path (5-7x faster than Python refstore.decode!)
        use_cpp = (ext_loader is None and not has_xref and pid in (0, 15, 16, 17, 18, 19))
        if use_cpp:
            with _CppBlkDec(blk_root, threads=min(4, max(1, os.cpu_count() or 1))) as cdec:
                if cdec.ok:
                    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err) as p:
                        try:
                            cnt = [0]
                            def _write_frame(_disp, rgb):
                                if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
                                    raise ValueError("NVBV frame does not match header")
                                frame = sr_ctx.upscale(rgb) if sr_ctx is not None else rgb
                                p.stdin.write(np.ascontiguousarray(frame))
                                cnt[0] += 1
                            with p.stdin:
                                _, n_dec = cdec.decode_nvbv_file(nvbv_path, on_frame=_write_frame)
                            if p.wait(timeout=1800):
                                err.seek(0)
                                raise RuntimeError(f"ffmpeg wrap failed: {err.read(200).decode(errors='replace')}")
                            return dict(frames=cnt[0], w=out_W, h=out_H, bytes=os.path.getsize(out_mp4))
                        except Exception:
                            if p.poll() is None:
                                p.kill()
                            raise

        with V.NVBVReader(nvbv_path) as reader, tempfile.TemporaryFile() as err, \
                subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err) as p:
            try:
                with p.stdin:
                    for N, rgb in enumerate(_display_frames(reader, blk_root, ext_loader), 1):
                        if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
                            raise ValueError("NVBV frame does not match header")
                        frame = sr_ctx.upscale(rgb) if sr_ctx is not None else rgb
                        p.stdin.write(np.ascontiguousarray(frame))
                if p.wait(timeout=1800):
                    err.seek(0)
                    raise RuntimeError(f"ffmpeg wrap failed: {err.read(200).decode(errors='replace')}")
            finally:
                if p.poll() is None:
                    p.kill()
        return dict(frames=N, w=out_W, h=out_H, bytes=os.path.getsize(out_mp4))
    finally:
        if sr_ctx is not None:
            sr_ctx.close()
        if tmp_aud and os.path.exists(tmp_aud):
            os.unlink(tmp_aud)
