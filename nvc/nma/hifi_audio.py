"""Hi-Fi Lossless Audio Archive Engine (.nms / NAA0002) with integrated album art
preservation & deduplication, cross-track exact PCM deduplication, and intra-track
loop coding.

100% BIT-EXACT LOSSLESS for 8-bit, 16-bit, and 24-bit FLAC sources (mono or stereo,
any sample rate: 22050, 32000, 44100, 48000, 96000 Hz, etc.):
  - Preserves ALL non-padding/non-seektable FLAC metadata blocks byte-identically:
    VORBIS_COMMENT, PICTURE (album cover art), CUESHEET, APPLICATION, etc.
  - Deduplicates embedded PICTURE blocks by SHA-256 into <plain>/audio/art/<p2>/<sha>.pic[.xz]
    (using xz when >= 5% smaller, e.g. PNG covers, and raw .pic for JPEG covers).
  - Cross-track exact PCM deduplication ("pcm_ref"): tracks with identical decoded PCM
    (regardless of tags, filename, album art, or FLAC compression level) share a single
    audio object with zero extra audio bytes while preserving each track's own metadata & art.
  - Intra-track loop coding ("nms_loop" — NAA0002 binary format): finds long-range exact
    or low-residual BGM loops (including multi-repeat and multi-section loops) across
    8/16/24-bit mono/stereo PCM, selecting NAA0002 only when >= 1.5% smaller than FLAC -8.
  - Optimal "flac_frames" mode: compares stripped original FLAC frames against fresh
    FLAC -8 (--no-padding --no-seektable) and stores whichever is smaller; reconstruction
    is a < 1 ms zero-decode byte splice with exact STREAMINFO MD5, tags, and album art.
"""
import base64
import collections
import concurrent.futures
import ctypes
import hashlib
import json
import lzma
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import numpy as np

# NAA0002 / NAA0003 binary container formats
NMS_MAGIC = b"NAA00002"
NMS3_MAGIC = b"NAA00003"
# magic(8), sr(u32), total_samples(u32), ch(u8), bits(u8), num_segs(u16), flags(u32) = 24 bytes
NMS_HEAD = struct.Struct("<8sIIBBHI")
# seg_type(u8), seg_samples(u32), src_offset(u32), payload_len(u32) = 13 bytes
NMS_SEG = struct.Struct("<BIII")
# SEG_REF_WARP sub-header: ref_flags(u8), fir_qbits(u8), reserved(u16), src_start_q32(i64), rate_q32(u64) = 20 bytes
NMS3_REF_WARP_SUBHDR = struct.Struct("<BBHqQ")

SEG_FLAC = 1        # standard FLAC stream for seg_samples frames
SEG_LOOP_COPY = 2   # exact sample-aligned copy from src_offset earlier in decoded PCM
SEG_LOOP_DELTA = 3  # copy from src_offset + signed int32 residual stored as a FLAC stream
SEG_NMS3 = 4        # pure-C11 fixed-point nms3_core coded PCM segment (NAA00003)
SEG_REF_WARP = 5    # unified ref(track, offset, rate, fir9) + nms3_core/FLAC residual (NAA00003)

NMS3_REF_FLAG_EXT = 0x01       # 0 = intra-track earlier PCM [0..dst), 1 = cross-track provider PCM
NMS3_REF_FLAG_FIR9 = 0x02      # 1 = ch*ch*9 int16 LE weights follow sub-header
NMS3_REF_FLAG_RES_FLAC = 0x04  # 0 = nms3_core residual (or empty), 1 = FLAC residual

# FLAC metadata block types
FLAC_META_STREAMINFO = 0
FLAC_META_PADDING = 1
FLAC_META_APPLICATION = 2
FLAC_META_SEEKTABLE = 3
FLAC_META_VORBIS_COMMENT = 4
FLAC_META_CUESHEET = 5
FLAC_META_PICTURE = 6

# Minimum relative savings required to pick nms_loop over best stripped FLAC
NMS_LOOP_MIN_GAIN = 0.015  # 1.5%


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 21), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python FLAC metadata parser & zero-decode splicer
# ---------------------------------------------------------------------------
def parse_streaminfo(si: bytes) -> dict:
    """Parse a 34-byte FLAC STREAMINFO metadata block payload."""
    if len(si) != 34:
        raise ValueError(f"invalid STREAMINFO length: {len(si)}")
    min_bs, max_bs = struct.unpack(">HH", si[0:4])
    min_fs = (si[4] << 16) | (si[5] << 8) | si[6]
    max_fs = (si[7] << 16) | (si[8] << 8) | si[9]
    v = struct.unpack(">Q", si[10:18])[0]
    sr = (v >> 44) & 0xFFFFF
    ch = ((v >> 41) & 0x7) + 1
    bits = ((v >> 36) & 0x1F) + 1
    total_samples = v & 0xFFFFFFFFF
    pcm_md5 = si[18:34].hex()
    return dict(
        min_blocksize=min_bs,
        max_blocksize=max_bs,
        min_framesize=min_fs,
        max_framesize=max_fs,
        sr=sr,
        ch=ch,
        bits=bits,
        total_samples=total_samples,
        pcm_md5=pcm_md5,
        raw=si,
    )


def parse_flac_bytes(data: bytes) -> dict:
    """Parse FLAC metadata blocks and return STREAMINFO, preserved blocks, and frames offset.

    Skips optional leading ID3v2 tag if present. Drops PADDING (1) and SEEKTABLE (3);
    preserves all other metadata blocks (VORBIS_COMMENT, PICTURE, CUESHEET, APPLICATION, etc.)
    in original order with exact raw payload bytes.
    """
    n = len(data)
    off = 0
    if n >= 10 and data[:3] == b"ID3":
        id3_sz = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        flags = data[5]
        off = 10 + id3_sz + (10 if (flags & 0x10) else 0)
    if off + 4 > n or data[off : off + 4] != b"fLaC":
        raise ValueError("not a FLAC stream (missing fLaC magic)")
    off += 4

    streaminfo = None
    preserved = []  # list of (block_type: int, payload: bytes)
    pic_bytes = 0
    pad_bytes = 0

    while True:
        if off + 4 > n:
            raise ValueError("truncated FLAC metadata block header")
        b0 = data[off]
        is_last = (b0 & 0x80) != 0
        btype = b0 & 0x7F
        blen = (data[off + 1] << 16) | (data[off + 2] << 8) | data[off + 3]
        off += 4
        if off + blen > n:
            raise ValueError(f"truncated FLAC metadata block payload (type={btype}, len={blen})")
        payload = data[off : off + blen]
        off += blen

        if btype == FLAC_META_STREAMINFO:
            if streaminfo is None:
                streaminfo = parse_streaminfo(payload)
        elif btype == FLAC_META_PADDING:
            pad_bytes += 4 + blen
        elif btype == FLAC_META_SEEKTABLE:
            pad_bytes += 4 + blen
        else:
            preserved.append((btype, payload))
            if btype == FLAC_META_PICTURE:
                pic_bytes += 4 + blen

        if is_last:
            break

    if streaminfo is None:
        raise ValueError("FLAC stream missing STREAMINFO block")

    return dict(
        streaminfo=streaminfo,
        preserved=preserved,
        frames_offset=off,
        frames_len=n - off,
        pic_bytes=pic_bytes,
        pad_bytes=pad_bytes,
    )


def parse_flac_header_file(path: str) -> dict:
    """Fast header-only FLAC metadata parse (does not read audio frames)."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(10)
        off = 0
        if len(head) >= 10 and head[:3] == b"ID3":
            id3_sz = (
                ((head[6] & 0x7F) << 21)
                | ((head[7] & 0x7F) << 14)
                | ((head[8] & 0x7F) << 7)
                | (head[9] & 0x7F)
            )
            off = 10 + id3_sz + (10 if (head[5] & 0x10) else 0)
        f.seek(off)
        magic = f.read(4)
        if magic != b"fLaC":
            raise ValueError(f"{path}: not a FLAC file")
        off += 4
        streaminfo = None
        preserved = []
        pic_bytes = 0
        while True:
            hdr = f.read(4)
            if len(hdr) < 4:
                raise ValueError(f"{path}: truncated metadata header")
            is_last = (hdr[0] & 0x80) != 0
            btype = hdr[0] & 0x7F
            blen = (hdr[1] << 16) | (hdr[2] << 8) | hdr[3]
            off += 4 + blen
            if btype == FLAC_META_STREAMINFO:
                payload = f.read(blen)
                if len(payload) != blen:
                    raise ValueError(f"{path}: truncated STREAMINFO")
                if streaminfo is None:
                    streaminfo = parse_streaminfo(payload)
            elif btype in (FLAC_META_PADDING, FLAC_META_SEEKTABLE):
                f.seek(blen, 1)
            else:
                payload = f.read(blen)
                if len(payload) != blen:
                    raise ValueError(f"{path}: truncated metadata block {btype}")
                preserved.append((btype, payload))
                if btype == FLAC_META_PICTURE:
                    pic_bytes += 4 + blen
            if is_last:
                break
    if streaminfo is None:
        raise ValueError(f"{path}: missing STREAMINFO")
    return dict(
        streaminfo=streaminfo,
        preserved=preserved,
        frames_offset=off,
        frames_len=file_size - off,
        pic_bytes=pic_bytes,
    )


def _flac_meta_header(btype: int, length: int, is_last: bool) -> bytes:
    if length > 0xFFFFFF:
        raise ValueError(f"FLAC metadata block too large: {length}")
    b0 = (0x80 if is_last else 0) | (btype & 0x7F)
    return bytes((b0, (length >> 16) & 0xFF, (length >> 8) & 0xFF, length & 0xFF))


def strip_flac_bytes(flac_bytes: bytes) -> bytes:
    """Strip all non-STREAMINFO metadata blocks, yielding minimal audio-only FLAC."""
    info = parse_flac_bytes(flac_bytes)
    si_raw = info["streaminfo"]["raw"]
    return b"fLaC" + _flac_meta_header(FLAC_META_STREAMINFO, 34, True) + si_raw + flac_bytes[info["frames_offset"] :]


def splice_flac_bytes(stripped_flac: bytes, meta_payloads: list) -> bytes:
    """Zero-decode splice of stripped audio-only FLAC + preserved metadata blocks."""
    info = parse_flac_bytes(stripped_flac)
    si_raw = info["streaminfo"]["raw"]
    parts = [
        b"fLaC",
        _flac_meta_header(FLAC_META_STREAMINFO, 34, len(meta_payloads) == 0),
        si_raw,
    ]
    n_meta = len(meta_payloads)
    for idx, (btype, payload) in enumerate(meta_payloads):
        parts.append(_flac_meta_header(btype, len(payload), idx == n_meta - 1))
        parts.append(payload)
    parts.append(stripped_flac[info["frames_offset"] :])
    return b"".join(parts)


def splice_flac_file_to_file(stripped_flac_path: str, meta_payloads: list, out_path: str) -> int:
    """Stream-splice stripped audio-only FLAC + metadata blocks directly to out_path."""
    hdr = parse_flac_header_file(stripped_flac_path)
    si_raw = hdr["streaminfo"]["raw"]
    frames_off = hdr["frames_offset"]
    total = 0
    with open(out_path, "wb") as fo:
        fo.write(b"fLaC")
        fo.write(_flac_meta_header(FLAC_META_STREAMINFO, 34, len(meta_payloads) == 0))
        fo.write(si_raw)
        total += 4 + 4 + 34
        n_meta = len(meta_payloads)
        for idx, (btype, payload) in enumerate(meta_payloads):
            fo.write(_flac_meta_header(btype, len(payload), idx == n_meta - 1))
            fo.write(payload)
            total += 4 + len(payload)
        with open(stripped_flac_path, "rb") as fi:
            fi.seek(frames_off)
            while True:
                chunk = fi.read(1 << 20)
                if not chunk:
                    break
                fo.write(chunk)
                total += len(chunk)
    return total


# ---------------------------------------------------------------------------
# All-format PCM (8 / 16 / 24-bit, mono / stereo / multi-ch) encode & decode
# ---------------------------------------------------------------------------
def pcm_to_packed_bytes(pcm_i32: np.ndarray, bits: int) -> bytes:
    """Convert int32 [N, ch] signed PCM to canonical little-endian packed bytes (s8/s16le/s24le)."""
    if bits == 8:
        return np.ascontiguousarray(pcm_i32, dtype=np.int8).tobytes()
    if bits == 16:
        return np.ascontiguousarray(pcm_i32, dtype="<i2").tobytes()
    if bits == 24:
        a = np.ascontiguousarray(pcm_i32, dtype="<i4").reshape(-1)
        b = a.view(np.uint8).reshape(-1, 4)[:, :3]
        return np.ascontiguousarray(b).tobytes()
    raise ValueError(f"unsupported PCM bit depth: {bits}")


def packed_bytes_to_pcm(raw: bytes, ch: int, bits: int) -> np.ndarray:
    """Convert canonical packed little-endian signed PCM bytes to int32 [N, ch]."""
    bps_bytes = bits // 8
    if bits not in (8, 16, 24) or len(raw) % (bps_bytes * ch) != 0:
        raise ValueError(f"bad packed PCM byte length {len(raw)} for ch={ch}, bits={bits}")
    if bits == 8:
        return np.frombuffer(raw, dtype=np.int8).astype(np.int32).reshape(-1, ch).copy()
    if bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.int32).reshape(-1, ch).copy()
    # 24-bit little-endian signed -> shift into top 24 bits of int32, arithmetic shift >> 8
    n_samp = len(raw) // 3
    if n_samp == 0:
        return np.empty((0, ch), dtype=np.int32)
    u = np.zeros((n_samp, 4), dtype=np.uint8)
    u[:, 1:4] = np.frombuffer(raw, dtype=np.uint8).reshape(n_samp, 3)
    i32 = u.view("<i4").reshape(-1) >> 8
    return i32.reshape(-1, ch).copy()


def probe_audio(path: str) -> dict:
    """Probe FLAC or general audio stream parameters."""
    if path.lower().endswith(".flac"):
        try:
            si = parse_flac_header_file(path)["streaminfo"]
            return dict(sr=si["sr"], ch=si["ch"], bits=si["bits"], total_samples=si["total_samples"], codec="flac")
        except Exception:
            pass
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,bits_per_raw_sample,sample_fmt,codec_name:format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    )
    j = json.loads(r.stdout or "{}")
    st = (j.get("streams") or [{}])[0]
    sr = int(st.get("sample_rate") or 44100)
    ch = int(st.get("channels") or 2)
    bits = int(st.get("bits_per_raw_sample") or (24 if "32" in str(st.get("sample_fmt", "")) else 16))
    return dict(sr=sr, ch=ch, bits=bits, codec=st.get("codec_name", ""), fmt=st.get("sample_fmt", ""))


def decode_flac_file_pcm(path: str) -> tuple:
    """Decode a FLAC file to exact (pcm_i32 [N, ch], packed_bytes, streaminfo_dict)."""
    hdr = parse_flac_header_file(path)
    si = hdr["streaminfo"]
    ch, bits = si["ch"], si["bits"]
    if bits not in (8, 16, 24):
        raise ValueError(f"unsupported FLAC bits_per_sample={bits} in {path}")
    r = subprocess.run(
        ["flac", "-d", "--silent", "--force-raw-format", "--endian=little", "--sign=signed", "-c", path],
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"flac decode failed on {path}: {r.stderr.decode(errors='replace')[:300]}")
    raw = r.stdout
    pcm = packed_bytes_to_pcm(raw, ch, bits)
    if si["total_samples"] and len(pcm) != si["total_samples"]:
        raise RuntimeError(f"{path}: decoded {len(pcm)} samples != STREAMINFO {si['total_samples']}")
    if si["pcm_md5"] != "0" * 32:
        got_md5 = md5_bytes(raw)
        if got_md5 != si["pcm_md5"]:
            raise RuntimeError(f"{path}: decoded PCM MD5 {got_md5} != STREAMINFO {si['pcm_md5']}")
    return pcm, raw, hdr


def decode_flac_bytes_pcm(flac_bytes: bytes, ch: int, bits: int) -> np.ndarray:
    """Decode in-memory FLAC stream bytes to exact int32 [N, ch]."""
    r = subprocess.run(
        ["flac", "-d", "--silent", "--force-raw-format", "--endian=little", "--sign=signed", "-c", "-"],
        input=flac_bytes,
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"flac bytes decode failed: {r.stderr.decode(errors='replace')[:300]}")
    return packed_bytes_to_pcm(r.stdout, ch, bits)


def encode_pcm_flac(pcm_i32: np.ndarray, sr: int, bits: int, level: int = 8, strip: bool = True) -> bytes:
    """Encode int32 [N, ch] PCM to FLAC (with exact STREAMINFO MD5 & total_samples)."""
    ch = int(pcm_i32.shape[1])
    raw = pcm_to_packed_bytes(pcm_i32, bits)
    return encode_packed_pcm_flac(raw, sr, ch, bits, level=level, strip=strip)


def encode_packed_pcm_flac(raw_pcm: bytes, sr: int, ch: int, bits: int, level: int = 8, strip: bool = True) -> bytes:
    """Encode packed little-endian signed PCM bytes to FLAC via temp file (so STREAMINFO MD5 is exact!)."""
    tmp_dir = None
    fd, tmp_path = tempfile.mkstemp(prefix="nms_enc_", suffix=".flac", dir=tmp_dir)
    os.close(fd)
    try:
        cmd = [
            "flac", "--silent", "--force",
            "--force-raw-format", "--endian=little", "--sign=signed",
            f"--channels={ch}", f"--bps={bits}", f"--sample-rate={sr}",
            f"-{int(level)}", "--no-padding", "--no-seektable",
            "-o", tmp_path, "-",
        ]
        r = subprocess.run(cmd, input=raw_pcm, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(f"flac -{level} encode failed: {r.stderr.decode(errors='replace')[:300]}")
        with open(tmp_path, "rb") as f:
            out = f.read()
        return strip_flac_bytes(out) if strip else out
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Fast, high-recall intra-track multi-loop finder (8 / 16 / 24-bit, mono / stereo)
# ---------------------------------------------------------------------------
def _extract_runs(mask: np.ndarray, min_len: int) -> list:
    """Return list of (start, end) True runs in 1D bool array with length >= min_len."""
    if not mask.any():
        return []
    padded = np.empty(len(mask) + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = mask
    starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
    ends = np.nonzero(~padded[1:] & padded[:-1])[0]
    out = []
    for s, e in zip(starts, ends):
        if int(e - s) >= min_len:
            out.append((int(s), int(e)))
    return out


def find_intra_loops(
    pcm_i32: np.ndarray,
    sr: int,
    bits: int = 16,
    min_loop_s: float = 8.0,
    min_exact_s: float = 5.0,
) -> list:
    """Detect one or more non-overlapping intra-track exact or low-residual loops in pcm_i32 [N, ch].

    Returns a sorted list of dicts:
        {"mode": "exact"|"delta", "lag": int, "start": int, "end": int, "len": int, "corr": float}
    where for every sample t in [start, end), src = t - lag >= 0 and:
      - mode == "exact": pcm[t] == pcm[t - lag] BIT-FOR-BIT across all channels!
      - mode == "delta": residual pcm[t] - pcm[t - lag] fits strictly inside signed `bits`-bit range
        and has very small mean amplitude (high FLAC residual compression).
    """
    N = len(pcm_i32)
    min_loop_n = int(sr * min_loop_s)
    min_exact_n = int(sr * min_exact_s)
    if N < min_loop_n + min_exact_n + sr:
        return []

    mono = pcm_i32.mean(axis=1) if pcm_i32.shape[1] > 1 else pcm_i32[:, 0].astype(np.float64)
    hop = max(1, sr // 200)
    M = N // hop
    if M < 64:
        return []
    env = np.sqrt(np.mean(mono[: M * hop].reshape(M, hop) ** 2, axis=1))
    env = env - env.mean()
    if float(np.dot(env, env)) < 1e-12:
        return []

    nfft = 1 << int(math.ceil(math.log2(2 * M)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(env, nfft)) ** 2, nfft)[:M]
    min_lag_b = max(1, int(min_loop_s * (sr / hop)))
    max_lag_b = int(M * 0.78)
    if max_lag_b <= min_lag_b:
        return []

    e_cum = np.concatenate([[0.0], np.cumsum(env * env)])
    lags = np.arange(min_lag_b, max_lag_b)
    ov = M - lags
    denom = np.sqrt(np.maximum(e_cum[ov] * (e_cum[M] - e_cum[lags]), 1e-12))
    corr = ac[lags] / denom

    # Prefer local maxima of envelope autocorrelation with 0.4s non-max suppression
    # so rhythmic beat-harmonic peaks ~1-2s away never suppress the true loop lag!
    order = np.argsort(corr)[::-1]
    tried_bins = []
    tested_exact_lags = set()
    candidates = []  # list of (score, mode, lag, runs_abs, corr_val)

    min_sval = -(1 << (bits - 1))
    max_sval = (1 << (bits - 1)) - 1
    # Adaptive delta mean threshold scaled by bit depth (~40 for 16-bit, ~10240 for 24-bit, ~2 for 8-bit)
    scale = max(1.0, float(1 << max(0, bits - 16)))
    delta_mean_lim = 40.0 * scale if bits >= 16 else 2.0
    blk = 1024
    nms_bins = max(1, int(0.4 * sr / hop))

    for idx in order:
        cval = float(corr[idx])
        if cval < 0.45:
            break
        lb = int(lags[idx])
        if any(abs(lb - tb) < nms_bins for tb in tried_bins):
            continue
        tried_bins.append(lb)
        if len(tried_bins) > 8:
            break
        approx_lag = lb * hop
        ov_n = N - approx_lag
        if ov_n < min_exact_n:
            continue

        # Refine candidate sample-accurate lags across 5 probe positions
        cand_lags = set()
        for frac in (0.15, 0.30, 0.50, 0.70, 0.85):
            t0 = int(ov_n * frac)
            w = min(sr * 2, ov_n - t0 - 1)
            if w < sr // 2:
                continue
            win_a = mono[t0 : t0 + w]
            s_lo = max(0, t0 + approx_lag - hop * 4)
            s_hi = min(N, t0 + approx_lag + w + hop * 4)
            seg_b = mono[s_lo:s_hi]
            if len(seg_b) < len(win_a):
                continue
            nf2 = 1 << int(math.ceil(math.log2(len(seg_b) + len(win_a))))
            cc = np.fft.irfft(
                np.fft.rfft(seg_b, nf2) * np.conj(np.fft.rfft(win_a, nf2)), nf2
            )[: len(seg_b) - len(win_a) + 1]
            clag = (s_lo + int(np.argmax(cc))) - t0
            if min_loop_n <= clag < N - min_exact_n:
                cand_lags.add(int(clag))

        for clag in cand_lags:
            if clag in tested_exact_lags:
                continue
            tested_exact_lags.add(clag)

            # Use int64 diff briefly for 24-bit overflow safety, then check exact & delta runs
            a_slice = pcm_i32[clag:]
            b_slice = pcm_i32[: N - clag]

            # 1) Exact equality runs (0 payload bytes -> SEG_LOOP_COPY!)
            eq = np.all(a_slice == b_slice, axis=1)
            ex_runs = _extract_runs(eq, min_exact_n)
            if ex_runs:
                abs_runs = [(clag + s, clag + e) for s, e in ex_runs]
                tot = sum(e - s for s, e in abs_runs)
                # Strongly prefer exact runs (1.0 weight) over delta runs (0.45 weight)
                candidates.append((tot * 1.0, "exact", clag, abs_runs, round(cval, 3)))

            # 2) Low-residual delta runs (for dithered/faded loops -> SEG_LOOP_DELTA)
            nb = len(a_slice) // blk
            if nb >= max(1, min_exact_n // blk):
                diff = a_slice[: nb * blk].astype(np.int64) - b_slice[: nb * blk].astype(np.int64)
                d_blk = diff.reshape(nb, blk, -1)
                bmin = d_blk.min(axis=(1, 2))
                bmax = d_blk.max(axis=(1, 2))
                bmean = np.abs(d_blk).mean(axis=(1, 2))
                # Exclude blocks that are completely identical if we already found exact runs, or include to bridge tiny glitches
                ok_b = (bmin >= min_sval) & (bmax <= max_sval) & (bmean <= delta_mean_lim)
                d_runs = _extract_runs(ok_b, max(1, (min_exact_n + blk - 1) // blk))
                if d_runs:
                    abs_runs = [(clag + s * blk, clag + e * blk) for s, e in d_runs]
                    # Check if any run has non-zero residual (otherwise exact already covers it)
                    tot = sum(e - s for s, e in abs_runs)
                    candidates.append((tot * 0.45, "delta", clag, abs_runs, round(cval, 3)))

    if not candidates:
        return []

    # Sort by score descending and greedily pick non-overlapping loop spans
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = []  # list of dicts with start, end, lag, mode, corr

    def overlaps_any(s, e):
        for c in chosen:
            if not (e <= c["start"] or s >= c["end"]):
                return True
        return False

    for _, mode, lag, runs, cval in candidates:
        for s, e in runs:
            if not overlaps_any(s, e):
                chosen.append(dict(mode=mode, lag=lag, start=s, end=e, len=e - s, corr=cval))

    chosen.sort(key=lambda x: x["start"])
    return chosen


def find_intra_loop(pcm_i16, sr, min_loop_s=15.0, min_exact_s=8.0):
    """Backward-compatible single-loop wrapper around find_intra_loops."""
    loops = find_intra_loops(pcm_i16.astype(np.int32, copy=False), sr, bits=16, min_loop_s=min_loop_s, min_exact_s=min_exact_s)
    if not loops:
        return None
    best = max(loops, key=lambda x: x["len"])
    return dict(
        mode=best["mode"],
        lag=best["lag"],
        exact_start=best["start"],
        exact_end=best["end"],
        exact_len=best["len"],
        corr=best["corr"],
    )


# ---------------------------------------------------------------------------
# NAA0002 Binary Container Encoder & Decoder
# ---------------------------------------------------------------------------
def encode_nms_binary(pcm_i32: np.ndarray, sr: int, bits: int, loops: list, flac_level: int = 8) -> bytes:
    """Encode int32 [N, ch] PCM + detected loops into NAA0002 binary bytes."""
    N, ch = int(pcm_i32.shape[0]), int(pcm_i32.shape[1])
    min_sval = -(1 << (bits - 1))
    max_sval = (1 << (bits - 1)) - 1

    segs = []  # (seg_type, seg_samples, src_offset, payload_bytes)
    pos = 0

    for lp in sorted(loops, key=lambda x: x["start"]):
        s0, s1, lag, mode = int(lp["start"]), int(lp["end"]), int(lp["lag"]), lp["mode"]
        if s0 < pos or s1 > N or s0 - lag < 0 or s1 <= s0:
            continue
        if s0 > pos:
            p = encode_pcm_flac(pcm_i32[pos:s0], sr, bits, level=flac_level, strip=True)
            segs.append((SEG_FLAC, s0 - pos, 0, p))
            pos = s0

        src_off = s0 - lag
        seg_len = s1 - s0
        if mode == "exact" and np.array_equal(pcm_i32[s0:s1], pcm_i32[src_off : src_off + seg_len]):
            segs.append((SEG_LOOP_COPY, seg_len, src_off, b""))
            pos = s1
        elif mode == "delta":
            delta64 = pcm_i32[s0:s1].astype(np.int64) - pcm_i32[src_off : src_off + seg_len].astype(np.int64)
            if int(delta64.min()) >= min_sval and int(delta64.max()) <= max_sval:
                pd = encode_pcm_flac(delta64.astype(np.int32), sr, bits, level=flac_level, strip=True)
                segs.append((SEG_LOOP_DELTA, seg_len, src_off, pd))
                pos = s1
            else:
                p = encode_pcm_flac(pcm_i32[s0:s1], sr, bits, level=flac_level, strip=True)
                segs.append((SEG_FLAC, seg_len, 0, p))
                pos = s1
        else:
            p = encode_pcm_flac(pcm_i32[s0:s1], sr, bits, level=flac_level, strip=True)
            segs.append((SEG_FLAC, seg_len, 0, p))
            pos = s1

    if pos < N:
        p = encode_pcm_flac(pcm_i32[pos:N], sr, bits, level=flac_level, strip=True)
        segs.append((SEG_FLAC, N - pos, 0, p))

    if len(segs) > 0xFFFF:
        raise ValueError(f"too many NAA0002 segments: {len(segs)}")

    parts = [NMS_HEAD.pack(NMS_MAGIC, sr, N, ch, bits, len(segs), 0)]
    for stype, slen, soff, pay in segs:
        parts.append(NMS_SEG.pack(stype, slen, soff, len(pay)))
        if pay:
            parts.append(pay)
    return b"".join(parts)


def decode_nms_binary(data: bytes) -> tuple:
    """Decode NAA0002 binary bytes back to exact (pcm_i32 [N, ch], header_info)."""
    if len(data) < NMS_HEAD.size:
        raise ValueError("NAA0002 truncated header")
    magic, sr, total_samples, ch, bits, num_segs, flags = NMS_HEAD.unpack_from(data, 0)
    if magic != NMS_MAGIC:
        raise ValueError(f"bad NAA0002 magic: {magic!r}")
    if bits not in (8, 16, 24) or ch < 1 or ch > 8:
        raise ValueError(f"invalid NAA0002 format: ch={ch}, bits={bits}")
    if flags != 0:
        raise ValueError(f"unsupported NAA0002 flags: {flags}")

    out = np.empty((total_samples, ch), dtype=np.int32)
    off = NMS_HEAD.size
    dst = 0

    for seg_idx in range(num_segs):
        if off + NMS_SEG.size > len(data):
            raise ValueError(f"NAA0002 truncated segment header {seg_idx}")
        stype, seg_samples, src_off, pay_len = NMS_SEG.unpack_from(data, off)
        off += NMS_SEG.size
        if off + pay_len > len(data):
            raise ValueError(f"NAA0002 truncated segment payload {seg_idx}")
        pay = data[off : off + pay_len]
        off += pay_len

        if dst + seg_samples > total_samples:
            raise ValueError(f"NAA0002 segment {seg_idx} overflows total_samples")

        if stype == SEG_FLAC:
            seg_pcm = decode_flac_bytes_pcm(pay, ch, bits)
            if len(seg_pcm) != seg_samples:
                raise ValueError(f"NAA0002 SEG_FLAC {seg_idx} decoded {len(seg_pcm)} != {seg_samples}")
            out[dst : dst + seg_samples] = seg_pcm
        elif stype == SEG_LOOP_COPY:
            if pay_len != 0 or src_off >= dst:
                raise ValueError(f"NAA0002 invalid SEG_LOOP_COPY {seg_idx} (src={src_off}, dst={dst}, pay={pay_len})")
            done = 0
            lag = dst - src_off
            while done < seg_samples:
                step = min(seg_samples - done, lag)
                out[dst + done : dst + done + step] = out[src_off + done : src_off + done + step]
                done += step
        elif stype == SEG_LOOP_DELTA:
            if src_off >= dst:
                raise ValueError(f"NAA0002 invalid SEG_LOOP_DELTA {seg_idx} (src={src_off}, dst={dst})")
            delta = decode_flac_bytes_pcm(pay, ch, bits)
            if len(delta) != seg_samples:
                raise ValueError(f"NAA0002 SEG_LOOP_DELTA {seg_idx} decoded {len(delta)} != {seg_samples}")
            done = 0
            lag = dst - src_off
            while done < seg_samples:
                step = min(seg_samples - done, lag)
                out[dst + done : dst + done + step] = (
                    out[src_off + done : src_off + done + step] + delta[done : done + step]
                )
                done += step
        else:
            raise ValueError(f"unknown NAA0002 segment type {stype}")

        dst += seg_samples

    if dst != total_samples:
        raise ValueError(f"NAA0002 decoded {dst} samples != total_samples {total_samples}")
    if off != len(data):
        raise ValueError(f"NAA0002 trailing bytes: {len(data) - off}")

    return out, dict(sr=sr, ch=ch, bits=bits, total_samples=total_samples, num_segs=num_segs, flags=flags)


# ---------------------------------------------------------------------------
# Pure-C11 Fixed-Point nms3_core ctypes Bridge & NAA00003 (.nms3) Engine
# ---------------------------------------------------------------------------
_NMS3_LIB = None
_NMS3_LIB_TRIED = False


def _load_nms3_lib():
    global _NMS3_LIB, _NMS3_LIB_TRIED
    if _NMS3_LIB_TRIED:
        return _NMS3_LIB
    _NMS3_LIB_TRIED = True
    cands = []
    if os.environ.get("NMS3_LIB_PATH"):
        cands.append(os.environ["NMS3_LIB_PATH"])
    _work = os.environ.get("NVC_WORK") or os.path.expanduser("~/nvc-work")
    _repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cands.extend([
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "libnms3.so"),
        os.path.join(_repo, "native", "build", "libnms3.so"),
        os.path.join(_work, "research", "audio_next", "libnms3.so"),
    ])
    for p in cands:
        if p and os.path.isfile(p):
            lib = ctypes.CDLL(p)
            lib.nms3_encode_pcm_ex.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.nms3_encode_pcm_ex.restype = ctypes.c_int
            lib.nms3_decode_pcm.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint8, ctypes.c_uint8,
            ]
            lib.nms3_decode_pcm.restype = ctypes.c_int
            lib.nms3_free.argtypes = [ctypes.c_void_p]
            lib.nms3_free.restype = None
            lib.nms3_warp_predict_ex.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int16), ctypes.c_uint8, ctypes.POINTER(ctypes.c_int32),
            ]
            lib.nms3_warp_predict_ex.restype = ctypes.c_int
            _NMS3_LIB = lib
            break
    return _NMS3_LIB


def nms3_core_available() -> bool:
    return _load_nms3_lib() is not None


def nms3_core_encode(pcm_i32: np.ndarray, sr: int, bits: int, frame_size: int = 32768, enc_flags: int = 0) -> bytes:
    """Encode int32 [N, ch] PCM using pure-C11 fixed-point nms3_core."""
    lib = _load_nms3_lib()
    if lib is None:
        raise RuntimeError("libnms3.so not found (set NMS3_LIB_PATH or build libnms3.so)")
    arr = np.ascontiguousarray(pcm_i32, dtype=np.int32)
    n_frames, ch = int(arr.shape[0]), int(arr.shape[1])
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = lib.nms3_encode_pcm_ex(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_frames, int(sr), int(ch), int(bits), int(frame_size), int(enc_flags),
        ctypes.byref(out_ptr), ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"nms3_encode_pcm_ex failed (rc={rc})")
    try:
        return ctypes.string_at(out_ptr, int(out_len.value))
    finally:
        lib.nms3_free(out_ptr)


def nms3_core_decode(data: bytes, n_frames: int, sr: int, ch: int, bits: int) -> np.ndarray:
    """Decode nms3_core bitstream into exact int32 [n_frames, ch] PCM (pure integer C11)."""
    lib = _load_nms3_lib()
    if lib is None:
        raise RuntimeError("libnms3.so not found (set NMS3_LIB_PATH or build libnms3.so)")
    buf = np.frombuffer(data, dtype=np.uint8)
    out = np.empty((int(n_frames), int(ch)), dtype=np.int32)
    rc = lib.nms3_decode_pcm(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(data),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_frames), int(sr), int(ch), int(bits),
    )
    if rc != 0:
        raise RuntimeError(f"nms3_decode_pcm failed (rc={rc})")
    return out


def nms3_warp_predict(
    ref_pcm: np.ndarray,
    out_len: int,
    bits: int,
    src_start_q32: int,
    rate_q32: int,
    fir9_w: np.ndarray = None,
    fir_qbits: int = 15,
) -> np.ndarray:
    """Deterministic fixed-point 16-tap Kaiser-sinc warp + optional FIR-9 prediction (pure integer C11)."""
    lib = _load_nms3_lib()
    if lib is None:
        raise RuntimeError("libnms3.so not found (set NMS3_LIB_PATH or build libnms3.so)")
    ref_c = np.ascontiguousarray(ref_pcm, dtype=np.int32)
    ref_len, ch = int(ref_c.shape[0]), int(ref_c.shape[1])
    pred = np.empty((int(out_len), ch), dtype=np.int32)
    if fir9_w is not None:
        fw = np.ascontiguousarray(fir9_w, dtype=np.int16)
        fptr = fw.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
    else:
        fptr = ctypes.POINTER(ctypes.c_int16)()
    rc = lib.nms3_warp_predict_ex(
        ref_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ref_len, int(out_len), ch, int(bits),
        ctypes.c_int64(int(src_start_q32)), ctypes.c_uint64(int(rate_q32)),
        fptr, ctypes.c_uint8(int(fir_qbits)),
        pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError(f"nms3_warp_predict_ex failed (rc={rc})")
    return pred


def fit_fir9_weights(warped_pcm: np.ndarray, tgt_pcm: np.ndarray) -> tuple:
    """Fit optimal quantized FIR-9 (ch x ch x 9) filter + adaptive Q-shift (12..15) for warped -> tgt."""
    N, ch = int(warped_pcm.shape[0]), int(warped_pcm.shape[1])
    if ch not in (1, 2) or N < 64:
        return None, 15
    pad = np.pad(warped_pcm, ((4, 4), (0, 0)), mode="edge")
    step = max(1, N // 150000)
    idx = np.arange(0, N, step)
    cols = []
    for ic in range(ch):
        for k in range(9):
            cols.append(pad[idx + k, ic].astype(np.float64))
    R = np.stack(cols, axis=1)  # [M, 9*ch]
    X = tgt_pcm[idx].astype(np.float64)  # [M, ch]
    n_col = 9 * ch
    A = R.T @ R
    A += np.eye(n_col) * (1e-6 * float(np.trace(A)) / n_col + 1e-3)
    try:
        W = np.linalg.solve(A, R.T @ X)  # [9*ch, ch]
    except np.linalg.LinAlgError:
        return None, 15
    mx = float(np.max(np.abs(W)))
    qbits = 15
    while qbits > 10 and mx * float(1 << qbits) > 32760.0:
        qbits -= 1
    sc = float(1 << qbits)
    out = np.zeros((ch, ch, 9), dtype=np.int16)
    for oc in range(ch):
        for ic in range(ch):
            for k in range(9):
                val = int(round(float(W[ic * 9 + k, oc]) * sc))
                out[oc, ic, k] = max(-32767, min(32767, val))
    return out, qbits


def _fft_xcorr_1d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Valid cross-correlation corr[k] = sum_j a[k+j] * b[j] using numpy FFT (zero scipy dependency)."""
    la, lb = len(a), len(b)
    if la < lb or lb == 0:
        return np.zeros(0, dtype=np.float64)
    nfft = 1 << int(math.ceil(math.log2(la + lb - 1)))
    fa = np.fft.rfft(a, nfft)
    fb = np.fft.rfft(b[::-1], nfft)
    cc = np.fft.irfft(fa * fb, nfft)[lb - 1 : la]
    return cc


def _probe_align_warped(ref_pcm: np.ndarray, tgt_mono: np.ndarray, sr: int, rate_f: float,
                        t_start: int, win_len: int, approx_src: int = None, search_pad: int = None):
    """Find best exact source coordinate in ref_pcm matching tgt_mono[t_start : t_start+win_len] at rate_f."""
    N_ref = len(ref_pcm)
    q = tgt_mono[t_start : t_start + win_len]
    q_norm = float(np.sqrt(np.dot(q, q)) + 1e-9)
    rate_q32 = int(round(rate_f * (1 << 32)))

    if approx_src is None:
        # Coarse search across entire reference warped at rate_f (downsampled by ds)
        ds = 16 if sr < 60000 else 32
        out_tot = max(1, int(N_ref / rate_f))
        if out_tot < win_len:
            return None, 0.0
        # Fast float resample of ref mono for coarse search only (decoder never touches this!)
        ref_m = ref_pcm.mean(axis=1).astype(np.float64)
        n_ds = out_tot // ds
        q_ds_len = win_len // ds
        if n_ds <= q_ds_len or q_ds_len < 16:
            return None, 0.0
        pos_ds = (np.arange(n_ds, dtype=np.float64) * ds) * rate_f
        pos_ds = np.clip(pos_ds, 0.0, float(N_ref - 1))
        idx0 = pos_ds.astype(np.int64)
        frac = pos_ds - idx0
        idx1 = np.minimum(idx0 + 1, N_ref - 1)
        r_ds = ref_m[idx0] * (1.0 - frac) + ref_m[idx1] * frac
        q_ds = q[: q_ds_len * ds].reshape(q_ds_len, ds).mean(axis=1)
        cc = _fft_xcorr_1d(r_ds, q_ds)
        cs = np.concatenate([[0.0], np.cumsum(r_ds * r_ds)])
        re = np.maximum(cs[q_ds_len:] - cs[:-q_ds_len], 1e-9)
        qn_ds = float(np.sqrt(np.dot(q_ds, q_ds)) + 1e-9)
        ncc = np.abs(cc) / (np.sqrt(re) * qn_ds)
        best_ds = int(np.argmax(ncc))
        approx_src = int(round(best_ds * ds * rate_f))
        search_pad = ds * 16

    pad = search_pad if search_pad is not None else 2048
    out_pad = int(math.ceil(pad / max(rate_f, 0.1)))
    src0 = max(0, approx_src - pad)
    seg_out_len = win_len + 2 * out_pad
    max_avail = int((N_ref - src0) / rate_f)
    seg_out_len = min(seg_out_len, max_avail)
    if seg_out_len < win_len:
        return None, 0.0

    # Use exact C11 nms3_warp_predict for fine sample-accurate correlation!
    w_seg = nms3_warp_predict(ref_pcm, seg_out_len, 0, src0 << 32, rate_q32, None, 15)
    wm = w_seg.mean(axis=1).astype(np.float64)
    cc_f = _fft_xcorr_1d(wm, q)
    cs_f = np.concatenate([[0.0], np.cumsum(wm * wm)])
    re_f = np.maximum(cs_f[win_len:] - cs_f[:-win_len], 1e-9)
    ncc_f = np.abs(cc_f) / (np.sqrt(re_f) * q_norm)
    j = int(np.argmax(ncc_f))
    corr = float(ncc_f[j])
    # Exact sub-sample phase refinement using C11 nms3_warp_predict on a compact 8192-sample window (< 1 ms!)
    exact_src_f = float(src0) + float(j) * rate_f
    sub_w = min(win_len, 8192)
    q_sub = q[:sub_w]
    qn_sub = float(np.sqrt(np.dot(q_sub, q_sub)) + 1e-9)
    best_sc = -1.0
    for step in (0.25, 0.0625, 0.015625):
        center = exact_src_f
        for k in (-3, -2, -1, 0, 1, 2, 3):
            cand_src = center + k * step
            ws = nms3_warp_predict(ref_pcm, sub_w, 0, int(round(cand_src * (1 << 32))), rate_q32, None, 15)
            wm_s = ws.mean(axis=1).astype(np.float64)
            wn = float(np.sqrt(np.dot(wm_s, wm_s)) + 1e-9)
            sc = abs(float(np.dot(wm_s, q_sub))) / (wn * qn_sub)
            if sc > best_sc:
                best_sc = sc
                exact_src_f = cand_src
    return exact_src_f, max(corr, best_sc)


def detect_ref_alignment(
    ref_pcm: np.ndarray,
    tgt_pcm: np.ndarray,
    sr: int,
    bits: int,
    detect_warp: bool = True,
) -> dict:
    """Detect exact (src_start_q32, rate_q32, fir9_w, fir_qbits) aligning ref_pcm -> tgt_pcm.

    Handles:
      - 1.0x exact/offset remasters & Instrumental -> Vocal pairs (with FIR-9 EQ/phase matching)
      - Speed/pitch warped variants (Nightcore 1.25x, Slowed 0.80x, Speed Shoes, CD clock drift!)
    Returns dict with alignment params + L1 reduction ratio, or None if uncorrelated.
    """
    N_ref, ch_r = int(ref_pcm.shape[0]), int(ref_pcm.shape[1])
    N_tgt, ch_t = int(tgt_pcm.shape[0]), int(tgt_pcm.shape[1])
    if ch_r != ch_t or ch_t not in (1, 2) or N_tgt < sr // 2 or N_ref < sr // 2:
        return None

    tgt_mono = tgt_pcm.mean(axis=1).astype(np.float64)
    tgt_l1 = float(np.abs(tgt_pcm).mean())
    if tgt_l1 < 1e-6:
        return None

    # Candidate initial rates: always try 1.0x first; if detect_warp, also try duration ratio & standard rates!
    cand_rates = [1.0]
    if detect_warp:
        dur_r = float(N_ref) / float(N_tgt)
        if 0.55 <= dur_r <= 1.85 and abs(dur_r - 1.0) > 0.005:
            cand_rates.append(dur_r)
            # Snap nearby clean fractions (e.g. 1.25, 1.20, 0.80, 1.50, 1.3333)
            for snap in (1.25, 1.20, 1.30, 1.15, 1.10, 1.50, 0.85, 0.80, 0.75, 4.0 / 3.0):
                if abs(dur_r - snap) < 0.03 and all(abs(snap - r) > 1e-4 for r in cand_rates):
                    cand_rates.append(snap)

    win = min(sr * 10, N_tgt // 3)
    t_early = max(0, min(N_tgt // 5, N_tgt - win))
    t_late = max(t_early + win // 2, min((N_tgt * 3) // 4, N_tgt - win))
    if t_late + win > N_tgt:
        t_late = max(0, N_tgt - win)

    best = None
    for r0 in cand_rates:
        src_e, corr_e = _probe_align_warped(ref_pcm, tgt_mono, sr, r0, t_early, win)
        if src_e is None or corr_e < 0.28:
            continue

        rate_f = r0
        src_start_f = src_e - t_early * rate_f

        # Two-point rate refinement (locks CD clock drift & Nightcore rate to <0.05 sample across song!)
        if t_late > t_early + sr:
            approx_late = int(round(src_e + (t_late - t_early) * r0))
            if 0 <= approx_late < N_ref:
                src_l, corr_l = _probe_align_warped(
                    ref_pcm, tgt_mono, sr, r0, t_late, win,
                    approx_src=approx_late, search_pad=max(2048, int(0.03 * (t_late - t_early))),
                )
                if src_l is not None and corr_l > 0.25:
                    rate_refined = (src_l - src_e) / float(t_late - t_early)
                    if 0.5 <= rate_refined <= 2.0:
                        # Snap to exact r0 (e.g. 1.0x or 1.25x) if drift < 0.5 sample over full track!
                        if abs(rate_refined - r0) * N_tgt < 0.5:
                            rate_f = r0
                            # Average early and late start estimates for optimal sub-sample lock
                            s_e0 = src_e - t_early * rate_f
                            s_l0 = src_l - t_late * rate_f
                            src_start_f = 0.5 * (s_e0 + s_l0)
                            if rate_f == 1.0 and abs(src_start_f - round(src_start_f)) < 0.15:
                                src_start_f = round(src_start_f)
                        else:
                            rate_f = rate_refined
                            src_start_f = src_e - t_early * rate_f
                            # Re-verify early probe at refined rate for exact fractional phase!
                            src_e2, corr_e2 = _probe_align_warped(
                                ref_pcm, tgt_mono, sr, rate_f, t_early, win,
                                approx_src=int(round(src_e)), search_pad=256,
                            )
                            if src_e2 is not None and corr_e2 >= corr_e * 0.95:
                                src_start_f = src_e2 - t_early * rate_f
                                corr_e = corr_e2

        src_start_q32 = int(round(src_start_f * (1 << 32)))
        rate_q32 = int(round(rate_f * (1 << 32)))
        warped = nms3_warp_predict(ref_pcm, N_tgt, bits, src_start_q32, rate_q32, None, 15)
        fir9_w, fir_qbits = fit_fir9_weights(warped, tgt_pcm)
        if fir9_w is not None:
            pred = nms3_warp_predict(ref_pcm, N_tgt, bits, src_start_q32, rate_q32, fir9_w, fir_qbits)
        else:
            pred = warped
        res_l1 = float(np.abs(tgt_pcm - pred).mean())
        ratio = res_l1 / tgt_l1
        if best is None or ratio < best["l1_ratio"]:
            best = dict(
                src_start_q32=src_start_q32,
                rate_q32=rate_q32,
                rate_f=rate_f,
                fir9_w=fir9_w,
                fir_qbits=fir_qbits,
                corr=round(corr_e, 4),
                l1_ratio=ratio,
                pred=pred,
            )
        if ratio < 0.15:
            break  # Already an unmistakable match (e.g. Nightcore warp L1 ratio ~0.002!)

    if best is None or best["l1_ratio"] > 0.85:
        return None
    return best


def encode_nms3_binary(
    pcm_i32: np.ndarray,
    sr: int,
    bits: int,
    segments: list = None,
    ref_pcm: np.ndarray = None,
    flac_level: int = 8,
    frame_size: int = 32768,
) -> bytes:
    """Encode int32 [N, ch] PCM into NAA00003 (.nms3) binary container.

    segments: optional list of tuples covering [0..N) contiguously:
      - ("nms3", s0, s1)
      - ("flac", s0, s1)
      - ("loop_copy", s0, s1, src_off)
      - ("loop_delta", s0, s1, src_off)
      - ("ref_warp", s0, s1, is_ext, src_start_q32, rate_q32, fir9_w, fir_qbits, res_codec)
        where res_codec is "nms3" (default) or "flac".
    If segments is None, encodes the whole track as one SEG_NMS3 segment.
    """
    N, ch = int(pcm_i32.shape[0]), int(pcm_i32.shape[1])
    if segments is None:
        segments = [("nms3", 0, N)]

    packed_segs = []
    pos = 0
    for seg in segments:
        kind = seg[0]
        s0, s1 = int(seg[1]), int(seg[2])
        if s0 != pos or s1 < s0 or s1 > N:
            raise ValueError(f"NAA00003 non-contiguous segment {seg} at pos={pos}, N={N}")
        seg_len = s1 - s0
        if kind == "nms3":
            pay = nms3_core_encode(pcm_i32[s0:s1], sr, bits, frame_size=frame_size)
            packed_segs.append((SEG_NMS3, seg_len, 0, pay))
        elif kind == "flac":
            pay = encode_pcm_flac(pcm_i32[s0:s1], sr, bits, level=flac_level, strip=True)
            packed_segs.append((SEG_FLAC, seg_len, 0, pay))
        elif kind == "loop_copy":
            src_off = int(seg[3])
            if not np.array_equal(pcm_i32[s0:s1], pcm_i32[src_off : src_off + seg_len]):
                raise ValueError("NAA00003 loop_copy mismatch")
            packed_segs.append((SEG_LOOP_COPY, seg_len, src_off, b""))
        elif kind == "loop_delta":
            src_off = int(seg[3])
            delta = (pcm_i32[s0:s1] - pcm_i32[src_off : src_off + seg_len]).astype(np.int32)
            pay = encode_pcm_flac(delta, sr, bits, level=flac_level, strip=True)
            packed_segs.append((SEG_LOOP_DELTA, seg_len, src_off, pay))
        elif kind == "ref_warp":
            is_ext = bool(seg[3])
            src_start_q32 = int(seg[4])
            rate_q32 = int(seg[5])
            fir9_w = seg[6]
            fir_qbits = int(seg[7]) if len(seg) > 7 and seg[7] is not None else 15
            res_codec = seg[8] if len(seg) > 8 and seg[8] is not None else "nms3"
            src_pcm = ref_pcm if is_ext else pcm_i32[:s0]
            if src_pcm is None or len(src_pcm) == 0:
                raise ValueError("NAA00003 SEG_REF_WARP missing reference PCM")
            pred = nms3_warp_predict(src_pcm, seg_len, bits, src_start_q32, rate_q32, fir9_w, fir_qbits)
            res = (pcm_i32[s0:s1] - pred).astype(np.int32)

            rflags = (NMS3_REF_FLAG_EXT if is_ext else 0)
            fir_bytes = b""
            if fir9_w is not None:
                rflags |= NMS3_REF_FLAG_FIR9
                fir_bytes = np.ascontiguousarray(fir9_w, dtype="<i2").tobytes()
            if np.any(res != 0):
                if res_codec == "flac":
                    rflags |= NMS3_REF_FLAG_RES_FLAC
                    res_bytes = encode_pcm_flac(res, sr, bits, level=flac_level, strip=True)
                else:
                    res_bytes = nms3_core_encode(res, sr, bits, frame_size=frame_size)
            else:
                res_bytes = b""
            subhdr = NMS3_REF_WARP_SUBHDR.pack(rflags, fir_qbits if fir9_w is not None else 0, 0, src_start_q32, rate_q32)
            pay = subhdr + fir_bytes + res_bytes
            info_off = max(0, min(0xFFFFFFFF, src_start_q32 >> 32))
            packed_segs.append((SEG_REF_WARP, seg_len, info_off, pay))
        else:
            raise ValueError(f"unknown NAA00003 segment kind: {kind}")
        pos = s1

    if pos != N:
        raise ValueError(f"NAA00003 segments covered {pos} != {N}")
    if len(packed_segs) > 0xFFFF:
        raise ValueError(f"too many NAA00003 segments: {len(packed_segs)}")

    parts = [NMS_HEAD.pack(NMS3_MAGIC, sr, N, ch, bits, len(packed_segs), 0)]
    for stype, slen, soff, pay in packed_segs:
        parts.append(NMS_SEG.pack(stype, slen, soff, len(pay)))
        if pay:
            parts.append(pay)
    return b"".join(parts)


def decode_nms3_binary(data: bytes, ref_pcm: np.ndarray = None) -> tuple:
    """Decode NAA00002 or NAA00003 binary bytes back to exact (pcm_i32 [N, ch], header_info)."""
    if len(data) < NMS_HEAD.size:
        raise ValueError("NAA0003 truncated header")
    magic, sr, total_samples, ch, bits, num_segs, flags = NMS_HEAD.unpack_from(data, 0)
    if magic == NMS_MAGIC:
        return decode_nms_binary(data)
    if magic != NMS3_MAGIC:
        raise ValueError(f"bad NAA0003 magic: {magic!r}")
    if bits not in (8, 16, 24) or ch < 1 or ch > 8:
        raise ValueError(f"invalid NAA0003 format: ch={ch}, bits={bits}")
    if flags != 0:
        raise ValueError(f"unsupported NAA0003 flags: {flags}")

    out = np.empty((total_samples, ch), dtype=np.int32)
    off = NMS_HEAD.size
    dst = 0

    for seg_idx in range(num_segs):
        if off + NMS_SEG.size > len(data):
            raise ValueError(f"NAA0003 truncated segment header {seg_idx}")
        stype, seg_samples, src_off, pay_len = NMS_SEG.unpack_from(data, off)
        off += NMS_SEG.size
        if off + pay_len > len(data):
            raise ValueError(f"NAA0003 truncated segment payload {seg_idx}")
        pay = data[off : off + pay_len]
        off += pay_len

        if dst + seg_samples > total_samples:
            raise ValueError(f"NAA0003 segment {seg_idx} overflows total_samples")

        if stype == SEG_FLAC:
            seg_pcm = decode_flac_bytes_pcm(pay, ch, bits)
            if len(seg_pcm) != seg_samples:
                raise ValueError(f"NAA0003 SEG_FLAC {seg_idx} decoded {len(seg_pcm)} != {seg_samples}")
            out[dst : dst + seg_samples] = seg_pcm
        elif stype == SEG_LOOP_COPY:
            if pay_len != 0 or src_off >= dst:
                raise ValueError(f"NAA0003 invalid SEG_LOOP_COPY {seg_idx}")
            done = 0
            lag = dst - src_off
            while done < seg_samples:
                step = min(seg_samples - done, lag)
                out[dst + done : dst + done + step] = out[src_off + done : src_off + done + step]
                done += step
        elif stype == SEG_LOOP_DELTA:
            if src_off >= dst:
                raise ValueError(f"NAA0003 invalid SEG_LOOP_DELTA {seg_idx}")
            delta = decode_flac_bytes_pcm(pay, ch, bits)
            if len(delta) != seg_samples:
                raise ValueError(f"NAA0003 SEG_LOOP_DELTA {seg_idx} decoded {len(delta)} != {seg_samples}")
            done = 0
            lag = dst - src_off
            while done < seg_samples:
                step = min(seg_samples - done, lag)
                out[dst + done : dst + done + step] = (
                    out[src_off + done : src_off + done + step] + delta[done : done + step]
                )
                done += step
        elif stype == SEG_NMS3:
            out[dst : dst + seg_samples] = nms3_core_decode(pay, seg_samples, sr, ch, bits)
        elif stype == SEG_REF_WARP:
            if pay_len < NMS3_REF_WARP_SUBHDR.size:
                raise ValueError(f"NAA0003 truncated SEG_REF_WARP subheader {seg_idx}")
            rflags, fir_qbits, rres, src_start_q32, rate_q32 = NMS3_REF_WARP_SUBHDR.unpack_from(pay, 0)
            if (rflags & ~0x07) != 0 or rres != 0:
                raise ValueError(f"NAA0003 invalid SEG_REF_WARP flags/reserved {seg_idx}")
            sub_pos = NMS3_REF_WARP_SUBHDR.size
            is_ext = (rflags & NMS3_REF_FLAG_EXT) != 0
            has_fir9 = (rflags & NMS3_REF_FLAG_FIR9) != 0
            res_is_flac = (rflags & NMS3_REF_FLAG_RES_FLAC) != 0

            fir9_w = None
            if has_fir9:
                n_w = ch * ch * 9
                if sub_pos + n_w * 2 > pay_len:
                    raise ValueError(f"NAA0003 truncated SEG_REF_WARP FIR-9 {seg_idx}")
                fir9_w = np.frombuffer(pay, dtype="<i2", count=n_w, offset=sub_pos).reshape(ch, ch, 9)
                sub_pos += n_w * 2

            src_pcm = ref_pcm if is_ext else out[:dst]
            if src_pcm is None or len(src_pcm) == 0:
                raise ValueError(f"NAA0003 SEG_REF_WARP {seg_idx} missing reference PCM (ext={is_ext})")
            pred = nms3_warp_predict(src_pcm, seg_samples, bits, src_start_q32, rate_q32, fir9_w, fir_qbits or 15)

            res_pay = pay[sub_pos:]
            if len(res_pay) > 0:
                if res_is_flac:
                    res = decode_flac_bytes_pcm(res_pay, ch, bits)
                else:
                    res = nms3_core_decode(res_pay, seg_samples, sr, ch, bits)
                out[dst : dst + seg_samples] = (pred.astype(np.int64) + res.astype(np.int64)).astype(np.int32)
            else:
                out[dst : dst + seg_samples] = pred
        else:
            raise ValueError(f"unknown NAA0003 segment type {stype}")

        dst += seg_samples

    if dst != total_samples:
        raise ValueError(f"NAA0003 decoded {dst} samples != total_samples {total_samples}")
    if off != len(data):
        raise ValueError(f"NAA0003 trailing bytes: {len(data) - off}")

    return out, dict(sr=sr, ch=ch, bits=bits, total_samples=total_samples, num_segs=num_segs, flags=flags)


# ---------------------------------------------------------------------------
# Worker helper for parallel batch encoding (top-level for multiprocessing)
# ---------------------------------------------------------------------------
def _encode_unique_track_worker(args):
    """Process one unique FLAC file in a worker process (CPU-heavy FLAC-8 + loop search).

    Writes encoded audio payload to a temp file and returns a compact dict for atomic commit.
    """
    rel_path, src_path, tmp_dir = args
    st = os.stat(src_path)
    with open(src_path, "rb") as f:
        orig_bytes = f.read()
    orig_size = len(orig_bytes)

    pcm, raw_pcm, hdr = decode_flac_file_pcm(src_path)
    si = hdr["streaminfo"]
    sr, ch, bits = si["sr"], si["ch"], si["bits"]
    total_samples = len(pcm)
    pcm_sha = sha256_bytes(raw_pcm)
    pcm_md5 = md5_bytes(raw_pcm)

    # Compare stripped original FLAC frames vs fresh FLAC -8 (--no-padding --no-seektable)
    orig_stripped = strip_flac_bytes(orig_bytes)
    flac8_stripped = encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=8, strip=True)
    best_flac = flac8_stripped if len(flac8_stripped) < len(orig_stripped) else orig_stripped

    # Search for intra-track loops
    loops = find_intra_loops(pcm, sr, bits)
    audio_mode = "flac_frames"
    obj_ext = "flac"
    obj_bytes = best_flac
    loop_saved = 0
    flac1_frames_len = None

    if loops:
        nms_bytes = encode_nms_binary(pcm, sr, bits, loops, flac_level=8)
        if len(nms_bytes) <= int(len(best_flac) * (1.0 - NMS_LOOP_MIN_GAIN)):
            # Mandatory bit-exact lossless verification before accepting nms_loop!
            dec_pcm, _ = decode_nms_binary(nms_bytes)
            if sha256_bytes(pcm_to_packed_bytes(dec_pcm, bits)) != pcm_sha:
                raise RuntimeError(f"NAA0002 bit-exact verification failed on {rel_path}")
            audio_mode = "nms_loop"
            obj_ext = "nms"
            obj_bytes = nms_bytes
            loop_saved = len(best_flac) - len(nms_bytes)
            # Measure fast level-1 FLAC audio frames length so rebuilt file size is exact
            f1 = encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=1, strip=True)
            f1_hdr = parse_flac_bytes(f1)
            flac1_frames_len = f1_hdr["frames_len"]

    obj_sha = sha256_bytes(obj_bytes)
    fd, tmp_obj = tempfile.mkstemp(prefix="nms_obj_", suffix="." + obj_ext, dir=tmp_dir)
    with os.fdopen(fd, "wb") as fo:
        fo.write(obj_bytes)

    if obj_ext == "flac":
        bf_hdr = parse_flac_bytes(best_flac)
        frames_len = bf_hdr["frames_len"]
    else:
        frames_len = flac1_frames_len

    return dict(
        rel_path=rel_path,
        src_path=src_path,
        orig_size=orig_size,
        mtime_ns=st.st_mtime_ns,
        mode_bits=st.st_mode & 0o7777,
        pcm_sha256=pcm_sha,
        pcm_md5=pcm_md5,
        sr=sr,
        ch=ch,
        bits=bits,
        total_samples=total_samples,
        audio_mode=audio_mode,
        obj_sha=obj_sha,
        obj_ext=obj_ext,
        obj_size=len(obj_bytes),
        tmp_obj=tmp_obj,
        frames_len=frames_len,
        loop_saved=loop_saved,
        preserved=hdr["preserved"],
        pic_bytes=hdr["pic_bytes"],
        loops=loops,
    )


# ---------------------------------------------------------------------------
# AudioNmsStore (<plain>/audio/)
# ---------------------------------------------------------------------------
class AudioNmsStore:
    """Hi-Fi lossless .nms (NAA0002) audio archive store under <plain>/audio/."""

    def __init__(self, plain: str, cache: str = None):
        self.plain = plain
        self.root = os.path.join(plain, "audio")
        self.cache = os.path.join(cache or os.path.join(plain, "cache"), "audio-nms-built")
        self.maps = {}       # rel_path -> map dict
        self.pcm_index = {}  # pcm_sha256 -> (obj_sha, obj_ext, frames_len)
        self.obj_refs = {}   # obj_sha -> (ref_obj_sha, ref_obj_ext)
        self.load()

    def load(self):
        self.maps = {}
        self.pcm_index = {}
        self.obj_refs = {}
        d = os.path.join(self.root, "map")
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if not f.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(d, f), "r", encoding="utf-8") as fh:
                        m = json.load(fh)
                    if m.get("format") != "nms":
                        continue
                    path = m["path"]
                    self.maps[path] = m
                    psha = m.get("pcm_sha256")
                    osha = m.get("obj_sha")
                    if psha and osha:
                        am = m.get("audio_mode")
                        oext = m.get("obj_ext") or (
                            "nms3" if am in ("nms3", "nms3_ref") else ("nms" if am == "nms_loop" else "flac")
                        )
                        flen = m.get("frames_len")
                        pkey = (psha, m.get("sr"), m.get("ch"), m.get("bits"), m.get("total_samples"))
                        if pkey not in self.pcm_index or am != "pcm_ref":
                            self.pcm_index[pkey] = (osha, oext, flen)
                        if m.get("ref_obj_sha"):
                            self.obj_refs[osha] = (m["ref_obj_sha"], m.get("ref_obj_ext") or "flac")
                except (OSError, ValueError, KeyError):
                    pass
        return self

    def sig(self):
        d = os.path.join(self.root, "map")
        try:
            return tuple(sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(d)))
        except OSError:
            return ()

    def obj_path(self, sha: str, ext: str) -> str:
        return os.path.join(self.root, "obj", sha[:2], f"{sha}.{ext}")

    def art_path(self, sha: str, xz: bool = False) -> str:
        suf = ".pic.xz" if xz else ".pic"
        return os.path.join(self.root, "art", sha[:2], sha + suf)

    def map_path(self, rel_path: str) -> str:
        return os.path.join(self.root, "map", hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:32] + ".json")

    def _put_bytes_atomic(self, dst: str, data: bytes) -> int:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) == len(data):
            return len(data)
        tmp = dst + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        return len(data)

    def _put_file_atomic(self, src_tmp: str, dst: str) -> int:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sz = os.path.getsize(src_tmp)
        if os.path.exists(dst) and os.path.getsize(dst) == sz:
            os.unlink(src_tmp)
            return sz
        try:
            os.replace(src_tmp, dst)
        except OSError:
            tmp = dst + f".{os.getpid()}.tmp"
            with open(src_tmp, "rb") as fin, open(tmp, "wb") as fout:
                while True:
                    buf = fin.read(1 << 20)
                    if not buf:
                        break
                    fout.write(buf)
                fout.flush()
                os.fsync(fout.fileno())
            os.unlink(src_tmp)
            os.replace(tmp, dst)
        return sz

    def put_art(self, raw_pic_payload: bytes) -> tuple:
        """Deduplicate a raw FLAC PICTURE block payload into audio/art/<p2>/<sha>.pic[.xz].

        Returns (art_sha, art_xz, stored_bytes, is_new).
        """
        art_sha = sha256_bytes(raw_pic_payload)
        p_xz = self.art_path(art_sha, xz=True)
        p_raw = self.art_path(art_sha, xz=False)
        if os.path.exists(p_xz):
            return art_sha, True, os.path.getsize(p_xz), False
        if os.path.exists(p_raw):
            return art_sha, False, os.path.getsize(p_raw), False

        xz_data = lzma.compress(raw_pic_payload, format=lzma.FORMAT_XZ, preset=6)
        if len(xz_data) <= int(len(raw_pic_payload) * 0.95):
            sz = self._put_bytes_atomic(p_xz, xz_data)
            return art_sha, True, sz, True
        sz = self._put_bytes_atomic(p_raw, raw_pic_payload)
        return art_sha, False, sz, True

    def get_art(self, art_sha: str, art_xz: bool) -> bytes:
        p = self.art_path(art_sha, xz=art_xz)
        with open(p, "rb") as f:
            raw = f.read()
        if art_xz:
            raw = lzma.decompress(raw)
        if sha256_bytes(raw) != art_sha:
            raise RuntimeError(f"audio art SHA-256 mismatch for {art_sha}")
        return raw

    def _build_meta_blocks_json(self, preserved: list) -> tuple:
        """Convert parsed preserved blocks to JSON meta_blocks list + compute exact metadata byte overhead.

        Returns (meta_blocks_json, meta_total_bytes, new_art_bytes).
        """
        meta_blocks = []
        meta_total_bytes = 0
        new_art_bytes = 0
        for btype, payload in preserved:
            meta_total_bytes += 4 + len(payload)
            if btype == FLAC_META_PICTURE:
                art_sha, art_xz, stored_sz, is_new = self.put_art(payload)
                if is_new:
                    new_art_bytes += stored_sz
                meta_blocks.append(dict(type=FLAC_META_PICTURE, art_sha=art_sha, art_xz=art_xz, art_size=len(payload)))
            else:
                meta_blocks.append(dict(type=btype, b64=base64.b64encode(payload).decode("ascii")))
        return meta_blocks, meta_total_bytes, new_art_bytes

    def _resolve_meta_blocks(self, m: dict) -> list:
        """Resolve JSON meta_blocks back to [(block_type, raw_payload_bytes), ...]."""
        out = []
        for blk in m.get("meta_blocks", []):
            bt = int(blk["type"])
            if bt == FLAC_META_PICTURE and "art_sha" in blk:
                payload = self.get_art(blk["art_sha"], bool(blk.get("art_xz", False)))
            else:
                payload = base64.b64decode(blk["b64"])
            out.append((bt, payload))
        return out

    def _write_map(self, m: dict):
        p = self.map_path(m["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(m, f, sort_keys=True, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        self.maps[m["path"]] = m
        am = m.get("audio_mode")
        oext = m.get("obj_ext") or (
            "nms3" if am in ("nms3", "nms3_ref") else ("nms" if am == "nms_loop" else "flac")
        )
        pkey = (m["pcm_sha256"], m.get("sr"), m.get("ch"), m.get("bits"), m.get("total_samples"))
        if pkey not in self.pcm_index or am != "pcm_ref":
            self.pcm_index[pkey] = (m["obj_sha"], oext, m.get("frames_len"))
        if m.get("ref_obj_sha"):
            self.obj_refs[m["obj_sha"]] = (m["ref_obj_sha"], m.get("ref_obj_ext") or "flac")

    def _compute_rebuilt_size(self, meta_total_bytes: int, frames_len: int) -> int:
        # fLaC (4) + STREAMINFO header (4) + STREAMINFO body (34) + meta_blocks + raw FLAC frames
        return 4 + 4 + 34 + meta_total_bytes + frames_len

    def store_flac(self, rel_path: str, src_path: str, verify: bool = True) -> dict:
        """Encode and store a single FLAC file into <plain>/audio/ with 100% lossless verification."""
        rel_path = rel_path.strip("/")
        st = os.stat(src_path)
        pcm, raw_pcm, hdr = decode_flac_file_pcm(src_path)
        si = hdr["streaminfo"]
        sr, ch, bits = si["sr"], si["ch"], si["bits"]
        total_samples = len(pcm)
        pcm_sha = sha256_bytes(raw_pcm)
        pcm_md5 = md5_bytes(raw_pcm)

        meta_blocks, meta_total_bytes, new_art_bytes = self._build_meta_blocks_json(hdr["preserved"])

        # 1) Cross-track exact PCM deduplication check (strictly typed by sr, ch, bits, total_samples!)
        pcm_key = (pcm_sha, sr, ch, bits, total_samples)
        if pcm_key in self.pcm_index:
            obj_sha, obj_ext, frames_len = self.pcm_index[pcm_key]
            if frames_len is None:
                if obj_ext == "flac":
                    frames_len = parse_flac_header_file(self.obj_path(obj_sha, "flac"))["frames_len"]
                else:
                    f1 = encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=1, strip=True)
                    frames_len = parse_flac_bytes(f1)["frames_len"]
            rebuilt_size = self._compute_rebuilt_size(meta_total_bytes, frames_len)
            m = dict(
                version=3 if obj_ext == "nms3" else 2,
                format="nms",
                path=rel_path,
                size=rebuilt_size,
                mtime_ns=st.st_mtime_ns,
                mode_bits=st.st_mode & 0o7777,
                stored_bytes=0,
                pcm_sha256=pcm_sha,
                pcm_md5=pcm_md5,
                sr=sr,
                ch=ch,
                bits=bits,
                total_samples=total_samples,
                audio_mode="pcm_ref",
                obj_sha=obj_sha,
                obj_ext=obj_ext,
                frames_len=frames_len,
                meta_blocks=meta_blocks,
            )
            if obj_sha in self.obj_refs:
                m["ref_obj_sha"], m["ref_obj_ext"] = self.obj_refs[obj_sha]
            self._commit_map_verified(m, pcm_sha, hdr["preserved"], si, verify)
            return m

        # 2) Unique PCM track: pick best of stripped original FLAC vs FLAC -8 vs NAA0002 nms_loop
        tmp_dir = tempfile.gettempdir()
        res = _encode_unique_track_worker((rel_path, src_path, tmp_dir))
        dst_obj = self.obj_path(res["obj_sha"], res["obj_ext"])
        stored_obj_bytes = self._put_file_atomic(res["tmp_obj"], dst_obj)
        rebuilt_size = self._compute_rebuilt_size(meta_total_bytes, res["frames_len"])

        m = dict(
            version=2,
            format="nms",
            path=rel_path,
            size=rebuilt_size,
            mtime_ns=res["mtime_ns"],
            mode_bits=res["mode_bits"],
            stored_bytes=stored_obj_bytes,
            pcm_sha256=pcm_sha,
            pcm_md5=pcm_md5,
            sr=sr,
            ch=ch,
            bits=bits,
            total_samples=total_samples,
            audio_mode=res["audio_mode"],
            obj_sha=res["obj_sha"],
            obj_ext=res["obj_ext"],
            frames_len=res["frames_len"],
            meta_blocks=meta_blocks,
        )
        self._commit_map_verified(m, pcm_sha, hdr["preserved"], si, verify)
        return m

    def _verify_rebuilt(self, rel_path: str, expected_pcm_sha: str, expected_preserved: list, expected_si: dict | None = None):
        """Mandatory end-to-end rebuild verification: STREAMINFO + PCM SHA-256 + exact metadata blocks."""
        tmp_dir = None
        fd, tmp = tempfile.mkstemp(prefix="nms_ver_", suffix=".flac", dir=tmp_dir)
        os.close(fd)
        try:
            self.rebuild_to_file(rel_path, tmp, verify=True)
            rebuilt_sz = os.path.getsize(tmp)
            m = self.maps[rel_path]
            _, raw_pcm, rhdr = decode_flac_file_pcm(tmp)
            rsi = rhdr["streaminfo"]
            if expected_si is not None:
                for k in ("sr", "ch", "bits", "total_samples"):
                    if rsi.get(k) != expected_si.get(k):
                        raise RuntimeError(
                            f"{rel_path}: rebuilt FLAC STREAMINFO {k} mismatch ({rsi.get(k)} != {expected_si.get(k)})!"
                        )
            if sha256_bytes(raw_pcm) != expected_pcm_sha:
                raise RuntimeError(f"{rel_path}: rebuilt FLAC PCM SHA-256 mismatch!")
            if rhdr["preserved"] != expected_preserved:
                raise RuntimeError(f"{rel_path}: rebuilt FLAC metadata blocks differ from original!")
            if rebuilt_sz != m["size"]:
                m["size"] = rebuilt_sz
                self._write_map(m)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _commit_map_verified(self, m: dict, expected_pcm_sha: str, expected_preserved: list, expected_si: dict | None, verify: bool):
        """Write map atomically and roll back to previous map on disk if final verification fails."""
        rel_path = m["path"]
        mp = self.map_path(rel_path)
        prev_bytes = open(mp, "rb").read() if os.path.exists(mp) else None
        prev_mem = self.maps.get(rel_path)
        self._write_map(m)
        if not verify:
            return
        try:
            self._verify_rebuilt(rel_path, expected_pcm_sha, expected_preserved, expected_si=expected_si)
        except Exception:
            if prev_bytes is not None:
                tmp = mp + f".{os.getpid()}.rb"
                with open(tmp, "wb") as f:
                    f.write(prev_bytes)
                os.replace(tmp, mp)
                if prev_mem is not None:
                    self.maps[rel_path] = prev_mem
            else:
                if os.path.exists(mp):
                    os.unlink(mp)
                self.maps.pop(rel_path, None)
            raise

    def _decode_obj_pcm(
        self,
        obj_sha: str,
        obj_ext: str,
        ref_obj_sha: str = None,
        ref_obj_ext: str = None,
        verify: bool = True,
        depth: int = 0,
    ) -> tuple:
        """Decode an archive audio object (.flac, .nms, or .nms3) to exact (pcm_i32, info_dict)."""
        if depth > 4:
            raise RuntimeError("nms3: cross-track reference recursion depth exceeded")
        obj_p = self.obj_path(obj_sha, obj_ext)
        with open(obj_p, "rb") as f:
            data = f.read()
        if verify and sha256_bytes(data) != obj_sha:
            raise RuntimeError(f"audio object SHA-256 mismatch ({obj_sha}.{obj_ext})")
        if obj_ext == "flac":
            hdr = parse_flac_bytes(data)
            si = hdr["streaminfo"]
            pcm = decode_flac_bytes_pcm(data, si["ch"], si["bits"])
            return pcm, dict(sr=si["sr"], ch=si["ch"], bits=si["bits"], total_samples=len(pcm))
        ref_pcm = None
        if ref_obj_sha:
            rext = ref_obj_ext or "flac"
            ref_pcm, _ = self._decode_obj_pcm(ref_obj_sha, rext, verify=verify, depth=depth + 1)
        if obj_ext == "nms3":
            return decode_nms3_binary(data, ref_pcm=ref_pcm)
        return decode_nms_binary(data)

    def encode_v3(
        self,
        rel_path: str,
        src_path: str,
        use_nms3: bool = True,
        ref_track=None,
        detect_warp: bool = True,
        verify: bool = True,
    ) -> dict:
        """Encode and store a FLAC track using NAA00003 (.nms3) unified reference + pure-C11 core.

        Parameters:
          - use_nms3: enable pure-C11 nms3_core + NAA00003 container (falls back to v2 store_flac if False).
          - ref_track: optional provider track reference for cross-track FIR-9 / warp delta:
              * archive rel_path already stored in self.maps, OR
              * tuple (ref_obj_sha, ref_obj_ext) of an existing object in audio/obj/.
          - detect_warp: enable automatic speed/pitch warp detection (Nightcore / Slowed / CD clock drift).
          - verify: mandatory bit-exact PCM SHA-256 + metadata roundtrip verification before returning.
        """
        if not use_nms3:
            return self.store_flac(rel_path, src_path, verify=verify)

        rel_path = rel_path.strip("/")
        st = os.stat(src_path)
        with open(src_path, "rb") as f:
            orig_bytes = f.read()
        pcm, raw_pcm, hdr = decode_flac_file_pcm(src_path)
        si = hdr["streaminfo"]
        sr, ch, bits = si["sr"], si["ch"], si["bits"]
        total_samples = len(pcm)
        pcm_sha = sha256_bytes(raw_pcm)
        pcm_md5 = md5_bytes(raw_pcm)

        meta_blocks, meta_total_bytes, _ = self._build_meta_blocks_json(hdr["preserved"])

        # 1) Exact cross-track PCM dedup (0 bytes!, strictly typed by sr, ch, bits, total_samples!)
        if (pcm_sha, sr, ch, bits, total_samples) in self.pcm_index:
            return self.store_flac(rel_path, src_path, verify=verify)

        # 2) Compute baseline best stripped FLAC (-8 vs original stripped)
        orig_stripped = strip_flac_bytes(orig_bytes)
        flac8_stripped = encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=8, strip=True)
        best_flac = flac8_stripped if len(flac8_stripped) < len(orig_stripped) else orig_stripped

        best_bytes = best_flac
        best_mode = "flac_frames"
        best_ext = "flac"
        best_ref_sha = None
        best_ref_ext = None

        # 3) Optional cross-track reference (Instrumental -> Vocal FIR-9, Remaster, Nightcore/Slowed warp!)
        if ref_track is not None:
            if isinstance(ref_track, tuple):
                r_sha, r_ext = ref_track[0], ref_track[1]
            else:
                rmap = self.maps.get(ref_track.strip("/"))
                if rmap is None:
                    raise KeyError(f"ref_track not found in AudioNmsStore: {ref_track}")
                r_sha = rmap["obj_sha"]
                r_ext = rmap.get("obj_ext") or (
                    "nms3" if rmap.get("audio_mode") in ("nms3", "nms3_ref")
                    else ("nms" if rmap.get("audio_mode") == "nms_loop" else "flac")
                )
            p_ref_sha, p_ref_ext = self.obj_refs.get(r_sha, (None, None))
            ref_pcm, _ = self._decode_obj_pcm(r_sha, r_ext, ref_obj_sha=p_ref_sha, ref_obj_ext=p_ref_ext, verify=verify)
            aln = detect_ref_alignment(ref_pcm, pcm, sr, bits, detect_warp=detect_warp)
            if aln is not None:
                segs = [(
                    "ref_warp", 0, total_samples, True,
                    aln["src_start_q32"], aln["rate_q32"],
                    aln["fir9_w"], aln["fir_qbits"], "nms3",
                )]
                cand_ref = encode_nms3_binary(pcm, sr, bits, segments=segs, ref_pcm=ref_pcm)
                if len(cand_ref) < len(best_bytes):
                    dec_p, _ = decode_nms3_binary(cand_ref, ref_pcm=ref_pcm)
                    if sha256_bytes(pcm_to_packed_bytes(dec_p, bits)) != pcm_sha:
                        raise RuntimeError(f"NAA00003 cross-track verification failed on {rel_path}")
                    best_bytes = cand_ref
                    best_mode = "nms3_ref"
                    best_ext = "nms3"
                    best_ref_sha = r_sha
                    best_ref_ext = r_ext

        # 4) Standalone NAA00003 (intra-track loops + pure-C11 nms3_core!)
        loops = find_intra_loops(pcm, sr, bits)
        segs_solo = []
        pos = 0
        for lp in sorted(loops, key=lambda x: x["start"]):
            s0, s1, lag, lmode = int(lp["start"]), int(lp["end"]), int(lp["lag"]), lp["mode"]
            if s0 < pos or s1 > total_samples or s0 - lag < 0 or s1 <= s0:
                continue
            if s0 > pos:
                segs_solo.append(("nms3", pos, s0))
                pos = s0
            src_off = s0 - lag
            if lmode == "exact" and np.array_equal(pcm[s0:s1], pcm[src_off : src_off + (s1 - s0)]):
                segs_solo.append(("loop_copy", s0, s1, src_off))
            else:
                # Non-exact loop delta: use SEG_REF_WARP intra-track (rate=1.0, no FIR9, nms3_core residual!)
                # Split if multi-repeat lag < seg_len so every segment references strictly earlier PCM [0..dst)!
                cur_d = s0
                while cur_d < s1:
                    step = min(s1 - cur_d, lag)
                    segs_solo.append((
                        "ref_warp", cur_d, cur_d + step, False,
                        (cur_d - lag) << 32, 1 << 32, None, 15, "nms3",
                    ))
                    cur_d += step
            pos = s1
        if pos < total_samples:
            segs_solo.append(("nms3", pos, total_samples))
        if not segs_solo:
            segs_solo = [("nms3", 0, total_samples)]

        cand_solo = encode_nms3_binary(pcm, sr, bits, segments=segs_solo)
        if len(cand_solo) < len(best_bytes):
            dec_p, _ = decode_nms3_binary(cand_solo)
            if sha256_bytes(pcm_to_packed_bytes(dec_p, bits)) != pcm_sha:
                raise RuntimeError(f"NAA00003 standalone verification failed on {rel_path}")
            best_bytes = cand_solo
            best_mode = "nms3"
            best_ext = "nms3"
            best_ref_sha = None
            best_ref_ext = None

        obj_sha = sha256_bytes(best_bytes)
        stored_sz = self._put_bytes_atomic(self.obj_path(obj_sha, best_ext), best_bytes)
        if best_ext == "flac":
            frames_len = parse_flac_bytes(best_bytes)["frames_len"]
        else:
            f1 = encode_packed_pcm_flac(raw_pcm, sr, ch, bits, level=1, strip=True)
            frames_len = parse_flac_bytes(f1)["frames_len"]
        rebuilt_size = self._compute_rebuilt_size(meta_total_bytes, frames_len)

        m = dict(
            version=3 if best_ext == "nms3" else 2,
            format="nms",
            path=rel_path,
            size=rebuilt_size,
            mtime_ns=st.st_mtime_ns,
            mode_bits=st.st_mode & 0o7777,
            stored_bytes=stored_sz,
            pcm_sha256=pcm_sha,
            pcm_md5=pcm_md5,
            sr=sr,
            ch=ch,
            bits=bits,
            total_samples=total_samples,
            audio_mode=best_mode,
            obj_sha=obj_sha,
            obj_ext=best_ext,
            frames_len=frames_len,
            meta_blocks=meta_blocks,
        )
        if best_ref_sha:
            m["ref_obj_sha"] = best_ref_sha
            m["ref_obj_ext"] = best_ref_ext
        self._commit_map_verified(m, pcm_sha, hdr["preserved"], si, verify)
        return m

    def rebuild_to_file(self, rel_path: str, out_path: str, verify: bool = True) -> int:
        """Rebuild a full valid .flac (with exact tags & album art) to out_path."""
        m = self.maps[rel_path]
        obj_sha = m["obj_sha"]
        am = m.get("audio_mode")
        obj_ext = m.get("obj_ext") or (
            "nms3" if am in ("nms3", "nms3_ref") else ("nms" if am == "nms_loop" else "flac")
        )
        meta_payloads = self._resolve_meta_blocks(m)
        obj_p = self.obj_path(obj_sha, obj_ext)

        if obj_ext == "flac":
            if verify:
                if sha256_file(obj_p) != obj_sha:
                    raise RuntimeError(f"{rel_path}: audio object SHA-256 mismatch ({obj_sha})")
            return splice_flac_file_to_file(obj_p, meta_payloads, out_path)

        # NAA0002 (.nms) or NAA0003 (.nms3): decode -> verify PCM SHA-256 -> fast FLAC-1 + splice
        pcm_i32, info = self._decode_obj_pcm(
            obj_sha, obj_ext,
            ref_obj_sha=m.get("ref_obj_sha"),
            ref_obj_ext=m.get("ref_obj_ext"),
            verify=verify,
        )
        raw_pcm = pcm_to_packed_bytes(pcm_i32, info["bits"])
        if sha256_bytes(raw_pcm) != m["pcm_sha256"]:
            raise RuntimeError(f"{rel_path}: decoded {obj_ext} PCM SHA-256 mismatch!")
        stripped_f1 = encode_packed_pcm_flac(raw_pcm, info["sr"], info["ch"], info["bits"], level=1, strip=True)
        full_flac = splice_flac_bytes(stripped_f1, meta_payloads)
        with open(out_path, "wb") as fo:
            fo.write(full_flac)
        return len(full_flac)

    def cache_key(self, rel_path: str) -> str:
        m = self.maps[rel_path]
        sig_payload = json.dumps(
            [
                rel_path, m.get("obj_sha"), m.get("ref_obj_sha"),
                m.get("sr"), m.get("ch"), m.get("bits"), m.get("total_samples"),
                m.get("meta_blocks", []),
            ],
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        kh = hashlib.sha256(sig_payload).hexdigest()[:24]
        return f"{kh}.flac"

    def built(self, rel_path: str) -> str:
        m = self.maps[rel_path]
        k = self.cache_key(rel_path)
        dst = os.path.join(self.cache, k[:2], k)
        if os.path.exists(dst) and os.path.getsize(dst) == m["size"]:
            try:
                os.utime(dst)
            except OSError:
                pass
            return dst
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + f".{os.getpid()}.tmp"
        try:
            self.rebuild_to_file(rel_path, tmp, verify=True)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        self._trim()
        return dst

    def _trim(self, cap: int = 4 << 30):
        fs = []
        for dp, _, names in os.walk(self.cache):
            for n in names:
                if n.endswith(".tmp"):
                    continue
                q = os.path.join(dp, n)
                try:
                    s = os.stat(q)
                    fs.append((s.st_mtime, s.st_size, q))
                except OSError:
                    pass
        tot = sum(x[1] for x in fs)
        for _, sz, q in sorted(fs):
            if tot <= cap:
                break
            try:
                os.unlink(q)
                tot -= sz
            except OSError:
                pass

    def stat(self, rel_path: str) -> dict:
        m = self.maps[rel_path]
        return dict(
            size=m["size"],
            mtime_ns=m.get("mtime_ns", 0),
            mode=m.get("mode_bits", 0o644),
            stored_bytes=m.get("stored_bytes", 0),
        )

    def read(self, rel_path: str, offset: int, size: int) -> bytes:
        with open(self.built(rel_path), "rb") as f:
            f.seek(offset)
            return f.read(size)

    def pack_music_folder(
        self,
        src_dir: str,
        workers: int = None,
        only_paths: list = None,
        verify: bool = True,
        log=print,
    ) -> dict:
        """Parallel batch encoder for a folder of FLAC files into <plain>/audio/.

        Phase 1: Fast metadata/STREAMINFO MD5 pre-scan to group exact PCM twins before CPU encoding.
        Phase 2: Parallel worker encoding of unique PCM tracks (FLAC-8 + intra-track loop search).
        Phase 3: Atomic commit of unique objects, deduplicated album art, and cross-track pcm_ref maps.
        """
        t0 = time.monotonic()
        src_dir = os.path.abspath(src_dir)
        if workers is None:
            workers = min(8, max(1, (os.cpu_count() or 4) // 2))

        if only_paths is not None:
            items = [(p.strip("/"), os.path.join(src_dir, p.strip("/"))) for p in only_paths]
        else:
            items = []
            for dp, _, fs in os.walk(src_dir):
                for f in sorted(fs):
                    if f.lower().endswith(".flac"):
                        full = os.path.join(dp, f)
                        rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
                        items.append((rel, full))
            items.sort()

        # Phase 1: Fast STREAMINFO pre-grouping so duplicate PCM tracks aren't double-encoded in parallel
        primary_tasks = []
        deferred_dups = []
        seen_md5_keys = set()
        orig_total_bytes = 0
        orig_art_bytes = 0

        for rel, full in items:
            if rel in self.maps:
                continue
            orig_total_bytes += os.path.getsize(full)
            hdr = parse_flac_header_file(full)
            si = hdr["streaminfo"]
            orig_art_bytes += hdr["pic_bytes"]
            key = (si["pcm_md5"], si["sr"], si["ch"], si["bits"], si["total_samples"])
            if si["pcm_md5"] != "0" * 32 and key in seen_md5_keys:
                deferred_dups.append((rel, full))
            else:
                if si["pcm_md5"] != "0" * 32:
                    seen_md5_keys.add(key)
                primary_tasks.append((rel, full))

        tmp_base = tempfile.gettempdir()
        tmp_dir = tempfile.mkdtemp(prefix="nms_batch_", dir=tmp_base)

        stats = dict(
            tracks=0,
            orig_bytes=orig_total_bytes,
            orig_art_bytes=orig_art_bytes,
            stored_audio_bytes=0,
            stored_art_bytes=0,
            flac_frames_count=0,
            nms_loop_count=0,
            pcm_ref_count=0,
            loop_saved_bytes=0,
            pcm_ref_saved_bytes=0,
            unique_art_count=0,
        )
        seen_objs = set()
        seen_arts = set()

        try:
            # Phase 2: Parallel encode of primary tasks
            worker_args = [(rel, full, tmp_dir) for rel, full in primary_tasks]
            if workers > 1 and len(worker_args) > 1:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                    results = list(ex.map(_encode_unique_track_worker, worker_args))
            else:
                results = [_encode_unique_track_worker(a) for a in worker_args]

            # Phase 3a: Commit primary tracks
            for res in results:
                rel = res["rel_path"]
                meta_blocks, meta_total_bytes, _ = self._build_meta_blocks_json(res["preserved"])
                for blk in meta_blocks:
                    if blk["type"] == FLAC_META_PICTURE:
                        asha = blk["art_sha"]
                        if asha not in seen_arts:
                            seen_arts.add(asha)
                            stats["stored_art_bytes"] += os.path.getsize(self.art_path(asha, blk["art_xz"]))

                res_pkey = (res["pcm_sha256"], res["sr"], res["ch"], res["bits"], res["total_samples"])
                if res_pkey in self.pcm_index:
                    # Caught duplicate with unset MD5 or already present in store
                    if os.path.exists(res["tmp_obj"]):
                        os.unlink(res["tmp_obj"])
                    obj_sha, obj_ext, frames_len = self.pcm_index[res_pkey]
                    if frames_len is None:
                        frames_len = res["frames_len"]
                    m = dict(
                        version=3 if obj_ext == "nms3" else 2, format="nms", path=rel,
                        size=self._compute_rebuilt_size(meta_total_bytes, frames_len),
                        mtime_ns=res["mtime_ns"], mode_bits=res["mode_bits"], stored_bytes=0,
                        pcm_sha256=res["pcm_sha256"], pcm_md5=res["pcm_md5"],
                        sr=res["sr"], ch=res["ch"], bits=res["bits"], total_samples=res["total_samples"],
                        audio_mode="pcm_ref", obj_sha=obj_sha, obj_ext=obj_ext, frames_len=frames_len,
                        meta_blocks=meta_blocks,
                    )
                    if obj_sha in self.obj_refs:
                        m["ref_obj_sha"], m["ref_obj_ext"] = self.obj_refs[obj_sha]
                    self._write_map(m)
                    stats["pcm_ref_count"] += 1
                    stats["pcm_ref_saved_bytes"] += res["obj_size"]
                else:
                    dst_obj = self.obj_path(res["obj_sha"], res["obj_ext"])
                    stored_sz = self._put_file_atomic(res["tmp_obj"], dst_obj)
                    if res["obj_sha"] not in seen_objs:
                        seen_objs.add(res["obj_sha"])
                        stats["stored_audio_bytes"] += stored_sz
                    m = dict(
                        version=2, format="nms", path=rel,
                        size=self._compute_rebuilt_size(meta_total_bytes, res["frames_len"]),
                        mtime_ns=res["mtime_ns"], mode_bits=res["mode_bits"], stored_bytes=stored_sz,
                        pcm_sha256=res["pcm_sha256"], pcm_md5=res["pcm_md5"],
                        sr=res["sr"], ch=res["ch"], bits=res["bits"], total_samples=res["total_samples"],
                        audio_mode=res["audio_mode"], obj_sha=res["obj_sha"], obj_ext=res["obj_ext"],
                        frames_len=res["frames_len"], meta_blocks=meta_blocks,
                    )
                    self._write_map(m)
                    if res["audio_mode"] == "nms_loop":
                        stats["nms_loop_count"] += 1
                        stats["loop_saved_bytes"] += res["loop_saved"]
                    else:
                        stats["flac_frames_count"] += 1

                if verify:
                    self._verify_rebuilt(
                        rel, res["pcm_sha256"], res["preserved"],
                        expected_si=dict(sr=res["sr"], ch=res["ch"], bits=res["bits"], total_samples=res["total_samples"]),
                    )
                stats["tracks"] += 1
                if log:
                    log(
                        f"nms: {m['audio_mode']:11s} {rel} "
                        f"({res['orig_size']/1e6:.2f} -> {m['stored_bytes']/1e6:.2f} MB, "
                        f"{res['sr']}Hz/{res['bits']}b/{res['ch']}ch)"
                    )

            # Phase 3b: Commit deferred cross-track PCM duplicates (instant!)
            for rel, full in deferred_dups:
                orig_sz = os.path.getsize(full)
                m = self.store_flac(rel, full, verify=verify)
                for blk in m["meta_blocks"]:
                    if blk["type"] == FLAC_META_PICTURE:
                        asha = blk["art_sha"]
                        if asha not in seen_arts:
                            seen_arts.add(asha)
                            stats["stored_art_bytes"] += os.path.getsize(self.art_path(asha, blk["art_xz"]))
                if m["audio_mode"] == "pcm_ref":
                    stats["pcm_ref_count"] += 1
                    stats["pcm_ref_saved_bytes"] += orig_sz
                elif m["audio_mode"] == "nms_loop":
                    stats["nms_loop_count"] += 1
                    if m["obj_sha"] not in seen_objs:
                        seen_objs.add(m["obj_sha"])
                        stats["stored_audio_bytes"] += m["stored_bytes"]
                else:
                    stats["flac_frames_count"] += 1
                    if m["obj_sha"] not in seen_objs:
                        seen_objs.add(m["obj_sha"])
                        stats["stored_audio_bytes"] += m["stored_bytes"]
                stats["tracks"] += 1
                if log:
                    log(f"nms: {m['audio_mode']:11s} {rel} ({orig_sz/1e6:.2f} -> {m['stored_bytes']/1e6:.2f} MB)")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        stats["unique_art_count"] = len(seen_arts)
        stats["art_saved_bytes"] = max(0, stats["orig_art_bytes"] - stats["stored_art_bytes"])
        stats["total_stored_bytes"] = stats["stored_audio_bytes"] + stats["stored_art_bytes"]
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        return stats
