#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""fetch_public_bench.py — Reproducible downloader & verifier for the Public Standard Codec Benchmark Pack.

Downloads, prepares, verifies, and catalogs a compact (<= 1.0 GB) 100% publicly
licensed codec benchmark pack spanning images, video, and hi-res/multi-stem audio:

  1. images/kodak/           Kodak Lossless True Color Image Suite (24 PNGs, 768x512 / 512x768)
  2. video/derf/             Xiph.org Derf 720p test media (6 clips x 33 frames, lossless FFV1 .mkv)
     images/sequence/        10-frame animated PNG sequence from Sintel (for .nml delta chaining)
     video/variants/         2 clean variants (exact-dup + overlay) for .nmb LOAD_FILE dedup
  3. audio/sqam_hires/
       sqam/                 9 iconic EBU Tech 3253 SQAM 44.1kHz/16-bit FLAC tracks
       hires/                2 Public Domain / CC0 96kHz/24-bit stereo FLAC masters
       stems/                3 CC-BY 4.0 MUSDB18-7-WAV vocal + accompaniment + mixture stem sets
       transforms/           Deterministic 1.25x soxr speed-warp + 2x looped BGM FLAC tracks
  4. MANIFEST.json           Complete provenance (source URL, license, SHA-256, media specs, sizes)

Usage:
  OMP_NUM_THREADS=2 python3 scripts/fetch_public_bench.py --out ./public_bench
  python3 scripts/fetch_public_bench.py --out ./public_bench --verify-only
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# Enforce low CPU thread budget before importing native libraries
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from PIL import Image

USER_AGENT = "nvc-public-bench-fetcher/1.0 (+https://github.com/)"
MAX_TOTAL_BYTES = 1_000_000_000  # Strict <= 1.0 GB budget

# ---------------------------------------------------------------------------
# Benchmark catalog definitions
# ---------------------------------------------------------------------------

KODAK_BASE_URLS = [
    "https://r0k.us/graphics/kodak/kodak/kodim{idx:02d}.png",
]
KODAK_LICENSE = "Public Domain / Kodak Unrestricted Benchmark Test Suite"
KODAK_LICENSE_URL = "https://r0k.us/graphics/kodak/"

DERF_MIRRORS = [
    "https://mirror.accum.se/mirror/media.xiph.org/video/derf/y4m/{filename}",
    "https://media.xiph.org/video/derf/y4m/{filename}",
]

DERF_CLIPS = [
    {
        "out": "video/derf/FourPeople_720p60_33f.mkv",
        "filename": "FourPeople_1280x720_60.y4m",
        "start_frame": 0,
        "num_frames": 33,
        "description": "Xiph Derf 720p60 conferencing scene (FourPeople, static camera, 33 frames / 2 G16 GOPs)",
        "license": "Xiph.org Derf Test Media (Free for video codec research & benchmarking)",
        "license_url": "https://media.xiph.org/video/derf/",
    },
    {
        "out": "video/derf/Johnny_720p60_33f.mkv",
        "filename": "Johnny_1280x720_60.y4m",
        "start_frame": 0,
        "num_frames": 33,
        "description": "Xiph Derf 720p60 talking-head studio scene (Johnny, subtle motion, 33 frames / 2 G16 GOPs)",
        "license": "Xiph.org Derf Test Media (Free for video codec research & benchmarking)",
        "license_url": "https://media.xiph.org/video/derf/",
    },
    {
        "out": "video/derf/ducks_take_off_720p50_33f.mkv",
        "filename": "ducks_take_off_420_720p50.y4m",
        "start_frame": 0,
        "num_frames": 33,
        "description": "SVT / Xiph Derf 720p50 high-frequency water & motion stress test (ducks_take_off, 33 frames)",
        "license": "SVT High Definition Multi Format Test Set / Xiph Derf (Free for codec evaluation)",
        "license_url": "https://media.xiph.org/video/derf/",
    },
    {
        "out": "video/derf/park_joy_720p50_33f.mkv",
        "filename": "park_joy_420_720p50.y4m",
        "start_frame": 0,
        "num_frames": 33,
        "description": "SVT / Xiph Derf 720p50 complex foliage & panning crowd (park_joy, 33 frames)",
        "license": "SVT High Definition Multi Format Test Set / Xiph Derf (Free for codec evaluation)",
        "license_url": "https://media.xiph.org/video/derf/",
    },
    {
        "out": "video/derf/old_town_cross_720p50_33f.mkv",
        "filename": "old_town_cross_420_720p50.y4m",
        "start_frame": 0,
        "num_frames": 33,
        "description": "SVT / Xiph Derf 720p50 aerial architectural pan (old_town_cross, 33 frames)",
        "license": "SVT High Definition Multi Format Test Set / Xiph Derf (Free for codec evaluation)",
        "license_url": "https://media.xiph.org/video/derf/",
    },
    {
        "out": "video/derf/sintel_trailer_720p24_33f.mkv",
        "filename": "sintel_trailer_2k_720p24.y4m",
        "start_frame": 850,
        "num_frames": 33,
        "description": "Blender Foundation Sintel Trailer 720p24 CGI animation (frames 850..882, bright action shot)",
        "license": "CC-BY 3.0 (Blender Foundation / Durian Open Movie Project)",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
    },
]

SQAM_ZIP_URL = "https://qc.ebu.io/testmaterials/523/1/download/"
SQAM_LICENSE = "EBU Tech 3253 SQAM Test Material (Free for non-commercial audio evaluation)"
SQAM_LICENSE_URL = "https://tech.ebu.ch/publications/sqamcd"

SQAM_TRACKS = [
    ("27.flac", "sqam_27_castanets.flac", "EBU SQAM #27: Castanets (sharp percussive transients)"),
    ("40.flac", "sqam_40_harpsichord.flac", "EBU SQAM #40: Harpsichord arpeggio (plucked harmonics)"),
    ("44.flac", "sqam_44_soprano.flac", "EBU SQAM #44: Female soprano solo vocal"),
    ("49.flac", "sqam_49_female_speech.flac", "EBU SQAM #49: Female speech (English)"),
    ("50.flac", "sqam_50_male_speech.flac", "EBU SQAM #50: Male speech (English)"),
    ("65.flac", "sqam_65_orchestra.flac", "EBU SQAM #65: Symphony orchestra (R. Strauss)"),
    ("66.flac", "sqam_66_wind_ensemble.flac", "EBU SQAM #66: Wind ensemble (Stravinsky)"),
    ("69.flac", "sqam_69_pop_abba.flac", "EBU SQAM #69: Pop music (ABBA - Head Over Heels)"),
    ("70.flac", "sqam_70_rock_rabbitt.flac", "EBU SQAM #70: Rock/Country (Eddie Rabbitt)"),
]

HIRES_TRACKS = [
    {
        "out": "audio/sqam_hires/hires/goldberg_var04_96k24b.flac",
        "url": "https://archive.org/download/OpenGoldbergVariations/Kimiko%20Ishizaka%20-%20J.S.%20Bach-%20-Open-%20Goldberg%20Variations%2C%20BWV%20988%20%28Piano%29%20-%2005%20Variatio%204%20a%201%20Clav..flac",
        "trim_seconds": None,
        "description": "Kimiko Ishizaka - Open Goldberg Variations BWV 988, Variatio 4 (96kHz/24-bit studio Bosendorfer piano)",
        "license": "CC0 1.0 Universal (Public Domain Dedication)",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    },
    {
        "out": "audio/sqam_hires/hires/berlin_violin_96k24b_60s.flac",
        "url": "https://archive.org/download/aporee_66266_76615/BerlinTunnelViolinist.flac",
        "trim_seconds": 60,
        "description": "Radio Aporee - Berlin Underground Violinist (96kHz/24-bit acoustic field recording, first 60s lossless)",
        "license": "Public Domain Mark 1.0",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
    },
]

MUSDB_ZIP_URL = "https://zenodo.org/records/1256064/files/MUSDB18-7-WAV.zip"
MUSDB_LICENSE = "CC-BY 4.0 (SiSEC18 / MUSDB18 7-second uncompressed WAV excerpts, Zenodo 1256064)"
MUSDB_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"

MUSDB_SONGS = [
    ("test/AM Contra - Heart Peripheral", "am_contra_heart_peripheral"),
    ("test/Al James - Schoolboy Facination", "al_james_schoolboy_facination"),
    ("test/Angels In Amplifiers - I'm Alright", "angels_in_amplifiers_im_alright"),
]
MUSDB_STEMS = ("mixture", "vocals", "accompaniment")


# ---------------------------------------------------------------------------
# HTTP & Range I/O helpers
# ---------------------------------------------------------------------------

def _http_open(url: str, headers: dict[str, str] | None = None, timeout: int = 30, retries: int = 3):
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def download_file(urls: list[str], dest: Path, timeout: int = 60) -> str:
    """Download from the first working URL atomically into dest. Returns used URL."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for url in urls:
        try:
            with _http_open(url, timeout=timeout) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=256 * 1024)
            if tmp.stat().st_size == 0:
                raise RuntimeError(f"Empty download from {url}")
            tmp.replace(dest)
            return url
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed downloading {dest.name} from {urls}: {last_err}")


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable HTTP Range reader for extracting specific members from remote ZIP archives."""

    def __init__(self, url: str, timeout: int = 45):
        with _http_open(url, headers={"Range": "bytes=0-0"}, timeout=timeout) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" not in cr:
                raise RuntimeError(f"Server does not support HTTP Range for {url}: {resp.headers}")
            self.size = int(cr.split("/")[-1])
        self.pos = 0
        self.timeout = timeout

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        with _http_open(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=self.timeout) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


# ---------------------------------------------------------------------------
# Subprocess & Verification helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=merged_env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr.decode('utf-8', 'replace')[-2000:]}"
        )
    return proc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_png(path: Path, expected_sizes: set[tuple[int, int]] | None = None) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty PNG: {path}")
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        img.load()
        w, h = img.size
        mode = img.mode
    if mode != "RGB":
        raise RuntimeError(f"Expected RGB PNG for {path}, got mode={mode}")
    if expected_sizes and (w, h) not in expected_sizes:
        raise RuntimeError(f"Unexpected PNG size for {path}: {(w, h)} not in {expected_sizes}")
    return {"format": "PNG", "width": w, "height": h, "mode": mode}


def verify_video_mkv(path: Path, expected_frames: int = 33, threads: int = 2) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty video: {path}")
    probe = run_cmd([
        "ffprobe", "-v", "error", "-count_frames",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames",
        "-of", "json", str(path),
    ])
    info = json.loads(probe.stdout.decode("utf-8"))
    streams = info.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream in {path}")
    st = streams[0]
    frames = int(st.get("nb_read_frames", 0))
    if frames != expected_frames:
        raise RuntimeError(f"Expected {expected_frames} frames in {path}, got {frames}")
    # Full decode + FFV1 slice CRC verification
    run_cmd(["ffmpeg", "-hide_banner", "-v", "error", "-threads", str(threads), "-i", str(path), "-f", "null", "-"])
    return {
        "codec": st["codec_name"],
        "width": int(st["width"]),
        "height": int(st["height"]),
        "pix_fmt": st["pix_fmt"],
        "fps": st["r_frame_rate"],
        "frames": frames,
    }


def verify_flac(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty FLAC: {path}")
    # Official FLAC reference MD5 integrity verification
    run_cmd(["flac", "-t", "--totally-silent", str(path)])
    probe = run_cmd([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration",
        "-of", "json", str(path),
    ])
    info = json.loads(probe.stdout.decode("utf-8"))
    streams = info.get("streams", [])
    if not streams:
        raise RuntimeError(f"No audio stream in {path}")
    st = streams[0]
    return {
        "codec": st["codec_name"],
        "sample_rate": int(st["sample_rate"]),
        "channels": int(st["channels"]),
        "bit_depth": int(st.get("bits_per_raw_sample") or 16),
        "duration_sec": round(float(st["duration"]), 3),
    }


# ---------------------------------------------------------------------------
# Suite builders
# ---------------------------------------------------------------------------

def fetch_kodak(root: Path, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    records = []
    out_dir = root / "images" / "kodak"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 25):
        rel = f"images/kodak/kodim{idx:02d}.png"
        dest = root / rel
        urls = [tpl.format(idx=idx) for tpl in KODAK_BASE_URLS]
        used_url = urls[0]
        if not verify_only and (force or not dest.exists()):
            print(f"  [kodak] downloading {dest.name} ...", flush=True)
            used_url = download_file(urls, dest)
        media = verify_png(dest, expected_sizes={(768, 512), (512, 768)})
        records.append({
            "path": rel,
            "suite": "images/kodak",
            "description": f"Kodak Lossless True Color Suite image #{idx:02d}",
            "source_url": used_url,
            "mirror_urls": urls,
            "license": KODAK_LICENSE,
            "license_url": KODAK_LICENSE_URL,
            "derived_from": None,
            "transform": None,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "media": media,
        })
    return records


def _fetch_y4m_slice_to_ffv1(urls: list[str], start_frame: int, num_frames: int, dest: Path, threads: int) -> str:
    """Stream exact Y4M frame range via HTTP Range and encode losslessly to FFV1 .mkv."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_mkv = dest.with_suffix(".part.mkv")
    last_err: Exception | None = None
    for url in urls:
        try:
            with _http_open(url, headers={"Range": "bytes=0-255"}, timeout=30) as r:
                head = r.read()
            nl = head.index(b"\n")
            header_line = head[: nl + 1]
            tokens = header_line.decode("ascii").strip().split()
            w = next(int(t[1:]) for t in tokens if t.startswith("W"))
            h = next(int(t[1:]) for t in tokens if t.startswith("H"))
            # 4:2:0 8-bit Y4M frame payload = 6 bytes ("FRAME\n") + W*H*3//2
            frame_stride = 6 + (w * h * 3) // 2
            byte_start = len(header_line) + start_frame * frame_stride
            byte_end = byte_start + num_frames * frame_stride - 1

            with tempfile.TemporaryDirectory(prefix="derf_y4m_") as td:
                y4m_path = Path(td) / "slice.y4m"
                with open(y4m_path, "wb") as out:
                    out.write(header_line)
                    with _http_open(url, headers={"Range": f"bytes={byte_start}-{byte_end}"}, timeout=120) as r:
                        shutil.copyfileobj(r, out, length=512 * 1024)

                # Sanity-check FRAME magic at start of slice
                with open(y4m_path, "rb") as chk:
                    chk.seek(len(header_line))
                    magic = chk.read(6)
                    if magic != b"FRAME\n":
                        raise RuntimeError(f"Unexpected Y4M frame magic {magic!r} at frame {start_frame}")

                run_cmd([
                    "ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-threads", str(threads),
                    "-i", str(y4m_path),
                    "-frames:v", str(num_frames),
                    "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
                    "-g", "1", "-slices", "4", "-slicecrc", "1",
                    "-threads", str(threads),
                    str(tmp_mkv),
                ])
            tmp_mkv.replace(dest)
            return url
        except Exception as exc:
            last_err = exc
            if tmp_mkv.exists():
                tmp_mkv.unlink()
    raise RuntimeError(f"Failed fetching Y4M slice for {dest.name}: {last_err}")


def fetch_derf(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    records = []
    for clip in DERF_CLIPS:
        rel = clip["out"]
        dest = root / rel
        urls = [m.format(filename=clip["filename"]) for m in DERF_MIRRORS]
        used_url = urls[0]
        if not verify_only and (force or not dest.exists()):
            print(
                f"  [derf] streaming {clip['filename']} frames {clip['start_frame']}..{clip['start_frame'] + clip['num_frames'] - 1} -> {dest.name} ...",
                flush=True,
            )
            used_url = _fetch_y4m_slice_to_ffv1(urls, clip["start_frame"], clip["num_frames"], dest, threads)
        media = verify_video_mkv(dest, expected_frames=clip["num_frames"], threads=threads)
        records.append({
            "path": rel,
            "suite": "video/derf",
            "description": clip["description"],
            "source_url": used_url,
            "mirror_urls": urls,
            "license": clip["license"],
            "license_url": clip["license_url"],
            "derived_from": clip["filename"],
            "transform": f"lossless FFV1 v3 slice (frames {clip['start_frame']}..{clip['start_frame'] + clip['num_frames'] - 1})",
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "media": media,
        })
    return records


def build_sequence(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    """Extract 10 consecutive RGB PNG frames from Sintel 720p24 for .nml multi-image delta chaining."""
    records = []
    src_rel = "video/derf/sintel_trailer_720p24_33f.mkv"
    src_path = root / src_rel
    seq_dir = root / "images" / "sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = [seq_dir / f"sintel_f{i:02d}.png" for i in range(10)]
    if not verify_only and (force or not all(p.exists() for p in frame_paths)):
        print("  [sequence] extracting 10 RGB PNG frames from sintel_trailer_720p24_33f.mkv ...", flush=True)
        run_cmd([
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-threads", str(threads),
            "-i", str(src_path),
            "-frames:v", "10",
            "-pix_fmt", "rgb24",
            "-start_number", "0",
            str(seq_dir / "sintel_f%02d.png"),
        ])
    sintel_url = DERF_MIRRORS[0].format(filename="sintel_trailer_2k_720p24.y4m")
    for i, p in enumerate(frame_paths):
        rel = f"images/sequence/sintel_f{i:02d}.png"
        media = verify_png(p, expected_sizes={(1280, 720)})
        records.append({
            "path": rel,
            "suite": "images/sequence",
            "description": f"Sintel 720p animated sequence frame {i:02d}/09 (orig frame {850 + i}) for .nml delta chaining",
            "source_url": sintel_url,
            "mirror_urls": [m.format(filename="sintel_trailer_2k_720p24.y4m") for m in DERF_MIRRORS],
            "license": "CC-BY 3.0 (Blender Foundation / Durian Open Movie Project)",
            "license_url": "https://creativecommons.org/licenses/by/3.0/",
            "derived_from": src_rel,
            "transform": f"exact RGB24 PNG frame {i} from {src_rel}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "media": media,
        })
    return records


def build_variants(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    """Create 2 clean video variants (exact-dup + lower-third overlay) for .nmb LOAD_FILE dedup tests."""
    records = []
    src_rel = "video/derf/FourPeople_720p60_33f.mkv"
    src_path = root / src_rel
    var_dir = root / "video" / "variants"
    var_dir.mkdir(parents=True, exist_ok=True)
    src_urls = [m.format(filename="FourPeople_1280x720_60.y4m") for m in DERF_MIRRORS]

    # 1. Exact duplicate copy (tests 100% cross-file LOAD_FILE dedup)
    dup_rel = "video/variants/FourPeople_720p60_33f_exactdup.mkv"
    dup_path = root / dup_rel
    if not verify_only and (force or not dup_path.exists()):
        print(f"  [variants] creating {dup_path.name} ...", flush=True)
        shutil.copy2(src_path, dup_path)
    media_dup = verify_video_mkv(dup_path, expected_frames=33, threads=threads)
    records.append({
        "path": dup_rel,
        "suite": "video/variants",
        "description": "Exact duplicate of FourPeople_720p60_33f.mkv for .nmb LOAD_FILE exact-dedup benchmark",
        "source_url": src_urls[0],
        "mirror_urls": src_urls,
        "license": "Xiph.org Derf Test Media (Free for video codec research & benchmarking)",
        "license_url": "https://media.xiph.org/video/derf/",
        "derived_from": src_rel,
        "transform": "exact byte-identical copy",
        "size_bytes": dup_path.stat().st_size,
        "sha256": sha256_file(dup_path),
        "media": media_dup,
    })

    # 2. Small overlay / crop-box variant (lower-third bar + subtle 4px border matte, lossless FFV1)
    ovl_rel = "video/variants/FourPeople_720p60_33f_overlay.mkv"
    ovl_path = root / ovl_rel
    vf = "drawbox=x=32:y=632:w=420:h=56:color=black@0.85:t=fill,drawbox=x=0:y=0:w=1280:h=4:color=black:t=fill"
    if not verify_only and (force or not ovl_path.exists()):
        print(f"  [variants] creating {ovl_path.name} ...", flush=True)
        tmp = ovl_path.with_suffix(".part.mkv")
        run_cmd([
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-threads", str(threads),
            "-i", str(src_path),
            "-vf", vf,
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
            "-g", "1", "-slices", "4", "-slicecrc", "1",
            "-threads", str(threads),
            str(tmp),
        ])
        tmp.replace(ovl_path)
    media_ovl = verify_video_mkv(ovl_path, expected_frames=33, threads=threads)
    records.append({
        "path": ovl_rel,
        "suite": "video/variants",
        "description": "FourPeople_720p60_33f with deterministic lower-third overlay & top matte for .nmb partial LOAD_FILE dedup",
        "source_url": src_urls[0],
        "mirror_urls": src_urls,
        "license": "Xiph.org Derf Test Media (Free for video codec research & benchmarking)",
        "license_url": "https://media.xiph.org/video/derf/",
        "derived_from": src_rel,
        "transform": f"ffmpeg -vf {vf} -> lossless FFV1 v3",
        "size_bytes": ovl_path.stat().st_size,
        "sha256": sha256_file(ovl_path),
        "media": media_ovl,
    })
    return records


def fetch_sqam(root: Path, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    records = []
    out_dir = root / "audio" / "sqam_hires" / "sqam"
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [t for t in SQAM_TRACKS if not verify_only and (force or not (out_dir / t[1]).exists())]
    if needed:
        print(f"  [sqam] opening remote EBU SQAM ZIP via HTTP Range ({len(needed)} tracks) ...", flush=True)
        with zipfile.ZipFile(HttpRangeFile(SQAM_ZIP_URL)) as zf:
            for member, out_name, _ in needed:
                dest = out_dir / out_name
                tmp = dest.with_suffix(".flac.part")
                print(f"  [sqam] extracting {member} -> {out_name} ...", flush=True)
                with zf.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=256 * 1024)
                tmp.replace(dest)
    for member, out_name, desc in SQAM_TRACKS:
        rel = f"audio/sqam_hires/sqam/{out_name}"
        dest = root / rel
        media = verify_flac(dest)
        records.append({
            "path": rel,
            "suite": "audio/sqam_hires/sqam",
            "description": desc,
            "source_url": f"{SQAM_ZIP_URL}#{member}",
            "mirror_urls": [SQAM_ZIP_URL],
            "license": SQAM_LICENSE,
            "license_url": SQAM_LICENSE_URL,
            "derived_from": None,
            "transform": None,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "media": media,
        })
    return records


def fetch_hires(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    records = []
    for item in HIRES_TRACKS:
        rel = item["out"]
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not verify_only and (force or not dest.exists()):
            if item["trim_seconds"] is None:
                print(f"  [hires] downloading {dest.name} ...", flush=True)
                download_file([item["url"]], dest, timeout=120)
            else:
                print(f"  [hires] streaming first {item['trim_seconds']}s of {dest.name} ...", flush=True)
                tmp = dest.with_suffix(".part.flac")
                run_cmd([
                    "ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-threads", str(threads),
                    "-user_agent", USER_AGENT,
                    "-i", item["url"],
                    "-t", str(item["trim_seconds"]),
                    "-vn", "-c:a", "flac", "-compression_level", "8",
                    "-threads", str(threads),
                    str(tmp),
                ])
                tmp.replace(dest)
        media = verify_flac(dest)
        if media["sample_rate"] != 96000 or media["bit_depth"] != 24:
            raise RuntimeError(f"Expected 96kHz/24-bit FLAC for {dest}, got {media}")
        records.append({
            "path": rel,
            "suite": "audio/sqam_hires/hires",
            "description": item["description"],
            "source_url": item["url"],
            "mirror_urls": [item["url"]],
            "license": item["license"],
            "license_url": item["license_url"],
            "derived_from": None if item["trim_seconds"] is None else item["url"],
            "transform": None if item["trim_seconds"] is None else f"lossless trim to {item['trim_seconds']}s FLAC (96kHz/24-bit preserved)",
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "media": media,
        })
    return records


def fetch_stems(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    records = []
    out_dir = root / "audio" / "sqam_hires" / "stems"
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = []
    for zip_prefix, slug in MUSDB_SONGS:
        for stem in MUSDB_STEMS:
            out_name = f"{slug}_{stem}.flac"
            if not verify_only and (force or not (out_dir / out_name).exists()):
                needed.append((f"{zip_prefix}/{stem}.wav", out_name))
    if needed:
        print(f"  [stems] opening remote Zenodo MUSDB18-7-WAV.zip via HTTP Range ({len(needed)} stems) ...", flush=True)
        with zipfile.ZipFile(HttpRangeFile(MUSDB_ZIP_URL)) as zf, tempfile.TemporaryDirectory(prefix="musdb_stems_") as td:
            for member, out_name in needed:
                wav_tmp = Path(td) / "stem.wav"
                dest = out_dir / out_name
                flac_tmp = dest.with_suffix(".part.flac")
                print(f"  [stems] extracting {member} -> {out_name} ...", flush=True)
                with zf.open(member) as src, open(wav_tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=256 * 1024)
                run_cmd([
                    "ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-threads", str(threads),
                    "-i", str(wav_tmp),
                    "-c:a", "flac", "-compression_level", "8",
                    "-threads", str(threads),
                    str(flac_tmp),
                ])
                flac_tmp.replace(dest)
    for zip_prefix, slug in MUSDB_SONGS:
        song_title = zip_prefix.split("/", 1)[1]
        for stem in MUSDB_STEMS:
            out_name = f"{slug}_{stem}.flac"
            rel = f"audio/sqam_hires/stems/{out_name}"
            dest = root / rel
            media = verify_flac(dest)
            records.append({
                "path": rel,
                "suite": "audio/sqam_hires/stems",
                "description": f"MUSDB18-7-WAV CC-BY stem ({stem}): {song_title}",
                "source_url": f"{MUSDB_ZIP_URL}#{zip_prefix}/{stem}.wav",
                "mirror_urls": [MUSDB_ZIP_URL],
                "license": MUSDB_LICENSE,
                "license_url": MUSDB_LICENSE_URL,
                "derived_from": f"{zip_prefix}/{stem}.wav",
                "transform": "lossless PCM WAV -> FLAC level 8",
                "size_bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "media": media,
            })
    return records


def build_audio_transforms(root: Path, threads: int, force: bool, verify_only: bool) -> list[dict[str, Any]]:
    """Build deterministic 1.25x soxr speed-warp and 2x looped BGM tracks for .nms v3 tests."""
    records = []
    src_rel = "audio/sqam_hires/sqam/sqam_69_pop_abba.flac"
    src_path = root / src_rel
    out_dir = root / "audio" / "sqam_hires" / "transforms"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact 1.25x speed-warp using SoX resampler (soxr, 28-bit precision)
    warp_rel = "audio/sqam_hires/transforms/sqam_69_pop_abba_speed125x_soxr.flac"
    warp_path = root / warp_rel
    af_warp = "asetrate=44100*1.25,aresample=44100:resampler=soxr:precision=28"
    if not verify_only and (force or not warp_path.exists()):
        print(f"  [transforms] creating {warp_path.name} (1.25x soxr speed-warp) ...", flush=True)
        tmp = warp_path.with_suffix(".part.flac")
        run_cmd([
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-threads", str(threads),
            "-i", str(src_path),
            "-af", af_warp,
            "-sample_fmt", "s16",
            "-c:a", "flac", "-compression_level", "8",
            "-threads", str(threads),
            str(tmp),
        ])
        tmp.replace(warp_path)
    media_warp = verify_flac(warp_path)
    records.append({
        "path": warp_rel,
        "suite": "audio/sqam_hires/transforms",
        "description": "Exact 1.25x speed-warp (soxr precision=28) of EBU SQAM #69 for .nms v3 speed-warp dedup benchmark",
        "source_url": f"{SQAM_ZIP_URL}#69.flac",
        "mirror_urls": [SQAM_ZIP_URL],
        "license": SQAM_LICENSE,
        "license_url": SQAM_LICENSE_URL,
        "derived_from": src_rel,
        "transform": f"ffmpeg -af {af_warp} -> 16-bit FLAC level 8",
        "size_bytes": warp_path.stat().st_size,
        "sha256": sha256_file(warp_path),
        "media": media_warp,
    })

    # 2. Exact 2x seamless looped BGM track
    loop_rel = "audio/sqam_hires/transforms/sqam_69_pop_abba_loop2x.flac"
    loop_path = root / loop_rel
    if not verify_only and (force or not loop_path.exists()):
        print(f"  [transforms] creating {loop_path.name} (2x looped BGM) ...", flush=True)
        tmp = loop_path.with_suffix(".part.flac")
        run_cmd([
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-threads", str(threads),
            "-stream_loop", "1",
            "-i", str(src_path),
            "-c:a", "flac", "-compression_level", "8",
            "-threads", str(threads),
            str(tmp),
        ])
        tmp.replace(loop_path)
    media_loop = verify_flac(loop_path)
    records.append({
        "path": loop_rel,
        "suite": "audio/sqam_hires/transforms",
        "description": "Exact 2x seamless loop of EBU SQAM #69 for .nms v3 looped-BGM dedup benchmark",
        "source_url": f"{SQAM_ZIP_URL}#69.flac",
        "mirror_urls": [SQAM_ZIP_URL],
        "license": SQAM_LICENSE,
        "license_url": SQAM_LICENSE_URL,
        "derived_from": src_rel,
        "transform": "ffmpeg -stream_loop 1 -> 16-bit FLAC level 8",
        "size_bytes": loop_path.stat().st_size,
        "sha256": sha256_file(loop_path),
        "media": media_loop,
    })
    return records


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch, verify, and catalog the Public Standard Codec Benchmark Pack.")
    parser.add_argument("--out", type=Path, default=Path("public_bench"), help="Output directory (default: ./public_bench)")
    parser.add_argument("--threads", type=int, default=2, help="Max CPU threads for ffmpeg (default: 2)")
    parser.add_argument("--force", action="store_true", help="Re-download / regenerate existing files")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing files and rebuild MANIFEST.json")
    args = parser.parse_args()

    threads = max(1, min(args.threads, 2))
    os.environ["OMP_NUM_THREADS"] = str(threads)

    for tool in ("ffmpeg", "ffprobe", "flac"):
        if shutil.which(tool) is None:
            print(f"ERROR: required binary '{tool}' not found in PATH", file=sys.stderr)
            return 2

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Public Standard Codec Benchmark Pack -> {root} (threads={threads}, budget<=1.0 GB)")

    all_records: list[dict[str, Any]] = []
    all_records.extend(fetch_kodak(root, force=args.force, verify_only=args.verify_only))
    all_records.extend(fetch_derf(root, threads=threads, force=args.force, verify_only=args.verify_only))
    all_records.extend(build_sequence(root, threads=threads, force=args.force, verify_only=args.verify_only))
    all_records.extend(build_variants(root, threads=threads, force=args.force, verify_only=args.verify_only))
    all_records.extend(fetch_sqam(root, force=args.force, verify_only=args.verify_only))
    all_records.extend(fetch_hires(root, threads=threads, force=args.force, verify_only=args.verify_only))
    all_records.extend(fetch_stems(root, threads=threads, force=args.force, verify_only=args.verify_only))
    all_records.extend(build_audio_transforms(root, threads=threads, force=args.force, verify_only=args.verify_only))

    all_records.sort(key=lambda r: r["path"])
    total_bytes = sum(r["size_bytes"] for r in all_records)
    if total_bytes > MAX_TOTAL_BYTES:
        print(
            f"ERROR: benchmark pack exceeded 1.0 GB budget ({total_bytes / 1e6:.2f} MB > {MAX_TOTAL_BYTES / 1e6:.2f} MB)",
            file=sys.stderr,
        )
        return 1

    suites_summary: dict[str, dict[str, Any]] = {}
    for rec in all_records:
        s = rec["suite"]
        entry = suites_summary.setdefault(s, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += rec["size_bytes"]
    for s, entry in suites_summary.items():
        entry["mb"] = round(entry["bytes"] / (1024 * 1024), 2)

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": "scripts/fetch_public_bench.py",
        "budget_bytes": MAX_TOTAL_BYTES,
        "total_files": len(all_records),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "total_mb_decimal": round(total_bytes / 1_000_000, 2),
        "suites_summary": suites_summary,
        "files": all_records,
    }

    manifest_path = root / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print("\n=== Verification Complete ===")
    for suite, info in suites_summary.items():
        print(f"  {suite:30s}  {info['files']:3d} files  {info['mb']:7.2f} MiB")
    print(f"  {'TOTAL':30s}  {len(all_records):3d} files  {manifest['total_mib']:7.2f} MiB ({manifest['total_mb_decimal']:.2f} MB)")
    print(f"  Manifest written to: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
