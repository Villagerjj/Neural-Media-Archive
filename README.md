# Neural Media Archive (`NMA`)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Platform: Linux | SteamOS | Android](https://img.shields.io/badge/Platform-Linux%20%7C%20SteamOS%20%7C%20Android-2c6e49.svg)](#quick-start)
[![Bit-Exact Verification](https://img.shields.io/badge/Verification-Bit--Exact%20%2B%20SHA--256-informational.svg)](#deep-dives--docs)

> **Straight up:** `NMA` isn't for everyone — if you just want a single YouTube stream played on hardware silicon, stick to H.264/AV1. **But if you want a portable, encrypted, Syncthing-friendly media archive**, `NMA` delivers **up to ~48%–58% smaller archives than traditional `AV1 + AVIF + FLAC + .tar.gz`**, while mounting cleanly as normal `.png`, `.jpg`, `.mp4`, `.flac`, and `.kra` files on Linux, Steam Deck (SteamOS), and Android (`DroidFS NMA`).

`NMA` combines **four specialized pure-integer codecs**, **L1-cache micro-neural models** (all under 100 KB!), and **archive-wide cross-file & shared-block deduplication** — so related artwork series, multi-revision Krita/ZIP projects, edited video cuts, game OST loops, and remasters never pay to store the same visual or audio blocks twice.

---

## Headline Results: Solo Codecs & Combined Archives

All ratios below are **`% of reference` (lower is better; `100%` = tie)**. Every lossless check is verified bit-for-bit; every lossy comparison is matched on real decoded pixels/audio.

### 1. Combined Archive Performance (Real Mixed Libraries)

| Workload | Traditional Baseline | `NMA` Result | Savings |
|---|---|---:|---|
| **Mixed Media Archive** *(lossless artwork + lossy video + Hi-Fi audio + `.kra`)* | `10-bit AV1 + Lossless AVIF + FLAC .tar.gz` | **~42% – 55% of baseline** | **~45% – 58% smaller** on mixed libraries with series/variants/projects |
| **Lossless Illustration & Photo Series** *(24 mixed RGB/RGBA PNGs & JPEGs)* | Lossless AVIF `.tar.gz` | **49.5%** | **−50.5% smaller**, **0 B** neural weights, 100% bit-exact |
| **Public 64-File Mixed Archive** *(Kodak, Sintel, Xiph Derf, EBU SQAM, 96k/24b, MUSDB18)* | `AV1 + AVIF + FLAC .tar.gz -9` *(and `zstd --long=31`)* | **86.2% – 89.4%** *(incl. shared weights!)* | Beats **both** `.tar.gz -9` and deduped `zstd --long=31 -19` ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)) |
| **Multi-Revision Krita / ZIP Projects (`.nmp`)** | Original `.kra` / `.zip` saves | **10% – 40%** | **60% – 90% smaller**, deduplicated layers across revisions |
| **Portable Mobile Copy (`540p` + `14 KB` `NRef v3` SR)** | Raw 1080p media | **~6% – 20% of raw** | Sharp `540p → 1080p` upscaling at **`38.8–59 fps`** on a 2022 Snapdragon 695! |

### 2. Solo Codec Wins (Zero Deduplication!)

| Domain | Competitor | `NMA` Engine | Solo Result | Highlights |
|---|---|---|---:|---|
| **Lossless Audio** | `FLAC -8` & `WavPack -hhx4` | **`.nms` v3** *(Pure C11, 0 floats)* | **96.5% of FLAC-8** *(beats both **22/22**!)* | **89.7%** full archive w/ loops, FIR-9 stems & sinc warps; **58–290× RT** decode |
| **Lossy Audio** *(`feat/nma-lossy-audio-int4`)* | `libopus` (`-vbr on -compression_level 10`) | **Int4-Audio v11** *(`1.8 KB` C11 int4 + D4 VQ)* | **97.2% – 99.9%** *(beats Opus **3/4** presets!)* | Bluetooth **97.2%**, Tiny **97.9%**, Standard **99.9%**, Audiophile **102.6%** |
| **Lossless Images** | Lossless AVIF & `JPEG XL -e 9` | **`.nml`** + **Causal MoL-5** *(`730 KB` int8)* | **69.3% of AVIF-LL** · **97.6% Kodak / 72.2% CGI / 90.9% Art of `JXL -e 9`** | `.nml` beats AVIF-LL 34/34; `730 KB` Causal MoL-5 beats max-effort `JPEG XL -d 0 -e 9` across **all 3 domains**! |
| **Lossy Images** | `10-bit 4:4:4 AVIF` (`avifenc -s 3`) | **`.nmb` v2/v3** *(Set 19 + `QM` + `CCSO` + `IST16`)* | **99.3% @S2** · **85.9% @PSNR** *(All 34)* | Beats `avifenc` solo on **25/34** images @S2 and **34/34** @PSNR |
| **Video Variants & Subtitled Video** | `10-bit 4:4:4 libaom-av1` | **`.nmb`** `LOAD_FILE` + **Text-Layer Sep** | **22.5%–29.6%** *(variant)* · **58.7%** *(subtitled)* | Cross-file variants crush AV1 by **3.4×–4.4×**; lifting subtitles cuts size **−37%** with **+3.1 dB** sharper text |
| **Mobile 2× Super-Resolution** | `2.6 MB` `NRef v2 Omni` | **`NRef v3` W4A8 + `RE2-Interlace`** *(`14.0 KB`!)* | **36.81 dB / 70.59 S2** | **`185×` smaller** than `NRef v2`; **0 diffs** x86 == ARM64 `NEON SDOT`; **`38.8–59 fps`** on SD695 |

*(For the complete reproducible 4-way tables, per-file scores, and honest places where standalone `libaom-av1` still leads on zero-dedup natural 720p video, see **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.)*

---

## The 4 Core Engines (Plus Shared Block & Cross-File Reuse)

Every file entering an encrypted `gocryptfs -plaintextnames` store is routed to the best engine — and because **images and video share the same underlying block & reference infrastructure**, future cross-file block sharing compounds on top of whole-file and delta deduplication:

| Engine | Format | Handles | Core Tech |
|---|---|---|---|
| **Lossless Image Delta** | **`.nml`** (`NVSI` v2) | PNG, JPEG, WebP, GIF | Lossless JXL pixel bands, reversible JPEG-in-JXL, 16×16 tile block-maps & delta chains, SHA-256 dedup (**100% bit-exact**) |
| **Joint Neural+Block** | **`.nmb`** (`NVBV0001`) | Video & Lossy Images | YCoCg-R GOP-16 pyramid, `LOAD_FILE` cross-file deltas, **Set 19 `SNN-Coeff Tiny`** (`82.3 KB` L1-resident), AV2-inspired `CCSO` + `1 KB IST16`, **`14 KB` `NRef v3` W4A8 + `RE2-Interlace`** |
| **Hi-Fi Audio** | **`.nms` v3** (`NAA00003`) | FLAC, WAV (up to 192k/24b) | Zero-float C11 `nms3_core` (LPC-48, SILK LTP, NLMS, context rANS), loops, FIR-9 stems, fixed-point sinc warps, album art dedup (**100% bit-exact**) |
| **Compound Packages** | **`.nmp`** | `.kra`, `.zip`, `.cbz`, general | Unpacks project layers into SHA-256 deduplicated objects (`jxl`/`xz`/`raw`), preserving exact member sequences & comments |

---

## Quick Start

### 1. Build Portable Native Engines (~2 seconds)
Compiles zero-dependency `libnms3.so` (pure-C11 audio) and `libnref3.so` (pure-integer `NRef v3` W4A8 + `RE2-Interlace` 2× SR):
```bash
make -C native
```

### 2. Launch the Desktop GUI (Recommended)
```bash
python3 scripts/nma_gui.py
```
Pick a profile (**Hybrid Vault**, **Lossless Master**, **Hi-Fi Music**, or **Portable / Smallest 540p + `NRef v3`**), click **Init Store → Unlock → Add Source → Build**, then **Mount View** to browse normal files.

### 3. Or Use the CLI (Linux / SteamOS)
```bash
python3 scripts/nma.py init
python3 scripts/nma.py open
python3 scripts/nma.py build ~/MyMedia
python3 scripts/nma.py classes --stamp          # Syncthing Oldest-First pull order
python3 scripts/nma.py mount ~/NMA-Archive      # Transparent FUSE view
python3 scripts/nma.py export "Folder/img.png" --to /tmp/export
python3 scripts/nma.py close
```

### 4. Mobile Playback (`DroidFS NMA` on Android)
Sync your encrypted store via Syncthing (**Oldest First**) and open it in **`DroidFS NMA`** (linking static `libblkdec.a`, `nref3_core.cpp`, `nms3_core.c`, `libjxl.a`, `libFLAC.a`, `liblzma.a`) to browse `.nml` images, play `.nms v3` FLAC tracks natively with album art, and decode/upscale `.nmb` videos with `Set 19` + `NRef v3`.

---

## Deep Dives & Docs

We keep the deep technical details out of the front page — jump straight into whichever part you care about:
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full reproducible 4-way benchmark vs. `AV1`, `AVIF`, `FLAC`, `WavPack`, `Opus`, and `zstd` (`scripts/fetch_public_bench.py` + `scripts/run_public_bench.py`), mobile Snapdragon 695 timings, and honest trade-offs.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Repository map, invariants, environment variables, and step-by-step extension guides for adding new codecs, SNN probability nets, SR models, or container unpackers.
- **[`docs/TECHNICAL.md`](docs/TECHNICAL.md)** — Complete binary headers (`NVSI` v2, `NVBV0001`, `NAA00003`, `NREF3V01`), Set 17/19 `SNN-Coeff`, `NRef v2`/`v3`, and cross-architecture bit-exactness verification contracts.

---

## License & Attribution
- **Neural Media Archive (`NMA`)** is licensed under the **GNU General Public License v3.0 ([`LICENSE`](LICENSE))**.
- **DroidFS NMA** (Android companion fork) is based on [DroidFS](https://github.com/hardcore-sushi/DroidFS) under **AGPLv3**.
- Built with [gocryptfs](https://github.com/rfjakob/gocryptfs) (MIT), [libjxl](https://github.com/libjxl/libjxl) (BSD-3), [libFLAC](https://github.com/xiph/flac) (BSD-3), [XZ Utils](https://tukaani.org/xz/) (0BSD), [mfusepy](https://github.com/mxmlnkn/mfusepy) (ISC), [FFmpeg](https://ffmpeg.org/), and [PySide6](https://doc.qt.io/qtforpython-6/) (LGPLv3).
