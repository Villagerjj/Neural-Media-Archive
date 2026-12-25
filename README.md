# Neural Media Archive (`NMA`)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Platform: Linux | SteamOS | Android](https://img.shields.io/badge/Platform-Linux%20%7C%20SteamOS%20%7C%20Android-2c6e49.svg)](#quick-start)
[![Bit-Exact Verification](https://img.shields.io/badge/Verification-Bit--Exact%20%2B%20SHA--256-informational.svg)](#verification--safety)

**Neural Media Archive (`NMA`)** is an open-source, encrypted, Syncthing-friendly media archival system that combines **archive-wide deduplication**, **bit-exact lossless image and audio codecs**, and a **joint neural+block image/video codec** behind a transparent read-only virtual filesystem.

Mount an `NMA` archive on Linux, SteamOS, or Android (`DroidFS NMA`), and every application sees your original folder tree of standard `.png`, `.jpg`, `.mp4`, `.flac`, `.m3u`, and `.kra` files—reconstructed on demand with SHA-256 verification.

> **Brutally Honest Pitch:** `NMA` is **not** a magic zero-cost replacement for hardware H.264/AV1 streaming. It is a **personal archival & multi-device sync vault** built for real-world mixed libraries (artwork series, multi-revision Krita saves, remuxed/duplicated videos, and Hi-Fi FLAC soundtracks) where standard per-file compression (`AV1 + AVIF + FLAC + .tar.gz`) leaves **30%–55% of disk space on the table**. We report both the wins **and** every speed limit, mobile caveat, and failed experiment below.

---

## The 4 Format Engines

Every file entering an `NMA` store (encrypted with `gocryptfs -plaintextnames`, content-addressed, and stamped for Syncthing pull-order sync) is routed to one of four specialized engines:

| Engine | Extension / Magic | Domain | Core Mechanism | Fidelity |
|---|---|---|---|---|
| **Lossless Image Delta** | **`.nml`** (`NVSI` v2) | PNG, JPEG, WebP, GIF | Lossless JPEG XL pixel bands, reversible JPEG-in-JXL, 16×16 tile block-map & shelf-packed rectangle delta chains, SHA-256 whole-file dedup | **100% Bit-Exact** |
| **Joint Neural+Block** | **`.nmb`** (`NVBV0001` / `.blk`) | Video & Lossy Images | YCoCg-R GOP-16 pyramid, `LOAD_FILE` cross-file variant deltas, **Set 17 / Set 19 (`coef_tiny`, 82.3 KB)** multiply-free C11 spiking probability nets (`SNN-Coeff`), SNES-evolved fast priors, **`NRef v3` W4A8 Dual-MoE (14 KB) + `RE2-Interlace`** pure-integer 2× SR | **Lossy** (Good / Economy / 540p→1080p `NRef v3`) |
| **Hi-Fi Lossless Audio** | **`.nms` v3** (`NAA00003`) | FLAC, WAV (8/16/24-bit, up to 192 kHz) | Pure fixed-point C11 `nms3_core` (LPC-48, cross-ch `±12`, SILK gliding pitch LTP, 2-stage NLMS, context rANS), unified `ref(track, offset, rate, fir9)` loops/stems/warps, SHA-256 album art dedup | **100% Bit-Exact PCM + Tags + Art** |
| **Compound Packages** | **`.nmp`** | `.kra`, `.zip`/`.cbz`, non-media | Unpacks Krita/ZIP layers into SHA-256 deduplicated objects (`jxl` / `xz` / `raw`); `xz` wrapper for general files with ≥5% gain gate & 4 MiB pre-check | **100% Bit-Exact** |

---

## The Crazy Pros (Measured, Verified Benchmarks)

All ratios below are reported as **`% of reference` (lower is better; `100.0%` = tie)**. Every lossless figure is verified bit-for-bit via SHA-256 roundtrip; every lossy figure is matched on real decoded pixels (PSNR and SSIMULACRA 2).

> **Reproducible Public Standard Codec Benchmark (64 public files — Kodak, Sintel, Xiph Derf 720p, EBU SQAM, 96k/24b Hi-Res, MUSDB18 stems):** See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** (reproducible via `scripts/fetch_public_bench.py` + `scripts/run_public_bench.py`) for the full 4-way matrix vs. `AV1` / `AVIF` / `FLAC -8` / `WavPack` / `Opus` / `zstd --long=31 -19`, including every suite where standard codecs win.

### 1. Archive-Level Benchmarks vs. `AV1 + AVIF + FLAC + .tar.gz`

| Workload / Corpus | Baseline / Competitor | `NMA` Engine & Profile | `NMA` % of Competitor | Real-World Result |
|---|---|---|---:|---|
| **Full-Res Lossless Images** *(24 mixed RGB/RGBA series, standalone PNGs & JPEGs, 49.94 MB raw)* | Smart Lossless AVIF `.tar.gz` *(32.45 MB; JPEGs untouched)* | **`.nml`** (`chain=1`, `effort=7`, **0 B** model weights) | **49.5%** | **16.07 MB** (**32.2%** of raw). Wins every category: RGBA series **32.2%**, RGB series **48.6%**, standalone PNGs **69.2%**, JPEGs **79.2%** of AVIF. |
| **Hybrid Mixed Vault** *(lossless full-res images + 720p lossy videos; mimics a 96 GB mixed media vault of ~10,100 images & ~950 MP4s)* | PSNR-matched 10-bit AV1 + Lossless AVIF `.tar.gz` | **Hybrid Vault** (`.nml` + `.nmb` Good / Economy) | **52.0% – 55.1%** *(50.6%–53.3% @S2)* | **~45%–48% smaller** than AV1+AVIF `.tar.gz` even **including** shared model weights (**54.1%–59.3%** even with zero video duplicates). |
| **All-Lossy Media Vault** *(720p lossy images + 720p lossy videos)* | PSNR-matched 10-bit AV1 + 10-bit Lossy AVIF `.tar.gz` | **`.nmb` Joint Codec** *(excl. 2.0–2.5 MB shared weights, <0.003% of an 88–96 GB vault)* | **64.6% – 75.9%** *(58.0%–61.3% @S2)* | Lossy `.nmb` still images alone hit **72.7%–83.7%** of AVIF-default @PSNR; archive dedup turns video into a decisive archive-level win. |
| **Video Codec Alone (`evolved_quality_v2` + Set 17)** *(held-out 720p G16 panel, Good & Economy)* | Careful 17-frame `libaom-av1 cpu-used 3` | **`.nmb` All-Rounder** (`evolved_quality_v2` + Set 17 `SNN-Coeff`) | **110.5% @PSNR** *(single-clip)* → **88.5% @PSNR** *(w/ Vault dedup)* | **92.4% @S2** with real Vault dedup (`0.801×`), while running **2.32× faster** than `fast1`. |
| **Portable / 540p + `NRef v3` SR** *(mobile & archive)* | Raw 1080p media & `1080p` AV1 | **`.nmb` Set 19 (`540p`) + `NRef v3` W4A8 (`14 KB`) + `RE2-Interlace`** | **~6% – 20% of raw** | 4× fewer coded pixels; **`14.0 KB`** pure-integer `NRef v3` beats `2.60 MB` `NRef v2 Omni` (**`36.81 dB / 70.59 S2`**) and runs at **`38.8–59 fps`** on mid-range Snapdragon 695 ARM64 NEON `SDOT` (0 diffs x86 == ARM64). |
| **Hi-Fi Music Library** *(859-track, 16.47 GB FLAC game OST & rock collection)* | Source `.flac` library *(16.47 GB)* | **`.nms` v3** (`NAA00003` C11 + loops + cross-track + art dedup) | **83.67%** | **13.78 GB** (**2.69 GB saved**, 100% bit-exact PCM, tags & art; **391.9 MB** smaller than `.nms v2`). **~98%** album art dedup (5.46 MB total art). |
| **Krita Illustration Project** *(4-revision `.kra` saves, 5 shared layers + 1 edited layer/rev)* | Original `.kra` ZIP files | **`.nmp`** (`unpack_kra=True`) | **10% – 40%** *(60–90% saved)* | Unchanged layers stored once across all revisions + `xz`/reversible-JXL; **100% member-for-member bit-exact** `.kra` rebuild. |

### 2. Deep-Dive Highlights: `.nms v3` Audio & Set 17 `SNN-Coeff`

#### `.nms v3` Pure-C11 Fixed-Point Audio (Zero Floating-Point in Decoder!)
Benchmarked across 10 full tracks (336.5 MB total, 44.1 kHz/16-bit rock & OST + 96 kHz/24-bit Hi-Res + looped BGM + remasters, verified `0` sample errors):

| Test Scenario | `FLAC -8` (stripped) | `WavPack -hhx4` | **`.nms v3` (Pure C11)** | Decode Speed (1 x86 Core) |
|---|---:|---:|---:|---:|
| **Unique 44.1 kHz / 16-bit Rock & OST** *(no loops)* | 100.00% | 98.86%–99.21% | **97.62% – 98.45%** | **61 – 93× RT** |
| **Unique 96 kHz / 24-bit Hi-Res OST** | 100.00% | 98.51%–98.76% | **95.67% – 97.45%** | **29 – 31× RT** |
| **10-Track Weighted Solo Total (336.5 MB)** | 100.00% | 98.81% | **97.10%** *(beats both on 10/10 tracks!)* | **29 – 93× RT** (~25–45× RT ARM64) |
| **Looped Game BGM** *(intra-track loop dedup)* | 100.00% | 99.00% | **48.87%** *(>2× smaller!)* | **>60× RT** |
| **Vocal − Instrumental Stem Pair** *(FIR-9 delta)* | 100.00% | ~99% | **75.4% – 77.3%** | **>40× RT** |
| **Remaster Pair w/ CD Clock Drift** *(FIR-9 delta)* | 100.00% | 98.97% | **82.44% – 88.66%** | **>40× RT** |
| **1.25× Speed-Warped Variant** *(fixed-point 16-tap sinc)* | 100.00% | ~99% | **31.5%** | **>30× RT** |
| **Exact PCM Duplicate Across Albums** *(diff tags/art)* | 100.00% | 100.00% | **0.00% audio bytes** *(keeps own tags & art!)* | **<1 ms splice** |

#### Set 17 & Set 19 (`coef_tiny`) `SNN-Coeff` + `NRef v3` W4A8 Super-Resolution
- **Set 17 `SNN-Coeff` (`367.8 KB` total `int8` weights):** `part` 31.0 KB + `leaf` 149.5 KB + `coef` 187.4 KB, proven `int64` overflow bound `1.67×10^11 < 2^62`, zero QAT gap (`+0.0000 b/r`), and **0 diffs** between C11 and pure-Python `BLKC=0`. **19.8%–20.1% live firing rate** on 720p video (~80% ops skipped, **zero multiplications** in L1 and all output heads).
- **Set 19 `SNN-Coeff Tiny` (`262.7 KB` total / `82.3 KB` coef):** Registered alongside Set 17 (`uni_coef_snn19_tiny.int.npz`, `H=(96,64), G=(128,96)`). Hot tables (`66.8 KB`) fit almost wholly inside ARM64 L1D cache — cutting `SNN-Coeff` decode time on physical Snapdragon 695 by **`2.82×`** while **beating Set 17 by `−0.04%` to `−0.05%`** on held-out clips at identical decoded pixels (`0.000 dB` loss).
- **Bitrate savings at identical decoded pixels (`0.000 dB` loss):** **−10.42%** on held-out pictures (`30/30` smaller), **−7.48%** on Good 720p video, **−7.07%** on Economy 720p video, and **−8.65%** on G8 `DV+PCL` video — while running **2.38×–3.42× faster** than our earlier Set 14 dense MLP.
- **`NRef v3` W4A8 Dual-MoE + `RE2-Interlace` (`14.0 KB` pure-integer binary, `native/nref3/`):** Packed 4-bit weights (`[-8, 7]`, unpacked once to byte-backed `int8` in L1) × signed `int8` activations with ARM64 `NEON SDOT`. Delivers **`36.81 dB / 70.59 S2`** on held-out `540p → 1080p` video (beating `2.60 MB` `NRef v2 Omni` at **`185×` smaller weights!**). With `RE2-Interlace` temporal detail warping (`10.5 ms/f` on SD695), runs at **`25.8 ms/f` (`38.8 fps`)** in Smart 1-in-2 mode and **`~17 ms/f` (`59 fps`)** in Adaptive mode on a mid-range Snapdragon 695 while eliminating 2D anime flicker (`+4.05 dB → +0.10 dB` swing), with **0 pixel diffs** between x86-64 desktop and Android ARM64.
- **`NRef v2 Omni` (`2.60 MB` shared bit-exact integer U-Net, `nvc/nref_v2.py`):** Multi-task integer U-Net supporting inter-frame refinement (`+0.712 dB`), 2× SR (`+4.491 dB`), and 1× blind JPEG de-artifacting (`+0.38–0.52 dB`) with optional per-folder `rank=4` LoRAs (`int64 == numpy == torch`, 0 pixel diffs).

---

## The Honest Cons & Trade-Offs

Do not adopt `NMA` expecting magic. Here are the real costs and limitations:

1. **CPU `.nmb` Video Encoding Is Currently Slow**
   - While **`.nml`** images, **`.nms` v3** audio (859 tracks / 16.5 GB in **18.6 min** on 12 cores), and **pass-through MP4 dedup** (~15 min) are fast, software **`.nmb`** video encoding on 12–14 desktop CPU cores currently runs at **~1.7–3.4 fps at 720p** with the SNES v2 `All-Rounder` prior (~310 hours for an 18-hour video library at Economy tier).
   - Pure-C11 encoder hotpath porting (`blkc_frame.c` wavefront driver + `blkc_post_search.c` loop-filter search + direct Set 17 write) delivered a **`2.12×` byte-exact speedup** (`8.76 → 4.10 s/f` on 720p G16, `3.07 s/f` encode-only Economy), and native **ROCm/HIP GPU kernels (`blkgpu.hip` on RX 7900 XTX `gfx1100`)** already verified **`0`-diff bit-identical** speedups of **`77×`** on subpel phase building, **`63×–253×`** on `K=4` MV search, **`80×–120×`** on `finish_post` loop-filter search (`2,955 → 24.6 ms`), and a **`27.5 ms/f` (`36.4 fps`)** full GPU Inter-RD ceiling (cutting an 18-hour Vault from days down to a single ~9–14 hr overnight run once wired directly into `blkc_frame.c`). Until the full GPU-fed wavefront merge completes, use **Lossless Master** (pass-through MP4 + SHA-256/remux-twin dedup) if you need instant ingest on multi-hour video libraries.

2. **Custom Format Lock-In (Mitigated by Standard On-Read Reconstruction)**
   - Files inside the encrypted store are content-addressed `.nvsi`, `.nvbv`, `.nms3`, and JSON manifests—standard file managers cannot read the raw backing directory directly.
   - To browse or play files, you need desktop `nma mount` (Linux FUSE), our zero-dependency portable mounter (`nma_mount_lite.py` + `nms3dec` on Linux/SteamOS), or our Android **`DroidFS NMA`** fork.
   - **No permanent lock-in:** every read or `nma export` produces standard, verified `.png`, `.jpg`, `.mp4`, `.flac`, and `.kra` files.

3. **Edge-Device Decode Limits (Software vs. Silicon)**
   - Hardware H.264/HEVC/AV1 decoders on phones decode 1080p60 at <1 ms/frame and <1 W. Software C++17 `libblkdec` (optimized with ARMv8 SHA2 crypto, in-place strip `int32` deblocking, `int32` guided filter, and big-core 2-thread scheduling) decodes **Set 19 `540p` `.nmb` at `6.26 fps` (`159.7 ms/f`)** and **Set 17 `720p` at `3.64 fps` (`274.7 ms/f`)** on a mid-range Snapdragon 695 (Moto G Stylus 5G 2022), while **`NRef v3` W4A8 + `RE2-Interlace`** upscales `540p → 1080p` in **`25.8 ms/f` (`38.8 fps`)**. On Android, `DroidFS NMA` materializes and caches `.nmb` videos into local MP4 for smooth hardware ExoPlayer playback instead of real-time live software decoding.
   - `540p` + `NRef v3` SR is fast even on mid-range mobile CPUs, though 0.5× SR still slightly softens tiny text and 1-pixel line art compared to full-resolution `.nml` (use `.nml` for lossless still artwork).
   - **Legacy video soundtrack dedup (`audio_enabled`)** is **OFF by default** because Android `DroidFS NMA` does not yet read legacy `<plain>/audio/` video-soundtrack maps (unlike `.nms v3` music archives, which are natively supported in `DroidFS NMA`).

4. **Things We Tested and Honestly Rejected**
   - **Bit-exact half-res SR + lossless residual:** Measured **167%** of standard lossless JXL. Coding the high-frequency difference between neural upscaling and ground-truth pixels adds entropy instead of removing it.
   - **Per-chunk parametric audio (Top-K FFT Sinusoids & SIREN INRs):** Lost to `FLAC -8` everywhere (**103%–177%**). FFT sinusoids spent 3.2 bytes of parameters to save 1 byte of residual; `int8` SIREN weights suffered phase-quantization collapse (`+29.8 dB → −2.1 dB`), while `fp16` weights consumed 72% of the entire `FLAC -8` budget.
   - **Pixel-identical lossless H.264 syntax re-coding ("Lepton for H.264"):** 100% (23/23) of real-world H.264 MP4s tested already use CABAC (0% CAVLC), raw Annex-B compresses to `99.99–100.02%` with `zstd -19`/`xz -6`, realistic lossless syntax re-coding ceiling is only **4–8%** (or 8–14% with unplayable neural-CABAC at 10–25M bins/sec), and pixel-space lossless re-encoding (`x264 -qp 0`, `x265`, `FFV1`, `AV1 lossless`) blows up size by **4.6×–14.4×**. Instead, we kept lossless **elementary-stream remux-twin dedup** (100% savings on twins, 0% risk) and reused **H.264 SKIP/partition hints** to accelerate `.nmb` encoding by **1.3×–3.3×**!

---

## Quick Start

### 0. Build Optional Native Engines (Recommended, 2 seconds)

Build the portable pure-C11 `.nms v3` audio codec (`libnms3.so`) and pure-integer `NRef v3` W4A8 + `RE2-Interlace` super-resolution engine (`libnref3.so`):

```bash
make -C native
```

### 1. Desktop GUI (Recommended)

The PySide6 GUI exposes all 4 format engines, compression profiles, a **Live Impact Estimator** (size, encode speed, desktop/mobile decode speed), **Edge-Device Warnings**, preflight checks, and a non-blocking job runner:

```bash
python3 scripts/nma_gui.py
```

Choose a starting profile (**Hybrid Vault**, **Lossless Master**, **Hi-Fi Music Archive**, **Portable / Smallest**, or **Custom**), click **Init Store** → **Unlock** → **Add Source...** → **Build / Compress Vault**, then click **Mount View** to browse your standard files.

### 2. Command-Line Interface (Linux Desktop)

```bash
# 1. Create an encrypted Syncthing-friendly store (gocryptfs -plaintextnames + .stignore)
python3 scripts/nma.py init

# 2. Unlock the encrypted store (prompts for <password>)
python3 scripts/nma.py open

# 3. Pack a source media folder into the archive
python3 scripts/nma.py build ~/MyMedia

# 4. Stamp Syncthing pull-order mtimes (providers -> cargo -> standalone -> leecher)
python3 scripts/nma.py classes --stamp

# 5. Mount the read-only FUSE view (reconstructs standard .png/.jpg/.mp4/.flac on read)
python3 scripts/nma.py mount ~/NMA-Archive

# 6. Export specific files cleanly or unmount & lock
python3 scripts/nma.py export "Folder/image.png" "Album/01 Track.flac" --to /tmp/export
python3 scripts/nma.py close
```

### 3. Zero-Dependency Portable Linux / SteamOS (Steam Deck)

For immutable Linux systems (such as SteamOS) without `pip`, `numpy`, or `PySide6`, the portable reader bundles `nma_mount_lite.py` (pure Python 3 stdlib + vendored `mfusepy`) and a compact `157 KB` multi-threaded (`pthread`, up to 8 cores) `nms3dec` binary (`x86-64-v3`, zero AVX-512, zero `PT_GNU_PROPERTY` ISA lock) — decoding a 5-minute lossless `.nms v3` FLAC track with full album art in **`~0.68 s` (>450× real-time)**:

```bash
# Unlock with gocryptfs and mount with isolated stdlib Python (-I)
gocryptfs ~/Sync/NMA-Store /tmp/nma_plain
/usr/bin/python3 -I -u nma_mount_lite.py /tmp/nma_plain ~/NMA-Archive /tmp/nma_cache
```

### 4. Android (`DroidFS NMA` Fork)

Sync your encrypted store directory (e.g., `~/Sync/NMA-Store`) to your Android device via Syncthing with pull order set to **Oldest First** (`provider` → `cargo` → `standalone` → `leecher`, journals newest). Open the folder in **`DroidFS NMA`** (our AGPLv3 fork linking native `libnma_jni.so` with static `libblkdec.a`, `libFLAC.a`, `libjxl.a`, `liblzma.a`, and `nms3_core.c`) to view `.nml` images, play `.nmb` videos via MediaCodec/ExoPlayer, and stream bit-exact `.nms v3` FLAC tracks and `.m3u` playlists natively with embedded album art.

---

## Verification & Safety

- **Zero-trust decode gate:** Every `.nml`, `.nms v3`, and `.nmp` object is decode-verified and SHA-256 checked before commit; `nma` journals are per-machine and append-only so multi-device Syncthing sync never corrupts metadata.
- **Bit-exactness across architectures:** Pure-C11 `blkc_snn.c` (`.nmb` Set 17 & Set 19) matches pure-Python `BLKC=0` with **0 diffs** and passes ASan+UBSan with 0 errors; `nms3_core.c` uses **zero floating-point math** in its decoder so x86-64 and ARM64 produce identical PCM; `nref3_core.cpp` uses **100% deterministic integer arithmetic** (`x86-64 scalar == ARM64 NEON SDOT`, 0 pixel diffs); `NRef v2 Omni` passes `IntNetV2.self_check()` (`int64 == numpy == torch`, 0 pixel diffs).

For contributor orientation, module maps, and extension points, see **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.  
For full binary headers, math specs, GUI option tables, and cross-platform internals, see **[`docs/TECHNICAL.md`](docs/TECHNICAL.md)**.  
For the full reproducible 4-way benchmark against `AV1`, `AVIF`, `FLAC`, `WavPack`, `Opus`, and `zstd`, see **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## License & Upstream Attribution

- **Neural Media Archive (`NMA`)** is licensed under the **GNU General Public License v3.0 (GPLv3)**.
- **DroidFS NMA** (Android companion fork) is based on upstream [DroidFS](https://github.com/hardcore-sushi/DroidFS) and remains licensed under the **GNU Affero General Public License v3.0 (AGPLv3)** (GPLv3-compatible).
- `NMA` builds on outstanding open-source projects, each under its respective license:
  - **[gocryptfs](https://github.com/rfjakob/gocryptfs)** (MIT) — encrypted backing filesystem (`-plaintextnames`)
  - **[libjxl](https://github.com/libjxl/libjxl)** (BSD-3-Clause) — lossless pixel and reversible JPEG XL coding
  - **[libFLAC / FLAC](https://github.com/xiph/flac)** (BSD-3-Clause / GPLv2+) — lossless audio framing and metadata
  - **[XZ Utils / liblzma](https://tukaani.org/xz/)** (0BSD / Public Domain) — LZMA2 compression
  - **[mfusepy / libfuse3](https://github.com/mxmlnkn/mfusepy)** (ISC / LGPL-2.1) — Linux FUSE bindings
  - **[FFmpeg](https://ffmpeg.org/)** (LGPLv2.1+ / GPLv2+) — remuxing, source-codec hint extraction, and playback wrapping
  - **[PySide6](https://doc.qt.io/qtforpython-6/)** (LGPLv3) — desktop management GUI
