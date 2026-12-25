# Neural Media Archive (`NMA`) — Technical Architecture & Reference

> **License:** GNU General Public License v3.0 (GPLv3)  
> **Companion Android Fork (`DroidFS NMA`):** GNU Affero General Public License v3.0 (AGPLv3)

This document specifies the storage layout, binary formats (`.nml`, `.nmb`, `.nms` v3, `.nmp`), neural and spiking models, desktop GUI controls, Live Impact Estimator calibration, cross-platform playback engines, and bit-exactness verification contracts of **Neural Media Archive (`NMA`)**.

---

## Table of Contents

1. [System Overview & Encrypted Syncthing-Friendly Layout](#1-system-overview--encrypted-syncthing-friendly-layout)
2. [`.nml` — Lossless Image Delta Format (`NVSI` v2)](#2-nml--lossless-image-delta-format-nvsi-v2)
3. [`.nmb` — Joint Lossy Image + Video Codec (`NVBV0001` & `.blk`)](#3-nmb--joint-lossy-image--video-codec-nvbv0001--blk)
4. [`.nms` v3 — Hi-Fi Lossless Audio Engine (`NAA00003`)](#4-nms-v3--hi-fi-lossless-audio-engine-naa00003)
5. [`.nmp` — Compound Packages & Non-Media Files](#5-nmp--compound-packages--non-media-files)
6. [Desktop GUI Reference, Profiles & Live Impact Estimator](#6-desktop-gui-reference-profiles--live-impact-estimator)
7. [Cross-Platform Playback & Parity](#7-cross-platform-playback--parity)
8. [Verification & Bit-Exactness Guarantees](#8-verification--bit-exactness-guarantees)

---

## 1. System Overview & Encrypted Syncthing-Friendly Layout

`NMA` separates **encrypted, content-addressed storage** from **human-readable media presentation**:

1. **Encrypted Backing Store (`~/Sync/NMA-Store`):** Initialized with `gocryptfs -init -plaintextnames`. Because every stored object filename inside the archive is either a SHA-256 content hash or a fixed structural directory name, plaintext filenames leak zero personal titles while allowing Syncthing's `.stignore` to exclude machine-local scratch directories cleanly.
2. **Unlocked Plain Mount (`~/.local/share/nma/plain`):** Temporary `gocryptfs` decrypted view used by encoders, FUSE mounters, and verification tools.
3. **Read-Only FUSE View (`~/NMA-Archive`):** Virtual filesystem exposing the original folder tree with standard extensions (`.png`, `.jpg`, `.mp4`, `.flac`, `.m3u`, `.kra`), transparently reconstructing files on demand into the local cache (`~/.cache/nma`).

### On-Disk Directory Layout (`<plain>/`)

```text
<store-parent>/
├── .stignore                   # Excludes /store/tmp, /store/cache, /store/log, /store/local
└── store/                      # gocryptfs -plaintextnames encrypted directory
    ├── gocryptfs.conf
    ├── FORMAT                  # "imgarc 1\n<32-hex-uuid>\n"
    ├── imgarc.toml             # [defaults] and [[rule]] per-path image/delta rules
    ├── journal/                # Per-machine append-only .nvj journals (sync last -> atomic visibility)
    ├── obj/<aa>/<oid>.<rep>.nvsi             # .nml lossless image & byte objects (160B NVSI header + payload)
    ├── video/
    │   ├── obj/<aa>/<sha256>.nvbv            # .nmb seekable Neural Video Block Volume
    │   ├── obj/<aa>/<sha256>.{mp4,mkv,m4a}   # Exact remux-twin elementary stream objects
    │   └── map/<sha256(path)[:32]>.json      # Per-path video descriptors
    ├── audio/
    │   ├── obj/<aa>/<sha256>.{nms3,nms,flac} # .nms v3 / v2 / stripped FLAC audio objects
    │   ├── art/<aa>/<sha256>.pic[.xz]        # SHA-256 deduplicated FLAC PICTURE album art
    │   └── map/<sha256(path)[:32]>.json      # Per-path audio descriptors & metadata blocks
    ├── models/
    │   ├── obj/<aa>/<sha256>.npz             # Immutable banks, start tables, SNN weights, NRef, LoRAs
    │   └── manifest/<hash>.json              # Append-only model registry manifests
    ├── containers/
    │   ├── obj/<aa>/<sha256>.{jxl,xz,raw}    # Deduplicated .nmp unpacked members (.kra/.zip/.cbz)
    │   └── map/<sha256(path)[:32]>.json      # Deterministic archive manifests
    └── {tmp,cache,log,local}/  # Machine-local only (ignored by Syncthing via .stignore)
```

### Syncthing Pull-Order Sync Classes (`nma classes --stamp`)

Because object names are hashes, `NMA` steers Syncthing's **Oldest First** pull order by stamping immutable object files with deterministic UTC modification times (`nvc/nma/classes.py`, `models.py`, `video.py`):

| Priority | Sync Class | Stamped `mtime` (UTC) | Objects Included |
|---:|---|---|---|
| **1 (First)** | `provider` | `2000-01-01 00:00:00` (`946684800`) | Base images referenced by delta chains, shared transform banks, start tables, SNN probability networks, `NRef v2` base models, and video/audio reference providers |
| **2** | `cargo` | `2000-01-02 00:00:00` (`946771200`) | Per-folder LoRA adapters (`<plain>/models/`, typically tens to ~115 KB per creator/folder) |
| **3** | `standalone` | `2000-01-03 00:00:00` (`946857600`) | Self-contained objects that neither depend on nor feed another object |
| **4** | `leecher` | `2000-01-04 00:00:00` (`946944000`) | Delta-referenced images (`depth > 0`) and cross-file `LOAD_FILE` video variants |
| **5 (Last)** | *journals & maps* | *Unstamped (real wall clock)* | Append-only `journal/*.nvj` and `*/map/*.json` descriptors arrive **after** every object they reference |
| *(Virtual)* | `link` | *(No file on disk)* | Whole-file SHA-256 duplicate names recorded solely in journals (0 extra object bytes) |

---

## 2. `.nml` — Lossless Image Delta Format (`NVSI` v2)

Implemented in `nvc/imgarc/` (`obj.py`, `codec.py`, `archive.py`, `settings.py`). Every stored representation is an immutable file `obj/<aa>/<oid>.<rep>.nvsi` consisting of a **160-byte fixed header** followed immediately by the payload.

### 2.1 `NVSI` 160-Byte Header Layout (`<4sBBBBBBHIIQQ32s32s8s8sB3s32s4x` + `<I` CRC32)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | `b"NVSI"` |
| 4 | 1 | `uint8` | `ver` | Format version (`2`) |
| 5 | 1 | `uint8` | `kind` | `1` = sample/pixel object, `2` = byte object |
| 6 | 1 | `uint8` | `cid` | Codec ID (see table below) |
| 7 | 1 | `uint8` | `flags` | Bit 0 = `private` (unshared representation with 8-byte salt); bits 1–7 must be `0` |
| 8 | 2 | `uint8[2]` | `c, bits` | Channels (`1..4`) and bit depth (`8` or `16`); zero for `kind=2` |
| 10 | 2 | `uint16` | `depth` | Delta chain depth (`0` for whole objects; `>0` requires non-zero `base`) |
| 12 | 8 | `uint32[2]` | `w, h` | Width and height in pixels (`0, 0` for `kind=2`) |
| 20 | 16 | `uint64[2]` | `plen, n0` | Payload byte length and exact decoded byte length (`h*w*c*bits/8` for `kind=1`) |
| 36 | 32 | `bytes[32]` | `oid` | Object SHA-256 ID (must match filename) |
| 68 | 40 | `bytes[32+8]` | `base, br` | Base object SHA-256 and 8-byte base representation ID (all-zero if `depth == 0`) |
| 108 | 8 | `bytes[8]` | `salt` | Random salt if `private` flag set, else all-zero |
| 116 | 4 | `uint8 + uint8[3]` | `effort, cver` | `cjxl` effort (`1..9`) and `(major, minor, patch)` encoder version |
| 120 | 32 | `bytes[32]` | `psha` | SHA-256 of payload bytes (verified before decode) |
| 152 | 4 | `bytes[4]` | `reserved` | Must be `\x00\x00\x00\x00` |
| 156 | 4 | `uint32` | `crc32` | IEEE CRC-32 of bytes `0..155`; `<rep>` = `SHA256(header[0:160])[:16]` |

### 2.2 Pixel Banding, Delta Codecs & Reversible JPEG

Between stored bytes and reconstructed pixels, `.nml` uses **only unsigned wrap-around integer arithmetic** and stock lossless decoders (`djxl`, `zlib`, `liblzma`):

- **Sample Codecs (`kind=1`):**
  - `1` (`WHOLE_JXL`): Lossless JPEG XL (`cjxl -d 0 --keep_invisible=1`) over PAM samples.
  - `2` (`REF_DIFF_JXL`) / `4` (`REF_DIFF_XZ`): Whole-picture unsigned wrap-around residual (`b - a`) coded with lossless JXL or `xz`.
  - `3` (`REF_RECT_JXL`): 16×16 tile change bitmap (`zlib` level 9) + disjoint connected-component bounding rectangles shelf-packed onto a compact canvas; each rectangle chooses raw pixels (`mode=1`) or wrap-around delta (`mode=0`) by first-difference entropy and codes the canvas with lossless JXL.
  - `5` (`REF_BLOCK_XZ`): Block map + `xz`-compressed changed 16×16 tiles (evaluated when `≤25%` of tiles changed).
  - `6` (`BANDS`): Large images exceeding `band_mp * 21/17` MP (default `band_mp = 8.5`, ~10.5 MP threshold) are split on 16-pixel tile boundaries into horizontal bands, each picking its own optimal codec—including `7` (`REF_COPY`, 0 payload bytes for unchanged bands!).
  - `8` (`PNG_FILE`) / `9` (`WHOLE_XZ`): Raw wrapped PNG or `xz` of samples (also tested for 1-channel grayscale).
- **Byte Codecs (`kind=2`):**
  - `16` (`BYTES`): Raw verbatim bytes.
  - `17` (`BYTES_XZ`): `xz` preset 6 wrapper when saving `≥5%` (files `>8 MiB` run a **4 MiB compressibility pre-check** first to reject already-compressed files in milliseconds).
  - `18` (`JPEG_JXL`): Reversible JPEG XL recompression (`cjxl --lossless_jpeg=1`), bit-exact on `djxl --output_format jpeg`, typically **~20–21% smaller**.
- **PNG Metadata Preservation:** When `png="pixels"`, PNG pixel samples are stored as a `kind=1` object and all non-IDAT PNG chunks (metadata, ICC profiles, text chunks, palette) are stored in a compact skeleton object so reconstructed PNGs preserve pixels and metadata identically.
- **Multi-Hop Delta Chaining & Whole-File Dedup:** Configurable chain depth (`0, 1, 4, 8, unlimited`), cross-folder reference policy (`cross_folder`), search thoroughness (`fast | normal | exhaustive`), minimum relative gain (`min_gain`, default `10%`), and whole-file SHA-256 deduplication (`dedup=yes`).

---

## 3. `.nmb` — Joint Lossy Image + Video Codec (`NVBV0001` & `.blk`)

`.nmb` unifies still-image and video coding onto one integer block+neural architecture (`nvc/nma/video.py`, `unified_codec.py`, `vault_encode.py`, `models.py`).

### 3.1 Seekable Container (`NVBV0001`)

Each coded video is stored as a single immutable, random-access bundle `<plain>/video/obj/<aa>/<sha256>.nvbv`:
- **Header (`20 B`, `<8sIQ`):** Magic `b"NVBV0001"`, JSON metadata length, `frame_count`.
- **Metadata JSON:** Coded/original resolution, FPS rational, row/struct spec, quantization step, `pnet_id`, keyframe indices, external `provider_sha`, optional decode-time super-resolution (`sr_scale`, `sr_model`), and `audio_len` / `audio_ext`.
- **Random-Access Frame Index (`frame_count × 20 B`, `<QIIBBH`):** `payload_off`, `payload_len`, `disp_idx`, `flags` (`KEY=1`, `SHOW=2`, `XREF=4`). Enables instant GOP seeking via `keyframe_for_disp(target_disp)` without scanning the file.
- **Payloads:** Concatenated bit-exact `.blk` frame bitstreams followed by the stream-copied original audio track (never re-encoded).

### 3.2 Core Block Architecture & Reference Store (`G16q2ETK4DV`)

- **Color & Partitioning:** Reversible integer **YCoCg-R** color space; 32×32 superblocks recursively partitioned down to 4×4 with square, 2:1 rectangular, and 4:1 strip leaves.
- **Coding Tools (`M2s3vk0x2wtp7+fm`):** 11 directional/planar intra modes with fine angles (`±9°` in `3°` steps), `SMX` (14 extended modes), `CfL`/`CCP` chroma-from-luma, 2–8 color `PAL` palette leaves, learned+fixed transform banks (`bank2.npz` 655.6 KB for video, `bank13.npz` 794.9 KB for pictures), OBMC, local warped motion (`WARP`), difference-weighted bi-predictive blending (`DWT`), in-loop deblocking, and optional Wiener restoration (`+fmw`).
- **Hierarchical GOP-16 Pyramid & 8-Slot Reference Store (`refstore.py`):**
  - Frames use an 8-slot reference buffer (`NSLOT=8`) supporting hidden anchor frames, temporal MV projection (`PRJ`), neighbor-class context (`LCX`), and direct bi-pred `dirskip` (`DIR`).
  - **Unified Slot Load Primitive (`LOADS`):** Four load kinds share identical leaf syntax:
    - `LOAD_KEEP (1)`: Long-term reference surviving keyframes.
    - `LOAD_FILE (2)`: Cross-file delta reference (`32 B` provider SHA-256 + `uint32` frame index) — used automatically for variant pairs (e.g., music/no-music edits, fixed remasters, alternate versions) discovered by the 32×18 luma thumbnail scanner (`video.py`).
    - `LOAD_LIB (3)`: Reference to a shared archive library picture.
    - `LOAD_NET (4)`: Neural prediction slot generated deterministically by `NRef v2` from two store slots + signed temporal distances `(dA, dB)`.
- **Exact Packet-Level Remux-Twin Dedup:** Before encoding, `vault_encode.py` hashes elementary video packets (`ffmpeg -c copy -f hash -hash sha256`). Identical streams in different containers (e.g., `.mp4` vs `-Fixed.mkv`) store the coded stream once and rebuild cleanly via packet copy with zero re-encoding.

### 3.3 Multiply-Free C11 Spiking Probability Networks (`SNN-PNet` & `SNN-Coeff`, Set 17)

To shrink bitstreams without altering a single decoded pixel (`0.000 dB` loss), `.nmb` replaces static rANS symbol tables with event-driven integer **Spiking Neural Networks** (`ckern/src/blkc_snn.c`, 100% portable C11, zero x86-only intrinsics):

- **Neuron Dynamics:** `T=2` timestep refractory binary Leaky Integrate-and-Fire (`LIF`) neurons with `reset_mult = 2`, learned positive thresholds `thr`, learned 2-bit shift-only leak `bq ∈ {0, 1/4, 1/2, 3/4}`, and **100% `int8` weights (`[-127, 127]`)**.
- **Set 17 Topology & Footprint (`367.8 KB` total compressed):**
  - `uni_part_snn1.int.npz` (`31.0 KB`) + `uni_leaf_snn1.int.npz` (`149.5 KB`) — partition & leaf-decision probability nets (Set 16 subset = `180.4 KB`).
  - `uni_coef_snn1.int.npz` (`187.4 KB`) — two-stage coefficient probability net: **Tile SNN** (`442 → 192 → 128 → EOB[5 heads]`) + **Row SNN** (`326 → 288 → 192 → {lev(4), rem(4), egc(15)}`), paired with per-frame integer `CAdapt` across all 9 coefficient heads.
  - Signs remain raw (ablation proved causal sign mutual information yields only `0.02%–0.07%` max savings).
- **C11 Event-Driven Kernel Optimizations:**
  - Single fused C11 call per coded plane (`blk_snn_coef_plane`).
  - Precomputed tile-constant `tile_base[G0]` + exact causal difference table `r0c_diff[11][8][G0] = W[m] - W[0]` skipping ~75–85% of zero-coefficient causal slots with exact integer associativity.
  - Binary-spike accumulation in Layer 1 and all output heads evaluates only active spikes (**19.8%–20.1% firing rate** → ~80% ops skipped, **0 multiplications**).
- **Set 19 `SNN-Coeff Tiny` (`uni_coef_snn19_tiny.int.npz`, `82.3 KB` coef → `262.7 KB` total):**
  - Compact `H=(96,64), G=(128,96)` topology whose hot tables (`66.8 KB`) fit almost wholly inside ARM64's 64 KB L1D cache.
  - Registered alongside Set 17 in `pnet/registry.json` (`pnet_id = 19`), bundled automatically by `nvc/nma/models.py`, and decoded natively by `libblkdec` + `DroidFS NMA`.
  - Delivers **`2.82×` faster `SNN-Coeff` ARM64 NEON decode** while matching/beating Set 17 (`−0.04%` to `−0.05%` payload on held-out video clips at `0.000 dB` loss).
  - *Why `Large-UltraSparse` (7% firing) was rejected for mobile:* L0 input projection (`+57%` ops), LIF scans (`+60%` neurons), and `415.6 KB` hot tables scale linearly with width `G0` and spill L1D cache (`~1.35×` slower on ARM64 than Set 17).

### 3.4 SNES-Evolved Per-Level Fast-Search Priors & Source-Codec Hints

- **Per-Pyramid-Level Priors (`fast_evo_v2`):** Separate search budgets for `key`, `L0`, `L1`, `L2`, and `L3+` pyramid frames evolved with Separable Natural Evolution Strategies (SNES) against real 720p G16 + Set 17 rate-distortion:
  - **All-Rounder (`evolved_quality_v2`, default `evolved_turbo`):** `110.5% @PSNR / 115.3% @S2` of careful 17f AV1 → **`88.5% / 92.4%`** with Vault dedup (`0.801×`), running **`2.32×` faster than `fast1`** (`9.17 s/f` vs `21.29 s/f`; `1.74 fps` Economy on 14 cores).
  - **Fast Learner (`evolved_ultra`):** `122.7% / 125.1%` → **`98.3% / 100.2%`** with Vault dedup (`2.08 fps`, `2.9×` faster than `fast1`).
  - **Slow & Steady (`fast1`):** `109.0% / 113.2%` → **`87.3% / 90.7%`** with Vault dedup (`0.85 fps`).
- **Source-Codec SKIP & Partition Hints (`video_source_hints=True`):** Profiling proved single-ref MV search is only **1.2%–4.2%** of `.nmb` CPU time, whereas bi-predictive blend descent (`blend_cols`) + leaf RD + sub-splits consume **60%–87%**. Extracting per-macroblock SKIP/partition maps during FFmpeg decode exploits the measured **94.3%–99.8%** agreement between source `H264_SKIP` and `.nmb` keeping `≥16×16` leaves (**87.8%–99.1%** unsplit 32×32 on all-4-SKIP superblocks), gating expensive blend descent and sub-splits selectively for **1.3×–1.7×** speedup on busy 3D and **2.5×–3.3×** on 2D/game/held-frame clips with zero bitstream format change.

### 3.5 `NRef v2 Omni` — Bit-Exact Integer 3-Task Neural Predictor & LoRA

Implemented in `nvc/nref_v2.py` (`NRefV2('L')`, 2,268,288 params, **2.60 MB** bit-exact `.npz`):
- **Architecture:** Space-to-depth `2×` 4-scale U-Net (`/2 → /4 → /8 → /16`, widths `48, 64, 96, 128`, 2 integer residual blocks/scale), explicit difference input `D = (A - B + 256) >> 1`, time-aware integer prior blend `w0(dA, dB, up) ∈ [0..64]`, and strict `∑|W_int|·255 + |b_int| < 2^24` accumulator cap guaranteeing **0-diff exactness across `int64`, `float64` NumPy, `float32` PyTorch, and C/Android**.
- **3-Task Conditioning `cond = (c_tau, c_dist, c_mode, w0)`:**
  - `c_mode = 0`: **Video Inter-Frame Refinement** — `+0.712 dB` non-cut on strictly unseen video (`+0.125 dB` over 2-task baseline).
  - `c_mode = 255`: **2× Super-Resolution** — `36.407 dB` (`+4.491 dB` over bilinear baseline on strictly unseen images; `~3.3 ms` on desktop GPU).
  - `c_mode = 128`: **1× Blind JPEG/DCT De-Artifacting** (`q=30/50/70`) — `+0.377 dB` mean on strictly unseen images (`+0.490 dB` at `q=30`, `93.8%–100%` improved) vs. `+0.847–0.948 dB` for a dedicated single-task specialist. *Architectural note:* `NRefV2` injects `cond` at layer 0 only; optional `rank=4` LoRA adapters (~115 KB, stored in `cargo` sync class via `NRefV2.add_lora(4)`) or future per-scale integer FiLM biases unlock full specialist fidelity without bloating the shared 2.60 MB base.

### 3.6 `NRef v3` W4A8 Dual-MoE + `RE2-Interlace` (Pure-Integer Mobile 2× Super-Resolution)

Implemented in `native/nref3/nref3_core.{h,cpp}` (shared identically between desktop `libnref3.so` and Android `DroidFS NMA`):
- **Binary Format (`NREF3V01`, `14,376 B` / `14.04 KB`):** Packed 4-bit signed weights (`[-8, 7]`, 2 weights/byte, unpacked once at load time into byte-backed `int8_t` in L1), per-channel Q20 `int32` requantization multipliers/biases, and 4 Q16 residual-add scales. Zero floating-point math anywhere in the decoder.
- **Topology:** `3→32` stem (`3×3`), `32→64` split (`1×1`), 2 Dual-Expert Interlaced MoE residual blocks (`DW 3×3` + `groups=2` `PW 32→32` × 2), `32→16→2` spatial router with exact 257-entry integer sigmoid LUT (`g0 ∈ [0..64]`), and `32→12` `PixelShuffle(2)` residual head added onto exact integer `up2_exact`.
- **`RE2-Interlace` Temporal Detail Warping:** Estimates `16×16` integer SAD motion vectors (`±6 px` 2-step search) on LR luma and warps cached HR neural residual detail with per-pixel confidence gating (`err ≤ 12` full warp, `err ≥ 44` clean baseline fallback). Supports `NREF3_MODE_FULL (0)`, `NREF3_MODE_RE2_1IN2 (1)` (default), and `NREF3_MODE_RE2_ADAPTIVE (2)` — reaching **`38.8–59 fps`** on Snapdragon 695 while staying **0-diff bit-exact** between x86-64 scalar and ARM64 `NEON SDOT`.

---

## 4. `.nms` v3 — Hi-Fi Lossless Audio Engine (`NAA00003`)

Implemented in `nvc/nma/hifi_audio.py` and portable C11 `nms3_core.c` (compiled into `libnms3.so`, Android `libnma_jni.so`, and standalone `157 KB` `nms3dec`). Because every 32,768-sample `.nms v3` frame is fully independent, `nms3_decode_pcm()` spawns up to 8 POSIX `pthread` workers across frames (`NMS3_THREADS` configurable), accelerating end-to-end 5-minute track materialization (decrypt + C11 decode + `flac -0` wrap + byte-identical album art splice) to **`~0.68 s` (>450× real-time)** on desktop/SteamOS and multi-core Android ARM64.

### 4.1 Container Header & Segment Table (`NAA00003`)

- **Container Header (`24 B`, `<8sIIBBHI`):** Magic `b"NAA00003"` (v2 compatible with `b"NAA00002"`), `sample_rate (u32)`, `total_samples (u32)`, `channels (u8, 1..8)`, `bits (u8, 8|16|24)`, `num_segs (u16)`, `flags (u32, 0)`.
- **Per-Segment Header (`13 B`, `<BIII`):** `seg_type (u8)`, `seg_samples (u32)`, `src_offset (u32)`, `payload_len (u32)`:
  - `1` (`SEG_FLAC`): Stripped standard FLAC stream.
  - `2` (`SEG_LOOP_COPY`): Zero-byte exact sample-aligned repeat from earlier PCM (`src_offset`).
  - `3` (`SEG_LOOP_DELTA`): Earlier PCM copy + signed residual stream.
  - `4` (`SEG_NMS3`): Pure-C11 fixed-point `nms3_core` (`N3C1`) coded segment.
  - `5` (`SEG_REF_WARP`): Unified reference primitive `ref(track, offset, rate, fir9)` with 20-byte sub-header (`<BBHqQ`: `ref_flags`, `fir_qbits`, `reserved`, `src_start_q32`, `rate_q32`), optional `ch×ch×9` `int16` LE FIR-9 weights, and optional `nms3_core` or FLAC residual.

### 4.2 Pure Deterministic Fixed-Point `nms3_core` (`N3C1`)

**Zero floating-point math exists in the decoder (`nms3_decode_pcm` and `nms3_warp_predict_ex`).** Every `x86-64`, `arm64-v8a`, and `x86_64` Android decoder reconstructs identical `int32` PCM bit-for-bit:

1. **Frame Framing:** Default `32,768` samples (`0.74 s` @ 44.1 kHz / `0.34 s` @ 96 kHz, `<0.3%` header overhead, `<100 KB` decode RAM).
2. **Wasted-LSB & Silence Gate:** Detects common trailing zero bits per channel and right-shifts before coding; skips all-zero channels in 1 bit.
3. **Auto Stereo & Auto Pre-Diff:** Evaluates `L/R` vs. lossless `M/S` (`mid = (L+R)>>1, side = L-R`); automatically applies lossless 2nd-order pre-differencing (`Δ²x`) for `sr > 50 kHz` (eliminates high-sample-rate LPC ill-conditioning, gaining **−3.51%** on 96 kHz/24-bit tracks).
4. **Stage 1 — Order-48 LPC + Causal Cross-Channel `±12`:** Regularized (`1e-10`) Levinson-Durbin / Cholesky LPC-48 on `ch0`; joint LPC-48 + symmetric causal `ch0[t-12..t+12] → ch1[t]` coupling on `ch1` (already-decoded `ch0` captures Haas delay, stereo panning, and phase shift).
5. **Stage 2 — SILK-Style Subframe Gliding Pitch LTP:** 5-tap long-term pitch predictor updated per ~21–23 ms subframe with delta-coded pitch contour and 1-bit voiced/unvoiced periodicity gate.
6. **Stage 3 — 2-Stage Cascaded Online Fixed-Point NLMS:** `16` fast taps → `48` slow taps adapted sample-by-sample in exact integer arithmetic (**0 header bytes**, capturing non-stationary distortion, transients, and cymbals).
7. **Stage 4 — 32-Bit Context-Adaptive `rANS`:** 20 EMA volatility scale contexts × 4 Generalized-Gaussian tail shapes (`β ∈ {0.62, 0.82, 1.02, 1.35}`), precomputed integer CDFs with an O(1) 4096-entry decode LUT (`PROB_BITS=12`), RD-gated cross-channel `|e0[t]| → σ1` volatility blending, and per-subframe shape/energy-class reseed (**within 0.02% of Shannon entropy**).

### 4.3 Unified Reference Primitive (`SEG_REF_WARP`) & Album Art Dedup

- **Unified `ref(track, offset, rate, fir9)`:** Deterministic fixed-point 16-tap Kaiser-sinc resampler (`Q32.32` start offset and playback rate) plus optional quantized `ch×ch×9` stereo FIR-9 filter (`Q10..Q15`). One 60-line C11 kernel handles:
  - Intra-track exact/dithered BGM loops (**48.9%** of FLAC-8 on looped game OSTs).
  - Exact cross-track PCM dedup (`pcm_ref`, **0 B** extra audio while each track retains its own tags and cover art).
  - Vocal-over-Instrumental stem subtraction (**75.4%–77.3%** of FLAC-8, bit-exact).
  - Cross-version remaster delta with CD clock-drift lock (**82.4%–88.6%** of FLAC-8, bit-exact).
  - Parametric speed/pitch-warped variants (e.g., 1.25× speed-up / Nightcore / slowed — **31.5%** of FLAC-8, bit-exact).
- **Integrated FLAC Metadata & Album Art Deduplication:** Preserves `VORBIS_COMMENT`, `PICTURE`, `CUESHEET`, and `APPLICATION` blocks byte-identically (stripping `PADDING` and `SEEKTABLE`). Embedded `PICTURE` payloads are deduplicated by SHA-256 into `<plain>/audio/art/<p2>/<sha>.pic[.xz]` (`xz` used when saving `≥5%`, e.g., PNG covers; raw `.pic` for JPEG covers), shrinking album art by **~98%** on multi-disc libraries (`5.46 MB` stored across 859 tracks). Reconstructed `.flac` files carry exact `STREAMINFO` PCM MD5 signatures and pass `flac -t`.

---

## 5. `.nmp` — Compound Packages & Non-Media Files

Implemented in `nvc/nma/containers.py` (`ContainerStore`) and `nvc/imgarc/codec.py`:

- **Krita (`.kra`) & ZIP/CBZ Unpacking (`unpack_kra=True`):** Unpacks archive members into a deterministic manifest preserving member order, timestamps, compression type, and external attributes. Each uncompressed member is addressed by its SHA-256 under `<plain>/containers/obj/<aa>/<sha>.{jxl,xz,raw}`:
  - Embedded JPEGs (`≥512 B`) → reversible JXL (`--lossless_jpeg=1`, verified bit-exact via `djxl`).
  - Krita layer blobs (`layers/layer*`), embedded PNG previews, and XML (`≥64 B`) → `xz` preset 6 when `<97%` of raw size, else raw.
  - Across multi-revision Krita illustration saves, unchanged layers deduplicate instantly (**60–90% savings**), with **100% member-for-member bit-exact** reconstruction.
- **General Non-Media Compression (`non_media_codec="xz" | "raw"`):** Wraps arbitrary files in `xz` (LZMA2 preset 6) when it saves `≥5%`. Files over **8 MiB** run a fast **4 MiB prefix pre-check** (`xz_pays`) so already-compressed binaries, installers, or archives are bypassed immediately.
- **PDF & ISO Policies:** `unpack_pdf` (experimental raster image extraction) and `iso_unpack_depth` (`0` = raw/xz ISO, `1` = unpack ISO filesystem & route inner media, `2–3` = recursive nested archives) are configurable per profile.

---

## 6. Desktop GUI Reference, Profiles & Live Impact Estimator

Launched via `python3 scripts/nma_gui.py` (`nvc/nma/gui.py`, `nvc/nma/config.py`). Configuration lives in `~/.config/nma/config.json` (or `$NMA_CONFIG`), synced with `<plain>/imgarc.toml` when unlocked.

### 6.1 Built-In Compression Profiles (`PROFILES`)

Profiles act as curated starting points—users can mix any `.nml`/`.nmb`/`.nms`/`.nmp` knobs and export/import reusable Custom Profile JSON files.

| Profile ID | Label | Image Engine | Video Engine | Audio Engine | Est. Footprint & Notes |
|---|---|---|---|---|---|
| `hybrid_vault` | **Hybrid Vault (Recommended)** | `.nml` Lossless (`balanced`, `chain=1`, `effort=7`, `cross_folder=True`) | `.nmb` (`economy`, `step=27.25`, `All-Rounder`, Set 17 `SNN-Coeff`, `hints=True`, `delta+xref=True`) | `.nms v3` (art + loops + cross-track) | ~59% of AV1+Lossless AVIF; DroidFS NMA ready |
| `lossless_master` | **Lossless Master** | `.nml` Lossless (`balanced`, `chain=1`, `effort=7`) | Pass-through MP4 + SHA-256 & remux-twin dedup | `.nms v3` (100% bit-exact) | Zero generation loss on any file; instant video ingest & hardware mobile playback |
| `hifi_music` | **Hi-Fi Music Archive** | `.nml` Lossless (`balanced`) | `.nmb` (`economy`, Set 17) | `.nms v3` full stack (loops, stems, warps, art dedup) | Purpose-built for FLAC/OST libraries (~84% of source FLAC, bit-exact) |
| `portable_phone` | **Portable / Smallest** | `.nmb` Joint Lossy + `0.5× NRef v2 SR` (`orphans_hd`, `≥1200 px`) | `.nmb` (`economy`, `half_res_nref_sr`, `≥1080p`) + Set 17 | `.nms v3` full stack | ~6–20% of raw vault; triggers Edge-Device SR Warning for low-end CPUs |
| `custom` | **Custom Profile** | Any combination | Any combination | Any combination | Save/load JSON profiles without overwriting store paths |

### 6.2 Complete Configuration Reference (GUI Tabs 2–4)

#### Tab 2 — Images (`.nml` / `.nmb`) & Packages (`.nmp`)

| Setting (`config.json`) | Options / Range | Description & Trade-Off |
|---|---|---|
| `image_mode` | `lossless` / `unified_lossy` | `.nml` bit-exact delta JXL + reversible JPEG vs. `.nmb` joint lossy block+SNN+NRef codec |
| `img_preset` | `balanced` / `smallest` / `independent` / `custom` | Balanced (`chain=1, effort=7`, ~10.9 GB ref); Smallest (`chain=8, exhaustive, effort=9`, ~9.9 GB, ~6× slower); Independent (`chain=0`, ~13.5 GB, instant single-file decode) |
| `img_chain` | `0`, `1`, `4`, `8`, `unlimited` | Max delta reference hop depth |
| `img_cross_folder` | `bool` (default `True`) | Deduplicate visual variants across different folders |
| `img_dedup` | `bool` (default `True`) | Whole-file SHA-256 dedup (zero-byte `link` records) |
| `img_search` | `fast` / `normal` / `exhaustive` | Reference candidate search thoroughness |
| `img_effort` | `1..9` (default `7`) | JPEG XL compression effort |
| `img_min_gain` | `0..100%` (default `10%`) | Minimum relative byte savings required to create a delta reference |
| `img_png` / `img_jpeg` | `pixels`\|`keep` / `jxl`\|`keep` | Lossless PNG sample+skeleton vs verbatim; reversible JPEG-in-JXL (~20% smaller) vs verbatim |
| `img_keep_xz` | `bool` (default `True`) | Wrap raw byte objects in `xz` when saving ≥5% (4 MiB pre-check >8 MiB) |
| `img_downscale_sr` | `bool` (default `False`) | Store scoped HD images at 0.5× res and 2× upscale with `NRef v2` on decode (~3× smaller, lossy) |
| `img_sr_scope` / `img_sr_min_px` | `orphans_hd`\|`hd_only`\|`all`, `256..8192 px` (def `1200`) | Restricts 0.5× SR to orphaned HD images (no delta match — recommended), all HD, or all images |
| `img_dejpeg_decode` | `bool` (default `False`) | Run `NRef v2` 1× JPEG de-artifacting on decode (cleans old JPEG blocking; adds neural decode pass) |
| `non_media_codec` | `xz` / `raw` | LZMA2 vs verbatim SHA-256 deduped storage for non-media files |
| `unpack_kra` / `unpack_pdf` / `iso_unpack_depth` | `bool` / `bool` / `0..3` | Compound package unpacking policies (`.kra`/`.zip`/`.cbz`, experimental PDF rasters, ISO recursion depth) |

#### Tab 3 — Video (`.nmb`) & Shared Models

| Setting (`config.json`) | Options / Range | Description & Trade-Off |
|---|---|---|
| `video_mode` | `unified_blk` / `passthrough` | `.nmb` joint neural+block codec vs. raw MP4 pass-through + SHA-256 & remux-twin dedup |
| `video_auto_mode` | `bool` (default `True`) | Per-clip auto-routing: raw/lossless → lossless `.nmb`, high-bitrate MP4 → `.nmb`, already-tiny → pass-through |
| `video_quality` / `video_step` | `economy` (`27.25`) / `good` (`12.375`) / `custom` (`4.0..80.0`) | Economy (~37–42 dB PSNR, smallest) vs. Good (~41–45 dB PSNR, ~2.1× larger, ~1.5× slower) |
| `video_speed` | `evolved_turbo` (`All-Rounder`) / `evolved_ultra` (`Fast Learner`) / `fast1` (`Slow & Steady`) / `evolved_turbo_v2` / `fast0` / `exhaustive` | Per-level SNES-evolved fast-search priors vs. reference search |
| `video_threads` | `1..CPU cores` (default `12`) | Parallel isolated video workers (`BLKC_THREADS=1` per worker to avoid WPP/fork overhead) |
| `video_resolution` / `video_sr_min_h` | `native` / `half_res_nref_sr` / `720p_upscale_1080p`, `480..4320p` (def `1080p+`) | Native clarity vs. 0.5×/720p storage + neural upscale on decode |
| `video_wiener` | `bool` (default `False`) | Loop restoration Wiener filter (`+fmw`, ~−1.2% PSNR bitrate, ~neutral S2) |
| `video_delta_dedup` / `video_cross_file_refs` | `bool` / `bool` (default `True`) | Exact SHA-256 + remux-twin dedup and cross-file `LOAD_FILE` variant-pair references |
| `video_source_hints` | `bool` (default `True`) | Reuse source codec (H.264/HEVC/VP9/AV1) SKIP/partition hints to accelerate fast presets |
| `video_scene_cuts` / `video_periodic_keyframes` / `video_keyframe_sec` | `bool` (def `True`) / `bool` (def `False`) / `1..120 s` (def `10 s`) | Scene-cut keyframes are free; periodic keyframes improve seek latency at **+1–1.5% (10 s) / +2–3% (5 s)** extra bytes |
| `shared_model_enabled` / `shared_pnet_id` | `17` (`SNN-Coeff`) / `16` (`SNN-PNet`) / `14` (legacy MLP) / `0` (off) | Set 17 (`367.8 KB`, −7.1..−10.4%, recommended); Set 16 (`180.4 KB`, fastest mobile decode); Set 14 deprecated for mobile |
| `shared_model_id` / `per_folder_lora` | model ID or `auto` / `bool` (default `False`) | Shared `NRef v2` predictor ID and optional per-folder LoRA adapters (`cargo` sync class) |

#### Tab 4 — Audio (`.nms` v3) & Legacy Video Soundtrack Dedup

| Setting (`config.json`) | Default | Description |
|---|---|---|
| `nms_enabled` / `nms_v3_codec` | `True` / `True` | Bit-exact `.nms v3` C11 core (LPC-48 + SILK pitch + cross-ch + 2-stage NLMS + context rANS) |
| `nms_album_art_dedup` | `True` | Preserve & SHA-256 deduplicate FLAC `PICTURE` blocks and `VORBIS_COMMENT` tags identically |
| `nms_loop_dedup` | `True` | Intra-track exact/dithered long-range BGM loop detection (~45–55% extra savings on looped OSTs) |
| `nms_cross_track_dedup` | `True` | Exact decoded PCM master deduplication across compilations/albums (0 B audio, per-track tags/art preserved) |
| `nms_stem_remaster_dedup` | `True` | Cross-track aligned `FIR-9` delta for Vocal-over-Instrumental stems & remasters (73–82% of FLAC-8) |
| `nms_warp_remix_dedup` | `True` | Parametric fixed-point sinc warp for speed/pitch-warped variants & CD clock drift (~31–35% of FLAC-8) |
| `audio_enabled` / `audio_splice` / `audio_lowq_match` | `False` / `False` / `False` | Legacy video soundtrack dedup stage (desktop `nma mount` only; splicing & low-band matching enforce a mandatory listening preflight review gate and per-path exclusion list) |

### 6.3 Live Impact Estimator & Edge-Device Warnings

The persistent header bar (`estimate_config_impact()` in `config.py`) updates live on every widget change against calibrated reference measurements (an 88 GB mixed media vault of 35 GB raw images + 53 GB raw MP4s and a 16 GB FLAC OST library):
- **4 Live Metric Cards:** Estimated total size & `%` vs. AV1+AVIF, estimated desktop encode FPS & wall-clock time, estimated 720p C++ `libblkdec` decode FPS (desktop vs. mid-range Android), and `.nms` audio ratio & active format stack.
- **Automated Edge-Device Warnings (`ok` / `warn` / `error`):**
  - *0.5× + `NRef v2` SR (`EDGE_SR_WARNING`):* Flags heavy mobile CPU decode cost (<2.5 fps on budget phones vs. 3.3 ms on desktop GPU) and slight softening of tiny text/fine line art.
  - *1× JPEG De-Artifacting (`EDGE_DEJPEG_WARNING`):* Flags extra neural decode pass on low-end mobile devices.
  - *Legacy Set 14 MLP (`error`):* Warns against 3–10× slower dense float/Python MLP decode and directs users to Set 17 (`SNN-Coeff`).
  - *Low-End Mobile Decode Alert:* Triggers whenever projected mobile decode drops below `3.0 fps`.
  - *Legacy Audio Stage (`ANDROID_AUDIO_WARNING`):* Reminds users that `audio_enabled` is desktop-only and blocks DroidFS compatibility if turned on.
- **Preflight Modal (`PreflightDialog`):** Summarizes active sources, paths, format knobs, warnings, and any unconfirmed audio-review blockers before launching any write or dry-run (`-n`) job.

---

## 7. Cross-Platform Playback & Parity

All three readers share identical container formats, journal folding semantics, and SHA-256 verification:

| Platform | Implementation | Components Linked | Native Format Support |
|---|---|---|---|
| **Linux Desktop** | `nvc/nma/mount.py` (`nma mount`) | Python 3 + `mfusepy` + `libjxl` (`djxl`) + `libnms3.so` + `flac`/`ffmpeg` + `libblkc.so` | `.nml`, `.nmb` (`NVBV0001` + `LOAD_FILE`), `.nms` v2/v3, `.nmp`, legacy audio maps |
| **Portable Linux / SteamOS** | `nma_mount_lite.py` | **Zero pip deps** (`python3 -I` stdlib + vendored `mfusepy`) + `157 KB` multi-threaded (`pthread`) `nms3dec` (`-march=x86-64-v3 -mno-avx512f -fuse-ld=lld`, 0 `PT_GNU_PROPERTY`) + `flac -0` | `.nml`, `.nms` v2/v3 (incl. `SEG_REF_WARP` & album art dedup, `~0.68 s` / 5-min track), `.m3u` playlists |
| **Android (`DroidFS NMA`)** | `libnma_jni.so` (`nmacore` C++17/C11 + Kotlin `NmaArchive` / `NmaVideoBridge`) | Static `libblkdec.a` + `libFLAC.a` + `libjxl.a` + `liblzma.a` + `nms3_core.c` + `lodepng` + `zlib` over `gocryptfs` JNI | `.nml` (region-tiled `ARGB_8888` decode), `.nmb` (`remux_twin` packet-copy via `MediaMuxer`; `nvbv` via `libblkdec` → `MediaCodec` → ExoPlayer), `.nms` v2/v3 & `.m3u` native ExoPlayer playback |

- **Live Sync Reloading (`mount.py`):** Checks journal/map directory signatures every `5.0 s` so newly synced Syncthing files appear automatically without remounting.
- **Android Streaming & Memory Safety:** `NvbvReader` reads strictly through `nma::Io` (`open_ro` / `pread` / `close`) so multi-hundred-MB videos are never loaded whole into RAM; `NmaArchive` caches materialized outputs in app-private storage keyed by content hash.

---

## 8. Verification & Bit-Exactness Guarantees

Every engine in `NMA` enforces deterministic cross-platform parity and automated self-testing:

| Subsystem | Verification Contract | Measured Status |
|---|---|---|
| **`.nml` (`NVSI` v2)** | Header CRC-32 + filename/OID/rep match + payload SHA-256 + decode-and-compare gate (no off switch) | `verify --full` + `nma export` bit-exact across 24/24 real-vault images & multi-hop chains |
| **`.nmb` Set 17 `SNN-Coeff`** | C11 (`libblkc.so` / `libblkc_native.so`) == pure-Python `BLKC=0` bytes & decoded pixels; plain-Python `int64` replay; strict overflow bound `< 2^62`; ASan + UBSan | **PASS (23/23)** `t_snn_coeff.py` (`0` diffs across 700 tapped syms & all streams), **0 errors** under ASan+UBSan, `52/52` reserved-bit refusal tests |
| **`NRef v2 Omni` (2.60 MB)** | `IntNetV2.self_check()`: exact `int64 == float64 NumPy == float32 PyTorch` (`∑|W|·255 + |b| < 2^24`) | **PASS (0 pixel diffs)** across all 4 exported models |
| **`.nmb` Pure-C11 Hotpaths (`turbo_enc`)** | Direct Set 17 write (`picture.finish(..., pnet_id=17)`), `K=0..4` `blk_square_eval`, fused C11 `blkc_post_search.c` (`av1_search` 4.6×, `der_choose` 2.1×), and C11 `blkc_frame.c` wavefront driver (`blk_wavefront_search`) | **PASS (102/102 720p G16 frames 100.00% byte-for-byte identical)** — **`2.12×` faster** (`8.76 → 4.10 s/f`, `3.07 s/f` encode-only Economy), 0 warnings (GCC/native/ASan/Clang), 0 ASan+UBSan errors |
| **`.nmb` RX 7900 XTX HIP Kernels (`turbo_gpu`)** | Native ROCm/HIP `gfx1100` kernels (`blkgpu.hip`): `phase_planes` (`0.66 ms`, **77×**), `K=4` MV+BiPred (`8.49 ms`, **63×–253×**), `finish_post` (`19.4–24.6 ms`, **80×–120×**), full Inter-RD ceiling **`27.49 ms/f` (`36.4 fps`)** | **PASS (`max_abs_diff == 0` on all 7 kernels; 100% bit-identical SHA-256 end-to-end 17f G16 streams)**; `eqv2_gpu_fullpost` improves BD-rate **`−0.41%`** while running **`1.07×–1.10×`** faster than CPU |
| **`.nms` v3 (`NAA00003`)** | Zero float in C11 decoder (`nms3_core.c`, up to 8-thread `pthread` frame decode); mandatory encode-time decode roundtrip checking packed PCM SHA-256 + `STREAMINFO` MD5 + `PICTURE` byte count; 3-way parity (`Python` == `DroidFS C++ nmatool --gcf` == `SteamOS nma_mount_lite + nms3dec`) | **PASS (0 sample errors)** across 10/10 research tracks and 859/859 real-library tracks (`flac -t` + PCM SHA-256 + art verified live through encrypted `gocryptfs`; `~0.68 s` end-to-end 5-min load) |
| **`.nmp` (`.kra` / `.zip`)** | Per-member uncompressed SHA-256 verified on every `_get_member()` call | **PASS** 100% member-for-member bit-exact reconstruction on multi-revision `.kra` saves |
