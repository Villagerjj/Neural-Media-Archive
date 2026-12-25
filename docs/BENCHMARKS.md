# Public Standard Codec Benchmarks (`NMA` vs. `AV1` / `AVIF` / `FLAC` / `WavPack` / `Opus` / `zstd`)

This report presents a **100% reproducible, zero-sugar-coating 4-way benchmark** of **Neural Media Archive (`NMA`)** against best-in-class open-source standard codecs and deduplicating archival containers on **64 publicly licensed test files** (`230.83 MB` raw).

Every figure below is measured on real encoded bitstreams and verified on real decoded pixels/samples. All ratios are reported as **`% of reference` (lower is better; `100.0%` = identical size)**. Where standard codecs (`libaom-av1`, `AVIF`, or `Opus + zstd --long=31`) beat `NMA`, we state it plainly and explain why.

---

## Executive Summary

### Combined Unified Archive — 4-Way Comparison Matrix (All 64 Public Files)

| Unified Archive Mode | Quality Metric | Baseline A: Stock Archive (`.tar.gz -9`) | Baseline B: Deduped Std (`hardlink + tar \| zstd --long=31 -19`) | `NMA` Solo *(Codec Only, Dedup OFF)* | `NMA` Full *(Codec + Media-Aware Dedup)* | `NMA` Full **+ Set 17 Weights** (`367.8 KB`) | Split: Codec Gain / Dedup Gain *(vs. Base A)* |
|---|---|---:|---:|---:|---:|---:|---|
| **All-Lossless (Images + Audio, 56 files)** *(0 B neural weights)* | **Bit-Exact** | `91.51 MB` (`100.00%`) | `89.12 MB` (`97.38%`) | `84.00 MB` (**`91.79%`**) | `78.86 MB` (**`86.17%`**) | `78.86 MB` (**`86.17%`**) | **−8.21 pp** codec / **−5.62 pp** dedup |
| **All-Lossless (All 64 files incl. 136 MB FFV1 video)** *(0 B neural weights)* | **Bit-Exact** | `227.66 MB` (`100.00%`) | `203.05 MB` (`89.19%`) | `220.23 MB` (`96.74%`) | `200.01 MB` (**`87.86%`**) | `200.01 MB` (**`87.86%`**) | **−3.26 pp** codec / **−8.88 pp** dedup |
| **Hybrid Unified Archive — Economy (`s27.25`)** *(Lossless `.nml` + Lossy `.nmb` video + Lossless `.nms v3`)* | **Matched PSNR** | `93.97 MB` (`100.00%`) | `91.52 MB` (`97.39%`) | `86.93 MB` (**`92.50%`**) | `81.64 MB` (**`86.88%`**) | `82.01 MB` (**`87.28%`**) | **−7.50 pp** codec / **−5.62 pp** dedup |
| **Hybrid Unified Archive — Economy (`s27.25`)** | **Matched S2** | `93.85 MB` (`100.00%`) | `91.38 MB` (`97.36%`) | `86.93 MB` (**`92.62%`**) | `81.64 MB` (**`86.99%`**) | `82.01 MB` (**`87.39%`**) | **−7.38 pp** codec / **−5.63 pp** dedup |
| **Hybrid Unified Archive — Good (`s12.375`)** *(Lossless `.nml` + Lossy `.nmb` video + Lossless `.nms v3`)* | **Matched PSNR** | `99.15 MB` (`100.00%`) | `96.62 MB` (`97.45%`) | `93.08 MB` (**`93.89%`**) | `87.53 MB` (**`88.28%`**) | `87.90 MB` (**`88.66%`**) | **−6.11 pp** codec / **−5.61 pp** dedup |
| **Hybrid Unified Archive — Good (`s12.375`)** | **Matched S2** | `98.29 MB` (`100.00%`) | `95.72 MB` (`97.39%`) | `93.08 MB` (**`94.71%`**) | `87.53 MB` (**`89.05%`**) | `87.90 MB` (**`89.43%`**) | **−5.29 pp** codec / **−5.66 pp** dedup |
| **All-Lossy Unified Archive — Economy (`s27.25`)** *(Lossy `.nmb` img + Lossy `.nmb` video + Opus 160k)* | **Matched PSNR** | `15.37 MB` (`100.00%`) | **`14.01 MB` (`91.15%`)** | `15.85 MB` (`103.15%`) | `15.71 MB` (`102.22%`) | `16.09 MB` (`104.67%`) | **+3.15 pp** codec / **−0.93 pp** dedup |
| **All-Lossy Unified Archive — Economy (`s27.25`)** | **Matched S2** | `15.19 MB` (`100.00%`) | **`13.81 MB` (`90.92%`)** | `15.85 MB` (`104.37%`) | `15.71 MB` (`103.43%`) | `16.09 MB` (`105.91%`) | **+4.37 pp** codec / **−0.94 pp** dedup |
| **All-Lossy Unified Archive — Good (`s12.375`)** | **Matched PSNR** | `21.26 MB` (`100.00%`) | **`19.82 MB` (`93.25%`)** | `22.73 MB` (`106.94%`) | `22.32 MB` (`105.01%`) | `22.70 MB` (`106.78%`) | **+6.94 pp** codec / **−1.93 pp** dedup |
| **All-Lossy Unified Archive — Good (`s12.375`)** | **Matched S2** | `20.31 MB` (`100.00%`) | **`18.84 MB` (`92.74%`)** | `22.73 MB` (`111.92%`) | `22.32 MB` (`109.90%`) | `22.70 MB` (`111.75%`) | **+11.92 pp** codec / **−2.02 pp** dedup |

### Per-Modality Headline Scorecard (`% of Baseline A` — Lower Is Better)

| Modality / Suite | Metric | Baseline A (Stock) | Baseline B (`hardlink + zstd -19`) | `NMA` Solo *(Codec Only)* | `NMA` Full *(Codec + Dedup)* | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Lossless Images (34 PNGs)** | Bit-Exact | `100.00%` *(AVIF-LL `.tar.gz`)* | `99.94%` | **`69.33%`** | **`69.25%`** | **`.nml` crushes Lossless AVIF** (`74.1%` Kodak, `49.3%` Sintel) |
| **Lossless Audio (22 FLACs)** | Bit-Exact | `100.00%` *(FLAC -8 `.tar.gz`)* | `96.80%` | **`96.95%`** *(beats WavPack & FLAC-8 on 22/22!)* | **`90.06%`** *(89.66% of raw FLAC-8)* | **`.nms v3` wins decisively** — beats both `FLAC -8`, `WavPack -hhx4`, and `zstd --long=31` |
| **Lossy Images — Sintel CGI (10 PNGs)** | Matched PSNR / S2 *(def AVIF)* | `100.0% / 100.0%` | `98.7% / 98.7%` | **`77.0% / 79.0%`** *(Eco)* · **`90.4% / 93.8%`** *(Good)* | same *(all unique)* | **`.nmb` beats AVIF 10/10** at both PSNR & S2 on CGI animation |
| **Lossy Images — Kodak Photos (24 PNGs)** | Matched PSNR *(def / tune=psnr)* | `100.0% / 100.0%` | `98.7% / 98.7%` | **`86.8%` / `98.6%`** *(Eco)* · **`90.5%` / `99.9%`** *(Good)* | same *(all unique)* | **`.nmb` beats default AVIF @PSNR**, ties `tune=psnr` |
| **Lossy Images — Kodak Photos (24 PNGs)** | Matched **S2** *(default AVIF)* | `100.0%` | `98.7%` | `109.8%` *(Eco)* · `107.7%` *(Good)* | same *(all unique)* | **AVIF wins honestly** on natural photos at perceptual S2 |
| **Lossy Video — 6 Standalone Derf 720p** | Matched PSNR / S2 *(libaom-av1)* | `100.0% / 100.0%` | `99.9% / 99.9%` | `118.2% / 126.7%` *(Eco)* · `116.8% / 133.8%` *(Good)* | same *(no variants)* | **`libaom-av1` wins honestly** on standalone Derf 720p clips |
| **Lossy Video — `FourPeople_overlay` Variant** | Matched PSNR / S2 *(libaom-av1)* | `100.0% / 100.0%` | `99.9% / 99.9%` | `135.5% / 103.9%` *(Eco)* | **`29.6% / 22.5%`** *(Eco)* · **`46.9% / 35.7%`** *(Good)* | **`.nmb LOAD_FILE` crushes AV1 by 3.4×–4.4×** where `zstd` saves 0.08% |

### The Brutally Honest Takeaway

1. **Where `NMA` Wins Decisively:**
   - **Hybrid & All-Lossless Archival** (`86.2%–89.4%` of Stock `.tar.gz -9`, and `88.5%–91.8%` of Deduped `zstd --long=31 -19`, **even after paying the full `367.8 KB` Set 17 weight cost** on a small 230 MB corpus!).
   - **Lossless Images (`.nml`)**: **`69.25%`** of Lossless AVIF (`30.75%` smaller, 34/34 bit-exact, zero neural weights).
   - **Lossless Audio (`.nms v3`)**: Pure-C11 `nms3_core` beats **both** `FLAC -8` and `WavPack -hhx4` on **22 out of 22 tracks** standalone (`96.52%` of raw `FLAC -8`, decoding at `461–1,126×` real-time), and media-aware dedup (`SEG_LOOP_COPY` + `SEG_REF_WARP` `FIR-9` stems + `1.25×` fixed-point sinc warp + album art dedup) drives the full store to **`89.66%`** of raw `FLAC -8` (`90.06%` of `.tar.gz -9`, `93.04%` of `zstd --long=31 -19`).
   - **Cross-File Video Variants (`LOAD_FILE`) & CGI/Illustration Stills**: `FourPeople_overlay` compresses to **`29.6%` @PSNR / `22.5%` @S2** of `libaom-av1` at Economy (`17.7 KB` vs `59.8–78.7 KB`), and Sintel CGI frames beat default AVIF **10/10** at both PSNR and S2.
2. **Where Standard Codecs (`AV1` / `AVIF` / `Opus + zstd`) Win Honestly:**
   - **Standalone Natural 720p Video (`libaom-av1`)**: On the 6 standalone Xiph Derf 720p clips with zero cross-file dedup, careful 10-bit 4:4:4 `libaom-av1 cpu-used 3` beats `.nmb` across all 6 clips (`118.2%` byte-weighted @PSNR, `126.7%` @S2 at Economy; `116.8%` @PSNR, `133.8%` @S2 at Good).
   - **Natural Kodak Photographs at Perceptual SSIMULACRA 2 (`AVIF`)**: `.nmb`'s MSE-optimized RDO ties `avifenc -a tune=psnr` at PSNR (`98.6%` Economy / `99.9%` Good) and beats default AVIF at PSNR (`86.8%` / `90.5%`), but loses to default AVIF at SSIMULACRA 2 (`109.8%` Economy / `107.7%` Good).
   - **All-Lossy Archive on Low-Duplicate Natural Media**: When audio is converted to Opus 160 kbps (where `NMA` does not apply `.nms` loop/warp dedup, while Baseline B's `zstd --long=31 -19` deduplicates the raw repeated Opus packets in `loop2x.opus` for `-1.30 MB`!) and 87% of video bytes are un-deduplicated `park_joy` + `ducks_take_off`, Baseline B (`AV1 + AVIF + Opus + hardlink + zstd --long=31 -19`) wins cleanly (`90.9%–93.3%` vs `NMA Full`'s `102.2%–109.9%`).

---

## Corpus, Methodology & Reproducibility

### Public Benchmark Corpus (64 Files, `230,828,738 B` / `220.14 MiB`)

Every file is fetched from public upstream mirrors and verified by SHA-256 via `scripts/fetch_public_bench.py`:

| Suite | Files | Raw Size | Content & Purpose | License |
|---|---:|---:|---|---|
| `images/kodak` | 24 | `15.39 MB` | Kodak Lossless True Color Suite (`768×512` / `512×768` RGB PNGs) — natural photography | Public Domain / Kodak Benchmark |
| `images/sequence` | 10 | `3.12 MB` | Blender *Sintel* Trailer 720p CGI frames `850..859` (exact RGB24 PNGs) — CGI & `.nml` sequence test | CC-BY 3.0 (Blender Foundation) |
| `video/derf` | 6 | `106.35 MB` | Xiph Derf 720p lossless FFV1 slices (`33` frames = 2 `G16` GOPs each): `FourPeople`, `Johnny`, `ducks_take_off`, `old_town_cross`, `park_joy`, `sintel_trailer` | Xiph Derf / SVT / CC-BY 3.0 |
| `video/variants` | 2 | `29.88 MB` | `FourPeople_exactdup` (byte-identical copy) + `FourPeople_overlay` (deterministic lower-third box + top matte) | Derived from Xiph Derf `FourPeople` |
| `audio/sqam_hires/sqam` | 9 | `20.58 MB` | EBU Tech 3253 SQAM (`#27, 40, 44, 49, 50, 65, 66, 69, 70`, 44.1 kHz / 16-bit stereo FLAC) | EBU SQAM Test Material |
| `audio/sqam_hires/hires` | 2 | `41.69 MB` | *Open Goldberg Variations* Var. 4 (w/ 74.3 KB embedded cover art) + *Berlin Underground Violinist* 60s (96 kHz / 24-bit stereo FLAC) | CC0 1.0 / Public Domain Mark 1.0 |
| `audio/sqam_hires/stems` | 9 | `6.86 MB` | 3 MUSDB18-7-WAV songs (`accompaniment`, `mixture`, `vocals` × 3, 44.1 kHz / 16-bit FLAC) | CC-BY 4.0 (Zenodo 1256064) |
| `audio/sqam_hires/transforms` | 2 | `6.96 MB` | `sqam_69_pop_abba_loop2x` (2× seamless loop) + `sqam_69_pop_abba_speed125x_soxr` (`1.25×` soxr `precision=28` warp) | Derived from EBU SQAM #69 |
| **Total** | **64** | **`230.83 MB`** | **Full mixed image + video + hi-res/multi-stem audio archive** | **100% Public** |

### Exact Reproduction Commands & Tool Versions

```bash
# 1. Fetch & SHA-256 verify all 64 public benchmark files
python3 scripts/fetch_public_bench.py --out ./public_bench

# 2. Run the complete 4-way benchmark (resumable, <= 6 single-threaded workers)
python3 scripts/run_public_bench.py \
    --corpus ./public_bench \
    --out ./public_bench_results \
    --blk-root /path/to/nmb-blk-worktree \
    --workers 6
```

- **Reference Encoders / Tools:** `avifenc 1.4.2` (`libaom v3.15.3`, `dav1d 1.5.5`), `ffmpeg n9.1` (`libaom-av1`, `libopus`), `flac 1.5.0`, `wavpack 5.9.0`, `zstd 1.6.0`, `cjxl 0.13.0`.
- **Fair Color & Decode Paths:**
  - Lossy 10-bit AVIF (`avifenc -s 3 -d 10 -y 444`) is decoded via `avifdec -d 16` rounded in float64 to 8-bit RGB (preventing 8-bit truncation loss against AVIF). Both **default tune** (optimal for SSIMULACRA 2) and **`-a tune=psnr`** (optimal for PSNR) are swept across `q ∈ {20, 30, 40, 50, 60, 70, 80, 90}`.
  - Lossy 10-bit AV1 (`libaom-av1 -cpu-used 3 -g 33 -b:v 0`) converts RGB24 ↔ full-range BT.709 `yuv444p10le` in exact float64 arithmetic (avoiding FFmpeg's ~56 dB scaler ceiling) across `CRF ∈ {18, 24, 30, 36, 42, 48, 54}` on the exact same 33 frames (no framerate decimation).
  - Exact matched-PSNR and matched-S2 competitor sizes are obtained by per-file/per-clip log-linear interpolation on the real decoded RD curves, plus real container packing (`.tar.gz -9` and `hardlink + tar | zstd --long=31 -19`) on the nearest encoded streams to capture real container/block-dedup behavior.
- **Set 17 `SNN-Coeff` Shared Weights:** Exact compressed size on disk = **`376,634 B` (`367.8 KiB`)** (`uni_part_snn1.int.npz` 31,702 B + `uni_leaf_snn1.int.npz` 153,051 B + `uni_coef_snn1.int.npz` 191,881 B). Reported both excluded (amortized for large multi-GB archives) and **fully included** on this 230 MB test corpus.

---

## Suite 1: Lossless Images (34 PNGs: Kodak 24 + Sintel 10f)

All 34 images are verified **100% pixel-identical** on roundtrip for both `avifenc --lossless` and `.nml` (`nvc.imgarc`).

### 4-Way Suite Summary

| Suite | Files | Raw PNG | Baseline A: `avifenc --lossless` | Baseline B: `tar \| zstd --long=31 -19` | `NMA` Solo (`.nml`, `chain=0, dedup=no`) | `NMA` Full (`.nml`, `chain=1, cross_folder=yes, dedup=yes`) |
|---|---:|---:|---:|---:|---:|---:|
| **Kodak (Natural Photos)** | 24 | `15,394,305 B` | `13,686,053 B` (`100.00%`) | — | `10,142,396 B` (**`74.11%`**) | `10,142,396 B` (**`74.11%`**) |
| **Sintel Sequence (720p CGI)** | 10 | `3,122,623 B` | `3,409,927 B` (`100.00%`) | — | `1,681,838 B` (**`49.32%`**) | `1,681,838 B` (**`49.32%`**) |
| **All 34 Images (Objects Only)** | 34 | `18,516,928 B` | `17,095,980 B` (`100.00%`) | — | `11,824,234 B` (**`69.16%`**) | `11,815,976 B` (**`69.12%`**) |
| **All 34 Images (Full Archive On-Disk)** | 34 | `18,516,928 B` | `17,101,012 B` *(real `.tar.gz -9`)* | `17,091,492 B` (`99.94%`) | `11,856,953 B` (**`69.33%`**) | `11,841,967 B` (**`69.25%`**) |

> **Honest Observation on `images/sequence` (`sintel_f00..f09.png`):** `.nml Full` (`chain=1, min_gain=10%`) reported `refs = 0` delta chains on *Sintel* frames `850..859` (saving `14,986 B` only from PNG skeleton/metadata dedup). Why? Because *Sintel* frames 850..859 are a **moving-camera 3D action shot** (`MAD = 2.3–3.2` grey levels/frame); the only static `16×16` tiles (`22.2%`) are the solid black letterbox bars, which lossless JPEG XL already codes in near-zero bytes. `.nml`'s zero-motion tile-delta engine is designed for static-background artwork variations, comics, and layered edits—yet even with zero delta chaining, `.nml` still beats Lossless AVIF by **−50.7%** on Sintel (`49.3%`) and **−25.9%** on Kodak (`74.1%`), and beats the original PNGs by **−36.0%** overall!

---

## Suite 2: Lossy Images (34 PNGs: Kodak 24 + Sintel 10f)

Compares **`.nmb` (`P5s3cwp7+fm` + Set 17 `SNN-Coeff`, direct write)** against **`avifenc -s 3 -d 10 -y 444`** (both default tune and `-a tune=psnr`) at exact matched PSNR and exact matched SSIMULACRA 2 (`S2`). Because all 34 source PNGs are unique, `NMA` Solo and `NMA` Full produce the same per-image bytes here.

### Suite Summary — Economy (`step = 27.25`) & Good (`step = 12.375`)

| Suite & Tier | Files | `.nmb` Bytes | Mean PSNR | Mean S2 | `% of AVIF Default @PSNR` | `% of AVIF tune=psnr @PSNR` | `% of AVIF Default @S2` | Wins (`< 100%`) *(def-PSNR / tune-PSNR / def-S2)* |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Kodak 24 — Economy (`s27.25`)** | 24 | `617,144 B` | `33.85 dB` | `68.24` | **`86.83%`** | **`98.63%`** | `109.81%` *(AVIF wins)* | `24/24` · `14/24` · `5/24` |
| **Sintel 10f — Economy (`s27.25`)** | 10 | `27,346 B` | `44.63 dB` | `81.61` | **`77.04%`** | **`88.27%`** | **`78.98%`** | **`10/10` · `10/10` · `10/10`** |
| **All 34 — Economy (`s27.25`)** | 34 | `644,490 B` | `37.02 dB` | `72.17` | **`86.37%`** | **`98.14%`** | `108.02%` *(AVIF wins)* | `34/34` · `24/34` · `15/34` |
| **Kodak 24 — Good (`s12.375`)** | 24 | `1,307,123 B` | `38.24 dB` | `80.21` | **`90.54%`** | **`99.89%`** | `107.68%` *(AVIF wins)* | `24/24` · `12/24` · `1/24` |
| **Sintel 10f — Good (`s12.375`)** | 10 | `60,738 B` | `47.37 dB` | `86.94` | **`90.38%`** | `104.98%` | **`93.79%`** | `10/10` · `0/10` · **`10/10`** |
| **All 34 — Good (`s12.375`)** | 34 | `1,367,861 B` | `40.92 dB` | `82.19` | **`90.53%`** | `100.10%` | `106.98%` *(AVIF wins)* | `34/34` · `12/34` · `11/34` |

> **Why AVIF Beats `.nmb` on Kodak at SSIMULACRA 2:** `.nmb`'s encoder RDO minimizes weighted YCoCg-R squared error (PSNR-aligned) without psychovisual masking or variance-boost quantization. Consequently, `.nmb` beats default AVIF on **34/34 images** at matched PSNR and matches `avifenc -a tune=psnr` (`98.1%` Economy / `100.1%` Good), while **crushing** default AVIF on clean CGI animation (`sintel_f00..f09`: `77.0%–79.0%` at Economy, 10/10 wins at both PSNR & S2)—yet gives up **`+7.7%` to `+9.8%`** on natural Kodak photography when scored by perceptual SSIMULACRA 2.

<details>
<summary><strong>Full 34-Image Per-File Breakdown (Lossless .nml + Lossy .nmb Economy &amp; Good)</strong></summary>

| File | Raw PNG | AVIF-LL | `.nml` (`% AVIF-LL`) | `.nmb` Eco (`s27.25`) | Eco PSNR / S2 | Eco `% AVIF` *(defP / tpP / S2)* | `.nmb` Good (`s12.375`) | Good PSNR / S2 | Good `% AVIF` *(defP / tpP / S2)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kodim01.png` | `736,501` | `621,260` | `460,990` (`74.2%`) | `43,249` | `31.88` / `66.60` | `94.2%` / `102.5%` / `114.6%` | `87,159` | `37.32` / `80.03` | `94.8%` / `101.5%` / `109.5%` |
| `kodim02.png` | `617,995` | `554,600` | `411,120` (`74.1%`) | `13,943` | `33.91` / `67.91` | `83.4%` / `97.3%` / `101.2%` | `39,557` | `37.98` / `80.04` | `90.0%` / `101.2%` / `103.4%` |
| `kodim03.png` | `502,888` | `482,448` | `332,785` (`69.0%`) | `11,669` | `36.12` / `71.48` | `81.5%` / `92.2%` / `91.8%` | `26,459` | `40.09` / `81.21` | `88.3%` / `99.1%` / `107.1%` |
| `kodim04.png` | `637,432` | `551,351` | `415,758` (`75.4%`) | `16,682` | `33.97` / `67.37` | `92.2%` / `103.1%` / `112.3%` | `42,748` | `38.09` / `79.58` | `97.0%` / `106.7%` / `112.4%` |
| `kodim05.png` | `785,610` | `671,483` | `492,573` (`73.4%`) | `44,052` | `32.26` / `66.81` | `88.0%` / `94.5%` / `107.7%` | `84,610` | `37.26` / `79.97` | `91.0%` / `96.3%` / `105.3%` |
| `kodim06.png` | `618,959` | `566,030` | `427,729` (`75.6%`) | `31,458` | `33.01` / `68.17` | `87.2%` / `101.0%` / `114.1%` | `65,002` | `37.91` / `80.37` | `91.8%` / `100.3%` / `110.9%` |
| `kodim07.png` | `566,322` | `520,833` | `362,496` (`69.6%`) | `16,996` | `35.71` / `71.04` | `83.9%` / `93.9%` / `97.0%` | `33,454` | `39.81` / `81.51` | `88.9%` / `97.9%` / `100.5%` |
| `kodim08.png` | `788,470` | `688,401` | `507,281` (`73.7%`) | `43,120` | `32.06` / `66.43` | `87.6%` / `99.2%` / `117.5%` | `84,835` | `36.82` / `79.25` | `91.2%` / `99.2%` / `110.0%` |
| `kodim09.png` | `582,899` | `540,556` | `381,029` (`70.5%`) | `13,370` | `35.86` / `71.64` | `81.8%` / `95.9%` / `99.9%` | `27,278` | `39.23` / `81.03` | `81.1%` / `98.2%` / `99.8%` |
| `kodim10.png` | `593,463` | `540,527` | `391,005` (`72.3%`) | `13,908` | `35.41` / `70.24` | `79.3%` / `92.8%` / `95.7%` | `29,848` | `38.94` / `80.15` | `83.2%` / `97.4%` / `101.8%` |
| `kodim11.png` | `621,023` | `570,275` | `415,947` (`72.9%`) | `25,382` | `33.32` / `66.56` | `83.4%` / `100.3%` / `109.3%` | `56,567` | `38.02` / `79.71` | `90.6%` / `101.0%` / `104.2%` |
| `kodim12.png` | `531,024` | `505,877` | `359,366` (`71.0%`) | `12,591` | `35.19` / `70.07` | `85.6%` / `100.1%` / `100.2%` | `31,912` | `39.10` / `80.72` | `91.7%` / `102.8%` / `108.0%` |
| `kodim13.png` | `822,712` | `713,427` | `551,804` (`77.3%`) | `65,597` | `30.83` / `65.64` | `90.3%` / `100.8%` / `120.5%` | `123,805` | `36.38` / `80.44` | `94.1%` / `100.0%` / `108.6%` |
| `kodim14.png` | `692,201` | `612,644` | `457,345` (`74.7%`) | `35,812` | `32.36` / `65.75` | `88.8%` / `98.8%` / `113.2%` | `77,012` | `37.25` / `78.99` | `92.9%` / `100.1%` / `112.4%` |
| `kodim15.png` | `612,582` | `528,842` | `388,892` (`73.5%`) | `15,415` | `34.48` / `67.93` | `85.1%` / `100.0%` / `105.3%` | `38,197` | `38.56` / `79.71` | `92.6%` / `104.0%` / `109.1%` |
| `kodim16.png` | `534,247` | `518,696` | `375,200` (`72.3%`) | `19,355` | `34.30` / `68.00` | `90.3%` / `103.2%` / `110.6%` | `44,169` | `38.83` / `80.25` | `93.6%` / `102.7%` / `110.2%` |
| `kodim17.png` | `602,078` | `533,748` | `385,263` (`72.2%`) | `17,681` | `34.84` / `68.92` | `80.5%` / `93.9%` / `102.4%` | `38,730` | `38.79` / `79.83` | `86.4%` / `96.8%` / `105.0%` |
| `kodim18.png` | `780,947` | `660,176` | `515,749` (`78.1%`) | `37,495` | `32.32` / `65.75` | `86.1%` / `99.1%` / `115.5%` | `77,168` | `36.89` / `78.25` | `88.5%` / `99.2%` / `111.2%` |
| `kodim19.png` | `671,476` | `581,712` | `441,158` (`75.8%`) | `22,071` | `33.62` / `67.29` | `85.1%` / `100.4%` / `105.8%` | `50,561` | `38.02` / `80.01` | `89.7%` / `100.8%` / `106.1%` |
| `kodim20.png` | `492,462` | `411,962` | `337,034` (`81.8%`) | `14,495` | `35.28` / `69.42` | `82.4%` / `94.5%` / `100.4%` | `32,777` | `39.38` / `81.97` | `88.4%` / `97.6%` / `102.6%` |
| `kodim21.png` | `637,051` | `586,212` | `441,649` (`75.3%`) | `28,585` | `33.54` / `69.39` | `85.9%` / `98.8%` / `110.9%` | `56,662` | `38.05` / `80.55` | `86.5%` / `98.8%` / `108.1%` |
| `kodim22.png` | `701,970` | `610,608` | `473,481` (`77.5%`) | `25,919` | `32.91` / `66.21` | `89.8%` / `100.8%` / `112.5%` | `59,926` | `37.43` / `79.78` | `92.3%` / `100.7%` / `107.0%` |
| `kodim23.png` | `557,596` | `511,504` | `375,024` (`73.3%`) | `11,192` | `36.53` / `71.90` | `81.2%` / `95.7%` / `94.6%` | `24,464` | `39.91` / `81.66` | `87.0%` / `101.0%` / `100.1%` |
| `kodim24.png` | `706,397` | `602,881` | `441,718` (`73.3%`) | `37,107` | `32.67` / `67.26` | `85.1%` / `96.8%` / `113.7%` | `74,223` | `37.65` / `80.10` | `86.7%` / `97.7%` / `110.6%` |
| `sintel_f00.png` | `332,234` | `354,070` | `170,588` (`48.2%`) | `3,459` | `44.13` / `80.45` | `79.2%` / `89.3%` / `81.6%` | `7,530` | `46.84` / `86.22` | `93.2%` / `105.5%` / `94.1%` |
| `sintel_f01.png` | `328,264` | `349,854` | `167,913` (`48.0%`) | `3,200` | `44.12` / `80.72` | `78.8%` / `87.9%` / `77.9%` | `7,132` | `47.06` / `86.64` | `90.7%` / `103.7%` / `90.2%` |
| `sintel_f02.png` | `324,514` | `347,287` | `165,618` (`47.7%`) | `3,044` | `44.38` / `81.03` | `77.0%` / `87.8%` / `78.8%` | `6,762` | `47.14` / `86.84` | `92.3%` / `105.5%` / `90.6%` |
| `sintel_f03.png` | `318,525` | `341,389` | `160,468` (`47.0%`) | `2,937` | `44.35` / `81.13` | `79.0%` / `90.4%` / `80.0%` | `6,500` | `47.23` / `86.72` | `92.5%` / `105.3%` / `94.2%` |
| `sintel_f04.png` | `316,576` | `342,710` | `166,231` (`48.5%`) | `2,786` | `44.45` / `81.16` | `74.5%` / `88.5%` / `78.6%` | `6,294` | `47.34` / `86.81` | `90.7%` / `104.0%` / `94.9%` |
| `sintel_f05.png` | `313,696` | `343,173` | `166,142` (`48.4%`) | `2,674` | `44.61` / `81.71` | `77.1%` / `89.3%` / `77.7%` | `5,857` | `47.33` / `87.04` | `88.4%` / `102.8%` / `91.1%` |
| `sintel_f06.png` | `306,269` | `338,267` | `171,539` (`50.7%`) | `2,484` | `44.71` / `81.77` | `75.8%` / `88.2%` / `77.9%` | `5,636` | `47.53` / `87.09` | `87.5%` / `104.3%` / `94.1%` |
| `sintel_f07.png` | `304,176` | `338,961` | `176,717` (`52.1%`) | `2,388` | `44.92` / `82.40` | `77.4%` / `89.1%` / `77.7%` | `5,367` | `47.66` / `87.23` | `88.3%` / `105.7%` / `96.6%` |
| `sintel_f08.png` | `291,588` | `328,979` | `169,047` (`51.4%`) | `2,241` | `45.20` / `82.50` | `76.1%` / `85.5%` / `81.7%` | `4,927` | `47.73` / `87.33` | `88.8%` / `105.6%` / `97.1%` |
| `sintel_f09.png` | `286,781` | `325,237` | `167,575` (`51.5%`) | `2,133` | `45.41` / `83.20` | `74.0%` / `85.7%` / `77.6%` | `4,733` | `47.84` / `87.49` | `89.8%` / `108.3%` / `98.3%` |

</details>

---

## Suite 3: Lossy Video (8 × 33f 720p: 6 Xiph Derf + 2 Variants)

Compares **`.nmb` (`M2s3vk0x2wtp7+fm`, `G16q2ETK4DV`, Set 17 `SNN-Coeff`, `evolved_quality_v2` [All-Rounder] prior, `NVBV0001` container)** against **careful `libaom-av1` (`cpu-used 3`, 10-bit 4:4:4 full-range BT.709, `-g 33`, CRF `18..54`)** across all 33 frames per clip.

### 4-Way Video Totals (Byte-Weighted)

| Subset & Tier | Baseline A: `libaom-av1` (`100.0%`) *(PSNR / S2)* | Baseline B: Deduped `libaom-av1` (`hardlink + zstd -19`) | `NMA` Solo *(Zero Dedup)* | `NMA` Full *(SHA-256 + `LOAD_FILE`)* |
|---|---|---|---|---|
| **6 Standalone Derf Clips — Economy (`s27.25`)** | `2.34 MB` / `2.18 MB` | `2.34 MB` (`99.9%`) / `2.18 MB` (`99.9%`) | `2.76 MB` (`118.2%` @PSNR · `126.7%` @S2) | `2.76 MB` *(no variants in Derf6)* |
| **All 8 Clips (Derf6 + 2 Variants) — Economy (`s27.25`)** | `2.46 MB` / `2.34 MB` | `2.40 MB` (`97.6%` @PSNR · `96.6%` @S2) | `2.92 MB` (`119.0%` @PSNR · `125.1%` @S2) | `2.78 MB` (`113.2%` @PSNR · `118.9%` @S2) |
| **6 Standalone Derf Clips — Good (`s12.375`)** | `7.37 MB` / `6.43 MB` | `7.37 MB` (`100.0%`) / `6.43 MB` (`100.0%`) | `8.60 MB` (`116.8%` @PSNR · `133.8%` @S2) | `8.60 MB` *(no variants in Derf6)* |
| **All 8 Clips (Derf6 + 2 Variants) — Good (`s12.375`)** | `7.63 MB` / `6.77 MB` | `7.50 MB` (`98.3%` @PSNR · `97.5%` @S2) | `9.08 MB` (`119.0%` @PSNR · `134.1%` @S2) | `8.67 MB` (`113.5%` @PSNR · `127.8%` @S2) |

### Complete Per-Clip Breakdown — Economy (`step = 27.25`)

| Clip (`1280×720`, 33f) | `.nmb` Solo (`NVBV`) | Mean PSNR / S2 | `libaom-av1` @PSNR | Solo `% AV1` @PSNR | `libaom-av1` @S2 | Solo `% AV1` @S2 | `.nmb` Full (`NVBV`) | Full `% AV1` *(PSNR / S2)* | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `FourPeople_720p60_33f` | `80,591 B` | `37.22` / `75.42` | `59,177 B` | `136.2%` | `78,171 B` | `103.1%` | `80,591 B` | `136.2%` / `103.1%` | standalone |
| `Johnny_720p60_33f` | `58,140 B` | `38.00` / `76.01` | `34,493 B` | `168.6%` | `42,627 B` | `136.4%` | `58,140 B` | `168.6%` / `136.4%` | standalone |
| `ducks_take_off_720p50_33f` | `1,085,374 B` | `30.76` / `66.88` | `945,989 B` | `114.7%` | `894,228 B` | `121.4%` | `1,085,374 B` | `114.7%` / `121.4%` | standalone |
| `old_town_cross_720p50_33f` | `172,353 B` | `32.93` / `69.85` | `99,690 B` | `172.9%` | `109,771 B` | `157.0%` | `172,353 B` | `172.9%` / `157.0%` | standalone |
| `park_joy_720p50_33f` | `1,330,506 B` | `31.39` / `66.51` | `1,175,336 B` | `113.2%` | `1,032,298 B` | `128.9%` | `1,330,506 B` | `113.2%` / `128.9%` | standalone |
| `sintel_trailer_720p24_33f` | `34,276 B` | `45.53` / `82.83` | `22,348 B` | `153.4%` | `22,437 B` | `152.8%` | `34,276 B` | `153.4%` / `152.8%` | standalone |
| `FourPeople_exactdup` | `80,591 B` | `37.22` / `75.42` | `59,177 B` | `136.2%` | `78,171 B` | `103.1%` | **`0 B`** | **`0.0%` / `0.0%`** | `sha256_exact` |
| `FourPeople_overlay` | `80,530 B` | `37.27` / `75.39` *(Full: `37.30`/`75.56`)* | `59,419 B` *(Full: `59,824 B`)* | `135.5%` | `77,512 B` *(Full: `78,686 B`)* | `103.9%` | **`17,704 B`** | **`29.6%` / `22.5%`** | **`LOAD_FILE`** |
| **Total (All 8, Byte-Weighted)** | **`2,922,361 B`** | **`36.29` / `73.54`** | **`2,455,628 B`** | **`119.0%`** | **`2,335,214 B`** | **`125.1%`** | **`2,778,944 B`** | **`113.2%` / `118.9%`** | — |

### Complete Per-Clip Breakdown — Good (`step = 12.375`)

| Clip (`1280×720`, 33f) | `.nmb` Solo (`NVBV`) | Mean PSNR / S2 | `libaom-av1` @PSNR | Solo `% AV1` @PSNR | `libaom-av1` @S2 | Solo `% AV1` @S2 | `.nmb` Full (`NVBV`) | Full `% AV1` *(PSNR / S2)* | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `FourPeople_720p60_33f` | `238,305 B` | `39.66` / `81.30` | `130,939 B` | `182.0%` | `171,388 B` | `139.0%` | `238,305 B` | `182.0%` / `139.0%` | standalone |
| `Johnny_720p60_33f` | `230,632 B` | `40.01` / `81.38` | `97,773 B` | `235.9%` | `110,690 B` | `208.4%` | `230,632 B` | `235.9%` / `208.4%` | standalone |
| `ducks_take_off_720p50_33f` | `3,670,059 B` | `34.24` / `77.53` | `3,414,289 B` | `107.5%` | `2,851,187 B` | `128.7%` | `3,670,059 B` | `107.5%` / `128.7%` | standalone |
| `old_town_cross_720p50_33f` | `854,989 B` | `35.03` / `76.39` | `304,119 B` | `281.1%` | `304,936 B` | `280.4%` | `854,989 B` | `281.1%` / `280.4%` | standalone |
| `park_joy_720p50_33f` | `3,534,766 B` | `35.70` / `78.54` | `3,374,302 B` | `104.8%` | `2,943,158 B` | `120.1%` | `3,534,766 B` | `104.8%` / `120.1%` | standalone |
| `sintel_trailer_720p24_33f` | `76,017 B` | `47.75` / `87.35` | `47,262 B` | `160.8%` | `50,370 B` | `150.9%` | `76,017 B` | `160.8%` / `150.9%` | standalone |
| `FourPeople_exactdup` | `238,305 B` | `39.66` / `81.30` | `130,939 B` | `182.0%` | `171,388 B` | `139.0%` | **`0 B`** | **`0.0%` / `0.0%`** | `sha256_exact` |
| `FourPeople_overlay` | `236,337 B` | `39.73` / `81.32` *(Full: `39.84`/`81.60`)* | `130,119 B` *(Full: `136,005 B`)* | `181.6%` | `169,190 B` *(Full: `178,771 B`)* | `139.7%` | **`63,745 B`** | **`46.9%` / `35.7%`** | **`LOAD_FILE`** |
| **Total (All 8, Byte-Weighted)** | **`9,079,410 B`** | **`38.97` / `80.64`** | **`7,629,741 B`** | **`119.0%`** | **`6,772,307 B`** | **`134.1%`** | **`8,668,513 B`** | **`113.5%` / `127.8%`** | — |

> **Honest Technical Diagnosis of Standalone Video vs. `libaom-av1`:**
> 1. **Why `libaom-av1` wins standalone Derf6:** `libaom-av1 cpu-used 3` deploys a temporal Alt-Ref noise filter (`enable-arf-filter`), `128×128` superblocks, `64×64` transforms, global motion estimation (which specifically shines on slow pans like `old_town_cross`), and 25-frame lookahead rate control. `.nmb` caps superblocks at `32×32`, uses `8×8`/`16×16` transforms without global motion or Alt-Ref pre-filtering, and uses `evolved_quality_v2` fast search + Set 17 `SNN-Coeff`. Notice on high-entropy clips (`park_joy`, `ducks_take_off`), `.nmb` stays close (`104.8%–114.7%` @PSNR), whereas on static/panning scenes (`old_town_cross`, `Johnny`) AV1's Alt-Ref filter + global motion open a large single-clip lead (`169%–281%`).
> 2. **Where `.nmb` shines (`LOAD_FILE` Cross-File Delta):** On `FourPeople_overlay` (a clean edited variant with a lower-third bar and top matte), `.nmb` `LOAD_FILE` codes only the changed pixels directly from the decoded `FourPeople` `.nmb` frames—dropping `FourPeople_overlay` by **−78.0%** (Economy: `80,530 → 17,704 B`, **`29.6%` of AV1 @PSNR** and **`22.5%` of AV1 @S2**!) and **−73.0%** (Good: `236,337 → 63,745 B`, **`46.9%` @PSNR / `35.7%` @S2**). By contrast, Baseline B (`zstd --long=31 -19`) achieves only **`0.08%`** compression across the compressed AV1 IVF streams. In real media libraries with many edited/remuxed/watermarked video variants, `LOAD_FILE` turns video into an archive-level win; in a pure zero-variant natural-video collection, `libaom-av1` remains smaller and faster.

---

## Suite 4: Lossless & Lossy Audio (22 FLACs)

All 22 tracks are verified **100% PCM bit-exact (0 sample errors)** across `FLAC -8`, `WavPack -hhx4`, `.nms v3` Solo, and `.nms v3` Full (`AudioNmsStore` full rebuild with exact tags & embedded cover art).

### 4-Way Lossless Audio Summary (Plus `WavPack -hhx4` & `Opus 160k` Reference)

| Audio Suite | Tracks | Baseline A: `FLAC -8` *(stripped)* | `WavPack -hhx4` *(% stripped FLAC-8)* | Baseline B: `FLAC -8` + `zstd --long=31 -19` | `NMA` Solo: `.nms v3` *(Pure C11, No Dedup)* | `NMA` Full: `.nms v3` *(Loops + Stems + Warp + Art)* | `Opus 160k` *(Lossy Ref)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EBU SQAM (44.1k/16b)** | 9 | `20,366,484 B` *(`20,290,317`)* | `19,935,920 B` (`98.25%`) | — | `19,045,675 B` (**`93.51%`**) | `17,717,027 B` (**`87.32%`**)* | `6,244,920 B` |
| **Hi-Res Masters (96k/24b)** | 2 | `40,773,473 B` *(`40,682,198`)* | `40,614,532 B` (`99.83%`) | — | `40,493,752 B` (**`99.31%`**) | `40,419,130 B` (**`99.35%`**)† | `2,898,370 B` |
| **MUSDB18 Stems (3 songs × 3)** | 9 | `6,825,535 B` *(`6,750,952`)* | `6,558,452 B` (`97.15%`) | — | `6,155,379 B` (**`90.18%`**) | `5,906,247 B` (**`87.49%`**) | `1,323,182 B` |
| **Transforms (`loop2x` + `1.25×` warp)** | 2 | `6,781,988 B` *(`6,764,836`)* | `6,632,816 B` (`98.05%`) | — | `6,452,750 B` (**`95.15%`**) | `2,897,347 B` (**`42.83%`**) | `1,820,880 B` |
| **All 22 Tracks (Raw Files / Objects)** | 22 | `74,747,480 B` (`100.00%`) | `73,741,720 B` (`99.00%`)* | — | `72,147,556 B` (**`96.52%`**) | `66,939,751 B` (**`89.87%`**)* | `12,287,352 B` |
| **All 22 Tracks (Full Archive On-Disk)** | 22 | `74,414,052 B` *(real `.tar.gz -9`)* | — | `72,029,330 B` (`96.80%`) | `72,147,556 B` (**`96.95%`**) | **`67,015,972 B` (`90.06%`)**‡ | `12,263,736 B` *(Base B: `10,967,182 B`)* |

*\*Percentages marked with `*` compare audio payload bytes against stripped `FLAC -8` (`74,488,303 B`); `†` excludes `goldberg`'s `74,275 B` cover art, which `AudioNmsStore` deduplicates and xz-compresses to `59,152 B` in `audio/art/`; `‡` full on-disk `AudioNmsStore` = `66,939,751 B` objects + `59,152 B` art + `17,069 B` JSON maps = `67,015,972 B` (**`89.66%`** of raw `FLAC -8`, **`90.06%`** of `.tar.gz -9`, and **`93.04%`** of `zstd --long=31 -19`!).*

### Complete 22-Track Breakdown

| Track | Format | `FLAC -8` | `WavPack -hhx4` *(% str)* | `.nms v3` Solo *(% FLAC-8)* | `.nms v3` Full Obj *(% FLAC-8)* | Full Mode | 1-Core Decode |
|---|---|---:|---:|---:|---:|---|---:|
| `berlin_violin_96k24b_60s.flac` | 96k/24b | `21,686,210 B` | `21,614,954 B` (`99.71%`) | **`21,569,080 B` (`99.46%`)** | **`21,569,030 B` (`99.46%`)** | `nms3` | `460.9× RT` |
| `goldberg_var04_96k24b.flac` *(+74 KB art)* | 96k/24b | `19,087,263 B` | `18,999,578 B` (`99.97%`) | **`18,924,672 B` (`99.15%`)** | **`18,850,100 B` (`98.76%`)**† | `nms3` + art-xz | `510.7× RT` |
| `sqam_27_castanets.flac` *(8.28s verbatim repeat!)* | 44.1k/16b | `1,218,808 B` | `1,240,468 B` (`102.49%`) | `1,200,329 B` (`98.48%`) | **`598,329 B` (`49.09%`)** | `nms3` + `SEG_LOOP_COPY` | `733.1× RT` |
| `sqam_40_harpsichord.flac` | 44.1k/16b | `3,183,742 B` | `3,133,866 B` (`98.70%`) | `2,958,391 B` (`92.92%`) | **`2,958,100 B` (`92.91%`)** | `nms3` | `649.3× RT` |
| `sqam_44_soprano.flac` *(12.71s verbatim repeat!)* | 44.1k/16b | `1,623,327 B` | `1,572,012 B` (`97.34%`) | `1,450,772 B` (`89.37%`) | **`726,037 B` (`44.73%`)** | `nms3` + `SEG_LOOP_COPY` | `571.4× RT` |
| `sqam_49_female_speech.flac` | 44.1k/16b | `1,143,205 B` | `1,098,888 B` (`96.84%`) | `1,036,231 B` (`90.64%`) | **`1,035,957 B` (`90.62%`)** | `nms3` | `589.7× RT` |
| `sqam_50_male_speech.flac` | 44.1k/16b | `1,137,167 B` | `1,057,306 B` (`93.67%`) | `978,684 B` (`86.06%`) | **`978,412 B` (`86.04%`)** | `nms3` | `579.4× RT` |
| `sqam_65_orchestra.flac` | 44.1k/16b | `7,175,641 B` | `7,093,946 B` (`98.98%`) | `6,770,913 B` (`94.36%`) | **`6,770,638 B` (`94.36%`)** | `nms3` | `1,026.7× RT` |
| `sqam_66_wind_ensemble.flac` | 44.1k/16b | `1,205,070 B` | `1,173,794 B` (`98.09%`) | `1,159,767 B` (`96.24%`) | **`1,159,488 B` (`96.22%`)** | `nms3` | `491.2× RT` |
| `sqam_69_pop_abba.flac` | 44.1k/16b | `2,363,749 B` | `2,305,380 B` (`97.88%`) | `2,245,541 B` (`95.00%`) | **`2,245,284 B` (`94.99%`)** | `nms3` | `941.0× RT` |
| `sqam_70_rock_rabbitt.flac` | 44.1k/16b | `1,315,775 B` | `1,260,260 B` (`96.40%`) | `1,245,047 B` (`94.62%`) | **`1,244,782 B` (`94.60%`)** | `nms3` | `1,126.1× RT` |
| `al_james_..._accompaniment.flac` | 44.1k/16b | `789,256 B` | `752,120 B` (`96.31%`) | `716,594 B` (`90.79%`) | `716,544 B` (`90.79%`) | `nms3` | `614.1× RT` |
| `al_james_..._mixture.flac` *(← accomp)* | 44.1k/16b | `819,218 B` | `779,594 B` (`96.14%`) | `729,285 B` (`89.02%`) | **`657,584 B` (`80.27%`)** | `nms3_ref` (`FIR-9`) | `547.4× RT` |
| `al_james_..._vocals.flac` | 44.1k/16b | `628,422 B` | `606,710 B` (`97.84%`) | `583,928 B` (`92.92%`) | `583,878 B` (`92.91%`) | `nms3` | `625.6× RT` |
| `am_contra_..._accompaniment.flac` | 44.1k/16b | `854,691 B` | `823,610 B` (`97.31%`) | `762,132 B` (`89.17%`) | `762,082 B` (`89.16%`) | `nms3` | `542.2× RT` |
| `am_contra_..._mixture.flac` *(← accomp)* | 44.1k/16b | `872,074 B` | `837,870 B` (`97.00%`) | `766,601 B` (`87.91%`) | **`672,814 B` (`77.15%`)** | `nms3_ref` (`FIR-9`) | `652.8× RT` |
| `am_contra_..._vocals.flac` | 44.1k/16b | `650,224 B` | `625,838 B` (`97.49%`) | `591,762 B` (`91.01%`) | `591,712 B` (`91.00%`) | `nms3` | `681.0× RT` |
| `angels_..._accompaniment.flac` | 44.1k/16b | `785,205 B` | `757,040 B` (`97.44%`) | `717,234 B` (`91.34%`) | `717,184 B` (`91.34%`) | `nms3` | `480.3× RT` |
| `angels_..._mixture.flac` *(← accomp)* | 44.1k/16b | `806,163 B` | `772,610 B` (`96.83%`) | `723,523 B` (`89.75%`) | **`640,179 B` (`79.41%`)** | `nms3_ref` (`FIR-9`) | `529.5× RT` |
| `angels_..._vocals.flac` | 44.1k/16b | `620,282 B` | `603,060 B` (`98.54%`) | `564,320 B` (`90.98%`) | `564,270 B` (`90.97%`) | `nms3` | `519.3× RT` |
| `sqam_69_pop_abba_loop2x.flac` | 44.1k/16b | `4,720,340 B` | `4,610,702 B` (`97.86%`) | `4,496,804 B` (`95.26%`) | **`2,245,297 B` (`47.57%`)** | `nms3` + `SEG_LOOP_COPY` | `1,108.0× RT` |
| `sqam_69_pop_abba_speed125x_soxr.flac` | 44.1k/16b | `2,061,648 B` | `2,022,114 B` (`98.49%`) | `1,955,946 B` (`94.87%`) | **`652,050 B` (`31.63%`)** | `nms3_ref` (`1.25×` sinc) | `1,061.3× RT` |

- **Bonus Real-World Discovery:** Official EBU SQAM #27 (*Castanets*) and #44 (*Soprano*) contain exact verbatim repeated passages (`8.28 s` and `12.71 s`) inside the original EBU master files; `.nms v3` automatically detected both via `SEG_LOOP_COPY` (`49.09%` and `44.73%` of `FLAC -8`, verified 0 sample errors).
- **Why `.nms v3` Still Beats `zstd --long=31 -19`:** Baseline B (`tar | zstd --long=31 -19`) actually shrinks the 22 `FLAC -8` files by `3.20%` (`74.41 MB → 72.03 MB`) by matching repeated FLAC blocks in `loop2x`, `sqam_27`, and `sqam_44`. Yet `.nms v3 Full` still beats Baseline B by **`−6.96%` (`−5.01 MB`)** because a generic byte-level LZ window cannot beat `nms3_core`'s pure-codec LPC-48 + SILK LTP + 2-stage NLMS + rANS predictor (`22/22` wins standalone!), nor can it compute fixed-point `FIR-9` vocal-over-instrumental stem subtraction (`77.15%–80.27%`) or `1.25×` fixed-point 16-tap sinc warping (`31.63%`).

---

## Combined Archive Decomposition: Pure Codec Gain vs. Dedup Gain

Separating Baseline A (`tar | gzip -9`), Baseline B (`hardlink + tar | zstd --long=31 -19`), `NMA` Solo, and `NMA` Full reveals **exactly** where every megabyte of savings comes from on this 64-file public corpus:

| Archive Mode | Baseline A (`100.00%`) | Baseline B (`zstd --long=31`) | `NMA` Solo *(Pure Codec)* | `NMA` Full *(+ Media Dedup)* | Pure Codec Delta *(Solo − Base A)* | Media Dedup Delta *(Full − Solo)* | Advantage Over Fair Dedup Control *(Full − Base B)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-Lossless (56 Img+Aud)** | `91,514,980 B` | `89,120,397 B` (`97.38%`) | `84,004,509 B` (`91.79%`) | **`78,857,939 B` (`86.17%`)** | **`−7.51 MB` (`−8.21 pp`)** | **`−5.15 MB` (`−5.62 pp`)** | **`−10.26 MB` (`−11.51%`)** |
| **All-Lossless (64f incl. FFV1)** | `227,657,260 B` | `203,054,033 B` (`89.19%`) | `220,233,005 B` (`96.74%`) | **`200,011,971 B` (`87.86%`)** | **`−7.42 MB` (`−3.26 pp`)** | **`−20.22 MB` (`−8.88 pp`)** | **`−3.04 MB` (`−1.50%`)** |
| **Hybrid Economy (@PSNR)** | `93,970,189 B` | `91,515,364 B` (`97.39%`) | `86,926,870 B` (`92.50%`) | **`81,636,883 B` (`86.88%`)** *(+SNN: `87.28%`)* | **`−7.04 MB` (`−7.50 pp`)** | **`−5.29 MB` (`−5.62 pp`)** | **`−9.88 MB` (`−10.79%`)** *(+SNN: `−10.38%`)* |
| **Hybrid Economy (@S2)** | `93,849,909 B` | `91,376,012 B` (`97.36%`) | `86,926,870 B` (`92.62%`) | **`81,636,883 B` (`86.99%`)** *(+SNN: `87.39%`)* | **`−6.92 MB` (`−7.38 pp`)** | **`−5.29 MB` (`−5.63 pp`)** | **`−9.74 MB` (`−10.66%`)** *(+SNN: `−10.25%`)* |
| **Hybrid Good (@PSNR)** | `99,145,564 B` | `96,618,795 B` (`97.45%`) | `93,083,919 B` (`93.89%`) | **`87,526,452 B` (`88.28%`)** *(+SNN: `88.66%`)* | **`−6.06 MB` (`−6.11 pp`)** | **`−5.56 MB` (`−5.61 pp`)** | **`−9.09 MB` (`−9.41%`)** *(+SNN: `−9.02%`)* |
| **Hybrid Good (@S2)** | `98,287,968 B` | `95,720,335 B` (`97.39%`) | `93,083,919 B` (`94.71%`) | **`87,526,452 B` (`89.05%`)** *(+SNN: `89.43%`)* | **`−5.20 MB` (`−5.29 pp`)** | **`−5.56 MB` (`−5.66 pp`)** | **`−8.19 MB` (`−8.56%`)** *(+SNN: `−8.17%`)* |
| **All-Lossy Economy (@PSNR)** | `15,369,767 B` | **`14,009,763 B` (`91.15%`)** | `15,854,203 B` (`103.15%`) | `15,710,786 B` (`102.22%`) *(+SNN: `104.67%`)* | `+0.48 MB` (`+3.15 pp`) | `−0.14 MB` (`−0.93 pp`) | `+1.70 MB` *(Base B wins)* |
| **All-Lossy Economy (@S2)** | `15,189,816 B` | **`13,811,085 B` (`90.92%`)** | `15,854,203 B` (`104.37%`) | `15,710,786 B` (`103.43%`) *(+SNN: `105.91%`)* | `+0.66 MB` (`+4.37 pp`) | `−0.14 MB` (`−0.94 pp`) | `+1.90 MB` *(Base B wins)* |
| **All-Lossy Good (@PSNR)** | `21,258,969 B` | **`19,823,982 B` (`93.25%`)** | `22,734,623 B` (`106.94%`) | `22,323,726 B` (`105.01%`) *(+SNN: `106.78%`)* | `+1.48 MB` (`+6.94 pp`) | `−0.41 MB` (`−1.93 pp`) | `+2.50 MB` *(Base B wins)* |
| **All-Lossy Good (@S2)** | `20,312,664 B` | **`18,837,463 B` (`92.74%`)** | `22,734,623 B` (`111.92%`) | `22,323,726 B` (`109.90%`) *(+SNN: `111.75%`)* | `+2.42 MB` (`+11.92 pp`) | `−0.41 MB` (`−2.02 pp`) | `+3.49 MB` *(Base B wins)* |

- **Real Packed Container Cross-Check:** Packing the nearest real encoded AV1/AVIF streams directly into `.tar.gz -9` and `hardlink + tar | zstd --long=31 -19` agreed with the interpolated Hybrid baselines within `0.01%–0.89%` (e.g., Hybrid Economy @PSNR real `.tar.gz -9` = `93,957,452 B` vs interpolated `93,970,189 B`; real `zstd --long=31 -19` = `91,500,658 B` vs interpolated `91,515,364 B`).
- **Note on All-Lossless 64f (`FFV1`):** In Baseline B, `zstd --long=31 -19` compressed the FFV1 lossless videos from `136.14 MB` down to `113.88 MB` (`−15.07 MB` from hardlinking `FourPeople_exactdup` + `−7.19 MB` from LZ matching unmodified FFV1 slice blocks between `FourPeople` and `FourPeople_overlay`), whereas `NMA` pass-through FFV1 only applied exact SHA-256 dedup (`121.15 MB`). Even so, `NMA Full` (`200.01 MB`) still beat Baseline B (`203.05 MB`) overall thanks to `.nml` and `.nms v3`.

---

## Bit-Exactness & Cross-Implementation Verification Ledger

Every result in this report passed strict verification before commit:

| Check | Scope | Method | Result |
|---|---|---|---|
| **Lossless AVIF** | 34/34 PNGs | `avifdec` pixel-by-pixel equality vs. source PNG | **PASS (`34/34`, 0 pixel errors)** |
| **Lossless `.nml` (Solo & Full)** | 34/34 PNGs × 2 | `Archive.verify(level="full", against=corpus)` + independent NumPy RGB pixel equality | **PASS (`68/68`, 0 pixel errors)** |
| **Lossless Audio Baselines** | 22/22 FLACs × 2 | `FLAC -8` and `WavPack -hhx4` (`wvunpack`) PCM SHA-256 vs. source PCM | **PASS (`44/44`, 0 sample errors)** |
| **Lossless `.nms v3` (Solo & Full)** | 22/22 FLACs × 2 | `decode_nms3_binary` + full `AudioNmsStore.rebuild_to_file` PCM SHA-256 & metadata roundtrip | **PASS (`44/44`, 0 sample errors)** |
| **Lossy `.nmb` Images (C11)** | 34/34 PNGs × 2 tiers | `rebuild.decode` byte-for-byte decoded RGB match against encoder output | **PASS (`68/68`, 0 pixel diffs)** |
| **Lossy `.nmb` Video Solo + `LOAD_FILE` (C11)** | 16 NVBV bundles (528 frames) | `refstore.decode` (with `ext_loader` for `LOAD_FILE`) on encoder output + fresh disk reload | **PASS (`528/528` frames, 0 pixel diffs)** |
| **Pure-Python Reference (`BLKC=0`) Spot-Check** | Kodak Eco, Sintel Good, 33f Sintel Eco video, 33f `LOAD_FILE` Overlay Eco video | Isolated subprocess with `BLKC=0` pure-Python decoder SHA-256 vs. C11 `libblkc.so` | **PASS (`4/4`, 0 diffs)** |
| **Set 19 (`coef_tiny`) + `NRef v3` (`RE2-Interlace`)** | Desktop `unified_codec` vs. `DroidFS NMA` C++ `nmatool` + physical ARM64 `SDOT` | Per-frame SHA-256 across x86-64 scalar & ARM64 NEON `SDOT` | **PASS (`0` pixel diffs)** |

---

## Mobile ARM64 Decode & `NRef v3` W4A8 + `RE2-Interlace` Benchmarks

Measured directly on physical mid-range ARM64 hardware (**Moto G Stylus 5G 2022**, Qualcomm Snapdragon 695, `2×` Cortex-A78 + `6×` Cortex-A55, `armv8.2-a+dotprod+crypto`, Android 16):

### 1. `libblkdec` Video Decode Throughput (Optimized ARM64 + Set 19 `coef_tiny`)

Optimizations promoted to `libblkdec` (all verified 100% bit-exact across GCC, Clang, ASan+UBSan, and 260/260 real frames on physical ARM64):
- Hardware ARMv8 SHA-256 instructions (`-march=armv8.2-a+dotprod+crypto`)
- In-place strip `int32` deblocking (`blkc_lf2.c`) with fused clip
- `int32` Form 0/1 guided filter (`blkc_filter.c`) + parallel range check
- Parallel post-conv / restore (`blk_post.cpp`) + big-core `2`-thread default on big.LITTLE SoCs (avoids Cortex-A55 barrier stalls)
- **Set 19 `SNN-Coeff Tiny` (`82.3 KB` coef, `262.7 KB` total):** `2.82×` faster `SNN-Coeff` ARM64 NEON decode while beating Set 17 (`187.4 KB`) by `−0.04%` to `−0.05%` payload at `0.000 dB` loss

| Workload | Threads (SD695) | Mean Frame Time | Throughput | Pixel Diffs vs. Ref |
|---|---:|---:|---:|---:|
| **`540p` `.nmb` + Set 19 (`coef_tiny`)** | **2T** (2× A78) | **`159.7 ms/f`** | **`6.26 fps`** | `0` |
| **`540p` `.nmb` + Set 19 (`coef_tiny`)** | 4T (2× A78 + 2× A55) | `177.4 ms/f` | `5.64 fps` | `0` |
| **`720p` `.nmb` Economy (`s27.25`) + Set 17** | **2T** (2× A78) | **`274.7 ms/f`** | **`3.64 fps`** | `0` |

### 2. `NRef v3` W4A8 Dual-MoE (`14.0 KB`) + `RE2-Interlace` (`540p → 1080p` 2× SR)

Packed 4-bit weights (`[-8, 7]`, unpacked once to byte-backed `int8` in L1) × signed `int8` activations (`native/nref3/nref3_core.cpp`), beating 1-bit `BitPack`, runtime nibble-unpacking, and LLVM shift-add on physical Snapdragon 695 via 4-pixel-batched `NEON SDOT`:

| Upscaler Engine | On-Disk Weights | Held-Out `540p→1080p` PSNR / S2 | SD695 8T Speed | Notes |
|---|---:|---:|---:|---|
| **`NRef v2 Omni` (Integer U-Net)** | `2,600 KB` | `36.56 dB` | `<2.5 fps` | Heavy 3-task U-Net; desktop GPU fast (`~3.3 ms`) |
| **`NRef v3` W4A8 Dual-MoE (Full)** | **`14.0 KB`** (`185×` smaller!) | **`36.81 dB / 70.59 S2`** | `41.1 ms/f` (`24.3 fps`) | Pure integer; 0 diffs x86-64 == ARM64 NEON `SDOT` |
| **`NRef v3` + `RE2-Interlace` (Smart 1-in-2)** | **`14.0 KB`** | `36.25 dB / 69.26 S2` | **`25.8 ms/f` (`38.8 fps`)** | Default in `DroidFS NMA` & desktop; eliminates 2D flicker (`+4.05 → +0.10 dB`) |
| **`NRef v3` + `RE2-Interlace` (Adaptive)** | **`14.0 KB`** | Visually indistinguishable @ 3× zoom | **`~17 ms/f` (`~59 fps`)** | Reuses MV-warped HR detail while ≥80% blocks match (max gap 4) |
