# Architecture & Contributor Guide

This guide explains how **Neural Media Archive (`NMA`)** is structured, how data flows through its four storage engines, and where to plug in new codecs, neural models, or container formats.

---

## 1. Repository Map

```text
.
├── nvc/
│   ├── config.py             # Environment-overridable workspace paths (NVC_VAULT, NVC_WORK)
│   ├── nref_v2.py            # Bit-exact integer 3-task U-Net (NRef v2 Omni + LoRA)
│   ├── imgarc/               # Engine 1 (.nml): Bit-exact lossless image delta store (NVSI v2)
│   │   ├── archive.py        #   High-level Archive API (pack, verify, pixels, read)
│   │   ├── codec.py          #   Sample & byte codecs (JXL, rect-delta, bands, xz, reversible JPEG)
│   │   ├── fence.py          #   Strict write-fence guard (prevents writes outside allowed roots)
│   │   ├── journal.py        #   Per-machine append-only .nvj journals (Syncthing-safe)
│   │   ├── obj.py            #   160-byte NVSI v2 header serialization + CRC-32 + SHA-256
│   │   ├── plan.py           #   Multi-hop reference planning & candidate selection
│   │   ├── png.py            #   Lossless PNG pixel/chunk splitter & exact rebuilder
│   │   └── settings.py       #   imgarc.toml rule parser
│   └── nma/                  # Unified Archive Orchestration, Codecs, Mount & GUI
│       ├── config.py         #   Profiles, config schema, Live Impact Estimator, preflight checks
│       ├── classes.py        #   Syncthing pull-order mtime stamping (provider -> leecher)
│       ├── models.py         #   Content-addressed ModelStore (SNN weights, banks, NRef, LoRAs)
│       ├── video.py          #   Engine 2 (.nmb): NVBV0001 seekable container + remux/variant dedup
│       ├── unified_codec.py  #   Encoder/decoder bridge (.blk, libblkdec.so, libnref3.so)
│       ├── vault_encode.py   #   Multi-worker parallel encoder + SNES-evolved per-level priors
│       ├── hifi_audio.py     #   Engine 3 (.nms v3): Pure-C11 fixed-point audio + loops/stems/art
│       ├── audio.py          #   Legacy video-soundtrack dedup helpers
│       ├── containers.py     #   Engine 4 (.nmp): Bit-exact .kra/.zip/.cbz member deduplicator
│       ├── absorb.py         #   Incremental archive ingest & migration helpers
│       ├── tile_atlas.py     #   Tiled image atlas utilities
│       ├── mount.py          #   Read-only FUSE virtual filesystem (View)
│       └── gui.py            #   PySide6 desktop manager
├── native/                   # Portable, zero-dependency C/C++ native engines
│   ├── Makefile              #   Builds native/build/libnms3.so and native/build/libnref3.so
│   ├── nms3/                 #   Pure-C11 fixed-point lossless audio codec (zero float in decoder)
│   └── nref3/                #   Pure-integer W4A8 Dual-MoE 2x SR + RE2-Interlace (NEON SDOT / scalar)
├── scripts/
│   ├── nma.py                #   CLI entry point
│   ├── nma_gui.py            #   GUI entry point
│   ├── imgarc.py             #   Standalone .nml CLI
│   ├── imgarc_check.py       #   Zero-dependency independent .nml archive verifier
│   ├── fetch_public_bench.py #   Downloads & SHA-256 verifies the 64-file public benchmark corpus
│   ├── run_public_bench.py   #   Reproducible 4-way benchmark vs AV1 / AVIF / FLAC / WavPack / Opus / zstd
│   └── test_*.py             #   Self-contained verification & regression test suites
├── docs/
│   ├── ARCHITECTURE.md       #   This guide
│   ├── BENCHMARKS.md         #   Full reproducible benchmark tables & honest caveats
│   └── TECHNICAL.md          #   Binary headers, math specs, and cross-platform internals
└── research/                 # Background architecture & literature notes
```

---

## 2. Core Design Contracts

Every engine in `NMA` obeys four invariants that keep archives safe across Syncthing, Linux, SteamOS, and Android (`DroidFS NMA`):

1. **Content-Addressed Immutability:** Stored objects are written atomically to `<prefix>/obj/<aa>/<sha256>.<ext>` and never mutated in place. Metadata is recorded in append-only journals (`journal/*.nvj`) or per-path descriptors (`*/map/*.json`).
2. **Zero-Trust Decode Verification:** Encoders verify reconstructed bytes/pixels/PCM against the reference (SHA-256 for lossless engines, bit-exact decoder match for lossy `.nmb`) before committing an object.
3. **Cross-Architecture Integer Determinism:** All cross-platform decoders (`nms3_core.c`, `nref3_core.cpp`, `libblkdec`, `NRefV2`) use strictly defined integer arithmetic with zero floating-point drift, guaranteeing **0-diff** output between x86-64 and ARM64.
4. **Pull-Order Sync Friendliness:** `nvc/nma/classes.py` stamps immutable objects with deterministic mtimes (`provider` → `cargo` → `standalone` → `leecher`) so Syncthing's *Oldest First* order delivers shared dependencies before files that reference them.

---

## 3. Data Flow (Write & Read Paths)

```text
Source Files ──► Routing (nma build / gui.py)
                    ├── PNG / JPEG / WebP / GIF ──► nvc/imgarc (.nml / NVSI v2)
                    ├── MP4 / MKV / WebM / MOV  ──► nvc/nma/vault_encode + video.py (.nmb / NVBV0001)
                    │                                   └─► shared models bundled in ModelStore
                    ├── FLAC / WAV              ──► nvc/nma/hifi_audio.py + libnms3.so (.nms v3)
                    └── KRA / ZIP / CBZ / other ──► nvc/nma/containers.py (.nmp)
                                                        │
                                                        ▼
                                            Encrypted Store (gocryptfs -plaintextnames)
                                                        │
                                                        ▼
                      nvc/nma/mount.py (Linux FUSE)  ◄──┴──►  DroidFS NMA (Android C++17 JNI)
                      (transparent standard .png/.mp4/.flac/.kra view + on-demand cache)
```

---

## 4. Extension Points (How to Add On to NMA)

### A. Adding a New `.nml` Image Codec (`nvc/imgarc/codec.py`)
1. Allocate a new unused codec ID in `nvc/imgarc/obj.py` (`kind=1` for pixel arrays, `kind=2` for byte streams).
2. Implement `encode_<name>()` and `decode_<name>()` in `nvc/imgarc/codec.py`, returning deterministic bytes and verifying roundtrip exactness.
3. Register the candidate in `nvc/imgarc/archive.py` so the size-optimal selector competes it automatically against existing codecs.
4. Add a Known-Answer Test (KAT) vector in `nvc/imgarc/kat.py` and verify with `scripts/imgarc_test.py` and `scripts/imgarc_check.py`.

### B. Adding a New Probability Network (`SNN-Coeff` / `pnet_id`)
1. Train and quantize weights to `int8` `.int.npz`, then register an immutable SHA-256 entry in `pnet/registry.json` (e.g., Set 19 `uni_coef_snn19_tiny.int.npz`).
2. Add the new `pnet_id` to `ModelStore.bundle_blk_runtime_assets()` in `nvc/nma/models.py` and to the C++ `libblkdec` allowlist in `nvc/nma/unified_codec.py`.
3. Verify `0` pixel diffs between pure-Python (`BLKC=0`) and C++17 `libblkdec` before promoting.

### C. Adding a New Decode-Time Super-Resolution / Post-Filter Model (`NRef v3+`)
1. Follow the pure-integer binary contract in `native/nref3/nref3_core.h` (`NREF3V01` header + packed 4-bit weights unpacked once to byte-backed `int8` at load time).
2. Store the immutable binary in `ModelStore` (`nref3/<model_name>.nref3`) and reference it in NVBV metadata via `sr_scale` and `sr_model`.
3. Both desktop (`_CppNRef3` in `nvc/nma/unified_codec.py`) and Android (`blk_hook_impl.cpp`) automatically detect `sr_scale == 2` + `sr_model` and apply the upscaler transparently on read.

### D. Adding a New Audio Predictor or Segment Type (`.nms v3`)
1. Keep all decode math strictly integer/fixed-point inside `native/nms3/nms3_core.c` (`N3C1` frame payload or new `seg_type` in `NAA00003`).
2. Expose the encoder path in `nvc/nma/hifi_audio.py` (`AudioNmsStore`) and validate bit-exact PCM + tag + album-art preservation with `scripts/test_nma_hifi_audio.py`.

### E. Adding a New Compound Container Unpacker (`.nmp`)
1. Add the extension handler and deterministic member serializer in `nvc/nma/containers.py` (`ContainerStore`).
2. Verify member-for-member SHA-256 roundtrip fidelity with `scripts/test_nma_containers.py`.

---

## 5. Configuration & Environment Variables

`NMA` never requires hardcoded paths. All workspace locations and optional native libraries are configurable via environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `NVC_WORK` | Scratch/workspace directory for non-synced artifacts | `~/nvc-work` |
| `NVC_VAULT` | Optional protected source root guarded by `imgarc/fence.py` | `~/Vault` |
| `NMA_BLK_ROOT` | Path to unified `.blk` encoder worktree | `$NVC_WORK/research/blk/unified/wt` |
| `NMA_BLKDEC_LIB` | Path to standalone C++17 `libblkdec.so` | Auto-discovered near `NMA_BLK_ROOT` |
| `NMA_NREF3_LIB` | Path to compiled `libnref3.so` | `native/build/libnref3.so` |
| `NMA_NREF3_MODE` | NRef v3 mode (`0`=Full, `1`=RE2 1-in-2, `2`=RE2 Adaptive) | `1` |
| `NMS3_LIB_PATH` | Path to compiled `libnms3.so` | `native/build/libnms3.so` |
| `NMS3_THREADS` | Worker threads for parallel `.nms v3` audio frame decode | `min(8, cpu_count)` |
