"""Zero-format-change Cross-Video Tile Atlas builder for NMA archives.

Discovers recurring 32x32 tiles across a group of same-resolution videos (e.g., recurring
rooms, game HUDs/sprites, intros, overlays, watermarks, or multi-clip shoots) and packs
them into a standard (H, W, 3) Atlas reference image.

Because the Atlas is stored as a standard 1-frame .nvbv object and referenced via existing
refstore LOAD_FILE (kind=2, frame=0), it requires ZERO bitstream format changes and decodes
100% natively in Python, C++ libblkdec, and Android DroidFS!
"""
from __future__ import annotations

import numpy as np


def _tile_sig(tile: np.ndarray) -> np.ndarray:
    """Fast 4x4x3 downsampled feature vector (48 float32 values) for a 32x32 RGB tile."""
    return tile.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3), dtype=np.float32).ravel()


def build_tile_atlas(
    sample_frames: list[np.ndarray],
    tile_size: int = 32,
    match_mad: float = 8.0,
    min_videos: int = 2,
) -> tuple[np.ndarray, dict]:
    """Build a position-aware (H, W, 3) uint8 Tile Atlas from representative frames of N >= 2 videos.

    Strategy:
      1. Pass 1 (Position-aligned — zero-MV SKIP hits!): at each (cy, cx) tile slot, check if
         >= min_videos share a tile within match_mad L1 distance. If so, place the medoid tile
         at that exact (cy, cx) position so zero-MV SKIP / tiny MVs hit it directly.
      2. Pass 2 (Global recurring tiles): among unmatched tiles across videos, cluster globally
         by 4x4x3 signature + exact MAD check and fill remaining empty Atlas slots with the
         highest-frequency cross-video tiles (reachable via standard motion vectors).

    Returns (atlas_rgb uint8 [H, W, 3], stats dict).
    """
    if len(sample_frames) < min_videos:
        raise ValueError(f"Need at least {min_videos} sample frames to build a tile atlas")
    H, W, C = sample_frames[0].shape
    if C != 3:
        raise ValueError("Expected RGB uint8 frames (H, W, 3)")
    for fr in sample_frames:
        if fr.shape != (H, W, 3):
            raise ValueError(f"All frames must share shape {(H, W, 3)}, got {fr.shape}")

    ts = int(tile_size)
    gh, gw = H // ts, W // ts
    N = len(sample_frames)
    # Neutral gray background compresses to ~0 bytes in unused cells
    atlas = np.full((H, W, 3), 128, dtype=np.uint8)
    filled = np.zeros((gh, gw), dtype=bool)
    pos_hits = 0
    unmatched_pool: list[tuple[int, np.ndarray, np.ndarray]] = []  # (vid_idx, sig, tile)

    # Pass 1: exact-position recurring tiles (optimal for zero-MV SKIP / tiny MV cost!)
    for cy in range(gh):
        y0, y1 = cy * ts, (cy + 1) * ts
        for cx in range(gw):
            x0, x1 = cx * ts, (cx + 1) * ts
            tiles = [fr[y0:y1, x0:x1] for fr in sample_frames]
            sigs = np.stack([_tile_sig(t) for t in tiles], axis=0)  # (N, 48)
            # Pairwise signature L1 matrix (N x N)
            dmat = np.abs(sigs[:, None, :] - sigs[None, :, :]).mean(axis=2)
            # Pick medoid of largest cluster within match_mad
            counts = (dmat <= match_mad).sum(axis=1)
            best_i = int(np.argmax(counts))
            if int(counts[best_i]) >= min_videos:
                members = np.flatnonzero(dmat[best_i] <= match_mad)
                # Confirm true pixel MAD against medoid candidate
                ref_f = tiles[best_i].astype(np.float32)
                true_m = [m for m in members if float(np.abs(tiles[m].astype(np.float32) - ref_f).mean()) <= match_mad]
                if len(true_m) >= min_videos:
                    atlas[y0:y1, x0:x1] = tiles[best_i]
                    filled[cy, cx] = True
                    pos_hits += 1
                    continue
            # Collect non-flat tiles for global Pass 2
            for vi in range(N):
                if float(tiles[vi].std()) >= 6.0:
                    unmatched_pool.append((vi, sigs[vi], tiles[vi]))

    # Pass 2: fill remaining empty slots with globally recurring cross-video tiles
    empty_cells = [(cy, cx) for cy in range(gh) for cx in range(gw) if not filled[cy, cx]]
    global_hits = 0
    if empty_cells and unmatched_pool:
        # Greedy online clustering by signature L1 (fast O(M * K) with bounded centers)
        centers_sig: list[np.ndarray] = []
        centers_tile: list[np.ndarray] = []
        centers_vids: list[set[int]] = []
        centers_cnt: list[int] = []
        max_centers = min(512, max(64, len(empty_cells) * 2))

        for vi, sig, tile in unmatched_pool:
            matched = -1
            if centers_sig:
                cs = np.stack(centers_sig, axis=0)
                dists = np.abs(cs - sig[None, :]).mean(axis=1)
                j = int(np.argmin(dists))
                if float(dists[j]) <= match_mad:
                    if float(np.abs(centers_tile[j].astype(np.float32) - tile.astype(np.float32)).mean()) <= match_mad:
                        matched = j
            if matched >= 0:
                centers_vids[matched].add(vi)
                centers_cnt[matched] += 1
            elif len(centers_sig) < max_centers:
                centers_sig.append(sig)
                centers_tile.append(tile)
                centers_vids.append({vi})
                centers_cnt.append(1)

        ranked = [
            (len(centers_vids[i]), centers_cnt[i], centers_tile[i])
            for i in range(len(centers_sig))
            if len(centers_vids[i]) >= min_videos
        ]
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for (_, _, tile), (cy, cx) in zip(ranked, empty_cells):
            atlas[cy * ts:(cy + 1) * ts, cx * ts:(cx + 1) * ts] = tile
            filled[cy, cx] = True
            global_hits += 1

    # Edge-pad any non-multiple remainder border
    if gh * ts < H:
        atlas[gh * ts:, :, :] = atlas[gh * ts - 1:gh * ts, :, :]
    if gw * ts < W:
        atlas[:, gw * ts:, :] = atlas[:, gw * ts - 1:gw * ts, :]

    total_cells = gh * gw
    stats = dict(
        n_videos=N,
        tile_size=ts,
        total_cells=total_cells,
        pos_aligned_tiles=pos_hits,
        global_recurring_tiles=global_hits,
        fill_pct=round(100.0 * (pos_hits + global_hits) / max(total_cells, 1), 2),
    )
    return atlas, stats
