"""Encoder-side Neural Search Oracle for .nmb (pure-NumPy inference, <1 ms/frame, 0 decoder cost).

Predicts a per-16x16 macroblock partition/skip hint map (`_src_hints`, uint8: 2 = skip fine
sub-splits & blend descent, 0 = full RD search) directly from pixel frames and quant step.
Works on any input (raw, FFV1, downscaled 540p, fps-filtered) without requiring H.264 metadata,
introduces zero bitstream format changes, and has zero mobile decode cost.
"""
from __future__ import annotations

import os
import numpy as np


def default_oracle_path() -> str:
    if os.environ.get("NMA_SEARCH_ORACLE"):
        return os.environ["NMA_SEARCH_ORACLE"]
    work = os.environ.get("NVC_WORK") or os.path.expanduser("~/nvc-work")
    return os.path.join(work, "research", "blk", "oracle", "search_oracle_v1.npz")


def extract_16x16_features(tgt: np.ndarray, refs: list[np.ndarray], step: float, lev: int) -> np.ndarray:
    """Extract 12 fast per-16x16 block features -> float32 [12, ceil(H/16), ceil(W/16)] (edge-padded for 540p!)."""
    H, W, _ = tgt.shape
    H16, W16 = (H + 15) // 16, (W + 15) // 16
    H0, W0 = H16 * 16, W16 * 16
    ph, pw = H0 - H, W0 - W

    def _pad_f32(img):
        a = img.astype(np.float32)
        return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge") if (ph or pw) else a

    t_f = _pad_f32(tgt)
    ty = 0.25 * t_f[..., 0] + 0.5 * t_f[..., 1] + 0.25 * t_f[..., 2]
    tco = t_f[..., 0] - t_f[..., 2]
    tcg = t_f[..., 1] - 0.5 * (t_f[..., 0] + t_f[..., 2])

    r0 = _pad_f32(refs[0])
    r0y = 0.25 * r0[..., 0] + 0.5 * r0[..., 1] + 0.25 * r0[..., 2]
    d0 = np.abs(ty - r0y)
    if len(refs) >= 2:
        r1 = _pad_f32(refs[1])
        r1y = 0.25 * r1[..., 0] + 0.5 * r1[..., 1] + 0.25 * r1[..., 2]
        d1 = np.abs(ty - r1y)
        da = np.abs(ty - 0.5 * (r0y + r1y))
        dmin = np.minimum(np.minimum(d0, d1), da)
        d_c = np.minimum(np.abs(tco - (r0[..., 0] - r0[..., 2])), np.abs(tco - (r1[..., 0] - r1[..., 2])))
        d_g = np.minimum(
            np.abs(tcg - (r0[..., 1] - 0.5 * (r0[..., 0] + r0[..., 2]))),
            np.abs(tcg - (r1[..., 1] - 0.5 * (r1[..., 0] + r1[..., 2]))),
        )
    else:
        dmin = d0
        d_c = np.abs(tco - (r0[..., 0] - r0[..., 2]))
        d_g = np.abs(tcg - (r0[..., 1] - 0.5 * (r0[..., 0] + r0[..., 2])))

    gx = np.abs(np.diff(ty, axis=1, prepend=ty[:, :1]))
    gy = np.abs(np.diff(ty, axis=0, prepend=ty[:1, :]))
    grad = gx + gy

    def blk(a):
        return a.reshape(H16, 16, W16, 16).transpose(0, 2, 1, 3).reshape(H16, W16, 256)

    bd = blk(dmin)
    bd0 = blk(d0)
    bg = blk(grad)
    bty = blk(ty)
    bc = blk(d_c)
    bcg = blk(d_g)

    s_inv = 1.0 / max(float(step), 1.0)
    return np.stack([
        bd.mean(-1) * s_inv,
        bd.std(-1) * s_inv,
        np.percentile(bd, 90, axis=-1) * s_inv,
        bd.max(-1) * s_inv,
        bd0.mean(-1) * s_inv,
        bg.mean(-1) * s_inv,
        bg.max(-1) * s_inv,
        bty.std(-1) * s_inv,
        bc.mean(-1) * s_inv,
        bcg.mean(-1) * s_inv,
        np.full((H16, W16), np.log(max(float(step), 1.0)) / 4.0, dtype=np.float32),
        np.full((H16, W16), float(lev) / 3.0, dtype=np.float32),
    ], axis=0).astype(np.float32)


class SearchOracle:
    """Pure-NumPy 3-layer spatial Conv2d oracle (~5.5 KB compressed weights, <1 ms/frame on 720p CPU)."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w0 = np.ascontiguousarray(weights["w0"], dtype=np.float32)
        self.b0 = np.ascontiguousarray(weights["b0"], dtype=np.float32)
        self.w1 = np.ascontiguousarray(weights["w1"], dtype=np.float32)
        self.b1 = np.ascontiguousarray(weights["b1"], dtype=np.float32)
        self.w2 = np.ascontiguousarray(weights["w2"], dtype=np.float32).reshape(1, -1)
        self.b2 = float(weights["b2"].ravel()[0])

    @classmethod
    def load(cls, path: str | None = None) -> "SearchOracle | None":
        fp = path or default_oracle_path()
        if not fp or not os.path.isfile(fp):
            return None
        d = np.load(fp)
        return cls({k: d[k] for k in ("w0", "b0", "w1", "b1", "w2", "b2")})

    @staticmethod
    def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        Ci, H, W = x.shape
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
        out = np.broadcast_to(b[:, None, None], (w.shape[0], H, W)).copy()
        for dy in range(3):
            for dx in range(3):
                patch = xp[:, dy:dy + H, dx:dx + W].reshape(Ci, H * W)
                out += (w[:, :, dy, dx] @ patch).reshape(-1, H, W)
        return out

    def predict_hints(self, tgt: np.ndarray, refs: list[np.ndarray], step: float, lev: int, tau: float = 0.72) -> np.ndarray:
        """Predict uint8 [H//16, W//16] `_src_hints` map (2 = skip fine sub-splits, 0 = full search)."""
        feats = extract_16x16_features(tgt, refs, step, lev)
        h = np.maximum(self._conv3x3(feats, self.w0, self.b0), 0.0)
        h = np.maximum(self._conv3x3(h, self.w1, self.b1), 0.0)
        C, H, W = h.shape
        logits = (self.w2 @ h.reshape(C, H * W)).reshape(H, W) + self.b2
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return np.where(probs >= float(tau), np.uint8(2), np.uint8(0))
