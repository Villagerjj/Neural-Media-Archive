"""Semantic Text / Subtitle / HUD Layer Separation for Neural Media Archive (NMA).

Separates crisp high-contrast text & UI glyphs from continuous image/video backgrounds:
  - Tier 1 (Symbolic Font Layer, magic `NMATXT01`): Stores UTF-8 text spans + coordinates,
    font size, RGB color, and optional stroke/outline compressed with zlib (~150-800 B/page),
    re-rendering razor-sharp vector text on top of the decoded background (even AFTER 2x NRef v3
    super-resolution so 540p video gets native 1080p subtitles/HUD!).
  - Tier 2 (Self-Learned Glyph Atlas, magic `NMAGLY01`): Clusters connected glyph components
    for unknown/custom/manga/kanji fonts into a reusable 2-bit alpha dictionary (~3-4 B/char).
  - Automatic Encoder Detection (`detect_text_mask`): Fast morphological high-contrast stroke
    detector + background inpainting (`inpaint_background`) for clean background coding.
"""
from __future__ import annotations

import os
import struct
import zlib
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT_MAGIC = b"NMATXT01"
GLYPH_MAGIC = b"NMAGLY01"

DEFAULT_FONTS = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
)


def resolve_font(font_path: str | None = None) -> str | None:
    if font_path and os.path.isfile(font_path):
        return font_path
    env_p = os.environ.get("NMA_TEXT_FONT")
    if env_p and os.path.isfile(env_p):
        return env_p
    for p in DEFAULT_FONTS:
        if os.path.isfile(p):
            return p
    return None


def _load_font(size: int, font_path: str | None = None):
    fp = resolve_font(font_path)
    if fp:
        return ImageFont.truetype(fp, max(6, int(size)))
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Tier 1: Symbolic Font Text & Timed Video Subtitle/HUD Layer (`NMATXT01`)
# ---------------------------------------------------------------------------
_SYM_HDR = struct.Struct("<IIHHHB3B3BH")


def pack_symbolic_layer(items: Iterable[dict]) -> bytes:
    """Serialize symbolic text items (supports still images and timed video frame spans).

    Each item dict:
      x, y, size, text (str), rgb=(r,g,b),
      optional: stroke_w=0, stroke_rgb=(0,0,0), start_frame=0, end_frame=0xFFFFFFFF
    """
    items = list(items)
    buf = bytearray()
    buf += struct.pack("<H", len(items))
    for it in items:
        tb = str(it["text"]).encode("utf-8")
        rgb = it.get("rgb", (255, 255, 255))
        srgb = it.get("stroke_rgb", (0, 0, 0))
        sf = int(it.get("start_frame", 0))
        ef = int(it.get("end_frame", 0xFFFFFFFF))
        buf += _SYM_HDR.pack(
            sf, ef,
            int(it["x"]), int(it["y"]), int(it["size"]), int(it.get("stroke_w", 0)),
            int(rgb[0]), int(rgb[1]), int(rgb[2]),
            int(srgb[0]), int(srgb[1]), int(srgb[2]),
            len(tb),
        )
        buf += tb
    return TEXT_MAGIC + zlib.compress(bytes(buf), level=9)


def unpack_symbolic_layer(blob: bytes) -> list[dict]:
    if not blob.startswith(TEXT_MAGIC):
        raise ValueError("invalid NMATXT01 magic")
    raw = zlib.decompress(blob[len(TEXT_MAGIC):])
    pos = 0
    (n,) = struct.unpack_from("<H", raw, pos)
    pos += 2
    out = []
    for _ in range(n):
        sf, ef, x, y, sz, sw, r, g, b, sr, sg, sb, tlen = _SYM_HDR.unpack_from(raw, pos)
        pos += _SYM_HDR.size
        txt = raw[pos:pos + tlen].decode("utf-8")
        pos += tlen
        out.append(dict(
            start_frame=sf, end_frame=ef, x=x, y=y, size=sz,
            stroke_w=sw, rgb=(r, g, b), stroke_rgb=(sr, sg, sb), text=txt,
        ))
    return out


def render_symbolic_layer(
    H: int,
    W: int,
    items: Iterable[dict],
    frame_idx: int | None = None,
    scale: float = 1.0,
    font_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render symbolic text items onto (fg_rgb [H,W,3], alpha [H,W]) uint8.

    Supports `scale=2.0` to composite razor-sharp native 1080p subtitles after 540p->1080p NRef v3!
    """
    layer = Image.new("RGBA", (int(W), int(H)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for it in items:
        if frame_idx is not None:
            sf = int(it.get("start_frame", 0))
            ef = int(it.get("end_frame", 0xFFFFFFFF))
            if not (sf <= frame_idx <= ef):
                continue
        sc = float(scale)
        fnt = _load_font(max(6, int(round(it["size"] * sc))), font_path=font_path)
        sw = int(round(it.get("stroke_w", 0) * sc))
        rgb = it.get("rgb", (255, 255, 255))
        srgb = it.get("stroke_rgb", (0, 0, 0))
        draw.text(
            (int(round(it["x"] * sc)), int(round(it["y"] * sc))),
            it["text"],
            font=fnt,
            fill=(int(rgb[0]), int(rgb[1]), int(rgb[2]), 255),
            stroke_width=sw,
            stroke_fill=(int(srgb[0]), int(srgb[1]), int(srgb[2]), 255) if sw > 0 else None,
        )
    arr = np.array(layer)
    return arr[..., :3], arr[..., 3]


def composite_layer(bg_rgb: np.ndarray, fg_rgb: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Alpha-composite crisp foreground text/glyphs onto decoded RGB24 background."""
    a = alpha_u8.astype(np.float32)[..., None] * (1.0 / 255.0)
    out = bg_rgb.astype(np.float32) * (1.0 - a) + fg_rgb.astype(np.float32) * a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tier 2: Unknown-Font Self-Learned Glyph Atlas (`NMAGLY01`)
# ---------------------------------------------------------------------------
def pack_glyph_atlas(alpha_u8: np.ndarray, fg_rgb: np.ndarray, max_glyph_dim: int = 96, match_l1: float = 0.25) -> bytes:
    """Cluster connected foreground glyph components into a deduplicated 2-bit alpha dictionary."""
    import cv2

    mask = (alpha_u8 > 24).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    atlas = []
    instances = []

    for i in range(1, n_lbl):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 4 or w > max_glyph_dim or h > max_glyph_dim:
            continue
        sub_m = (labels[y:y + h, x:x + w] == i)
        patch_a = np.where(sub_m, alpha_u8[y:y + h, x:x + w], np.uint8(0))
        q2 = np.rint(patch_a.astype(np.float32) / 85.0).clip(0, 3).astype(np.uint8)
        patch_rgb = fg_rgb[y:y + h, x:x + w]
        med_rgb = tuple(int(np.median(patch_rgb[sub_m, c])) for c in range(3))

        gid = -1
        for k, (ah, aw, aq2) in enumerate(atlas):
            if ah == h and aw == w:
                if float(np.mean(np.abs(aq2.astype(np.int16) - q2.astype(np.int16)))) <= match_l1:
                    gid = k
                    break
        if gid < 0:
            gid = len(atlas)
            atlas.append((h, w, q2))
        instances.append((gid, x, y, med_rgb[0], med_rgb[1], med_rgb[2]))

    buf = bytearray()
    buf += struct.pack("<HHHH", int(alpha_u8.shape[0]), int(alpha_u8.shape[1]), len(atlas), len(instances))
    for h, w, q2 in atlas:
        # Pack 4 x 2-bit pixels per byte
        flat = q2.ravel()
        pad = (-len(flat)) & 3
        if pad:
            flat = np.append(flat, np.zeros(pad, dtype=np.uint8))
        packed = (flat[0::4] | (flat[1::4] << 2) | (flat[2::4] << 4) | (flat[3::4] << 6)).tobytes()
        buf += struct.pack("<BB", h, w) + packed
    for gid, x, y, r, g, b in instances:
        buf += struct.pack("<HHHBBB", gid, x, y, r, g, b)
    return GLYPH_MAGIC + zlib.compress(bytes(buf), level=9)


def render_glyph_atlas(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    if not blob.startswith(GLYPH_MAGIC):
        raise ValueError("invalid NMAGLY01 magic")
    raw = zlib.decompress(blob[len(GLYPH_MAGIC):])
    pos = 0
    H, W, n_atl, n_inst = struct.unpack_from("<HHHH", raw, pos)
    pos += 8
    atlas = []
    for _ in range(n_atl):
        h, w = struct.unpack_from("<BB", raw, pos)
        pos += 2
        n_px = h * w
        n_bytes = (n_px + 3) // 4
        pb = np.frombuffer(raw[pos:pos + n_bytes], dtype=np.uint8)
        pos += n_bytes
        unp = np.empty(n_bytes * 4, dtype=np.uint8)
        unp[0::4] = pb & 3
        unp[1::4] = (pb >> 2) & 3
        unp[2::4] = (pb >> 4) & 3
        unp[3::4] = (pb >> 6) & 3
        atlas.append((h, w, (unp[:n_px].reshape(h, w) * 85).astype(np.uint8)))

    fg_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    alpha = np.zeros((H, W), dtype=np.uint8)
    for _ in range(n_inst):
        gid, x, y, r, g, b = struct.unpack_from("<HHHBBB", raw, pos)
        pos += 9
        h, w, pa = atlas[gid]
        m = pa > alpha[y:y + h, x:x + w]
        alpha[y:y + h, x:x + w] = np.where(m, pa, alpha[y:y + h, x:x + w])
        fg_rgb[y:y + h, x:x + w, 0] = np.where(m, r, fg_rgb[y:y + h, x:x + w, 0])
        fg_rgb[y:y + h, x:x + w, 1] = np.where(m, g, fg_rgb[y:y + h, x:x + w, 1])
        fg_rgb[y:y + h, x:x + w, 2] = np.where(m, b, fg_rgb[y:y + h, x:x + w, 2])
    return fg_rgb, alpha


# ---------------------------------------------------------------------------
# Background Inpainting & High-Contrast Text Mask Helper (Encoder-Side)
# ---------------------------------------------------------------------------
def inpaint_background(comp_rgb: np.ndarray, alpha_u8: np.ndarray, dilate_px: int = 2) -> np.ndarray:
    """Cleanly inpaint background under a foreground text/glyph mask before lossy BG encoding."""
    import cv2

    mask = (alpha_u8 > 8).astype(np.uint8)
    if dilate_px > 0:
        k = dilate_px * 2 + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)
    if not np.any(mask):
        return comp_rgb.copy()
    return cv2.inpaint(comp_rgb, mask * 255, 3, cv2.INPAINT_TELEA)


def detect_high_contrast_text_mask(rgb: np.ndarray, min_contrast: int = 70) -> np.ndarray:
    """Fast heuristic high-contrast stroke mask detector (0/255 uint8) for UI/subtitle regions."""
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    stroke = np.maximum(tophat, blackhat)
    raw = (stroke >= min_contrast).astype(np.uint8)
    # Keep only compact glyph-sized connected components (filters large photo objects!)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    out = np.zeros_like(gray)
    for i in range(1, n_lbl):
        w, h, area = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]), int(stats[i, cv2.CC_STAT_AREA])
        if 6 <= area <= 24000 and 2 <= w <= 512 and 5 <= h <= 72:
            out[labels == i] = 255
    return out
