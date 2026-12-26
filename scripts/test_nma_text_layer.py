#!/usr/bin/env python3
"""Self-contained verification suite for nvc.nma.text_layer (Symbolic Text + Glyph Atlas + 2x Scale SR Overlay)."""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from nvc.nma import text_layer as TL


def run_tests():
    H, W = 256, 512
    yy = np.linspace(40, 180, H, dtype=np.float32)[:, None]
    bg = np.broadcast_to(np.stack([yy, yy * 0.8 + 20, 220 - yy * 0.5], axis=-1), (H, W, 3)).astype(np.uint8).copy()

    # 1. Symbolic Text Layer roundtrip (including timed video cues + 2x SR scaling!)
    items = [
        dict(x=24, y=20, size=24, rgb=(255, 255, 240), stroke_w=2, stroke_rgb=(0, 0, 0),
             start_frame=0, end_frame=10, text="NEURAL MEDIA ARCHIVE — TEXT LAYER"),
        dict(x=24, y=190, size=20, rgb=(255, 230, 120), stroke_w=2, stroke_rgb=(10, 10, 10),
             start_frame=5, end_frame=20, text="Crisp native 1080p subtitles after 2x SR!"),
    ]
    blob = TL.pack_symbolic_layer(items)
    assert len(blob) < 160, f"symbolic layer unexpectedly large: {len(blob)} B"
    items_dec = TL.unpack_symbolic_layer(blob)
    assert items_dec == items, "symbolic roundtrip mismatch"

    # Verify timed cue filtering (frame 2 has cue 0 only; frame 8 has both; frame 15 has cue 1 only)
    fg2, a2 = TL.render_symbolic_layer(H, W, items_dec, frame_idx=2)
    fg8, a8 = TL.render_symbolic_layer(H, W, items_dec, frame_idx=8)
    fg15, a15 = TL.render_symbolic_layer(H, W, items_dec, frame_idx=15)
    assert a8.sum() > a2.sum() > 0 and a8.sum() > a15.sum() > 0

    # Verify 2x super-resolved native text compositing (540p -> 1080p equivalent!)
    fg2x, a2x = TL.render_symbolic_layer(H * 2, W * 2, items_dec, frame_idx=8, scale=2.0)
    assert fg2x.shape == (H * 2, W * 2, 3) and a2x.max() == 255

    # 2. Composite + Background Inpainting
    comp = TL.composite_layer(bg, fg8, a8)
    inpainted = TL.inpaint_background(comp, a8, dilate_px=2)
    # Inpainted background under text should be MUCH closer to clean bg than raw composite!
    m = a8 > 32
    err_comp = float(np.mean(np.abs(comp[m].astype(np.float32) - bg[m].astype(np.float32))))
    err_inp = float(np.mean(np.abs(inpainted[m].astype(np.float32) - bg[m].astype(np.float32))))
    assert err_inp < err_comp * 0.25, f"inpainting failed: {err_inp:.2f} vs {err_comp:.2f}"

    # 3. Unknown-Font Tier 2 Glyph Atlas (repeated lines -> strong glyph deduplication!)
    items_rep = [
        dict(x=16, y=20 + i * 28, size=18, rgb=(20, 20, 30), text="the quick brown fox jumps over the lazy dog")
        for i in range(6)
    ]
    fg_r, a_r = TL.render_symbolic_layer(H, W, items_rep)
    gblob = TL.pack_glyph_atlas(a_r, fg_r)
    fg_g, a_g = TL.render_glyph_atlas(gblob)
    assert fg_g.shape == fg_r.shape and a_g.shape == a_r.shape
    # Check high alpha fidelity on reconstructed glyph atlas
    mae = float(np.mean(np.abs(a_g.astype(np.float32) - a_r.astype(np.float32))))
    assert mae < 4.0, f"glyph atlas alpha MAE too high: {mae:.2f}"

    # 4. Automatic high-contrast text mask detector smoke test
    det = TL.detect_high_contrast_text_mask(comp)
    assert det.shape == (H, W) and det[m].mean() > 40.0

    print(
        f"PASS text_layer: symbolic={len(blob)} B, glyph_atlas={len(gblob)} B (alpha MAE={mae:.2f}), "
        f"inpaint MAE {err_comp:.1f} -> {err_inp:.1f}, 2x SR overlay OK!"
    )


if __name__ == "__main__":
    run_tests()
