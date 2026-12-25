#!/usr/bin/env python3
"""CPU verification for NRef v2: step-0 time-aware baseline identity, int64/numpy/torch
bit-exactness, LoRA folding exactness, and synthetic joint image+video learning check."""
import os
import sys
import numpy as np
import torch

os.environ["NREF_DEVICE"] = "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc import nref_v2 as M


def run_tests():
    torch.manual_seed(0)
    rng = np.random.default_rng(42)

    # 1. Step-0 exact identity on interpolation, extrapolation, and picture upscale
    model = M.NRefV2("S")
    model.eval()
    A = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    B = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    inet = M.IntNetV2(M.export_int(model))

    # Interpolation (1, -1): w0 = 32 -> (A + B + 1) >> 1
    p_mid = inet.predict(A, B, M.cond_of(1, -1), "int")
    exp_mid = ((A.astype(np.int64) + B.astype(np.int64) + 1) >> 1).astype(np.uint8)
    assert np.array_equal(p_mid, exp_mid), "step-0 interpolation must equal exact (A+B)/2"

    # Extrapolation (16, 32): w0 = 64 -> exact A (fixes v1's catastrophic (A+B)/2 hole!)
    p_ext = inet.predict(A, B, M.cond_of(16, 32), "int")
    assert np.array_equal(p_ext, A), "step-0 extrapolation must equal exact A"

    # Picture upscale mode: w0 = 64 -> exact updown(T)
    U = M.updown_np(A)
    p_up = inet.predict(U, U, M.cond_of(0, 0, up=True), "int")
    assert np.array_equal(p_up, U), "step-0 picture mode must equal exact updown(T)"
    print(f"PASS 1/3: step-0 time-aware baselines exact (S params={M.nparams(model):,})")

    # 2. Synthetic joint training (video shift + picture 2x SR) + QAT + LoRA bit-exactness
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    # Build 2-sample batch: 1 shifted video frame + 1 sharp-edge picture to super-resolve
    yy, xx = np.mgrid[0:64, 0:64]
    pat1 = np.stack([((xx * 7 + yy * 3) % 256), ((xx * 5) % 256), ((yy * 9) % 256)], axis=2).astype(np.uint8)
    pat2 = np.where((((xx - 32) ** 2 + (yy - 32) ** 2) < 220)[..., None], np.array([230, 80, 140], np.uint8), np.array([30, 40, 70], np.uint8))

    # Video sample: pat2 shifted by -2 px in A, +2 px in B, 0 px in T
    A_v = np.roll(pat2, -2, axis=1)
    B_v = np.roll(pat2, +2, axis=1)
    T_v = pat2
    U_i = M.updown_np(pat1)

    At = torch.tensor(np.stack([A_v, U_i]).transpose(0, 3, 1, 2), dtype=torch.float32)
    Bt = torch.tensor(np.stack([B_v, U_i]).transpose(0, 3, 1, 2), dtype=torch.float32)
    Tt = torch.tensor(np.stack([T_v, pat1]).transpose(0, 3, 1, 2), dtype=torch.float32)
    Ct = torch.tensor([M.cond_of(1, -1), M.cond_of(0, 0, up=True)], dtype=torch.int64)

    with torch.no_grad():
        l0 = float((model(At, Bt, Ct) - Tt).abs().mean())
    for step in range(80):
        if step == 50:
            model.set_quant(True)
        P = model(At, Bt, Ct)
        loss = (P - Tt).abs().mean() / 255.0 + 0.5 * ((P - Tt) ** 2).mean() / (255.0 ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    with torch.no_grad():
        l1 = float((model(At, Bt, Ct) - Tt).abs().mean())
    assert l1 < l0 * 0.75, f"expected clear loss drop on joint image+video batch: {l0:.3f} -> {l1:.3f}"
    print(f"PASS 2/3: joint image+video QAT training drops L1 cleanly ({l0:.2f} -> {l1:.2f} grey levels in 80 steps)")

    # 3. Add per-folder LoRA, perturb weights, export int, verify int64 == numpy == torch bit-for-bit!
    model.add_lora(rank=4)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, M.QConv) and hasattr(m, "lb"):
                m.lb.normal_(0, 0.05)
    z = M.export_int(model)
    inet2 = M.IntNetV2(z)
    h = inet2.self_check()
    # Also verify video + picture modes match across all 3 backends
    for mode_cond in (M.cond_of(1, -1), M.cond_of(16, 32), M.cond_of(0, 0, up=True)):
        r_int = inet2.predict(A, B, mode_cond, "int")
        r_np = inet2.predict(A, B, mode_cond, "numpy")
        r_th = inet2.predict(A, B, mode_cond, "torch")
        assert np.array_equal(r_int, r_np) and np.array_equal(r_int, r_th), f"backend mismatch for {mode_cond}"
    print(f"PASS 3/3: exported NRefV2 + LoRA bit-exact across int64 / numpy / torch (sha={h[:12]})")


if __name__ == "__main__":
    run_tests()
