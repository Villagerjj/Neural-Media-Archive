#!/usr/bin/env python3
"""Regression tests for the SSIMULACRA 2 scorer in scripts/run_public_bench.py.

Verifies:
  1. Official libjxl v0.12.0 108-element weight table (catches shifted/extra entries).
  2. Exact Charalampidis truncated-cosine Gaussian kernel (radius=5, sigma=1.5) & zero-padded blur.
  3. Identity (100.0), symmetry/bounds, distortion monotonicity, odd image sizes, and CLI backend hook.
"""
import hashlib
import os
import stat
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from scripts import run_public_bench as bench

# Official libjxl v0.12.0 tools/ssimulacra2.cc Msssim::Score() weight[108]
LIBJXL_V012_WEIGHTS = np.array(
    [
        0.0, 0.0007376606707406586, 0.0, 0.0, 0.0007793481682867309, 0.0,
        0.0, 0.0004371155730107379, 0.0, 1.1041726426657346, 0.00066284834129271, 0.00015231632783718752,
        0.0, 0.0016406437456599754, 0.0, 1.8422455520539298, 11.441172603757666, 0.0,
        0.0007989109436015163, 0.000176816438078653, 0.0, 1.8787594979546387, 10.94906990605142, 0.0,
        0.0007289346991508072, 0.9677937080626833, 0.0, 0.00014003424285435884, 0.9981766977854967, 0.00031949755934435053,
        0.0004550992113792063, 0.0, 0.0, 0.0013648766163243398, 0.0, 0.0,
        0.0, 0.0, 0.0, 7.466890328078848, 0.0, 17.445833984131262,
        0.0006235601634041466, 0.0, 0.0, 6.683678146179332, 0.00037724407979611296, 1.027889937768264,
        225.20515300849274, 0.0, 0.0, 19.213238186143016, 0.0011401524586618361, 0.001237755635509985,
        176.39317598450694, 0.0, 0.0, 24.43300999870476, 0.28520802612117757, 0.0004485436923833408,
        0.0, 0.0, 0.0, 34.77906344483772, 44.835625328877896, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0008680556573291698, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0005313191874358747, 0.0, 0.00016533814161379112, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0004179171803251336, 0.0017290828234722833, 0.0,
        0.0020827005846636437, 0.0, 0.0, 8.826982764996862, 23.19243343998926, 0.0,
        95.1080498811086, 0.9863978034400682, 0.9834382792465353, 0.0012286405048278493, 171.2667255897307, 0.9807858872435379,
        0.0, 0.0, 0.0, 0.0005130064588990679, 0.0, 0.00010854057858411537,
    ],
    dtype=np.float64,
)


def test_weights_exact():
    w = bench._S2_WEIGHTS
    assert w.shape == (108,), f"expected (108,), got {w.shape}"
    assert np.array_equal(w, LIBJXL_V012_WEIGHTS), "weights diverge from libjxl v0.12.0"
    # Landmark indices sensitive to the old index-43 extra-zero shift bug
    assert w[45] == 6.683678146179332
    assert w[48] == 225.20515300849274
    assert w[54] == 176.39317598450694
    assert w[100] == 171.2667255897307
    assert w[107] == 0.00010854057858411537
    h = hashlib.sha256(w.tobytes()).hexdigest()
    assert h == hashlib.sha256(LIBJXL_V012_WEIGHTS.tobytes()).hexdigest()


def test_jxl_gaussian_kernel():
    k = bench._S2_G32.ravel()
    assert k.shape == (11,), k.shape
    assert np.allclose(k, k[::-1], atol=1e-7), "kernel not symmetric"
    assert abs(float(k.sum()) - 1.0) < 1e-6, f"kernel sum={k.sum()}"
    assert abs(float(k[5]) - 0.26462111) < 1e-5, f"center tap mismatch: {k[5]}"
    assert abs(float(k[0])) < 1e-6 and abs(float(k[-1])) < 1e-6, "endpoint taps should be ~0"
    # Verify zero-padded border behavior matches libjxl FastGaussian (corner weight = 0.632311^2)
    ones = np.ones((32, 32, 3), dtype=np.float32)
    blurred = bench._s2_blur32(ones)
    assert abs(float(blurred[0, 0, 0]) - (0.632311 ** 2)) < 1e-4, blurred[0, 0, 0]
    assert abs(float(blurred[16, 16, 0]) - 1.0) < 1e-6, blurred[16, 16, 0]


def test_scoring_invariants():
    rng = np.random.default_rng(42)
    # Odd dimensions (exercise _s2_half edge padding across pyramid levels)
    img = rng.integers(0, 256, size=(129, 193, 3), dtype=np.uint8)
    ref = bench.S2Ref(img)
    assert ref.score(img) == 100.0

    # Increasing noise must strictly decrease score
    n_low = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    n_mid = np.clip(img.astype(np.int16) + rng.integers(-16, 17, img.shape), 0, 255).astype(np.uint8)
    n_hi = np.clip(img.astype(np.int16) + rng.integers(-48, 49, img.shape), 0, 255).astype(np.uint8)
    s_low, s_mid, s_hi = ref.score(n_low), ref.score(n_mid), ref.score(n_hi)
    assert 100.0 > s_low > s_mid > s_hi, (s_low, s_mid, s_hi)

    # Increasing blur must strictly decrease score
    b_mild = cv2.GaussianBlur(img, (3, 3), 0.7)
    b_heavy = cv2.GaussianBlur(img, (9, 9), 2.5)
    sb_mild, sb_heavy = ref.score(b_mild), ref.score(b_heavy)
    assert 100.0 > sb_mild > sb_heavy, (sb_mild, sb_heavy)


def test_cli_backend_hook():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory(prefix="s2_cli_test_") as td:
        stub = os.path.join(td, "fake_ssimulacra2.sh")
        with open(stub, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env bash\n")
            f.write('test -f "$1" && test -f "$2"\n')
            f.write('echo "87.654321"\n')
        os.chmod(stub, os.stat(stub).st_mode | stat.S_IXUSR)
        ref = bench.S2Ref(img, cli_bin=stub)
        val = ref.score(img)
        assert abs(val - 87.654321) < 1e-9, val


def main():
    test_weights_exact()
    test_jxl_gaussian_kernel()
    test_scoring_invariants()
    test_cli_backend_hook()
    print("PASS test_s2_metric (108 libjxl weights, Charalampidis zero-padded kernel, invariants, CLI hook)")


if __name__ == "__main__":
    main()
