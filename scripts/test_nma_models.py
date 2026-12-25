#!/usr/bin/env python3
"""Verify nvc.nma.models ModelStore (shared provider models + cargo LoRAs, SHA-256 verify, sync stamps)."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc.nma import models as M


def run_test():
    tmp = tempfile.mkdtemp(prefix="nma_models_test_")
    try:
        plain = os.path.join(tmp, "plain")
        os.makedirs(plain, exist_ok=True)
        f_base = os.path.join(tmp, "nref_v2_base.npz")
        f_lora = os.path.join(tmp, "creator_a_lora.npz")
        open(f_base, "wb").write(b"BASE_WEIGHTS" * 1000)
        open(f_lora, "wb").write(b"LORA_ADAPTER" * 100)

        ms = M.ModelStore(plain)
        r1 = ms.put_model("nref_v2:base", f_base, role="provider", kind="nref", note="shared image+video predictor")
        r2 = ms.put_model("lora:CreatorA", f_lora, role="cargo", kind="lora", folder="CreatorA", note="folder adapter")
        assert ms.resolve("nref_v2:base") is not None
        assert ms.resolve("lora:CreatorA") is not None

        ms2 = M.ModelStore(plain)
        ok, bad = ms2.verify_all()
        assert ok == 2 and not bad, (ok, bad)
        s = ms2.summary()
        assert s["provider_files"] == 1 and s["cargo_files"] == 1, s
        assert r1["size"] == 12000 and r2["size"] == 1200
        print(f"PASS ModelStore (provider={s['provider_bytes']} B, cargo={s['cargo_bytes']} B, verified={ok}/2)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_test()
