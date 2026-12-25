#!/usr/bin/env python3
"""Verify nvc.nma.containers on synthetic multi-revision Krita (.kra) saves."""
import hashlib
import os
import shutil
import sys
import tempfile
import zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc.nma.containers import ContainerStore


def make_kra(path, shared_layers, unique_layer, xml_ver):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"application/x-krita", compress_type=zipfile.ZIP_STORED)
        zf.writestr("maindoc.xml", f"<DOC version='{xml_ver}'><layers count='{len(shared_layers)+1}'/></DOC>".encode())
        for idx, blob in enumerate(shared_layers, 1):
            zf.writestr(f"page/layers/layer{idx}", blob)
        zf.writestr(f"page/layers/layer{len(shared_layers)+1}", unique_layer)


def run_test():
    tmp = tempfile.mkdtemp(prefix="nma_kra_test_")
    try:
        rng = np.random.default_rng(123)
        # 5 shared comic layers (background, lineart, flat colors, shading, speech bubbles) ~ 500 KB total
        shared = []
        for k in range(5):
            # Realistic compressible Krita RGBA tile data (runs of flat colors + edges)
            a = np.zeros((256, 256, 4), dtype=np.uint8)
            a[20 + k * 10 : 180, 30:220] = rng.integers(0, 4, (160 - k * 10, 190, 4), dtype=np.uint8) * 60
            shared.append(a.tobytes())

        kra_paths = []
        orig_total = 0
        for rev in range(1, 5):
            # Each revision edits only the top sketch/dialogue layer!
            top = np.zeros((256, 256, 4), dtype=np.uint8)
            top[rev * 20 : rev * 20 + 60, 40:200] = (rev * 53) % 256
            p = os.path.join(tmp, f"comic_page_v{rev}.kra")
            make_kra(p, shared, top.tobytes(), rev)
            kra_paths.append(p)
            orig_total += os.path.getsize(p)

        plain = os.path.join(tmp, "plain")
        cs = ContainerStore(plain)
        for i, p in enumerate(kra_paths, 1):
            cs.pack_zip_or_kra(f"Comics/comic_page_v{i}.kra", p)

        stored = cs.total_unique_stored_bytes()
        # Verify 100% member-for-member bit-exact reconstruction of every revision!
        for i, src_p in enumerate(kra_paths, 1):
            rec_p = os.path.join(tmp, f"rebuilt_v{i}.kra")
            cs.rebuild_zip_or_kra(f"Comics/comic_page_v{i}.kra", rec_p)
            with zipfile.ZipFile(src_p, "r") as za, zipfile.ZipFile(rec_p, "r") as zb:
                assert za.namelist() == zb.namelist()
                for name in za.namelist():
                    assert za.read(name) == zb.read(name), f"mismatch on {name}"

        print(
            f"PASS ContainerStore (.kra multi-revision): 4 Krita saves {orig_total:,} B -> "
            f"{stored:,} B ({100.0 * stored / orig_total:.1f}% of original .kra, 100% member-for-member bit-exact!)"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_test()
