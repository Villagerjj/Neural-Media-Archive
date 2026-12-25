#!/usr/bin/env python3
"""Headless verification test for nma config, CLI hooks, and PySide6 Compression GUI."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from PySide6.QtWidgets import QApplication
from nvc.nma import config as nma_cfg
from nvc.nma.gui import NmaMainWindow, PreflightDialog


def run_tests():
    tmp = tempfile.mkdtemp(prefix="nma_gui_test_")
    try:
        cfg_path = os.path.join(tmp, "config.json")
        cipher = os.path.join(tmp, "store")
        plain = os.path.join(tmp, "plain")
        view = os.path.join(tmp, "view")
        cache = os.path.join(tmp, "cache")
        os.makedirs(cipher, exist_ok=True)
        os.makedirs(plain, exist_ok=True)

        # 1. Config defaults & round-trip
        c = nma_cfg.load_cfg(cfg_path)
        assert c["audio_enabled"] is False, "audio_enabled must default OFF for Android compatibility"
        assert c["video_periodic_keyframes"] is False, "periodic keyframes must default OFF"
        c.update(cipher=cipher, plain=plain, view=view, cache=cache, sources=[tmp])
        nma_cfg.save_cfg(c, cfg_path)
        c2 = nma_cfg.load_cfg(cfg_path)
        assert c2["cipher"] == cipher and c2["sources"] == [tmp]

        # 2. CLI `nma config` test
        env = dict(os.environ, NMA_CONFIG=cfg_path)
        r = subprocess.run(
            [sys.executable, "-W", "ignore", os.path.join(HERE, "nma.py"), "config", "video_periodic_keyframes=on", "img_chain=4"],
            env=env, capture_output=True, text=True, check=True,
        )
        out_cfg = json.loads(r.stdout)
        assert out_cfg["video_periodic_keyframes"] is True and out_cfg["img_chain"] == 4

        # Reset back for GUI defaults check
        subprocess.run(
            [sys.executable, "-W", "ignore", os.path.join(HERE, "nma.py"), "config", "video_periodic_keyframes=off", "img_chain=1"],
            env=env, capture_output=True, text=True, check=True,
        )

        # 3. Synthetic review.json + unconfirmed audio plan for preflight blocker test
        loc = os.path.join(plain, "local")
        rev_dir = os.path.join(loc, "audio-review")
        os.makedirs(rev_dir, exist_ok=True)
        fake_plan = dict(
            version=2, made="2026-12-06", rules=dict(splice=True, lowq=False), providers={},
            members=[dict(
                path="Test/clip.mp4", sha="abc", own=False, mode="splice", review=True, lowq=False, upgrade=False,
                passed="ok", root=tmp, spans=[dict(provider="Test/prov.mp4", provider_sha="def", t0=0.0, t1=10.0, offset_s=0.0, grid_ms=1.0, gain_db=0.0, passed="ok")],
            )],
            refused=[], summary=dict(providers=1, names=1, leecher_contents=1, whole_leechers=0, splices=1, saved_audio_bytes_est=1000, upgraded_contents=0, review_names=1),
        )
        json.dump(fake_plan, open(os.path.join(loc, "audio-plan.json"), "w"))
        json.dump(dict(
            made="2026-12-06", fingerprint="deadbeef", folder=rev_dir, warnings=["splice"],
            items=[dict(path="Test/clip.mp4", mode="splice", low_quality_match=False, upgrade=False, what="0-10s from prov", check="ok", clips=[])],
        ), open(os.path.join(rev_dir, "review.json"), "w"))

        # 4. Instantiate PySide6 GUI offscreen
        app = QApplication.instance() or QApplication([])
        win = NmaMainWindow(cfg_path=cfg_path)
        assert win.tabs.count() == 5

        # Default Android badge should be compatible (lossless img + passthrough vid + audio OFF)
        assert "Compatible" in win.lbl_android.text(), win.lbl_android.text()

        # Switch to unified_blk video -> Android badge stays compatible (DroidFS nma4 supports .nmb!)
        win._set_combo_data(win.cmb_vid_mode, "unified_blk")
        assert "Compatible" in win.lbl_android.text() and "nma4" in win.lbl_android.text(), win.lbl_android.text()
        assert "fps" in win.est_enc_val.text() and "fps" in win.est_dec_val.text(), (win.est_enc_val.text(), win.est_dec_val.text())
        assert win.banner_edge_warn.isHidden(), "No edge warning expected for native resolution Set 17"

        # Switch profile to portable_phone -> enables 0.5x SR and triggers Edge-Device Warning!
        win._set_combo_data(win.cmb_profile, "portable_phone")
        assert win.chk_img_downscale_sr.isChecked()
        assert win.cmb_vid_res.currentData() == "half_res_nref_sr"
        assert not win.banner_edge_warn.isHidden(), "Edge-device warning must show when 0.5x SR is enabled"

        # Switch back to hybrid_vault -> clears edge warning and keeps .nms audio enabled
        win._set_combo_data(win.cmb_profile, "hybrid_vault")
        assert not win.chk_img_downscale_sr.isChecked()
        assert win.chk_nms_enabled.isChecked() and win.chk_nms_art.isChecked()
        assert win.banner_edge_warn.isHidden(), "Hybrid Vault profile should have no edge warning"

        # Switch preset smallest -> updates chain=8, effort=9, min_gain=0
        win._set_combo_data(win.cmb_img_preset, "smallest")
        assert win.cmb_chain.currentData() == "8"
        assert win.sld_effort.value() == 9
        assert win.spn_min_gain.value() == 0

        # Quality tier good -> step=12.375
        win._set_combo_data(win.cmb_vid_quality, "good")
        assert abs(win.spn_vid_step.value() - 12.375) < 1e-6

        # Enable audio + splice + lowq -> banners visible, preflight blocks unconfirmed review
        win.chk_audio_enabled.setChecked(True)
        win.chk_audio_splice.setChecked(True)
        win.chk_audio_lowq.setChecked(True)
        win.save_ui_to_cfg()
        assert not win.banner_splice.isHidden()
        assert not win.banner_lowq.isHidden()

        warnings, blocking = nma_cfg.preflight_warnings(win.cfg)
        assert any("DroidFS" in w for w in warnings), warnings
        assert len(blocking) == 1 and "Audio review required" in blocking[0], blocking

        dlg = PreflightDialog("Build Vault", win.cfg, warnings, blocking, parent=win)
        assert dlg is not None
        dlg.close()

        # Verify shared models discovery works cleanly without crashing
        models = nma_cfg.list_shared_models(win.cfg)
        assert isinstance(models, list)

        win.close()
        app.processEvents()
        print(f"PASS all nma GUI & config checks ({len(models)} shared model/table artifacts discovered)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
