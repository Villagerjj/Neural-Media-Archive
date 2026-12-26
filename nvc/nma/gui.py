"""PySide6 Compression GUI for nma (Neural Media Archive).

Exposes every image, video, delta-dedup, shared-model, and audio option with
inline trade-off notes, warnings, a pre-encode preflight check, an interactive
audio review panel, and a live non-blocking job runner.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile

from PySide6.QtCore import QThread, Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nvc.imgarc import settings as img_settings
from nvc.nma import audio as nma_audio
from nvc.nma import config as nma_cfg

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NMA_SCRIPT = os.path.join(REPO_ROOT, "scripts", "nma.py")
IMGARC_SCRIPT = os.path.join(REPO_ROOT, "scripts", "imgarc.py")


def fmt_bytes(n):
    if n is None:
        return "-"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000.0 or unit == "TB":
            return f"{n:.2f} {unit}" if unit in ("GB", "TB") else f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000.0
    return f"{n:.2f} TB"


class CommandWorker(QThread):
    """Runs one subprocess command in its own process group, streaming output safely."""

    line = Signal(str)
    finished_rc = Signal(int, str)

    def __init__(self, cmd, label="", env=None, stdin_text=None):
        super().__init__()
        self.cmd = list(cmd)
        self.label = label or " ".join(self.cmd[:4])
        self.env = env
        self.stdin_text = stdin_text
        self._proc = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    def run(self):
        self.line.emit(f"$ {' '.join(self.cmd)}")
        try:
            self._proc = subprocess.Popen(
                self.cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE if self.stdin_text is not None else subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=self.env,
                start_new_session=True,
            )
            if self.stdin_text is not None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(self.stdin_text)
                    self._proc.stdin.flush()
                finally:
                    self._proc.stdin.close()
            if self._proc.stdout is not None:
                for raw in self._proc.stdout:
                    self.line.emit(raw.rstrip("\n"))
            rc = self._proc.wait()
            if self._cancelled:
                self.line.emit(f"[cancelled: {self.label}]")
            self.finished_rc.emit(rc, self.label)
        except Exception as ex:
            self.line.emit(f"[error launching command: {ex}]")
            self.finished_rc.emit(1, self.label)


class WarningBanner(QFrame):
    """Highlighted inline notice box (amber for warning, blue for info, red for blocker)."""

    STYLES = {
        "warn": ("#3a2c0a", "#d9a441", "#f8e3b0"),
        "info": ("#132a3e", "#4d9de0", "#d4e9fb"),
        "error": ("#3d1414", "#e05252", "#fad1d1"),
        "ok": ("#12321e", "#4caf50", "#d3f5d6"),
    }

    def __init__(self, text="", kind="warn", parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        lay.addWidget(self.label)
        self.set_kind(kind)

    def set_kind(self, kind):
        bg, border, fg = self.STYLES.get(kind, self.STYLES["warn"])
        self.setStyleSheet(
            f"WarningBanner {{ background-color: {bg}; border: 1px solid {border}; border-radius: 6px; }}"
            f"QLabel {{ color: {fg}; background: transparent; border: none; }}"
        )

    def set_text(self, text, kind=None):
        self.label.setText(text)
        if kind:
            self.set_kind(kind)


class PreflightDialog(QDialog):
    """Pre-encode review modal summarizing active settings, warnings, and any blockers."""

    def __init__(self, action_title, cfg, warnings, blocking, dry_run=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Preflight Check — {action_title}")
        self.resize(640, 460)
        lay = QVBoxLayout(self)

        head = QLabel(f"<b>Ready to run: {action_title}{' (DRY RUN)' if dry_run else ''}</b>")
        lay.addWidget(head)

        summary = QPlainTextEdit()
        summary.setReadOnly(True)
        summary.setMaximumHeight(165)
        lines = [
            f"Sources: {', '.join(cfg.get('sources', [])) or '(none)'}",
            f"Encrypted store: {cfg['cipher']}",
            f"Image tier: {cfg['image_mode']} (preset={cfg['img_preset']}, chain={cfg['img_chain']}, "
            f"cross_folder={cfg['img_cross_folder']}, effort={cfg['img_effort']}, jpeg={cfg['img_jpeg']}, dedup={cfg['img_dedup']})",
            f"Video tier: {cfg['video_mode']} (quality={cfg['video_quality']} step={cfg['video_step']}, "
            f"speed={cfg['video_speed']}, threads={cfg['video_threads']}, delta_dedup={cfg['video_delta_dedup']}, "
            f"periodic_keyframes={'ON ' + str(cfg['video_keyframe_sec']) + 's' if cfg['video_periodic_keyframes'] else 'OFF'})",
            f"Shared models: {'ON' if cfg['shared_model_enabled'] else 'OFF'} "
            f"(model={cfg['shared_model_id'] or 'auto'}, per_folder_lora={cfg['per_folder_lora']})",
            f"Audio dedup: {'ON' if cfg['audio_enabled'] else 'OFF'} "
            f"(splice={cfg['audio_splice']}, lowq={cfg['audio_lowq_match']}, excluded={len(cfg.get('audio_exclude', []))})",
        ]
        summary.setPlainText("\n".join(lines))
        lay.addWidget(summary)

        if blocking:
            lay.addWidget(WarningBanner("BLOCKED — resolve before encoding:\n• " + "\n• ".join(blocking), "error"))
        if warnings:
            lay.addWidget(WarningBanner("Warnings & Trade-offs:\n• " + "\n• ".join(warnings), "warn"))
        if not blocking and not warnings:
            lay.addWidget(WarningBanner("All checks clear. Full Android / DroidFS NMA compatibility active.", "ok"))

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_btn = btns.button(QDialogButtonBox.Ok)
        ok_btn.setText("Start Run" if not dry_run else "Start Dry Run")
        ok_btn.setEnabled(not blocking)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


class NmaMainWindow(QMainWindow):
    def __init__(self, cfg_path=None):
        super().__init__()
        self.cfg_path = cfg_path or nma_cfg.CFG_PATH()
        self.cfg = nma_cfg.load_cfg(self.cfg_path)
        self.worker = None
        self.mount_proc = None
        self._loading_ui = False
        self._review_data = None

        self.setWindowTitle("Neural Media Archive (NMA) — Compression & Vault Manager")
        self.resize(1180, 840)
        self._apply_style()

        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setSpacing(8)

        main.addWidget(self._build_top_bar())
        main.addWidget(self._build_live_estimator_bar())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_dashboard_tab(), "1. Dashboard & Profiles")
        self.tabs.addTab(self._build_images_tab(), "2. Images (.nml/.nmb) & Packages (.nmp)")
        self.tabs.addTab(self._build_video_tab(), "3. Video (.nmb) & Shared Models")
        self.tabs.addTab(self._build_audio_tab(), "4. Audio (.nms) & Soundtrack Dedup")
        self.tabs.addTab(self._build_jobs_tab(), "5. Jobs & Log")
        main.addWidget(self.tabs, 1)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage(f"Config: {self.cfg_path}")

        self._load_cfg_into_ui()
        self.refresh_state()

    def _apply_style(self):
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #3c424d;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QPushButton {
                padding: 5px 12px;
                border-radius: 4px;
            }
            QPushButton#primaryBtn {
                background-color: #2c6e49;
                color: #ffffff;
                font-weight: bold;
            }
            QPushButton#dangerBtn {
                background-color: #8b2635;
                color: #ffffff;
            }
        """)

    # ------------------------------------------------------------------ Top bar
    def _build_top_bar(self):
        box = QFrame()
        box.setFrameShape(QFrame.StyledPanel)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)

        self.lbl_store = QLabel("Store: ...")
        self.lbl_mount = QLabel("Mount: ...")
        self.lbl_android = QLabel("Android: ...")
        for w in (self.lbl_store, self.lbl_mount, self.lbl_android):
            w.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #262b33; color: #e2e8f0;")
            lay.addWidget(w)
        lay.addStretch(1)

        self.btn_init = QPushButton("Init Store")
        self.btn_open = QPushButton("Unlock")
        self.btn_mount = QPushButton("Mount View")
        self.btn_stamp = QPushButton("Stamp Sync Order")
        self.btn_close = QPushButton("Lock / Unmount")
        self.btn_refresh = QPushButton("Refresh")

        self.btn_init.clicked.connect(self.action_init_store)
        self.btn_open.clicked.connect(self.action_open_store)
        self.btn_mount.clicked.connect(self.action_toggle_mount)
        self.btn_stamp.clicked.connect(self.action_stamp_classes)
        self.btn_close.clicked.connect(self.action_close_store)
        self.btn_refresh.clicked.connect(self.refresh_state)

        for b in (self.btn_init, self.btn_open, self.btn_mount, self.btn_stamp, self.btn_close, self.btn_refresh):
            lay.addWidget(b)
        return box

    # ------------------------------------------------------------------ Live Estimator Bar
    def _build_live_estimator_bar(self):
        wrap = QFrame()
        wrap.setFrameShape(QFrame.StyledPanel)
        wrap.setStyleSheet("QFrame { background-color: #1b2028; border: 1px solid #353d49; border-radius: 6px; }")
        v = QVBoxLayout(wrap)
        v.setContentsMargins(10, 7, 10, 7)
        v.setSpacing(6)

        cards = QHBoxLayout()
        cards.setSpacing(8)

        def make_card(title):
            card = QFrame()
            card.setStyleSheet("QFrame { background: #232a35; border: 1px solid #3c4654; border-radius: 5px; }")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 5, 8, 5)
            cl.setSpacing(2)
            t = QLabel(title)
            t.setStyleSheet("color: #9aa5b1; font-size: 10px; font-weight: bold; border: none; background: transparent;")
            val = QLabel("—")
            val.setStyleSheet("color: #f1f5f9; font-size: 12px; font-weight: bold; border: none; background: transparent;")
            sub = QLabel("")
            sub.setStyleSheet("color: #cbd5e1; font-size: 10px; border: none; background: transparent;")
            sub.setWordWrap(True)
            cl.addWidget(t)
            cl.addWidget(val)
            cl.addWidget(sub)
            return card, val, sub

        c_size, self.est_size_val, self.est_size_sub = make_card("LIVE EST. SIZE & SAVINGS (88 GB VAULT REF)")
        c_enc, self.est_enc_val, self.est_enc_sub = make_card("LIVE EST. ENCODE SPEED (DESKTOP)")
        c_dec, self.est_dec_val, self.est_dec_sub = make_card("LIVE EST. DECODE SPEED (DESKTOP / ANDROID)")
        c_nms, self.est_nms_val, self.est_nms_sub = make_card("HI-FI AUDIO (.nms) & FORMAT STACK")

        for card in (c_size, c_enc, c_dec, c_nms):
            cards.addWidget(card, 1)
        v.addLayout(cards)

        self.banner_edge_warn = WarningBanner("", "ok")
        self.banner_edge_warn.setVisible(False)
        v.addWidget(self.banner_edge_warn)
        return wrap

    # ------------------------------------------------------------------ Tab 1: Dashboard
    def _build_dashboard_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # Profile selector (Custom encouraged!)
        prof_box = QGroupBox("Compression Profile (Profiles Set Defaults — Custom Tweaking Encouraged!)")
        pl = QVBoxLayout(prof_box)
        prow = QHBoxLayout()
        self.cmb_profile = QComboBox()
        for pid, pinfo in nma_cfg.PROFILES.items():
            self.cmb_profile.addItem(pinfo["label"], pid)
        self.cmb_profile.addItem("Custom Profile (mix any .nml / .nmb / .nms / .nmp settings)", "custom")
        self.cmb_profile.currentIndexChanged.connect(self._on_profile_selected)
        prow.addWidget(self.cmb_profile, 1)

        btn_save_prof = QPushButton("Save Custom Profile...")
        btn_load_prof = QPushButton("Load Profile...")
        btn_save_prof.clicked.connect(self.action_save_custom_profile)
        btn_load_prof.clicked.connect(self.action_load_custom_profile)
        prow.addWidget(btn_save_prof)
        prow.addWidget(btn_load_prof)
        pl.addLayout(prow)

        self.lbl_profile_desc = QLabel("")
        self.lbl_profile_desc.setWordWrap(True)
        self.lbl_profile_desc.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        pl.addWidget(self.lbl_profile_desc)
        lay.addWidget(prof_box)

        # Paths & Sources
        top_row = QHBoxLayout()

        paths_box = QGroupBox("Archive Paths")
        pf = QFormLayout(paths_box)
        self.ed_cipher = QLineEdit()
        self.ed_plain = QLineEdit()
        self.ed_view = QLineEdit()
        self.ed_cache = QLineEdit()
        for label, ed in (
            ("Encrypted store (Syncthing):", self.ed_cipher),
            ("Unlocked plain dir:", self.ed_plain),
            ("Read-only FUSE view:", self.ed_view),
            ("Local cache (unsynced):", self.ed_cache),
        ):
            row = QHBoxLayout()
            row.addWidget(ed, 1)
            br = QPushButton("...")
            br.setFixedWidth(34)
            br.clicked.connect(lambda _=False, e=ed: self._browse_dir(e))
            row.addWidget(br)
            pf.addRow(label, row)
        btn_save_paths = QPushButton("Save Paths")
        btn_save_paths.clicked.connect(self.save_ui_to_cfg)
        pf.addRow("", btn_save_paths)
        top_row.addWidget(paths_box, 3)

        src_box = QGroupBox("Source Folders (e.g. ~/Vault)")
        sl = QVBoxLayout(src_box)
        self.list_sources = QListWidget()
        sl.addWidget(self.list_sources, 1)
        sbtns = QHBoxLayout()
        b_add = QPushButton("Add Source...")
        b_rem = QPushButton("Remove Selected")
        b_add.clicked.connect(self.action_add_source)
        b_rem.clicked.connect(self.action_remove_source)
        sbtns.addWidget(b_add)
        sbtns.addWidget(b_rem)
        sl.addLayout(sbtns)
        top_row.addWidget(src_box, 2)
        lay.addLayout(top_row)

        # Primary Actions
        act_box = QGroupBox("Archive Compression & Maintenance Actions")
        al = QHBoxLayout(act_box)
        self.chk_dry_run = QCheckBox("Dry run (-n)")
        self.chk_dry_run.setToolTip("Preview what pack/repack/gc would do without writing objects or journals.")
        al.addWidget(self.chk_dry_run)

        self.btn_build = QPushButton("Build / Compress Vault")
        self.btn_build.setObjectName("primaryBtn")
        self.btn_update = QPushButton("Update")
        self.btn_prune = QPushButton("Update + Prune")
        self.btn_explain = QPushButton("Explain / Estimate")
        self.btn_verify = QPushButton("Verify")
        self.btn_repack = QPushButton("Repack")
        self.btn_gc = QPushButton("GC")

        self.btn_build.clicked.connect(lambda: self.action_run_archive_op("build"))
        self.btn_update.clicked.connect(lambda: self.action_run_archive_op("update"))
        self.btn_prune.clicked.connect(lambda: self.action_run_archive_op("update_prune"))
        self.btn_explain.clicked.connect(self.action_explain)
        self.btn_verify.clicked.connect(self.action_verify)
        self.btn_repack.clicked.connect(self.action_repack)
        self.btn_gc.clicked.connect(self.action_gc)

        for b in (self.btn_build, self.btn_update, self.btn_prune, self.btn_explain, self.btn_verify, self.btn_repack, self.btn_gc):
            al.addWidget(b)
        al.addStretch(1)
        lay.addWidget(act_box)

        # Stats + Sync Classes
        bot_row = QHBoxLayout()
        st_box = QGroupBox("Current Archive Summary")
        stl = QVBoxLayout(st_box)
        self.txt_stats = QPlainTextEdit()
        self.txt_stats.setReadOnly(True)
        self.txt_stats.setFont(QFont("monospace", 9))
        stl.addWidget(self.txt_stats)
        bot_row.addWidget(st_box, 3)

        cl_box = QGroupBox("Syncthing Pull-Order Classes")
        cll = QVBoxLayout(cl_box)
        self.tbl_classes = QTableWidget(0, 3)
        self.tbl_classes.setHorizontalHeaderLabels(["Class (sync order)", "Files / Links", "Stored Size"])
        self.tbl_classes.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_classes.setEditTriggers(QTableWidget.NoEditTriggers)
        cll.addWidget(self.tbl_classes)
        bot_row.addWidget(cl_box, 2)
        lay.addLayout(bot_row, 1)

        return tab

    # ------------------------------------------------------------------ Tab 2: Images & Delta Dedup
    def _build_images_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        tab = QWidget()
        lay = QVBoxLayout(tab)

        tier_box = QGroupBox("Image Format Mode (.nml Lossless vs .nmb Joint Lossy)")
        tf = QFormLayout(tier_box)
        self.cmb_img_mode = QComboBox()
        self.cmb_img_mode.addItem(".nml Lossless — Bit-exact delta-chained JXL + reversible JPEG (~50% of Lossless AVIF, DroidFS native)", "lossless")
        self.cmb_img_mode.addItem(".nmb Joint Lossy — Shared spiking block+neural codec (Set 17 SNN-Coeff + NRef v2 + delta dedup)", "unified_lossy")
        self.cmb_img_mode.currentIndexChanged.connect(self._on_setting_changed)
        tf.addRow("Image format:", self.cmb_img_mode)

        self.cmb_img_preset = QComboBox()
        self.cmb_img_preset.addItem("Balanced — chain=1, cross-folder=yes, effort=7 (~10.9 GB est., fast decode)", "balanced")
        self.cmb_img_preset.addItem("Smallest — chain=8, exhaustive, effort=9 (~9.9 GB est., ~6× slower encode)", "smallest")
        self.cmb_img_preset.addItem("Independent — chain=0, no cross-folder (~13.5 GB est., instant single-file decode)", "independent")
        self.cmb_img_preset.addItem("Custom", "custom")
        self.cmb_img_preset.currentIndexChanged.connect(self._on_img_preset_selected)
        tf.addRow("Delta preset:", self.cmb_img_preset)
        lay.addWidget(tier_box)

        delta_box = QGroupBox("Delta Deduping & Codec Knobs (imgarc.toml)")
        df = QFormLayout(delta_box)

        self.cmb_chain = QComboBox()
        for val, label in (
            ("0", "0 — Independent (every picture whole)"),
            ("1", "1 — Single-hop delta references (fast decode, balanced)"),
            ("4", "4 — 4-hop delta chains (strong series/variant savings)"),
            ("8", "8 — 8-hop delta chains (smallest)"),
            ("unlimited", "unlimited — Maximum delta chaining"),
        ):
            self.cmb_chain.addItem(label, val)
        self.cmb_chain.currentIndexChanged.connect(self._on_setting_changed)
        df.addRow("Reference chain depth:", self.cmb_chain)

        self.chk_cross_folder = QCheckBox("Allow cross-folder delta references (dedup variants across artist/favorite folders)")
        self.chk_cross_folder.stateChanged.connect(self._on_setting_changed)
        df.addRow("Cross-folder dedup:", self.chk_cross_folder)

        self.chk_img_dedup = QCheckBox("Whole-file SHA-256 deduplication (identical images/videos stored once as link records)")
        self.chk_img_dedup.stateChanged.connect(self._on_setting_changed)
        df.addRow("Whole-file dedup:", self.chk_img_dedup)

        self.cmb_search = QComboBox()
        for val in ("fast", "normal", "exhaustive"):
            self.cmb_search.addItem(val, val)
        self.cmb_search.currentIndexChanged.connect(self._on_setting_changed)
        df.addRow("Delta search thoroughness:", self.cmb_search)

        eff_row = QHBoxLayout()
        self.sld_effort = QSlider(Qt.Horizontal)
        self.sld_effort.setRange(1, 9)
        self.lbl_effort = QLabel("7")
        self.sld_effort.valueChanged.connect(lambda v: (self.lbl_effort.setText(str(v)), self._on_setting_changed()))
        eff_row.addWidget(self.sld_effort, 1)
        eff_row.addWidget(self.lbl_effort)
        df.addRow("JPEG XL effort (1–9):", eff_row)

        self.spn_min_gain = QSpinBox()
        self.spn_min_gain.setRange(0, 100)
        self.spn_min_gain.setSuffix(" %")
        self.spn_min_gain.valueChanged.connect(self._on_setting_changed)
        df.addRow("Minimum delta gain to chain:", self.spn_min_gain)

        self.cmb_png = QComboBox()
        self.cmb_png.addItem("pixels — Re-encode PNG pixels losslessly + keep metadata verbatim", "pixels")
        self.cmb_png.addItem("keep — Store original PNG bytes verbatim", "keep")
        self.cmb_png.currentIndexChanged.connect(self._on_setting_changed)
        df.addRow("PNG handling:", self.cmb_png)

        self.cmb_jpeg = QComboBox()
        self.cmb_jpeg.addItem("jxl — Reversible JPEG XL recompression (bit-exact JPEG rebuild, ~20% smaller)", "jxl")
        self.cmb_jpeg.addItem("keep — Store original JPEG bytes verbatim", "keep")
        self.cmb_jpeg.currentIndexChanged.connect(self._on_setting_changed)
        df.addRow("JPEG handling:", self.cmb_jpeg)

        self.chk_keep_xz = QCheckBox("Wrap raw byte objects with xz when it saves ≥ 5%")
        self.chk_keep_xz.stateChanged.connect(self._on_setting_changed)
        df.addRow("Raw-bytes xz:", self.chk_keep_xz)

        self.chk_img_downscale_sr = QCheckBox(
            "Store selected HD images at 0.5× resolution and 2× upscale with NRef v2 on decode (lossy; ~3× smaller, edge-heavy on budget phones)"
        )
        self.chk_img_downscale_sr.stateChanged.connect(self._on_setting_changed)
        df.addRow("0.5× store + NRef SR:", self.chk_img_downscale_sr)

        sr_scope_row = QHBoxLayout()
        self.cmb_img_sr_scope = QComboBox()
        self.cmb_img_sr_scope.addItem("Orphaned HD images only (no delta-dedup match — Recommended)", "orphans_hd")
        self.cmb_img_sr_scope.addItem("All HD images ≥ min edge", "hd_only")
        self.cmb_img_sr_scope.addItem("All images", "all")
        self.cmb_img_sr_scope.currentIndexChanged.connect(self._on_setting_changed)
        self.spn_img_sr_min_px = QSpinBox()
        self.spn_img_sr_min_px.setRange(256, 8192)
        self.spn_img_sr_min_px.setSingleStep(128)
        self.spn_img_sr_min_px.setSuffix(" px min edge")
        self.spn_img_sr_min_px.valueChanged.connect(self._on_setting_changed)
        sr_scope_row.addWidget(self.cmb_img_sr_scope, 1)
        sr_scope_row.addWidget(self.spn_img_sr_min_px)
        df.addRow("SR target scope:", sr_scope_row)

        self.chk_img_dejpeg = QCheckBox(
            "Apply NRef v2 1× JPEG de-artifacting on decode (cleans blocking on old lossy JPEGs; adds extra neural decode pass)"
        )
        self.chk_img_dejpeg.stateChanged.connect(self._on_setting_changed)
        df.addRow("JPEG de-artifacting:", self.chk_img_dejpeg)

        lay.addWidget(delta_box)

        cont_box = QGroupBox("Compound Packages (.nmp) & Non-Media Files (.kra, .pdf, .iso, programs)")
        cf = QFormLayout(cont_box)

        self.cmb_non_media = QComboBox()
        self.cmb_non_media.addItem("xz (LZMA2) — best lossless ratio for non-media / program files", "xz")
        self.cmb_non_media.addItem("raw — store non-media files verbatim (SHA-256 deduped)", "raw")
        self.cmb_non_media.currentIndexChanged.connect(self._on_setting_changed)
        cf.addRow("Non-media compression:", self.cmb_non_media)

        self.chk_unpack_kra = QCheckBox("Unpack Krita (.kra) & .zip/.cbz saves to deduplicate unchanged layers & compress previews")
        self.chk_unpack_kra.stateChanged.connect(self._on_setting_changed)
        cf.addRow("Krita (.kra) unpack:", self.chk_unpack_kra)

        self.chk_unpack_pdf = QCheckBox("Extract embedded raster images inside PDFs (experimental)")
        self.chk_unpack_pdf.stateChanged.connect(self._on_setting_changed)
        cf.addRow("PDF image unpack:", self.chk_unpack_pdf)

        self.spn_iso_depth = QSpinBox()
        self.spn_iso_depth.setRange(0, 3)
        self.spn_iso_depth.setToolTip("0 = store ISO as raw/xz; 1 = unpack ISO filesystem and compress inner media; 2+ = recurse into nested archives")
        self.spn_iso_depth.valueChanged.connect(self._on_setting_changed)
        cf.addRow("ISO unpack depth (0 = off):", self.spn_iso_depth)

        lay.addWidget(cont_box)

        self.banner_img_effect = WarningBanner("Save settings or apply them directly to an unlocked archive's imgarc.toml.", "info")
        lay.addWidget(self.banner_img_effect)

        btns = QHBoxLayout()
        b_save = QPushButton("Save Config")
        b_apply = QPushButton("Apply to Open Archive (imgarc set)")
        b_apply.setObjectName("primaryBtn")
        b_save.clicked.connect(self.save_ui_to_cfg)
        b_apply.clicked.connect(self.action_apply_imgarc_settings)
        btns.addWidget(b_save)
        btns.addWidget(b_apply)
        btns.addStretch(1)
        lay.addLayout(btns)
        lay.addStretch(1)

        scroll.setWidget(tab)
        return scroll

    # ------------------------------------------------------------------ Tab 3: Video & Shared Models
    def _build_video_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        tab = QWidget()
        lay = QVBoxLayout(tab)

        self.banner_video_android = WarningBanner("", "info")
        lay.addWidget(self.banner_video_android)

        vid_box = QGroupBox("Joint Video Codec (.nmb) & Quality")
        vf = QFormLayout(vid_box)

        self.cmb_vid_mode = QComboBox()
        self.cmb_vid_mode.addItem(".nmb Joint Neural+Block Codec (Set 17 SNN-Coeff + NRef v2 + delta dedup — DroidFS nma4 ready)", "unified_blk")
        self.cmb_vid_mode.addItem("Pass-through MP4 + SHA-256 & Remux-Twin Dedup (zero re-encoding, instant decode)", "passthrough")
        self.cmb_vid_mode.currentIndexChanged.connect(self._on_setting_changed)
        vf.addRow("Video format:", self.cmb_vid_mode)

        self.chk_vid_auto = QCheckBox("Auto-route per clip: raw/lossless → lossless .nmb, high-bitrate MP4 → .nmb, already-tiny clip → pass-through")
        self.chk_vid_auto.stateChanged.connect(self._on_setting_changed)
        vf.addRow("Auto-detect routing:", self.chk_vid_auto)

        self.cmb_vid_quality = QComboBox()
        self.cmb_vid_quality.addItem("Economy (step 27.25 — ~37–42 dB PSNR, smallest)", "economy")
        self.cmb_vid_quality.addItem("Good (step 12.375 — ~41–45 dB PSNR, high fidelity)", "good")
        self.cmb_vid_quality.addItem("Custom step", "custom")
        self.cmb_vid_quality.currentIndexChanged.connect(self._on_vid_quality_changed)
        vf.addRow("Quality tier:", self.cmb_vid_quality)

        self.spn_vid_step = QDoubleSpinBox()
        self.spn_vid_step.setRange(4.0, 80.0)
        self.spn_vid_step.setSingleStep(0.5)
        self.spn_vid_step.setDecimals(3)
        self.spn_vid_step.valueChanged.connect(self._on_setting_changed)
        vf.addRow("Quantization step:", self.spn_vid_step)

        self.cmb_vid_speed = QComboBox()
        self.cmb_vid_speed.addItem("All-Rounder (SNES v2 Champion — 88.5% AV1 w/ dedup, 2.3× faster than fast1 — Default)", "evolved_turbo")
        self.cmb_vid_speed.addItem("Fast Learner (SNES Max Speed — 98.3% AV1 w/ dedup, 2.9× faster than fast1)", "evolved_ultra")
        self.cmb_vid_speed.addItem("Slow & Steady (Reference fast1 — 87.3% AV1 w/ dedup, tightest fast search)", "fast1")
        self.cmb_vid_speed.addItem("evolved_turbo_v2 — SNES v2 alternate fast prior", "evolved_turbo_v2")
        self.cmb_vid_speed.addItem("fast0 — Mild pruning (whole leaf first)", "fast0")
        self.cmb_vid_speed.addItem("exhaustive — Reference full RD search (slowest, smallest)", "exhaustive")
        self.cmb_vid_speed.currentIndexChanged.connect(self._on_setting_changed)
        vf.addRow("Evolved prior profile:", self.cmb_vid_speed)

        self.spn_vid_threads = QSpinBox()
        self.spn_vid_threads.setRange(1, max(1, os.cpu_count() or 16))
        self.spn_vid_threads.valueChanged.connect(self._on_setting_changed)
        vf.addRow("CPU encoder threads:", self.spn_vid_threads)

        res_row = QHBoxLayout()
        self.cmb_vid_res = QComboBox()
        self.cmb_vid_res.addItem("Native source resolution (best clarity & phone decode speed)", "native")
        self.cmb_vid_res.addItem("Store 1080p at 540p + 14 KB NRef v3 W4A8 RE2 2× SR (mobile-fast 38.8–59 fps)", "540p_cap")
        self.cmb_vid_res.addItem("Store HD clips at 0.5× res, 2× super-resolve with NRef v2 on decode (4× fewer pixels; edge-heavy)", "half_res_nref_sr")
        self.cmb_vid_res.addItem("Store 1080p at 720p, upscale back to 1080p at decode (edge-heavy)", "720p_upscale_1080p")
        self.cmb_vid_res.currentIndexChanged.connect(self._on_setting_changed)
        self.spn_vid_sr_min_h = QSpinBox()
        self.spn_vid_sr_min_h.setRange(480, 4320)
        self.spn_vid_sr_min_h.setSingleStep(120)
        self.spn_vid_sr_min_h.setSuffix("p+ only")
        self.spn_vid_sr_min_h.valueChanged.connect(self._on_setting_changed)
        res_row.addWidget(self.cmb_vid_res, 1)
        res_row.addWidget(self.spn_vid_sr_min_h)
        vf.addRow("Resolution / SR policy:", res_row)

        self.chk_vid_wiener = QCheckBox("Enable Wiener restoration filter (+fmw; ~−1.2% PSNR, ~neutral SSIMULACRA 2)")
        self.chk_vid_wiener.stateChanged.connect(self._on_setting_changed)
        vf.addRow("Loop restoration:", self.chk_vid_wiener)
        lay.addWidget(vid_box)

        # Delta dedup & Seeking
        dd_box = QGroupBox("Video Delta Deduping & Seeking")
        ddf = QFormLayout(dd_box)

        self.chk_vid_delta = QCheckBox("Whole-file SHA-256 + remux-twin & variant-pair delta dedup")
        self.chk_vid_delta.stateChanged.connect(self._on_setting_changed)
        ddf.addRow("Delta dedup:", self.chk_vid_delta)

        self.chk_vid_xfile = QCheckBox("Allow cross-file / variant-pair reference slots (shared shots, credit rolls, -mus/-Fixed twins)")
        self.chk_vid_xfile.stateChanged.connect(self._on_setting_changed)
        ddf.addRow("Cross-file refs:", self.chk_vid_xfile)

        self.chk_vid_hints = QCheckBox("Use source codec SKIP/partition hints (H.264/HEVC/VP9/AV1) to speed up .nmb fast presets")
        self.chk_vid_hints.stateChanged.connect(self._on_setting_changed)
        ddf.addRow("Source codec hints:", self.chk_vid_hints)

        self.chk_scene_cuts = QCheckBox("Insert keyframes automatically at scene cuts (always recommended, measured free)")
        self.chk_scene_cuts.stateChanged.connect(self._on_setting_changed)
        ddf.addRow("Scene cuts:", self.chk_scene_cuts)

        kf_row = QHBoxLayout()
        self.chk_periodic_kf = QCheckBox("Insert periodic forced keyframes every")
        self.chk_periodic_kf.stateChanged.connect(self._on_setting_changed)
        self.spn_kf_sec = QSpinBox()
        self.spn_kf_sec.setRange(1, 120)
        self.spn_kf_sec.setSuffix(" s")
        self.spn_kf_sec.valueChanged.connect(self._on_setting_changed)
        kf_row.addWidget(self.chk_periodic_kf)
        kf_row.addWidget(self.spn_kf_sec)
        kf_row.addStretch(1)
        ddf.addRow("Periodic keyframes:", kf_row)

        lbl_kf = QLabel(nma_cfg.KEYFRAME_COST_NOTE)
        lbl_kf.setWordWrap(True)
        lbl_kf.setStyleSheet("color: #9aa5b1; font-size: 11px;")
        ddf.addRow("", lbl_kf)
        lay.addWidget(dd_box)

        # Shared neural models
        mod_box = QGroupBox("Shared Image+Video Neural Models & Per-Folder LoRAs")
        ml = QVBoxLayout(mod_box)
        mf = QFormLayout()
        self.chk_shared_model = QCheckBox("Use shared Vault-trained prediction (NRef v2) + spiking probability nets (SNN) across .nmb images & videos")
        self.chk_shared_model.stateChanged.connect(self._on_setting_changed)
        mf.addRow("Shared models:", self.chk_shared_model)

        self.cmb_pnet_id = QComboBox()
        self.cmb_pnet_id.addItem("Set 17 — SNN-Coeff + SNN-PNet (367.8 KB, −7.1%..−10.4%, multiply-free C11 — Recommended)", "17")
        self.cmb_pnet_id.addItem("Set 16 — SNN-PNet Decisions Only (180.4 KB, −3.5%..−5.9%, fastest mobile decode)", "16")
        self.cmb_pnet_id.addItem("Set 14 — Legacy Dense MLP (234 KB, slower Python/float — not recommended for mobile)", "14")
        self.cmb_pnet_id.addItem("0 — Off (classic static rANS tables only)", "0")
        self.cmb_pnet_id.currentIndexChanged.connect(self._on_setting_changed)
        mf.addRow("Probability network:", self.cmb_pnet_id)

        self.ed_model_id = QLineEdit()
        self.ed_model_id.setPlaceholderText("auto (latest passing registered model id)")
        self.ed_model_id.editingFinished.connect(self._on_setting_changed)
        mf.addRow("NRef model ID:", self.ed_model_id)

        self.chk_lora = QCheckBox("Enable per-folder LoRA adapters (stored in 'cargo' sync class, tens of KB per creator)")
        self.chk_lora.stateChanged.connect(self._on_setting_changed)
        mf.addRow("Per-folder LoRAs:", self.chk_lora)
        ml.addLayout(mf)

        self.tbl_models = QTableWidget(0, 4)
        self.tbl_models.setHorizontalHeaderLabels(["Type", "ID / File", "Size", "Notes / SHA"])
        self.tbl_models.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_models.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_models.setMaximumHeight(170)
        ml.addWidget(self.tbl_models)
        lay.addWidget(mod_box)

        b_save = QPushButton("Save Video & Model Settings")
        b_save.setObjectName("primaryBtn")
        b_save.clicked.connect(self.save_ui_to_cfg)
        lay.addWidget(b_save, 0, Qt.AlignLeft)
        lay.addStretch(1)

        scroll.setWidget(tab)
        return scroll

    # ------------------------------------------------------------------ Tab 4: Audio (.nms) & Soundtrack Dedup
    def _build_audio_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # Hi-Fi Lossless Audio Archive (.nms v3 — Android DroidFS nma5 Native!)
        nms_box = QGroupBox("Hi-Fi Lossless Audio Format (.nms v3 — Bit-Exact PCM + Album Art, DroidFS nma5 Native)")
        nl = QVBoxLayout(nms_box)
        self.chk_nms_enabled = QCheckBox("Compress FLAC / WAV music tracks into bit-exact .nms — plays natively as .flac in FUSE & DroidFS")
        self.chk_nms_enabled.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_enabled)

        self.chk_nms_v3 = QCheckBox("Use .nms v3 C11 core (LPC-48 + SILK gliding pitch + Stereo Cross + 2-Stage NLMS + Context rANS; beats FLAC-8 & WavPack at 30–60× RT)")
        self.chk_nms_v3.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_v3)

        self.chk_nms_art = QCheckBox("Preserve, deduplicate & compress integrated album art (FLAC PICTURE blocks + Vorbis tags restored 100% identically)")
        self.chk_nms_art.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_art)

        self.chk_nms_loop = QCheckBox("Detect exact/dithered long-range intra-track BGM loops (game OSTs shrink ~45–55% extra, 100% bit-exact PCM)")
        self.chk_nms_loop.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_loop)

        self.chk_nms_xtrack = QCheckBox("Deduplicate identical decoded PCM masters across albums/compilations (each track keeps its own tags & cover art)")
        self.chk_nms_xtrack.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_xtrack)

        self.chk_nms_stem = QCheckBox("Cross-track Vocal-over-Instrumental & Remaster delta (aligned FIR-9 subtraction — 73–82% of FLAC-8, bit-exact)")
        self.chk_nms_stem.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_stem)

        self.chk_nms_warp = QCheckBox("Parametric speed/pitch warp matching (Nightcore / Slowed / Speed Shoes / CD clock drift — ~35% of FLAC-8, bit-exact)")
        self.chk_nms_warp.stateChanged.connect(self._on_setting_changed)
        nl.addWidget(self.chk_nms_warp)
        lay.addWidget(nms_box)

        self.banner_audio_android = WarningBanner(nma_cfg.ANDROID_AUDIO_WARNING, "warn")
        lay.addWidget(self.banner_audio_android)

        opt_box = QGroupBox("Video Soundtrack Deduplication (Legacy Stage — OFF by Default for Android Safety)")
        ol = QVBoxLayout(opt_box)

        self.chk_audio_enabled = QCheckBox("Enable audio dedup stage (OFF by default — desktop mount only until DroidFS adds audio map support)")
        self.chk_audio_enabled.stateChanged.connect(self._on_audio_toggle)
        ol.addWidget(self.chk_audio_enabled)

        self.chk_audio_splice = QCheckBox("Allow partial-track splicing (shared intros / shorter better copy; requires preflight review)")
        self.chk_audio_splice.stateChanged.connect(self._on_audio_toggle)
        ol.addWidget(self.chk_audio_splice)

        self.banner_splice = WarningBanner(nma_audio.SPLICE_WARNING, "warn")
        self.banner_splice.setVisible(False)
        ol.addWidget(self.banner_splice)

        self.chk_audio_lowq = QCheckBox("Allow low-quality low-band matching (matches heavily degraded copies below 4 kHz; requires preflight review)")
        self.chk_audio_lowq.stateChanged.connect(self._on_audio_toggle)
        ol.addWidget(self.chk_audio_lowq)

        self.banner_lowq = WarningBanner(nma_audio.LOWQ_WARNING, "error")
        self.banner_lowq.setVisible(False)
        ol.addWidget(self.banner_lowq)

        # Actions row
        ab = QHBoxLayout()
        for label, fn in (
            ("Save Audio Toggles", self.action_save_audio_toggles),
            ("Scan Audio", lambda: self._run_nma(["audio", "scan"], "Audio scan")),
            ("Build Plan", lambda: self._run_nma(["audio", "plan"], "Audio plan")),
            ("Build Review Clips", lambda: self._run_nma(["audio", "review"], "Audio review")),
            ("Confirm Review", lambda: self._run_nma(["audio", "review", "--confirm"], "Confirm audio review")),
            ("Apply Stage", lambda: self._run_nma(["audio", "apply"], "Apply audio stage")),
            ("Audio GC", lambda: self._run_nma(["audio", "gc"], "Audio GC")),
            ("Turn Audio Off", lambda: self._run_nma(["audio", "off"], "Disable audio stage")),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(fn)
            ab.addWidget(btn)
        ol.addLayout(ab)
        lay.addWidget(opt_box)

        # Mid split: Status + Exclusions
        mid = QHBoxLayout()
        st_box = QGroupBox("Audio Stage Status")
        sl = QVBoxLayout(st_box)
        self.txt_audio_status = QPlainTextEdit()
        self.txt_audio_status.setReadOnly(True)
        self.txt_audio_status.setFont(QFont("monospace", 9))
        self.txt_audio_status.setMaximumHeight(110)
        sl.addWidget(self.txt_audio_status)
        mid.addWidget(st_box, 3)

        ex_box = QGroupBox("Excluded Archive Paths (Always Keep Own Audio)")
        exl = QVBoxLayout(ex_box)
        self.list_audio_excl = QListWidget()
        self.list_audio_excl.setMaximumHeight(85)
        exl.addWidget(self.list_audio_excl)
        exb = QHBoxLayout()
        b_ex_add = QPushButton("Add Path...")
        b_ex_rem = QPushButton("Remove")
        b_ex_add.clicked.connect(self.action_audio_exclude_add)
        b_ex_rem.clicked.connect(self.action_audio_exclude_remove)
        exb.addWidget(b_ex_add)
        exb.addWidget(b_ex_rem)
        exl.addLayout(exb)
        mid.addWidget(ex_box, 2)
        lay.addLayout(mid)

        # Review table
        rev_box = QGroupBox("Preflight Listening Review List (review.json)")
        rl = QVBoxLayout(rev_box)
        self.tbl_review = QTableWidget(0, 5)
        self.tbl_review.setHorizontalHeaderLabels(["Archive Path", "Mode", "Flags", "Details", "Check / Clips"])
        self.tbl_review.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_review.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_review.setEditTriggers(QTableWidget.NoEditTriggers)
        rl.addWidget(self.tbl_review, 1)

        rbtns = QHBoxLayout()
        b_play_a = QPushButton("Play Original Clip (A)")
        b_play_b = QPushButton("Play Archive Clip (B)")
        b_excl_sel = QPushButton("Exclude Selected File")
        b_open_dir = QPushButton("Open Review Folder")
        b_play_a.clicked.connect(lambda: self.action_play_review_clip("original"))
        b_play_b.clicked.connect(lambda: self.action_play_review_clip("archive"))
        b_excl_sel.clicked.connect(self.action_exclude_selected_review)
        b_open_dir.clicked.connect(self.action_open_review_folder)
        for b in (b_play_a, b_play_b, b_excl_sel, b_open_dir):
            rbtns.addWidget(b)
        rbtns.addStretch(1)
        rl.addLayout(rbtns)
        lay.addWidget(rev_box, 1)

        return tab

    # ------------------------------------------------------------------ Tab 5: Jobs & Log
    def _build_jobs_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        bar = QHBoxLayout()
        self.lbl_job = QLabel("Idle")
        self.prog = QProgressBar()
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        self.prog.setFixedWidth(180)
        self.btn_cancel = QPushButton("Cancel Job")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.action_cancel_job)
        b_clear = QPushButton("Clear Log")
        b_clear.clicked.connect(lambda: self.txt_log.clear())
        bar.addWidget(self.lbl_job, 1)
        bar.addWidget(self.prog)
        bar.addWidget(self.btn_cancel)
        bar.addWidget(b_clear)
        lay.addLayout(bar)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("monospace", 9))
        lay.addWidget(self.txt_log, 1)
        return tab

    # ------------------------------------------------------------------ Sync UI <-> Config
    def _set_combo_data(self, cmb, value):
        for i in range(cmb.count()):
            if str(cmb.itemData(i)) == str(value):
                cmb.setCurrentIndex(i)
                return

    def _load_cfg_into_ui(self):
        self._loading_ui = True
        try:
            c = self.cfg
            self.ed_cipher.setText(c["cipher"])
            self.ed_plain.setText(c["plain"])
            self.ed_view.setText(c["view"])
            self.ed_cache.setText(c["cache"])

            self.list_sources.clear()
            for s in c.get("sources", []):
                self.list_sources.addItem(s)

            # Profile
            self._set_combo_data(self.cmb_profile, c.get("profile", "custom"))

            # Images
            self._set_combo_data(self.cmb_img_mode, c["image_mode"])
            self._set_combo_data(self.cmb_img_preset, c["img_preset"])
            self._set_combo_data(self.cmb_chain, str(c["img_chain"]))
            self.chk_cross_folder.setChecked(bool(c["img_cross_folder"]))
            self.chk_img_dedup.setChecked(bool(c["img_dedup"]))
            self._set_combo_data(self.cmb_search, c["img_search"])
            self.sld_effort.setValue(int(c["img_effort"]))
            self.lbl_effort.setText(str(int(c["img_effort"])))
            self.spn_min_gain.setValue(int(c["img_min_gain"]))
            self._set_combo_data(self.cmb_png, c["img_png"])
            self._set_combo_data(self.cmb_jpeg, c["img_jpeg"])
            self.chk_keep_xz.setChecked(bool(c["img_keep_xz"]))
            self.chk_img_downscale_sr.setChecked(bool(c.get("img_downscale_sr", False)))
            self._set_combo_data(self.cmb_img_sr_scope, c.get("img_sr_scope", "orphans_hd"))
            self.spn_img_sr_min_px.setValue(int(c.get("img_sr_min_px", 1200)))
            self.chk_img_dejpeg.setChecked(bool(c.get("img_dejpeg_decode", False)))
            self._set_combo_data(self.cmb_non_media, c.get("non_media_codec", "xz"))
            self.chk_unpack_kra.setChecked(bool(c.get("unpack_kra", True)))
            self.chk_unpack_pdf.setChecked(bool(c.get("unpack_pdf", False)))
            self.spn_iso_depth.setValue(int(c.get("iso_unpack_depth", 0)))

            # Video & Models
            self._set_combo_data(self.cmb_vid_mode, c["video_mode"])
            self.chk_vid_auto.setChecked(bool(c.get("video_auto_mode", True)))
            self._set_combo_data(self.cmb_vid_quality, c["video_quality"])
            self.spn_vid_step.setValue(float(c["video_step"]))
            self._set_combo_data(self.cmb_vid_speed, c["video_speed"])
            self.spn_vid_threads.setValue(int(c["video_threads"]))
            self._set_combo_data(self.cmb_vid_res, c["video_resolution"])
            self.spn_vid_sr_min_h.setValue(int(c.get("video_sr_min_h", 1080)))
            self.chk_vid_wiener.setChecked(bool(c["video_wiener"]))
            self.chk_vid_delta.setChecked(bool(c["video_delta_dedup"]))
            self.chk_vid_xfile.setChecked(bool(c["video_cross_file_refs"]))
            self.chk_vid_hints.setChecked(bool(c.get("video_source_hints", True)))
            self.chk_scene_cuts.setChecked(bool(c["video_scene_cuts"]))
            self.chk_periodic_kf.setChecked(bool(c["video_periodic_keyframes"]))
            self.spn_kf_sec.setValue(int(c["video_keyframe_sec"]))
            self.chk_shared_model.setChecked(bool(c["shared_model_enabled"]))
            self._set_combo_data(self.cmb_pnet_id, str(c.get("shared_pnet_id", 17)))
            self.ed_model_id.setText(str(c.get("shared_model_id", "")))
            self.chk_lora.setChecked(bool(c["per_folder_lora"]))

            # Audio (.nms + legacy soundtrack dedup)
            self.chk_nms_enabled.setChecked(bool(c.get("nms_enabled", True)))
            self.chk_nms_v3.setChecked(bool(c.get("nms_v3_codec", True)))
            self.chk_nms_art.setChecked(bool(c.get("nms_album_art_dedup", True)))
            self.chk_nms_loop.setChecked(bool(c.get("nms_loop_dedup", True)))
            self.chk_nms_xtrack.setChecked(bool(c.get("nms_cross_track_dedup", True)))
            self.chk_nms_stem.setChecked(bool(c.get("nms_stem_remaster_dedup", True)))
            self.chk_nms_warp.setChecked(bool(c.get("nms_warp_remix_dedup", True)))
            self.chk_audio_enabled.setChecked(bool(c.get("audio_enabled", False)))
            self.chk_audio_splice.setChecked(bool(c.get("audio_splice", False)))
            self.chk_audio_lowq.setChecked(bool(c.get("audio_lowq_match", False)))
            self.list_audio_excl.clear()
            for p in c.get("audio_exclude", []):
                self.list_audio_excl.addItem(p)
        finally:
            self._loading_ui = False
        self._update_dynamic_banners()

    def collect_ui_cfg(self):
        c = dict(self.cfg)
        c["cipher"] = self.ed_cipher.text().strip() or c["cipher"]
        c["plain"] = self.ed_plain.text().strip() or c["plain"]
        c["view"] = self.ed_view.text().strip() or c["view"]
        c["cache"] = self.ed_cache.text().strip() or c["cache"]
        c["sources"] = [self.list_sources.item(i).text() for i in range(self.list_sources.count())]

        c["profile"] = self.cmb_profile.currentData() or "custom"
        c["image_mode"] = self.cmb_img_mode.currentData()
        c["img_preset"] = self.cmb_img_preset.currentData()
        ch = self.cmb_chain.currentData()
        c["img_chain"] = ch if ch == "unlimited" else int(ch)
        c["img_cross_folder"] = self.chk_cross_folder.isChecked()
        c["img_dedup"] = self.chk_img_dedup.isChecked()
        c["img_search"] = self.cmb_search.currentData()
        c["img_effort"] = int(self.sld_effort.value())
        c["img_min_gain"] = int(self.spn_min_gain.value())
        c["img_png"] = self.cmb_png.currentData()
        c["img_jpeg"] = self.cmb_jpeg.currentData()
        c["img_keep_xz"] = self.chk_keep_xz.isChecked()
        c["img_downscale_sr"] = self.chk_img_downscale_sr.isChecked()
        c["img_sr_scope"] = self.cmb_img_sr_scope.currentData()
        c["img_sr_min_px"] = int(self.spn_img_sr_min_px.value())
        c["img_dejpeg_decode"] = self.chk_img_dejpeg.isChecked()
        c["non_media_codec"] = self.cmb_non_media.currentData()
        c["unpack_kra"] = self.chk_unpack_kra.isChecked()
        c["unpack_pdf"] = self.chk_unpack_pdf.isChecked()
        c["iso_unpack_depth"] = int(self.spn_iso_depth.value())

        c["video_mode"] = self.cmb_vid_mode.currentData()
        c["video_auto_mode"] = self.chk_vid_auto.isChecked()
        c["video_quality"] = self.cmb_vid_quality.currentData()
        c["video_step"] = round(float(self.spn_vid_step.value()), 3)
        c["video_speed"] = self.cmb_vid_speed.currentData()
        c["video_threads"] = int(self.spn_vid_threads.value())
        c["video_resolution"] = self.cmb_vid_res.currentData()
        c["video_sr_min_h"] = int(self.spn_vid_sr_min_h.value())
        c["video_wiener"] = self.chk_vid_wiener.isChecked()
        c["video_delta_dedup"] = self.chk_vid_delta.isChecked()
        c["video_cross_file_refs"] = self.chk_vid_xfile.isChecked()
        c["video_source_hints"] = self.chk_vid_hints.isChecked()
        c["video_scene_cuts"] = self.chk_scene_cuts.isChecked()
        c["video_periodic_keyframes"] = self.chk_periodic_kf.isChecked()
        c["video_keyframe_sec"] = int(self.spn_kf_sec.value())
        c["shared_model_enabled"] = self.chk_shared_model.isChecked()
        c["shared_pnet_id"] = int(self.cmb_pnet_id.currentData() or 0)
        c["shared_model_id"] = self.ed_model_id.text().strip()
        c["per_folder_lora"] = self.chk_lora.isChecked()

        c["nms_enabled"] = self.chk_nms_enabled.isChecked()
        c["nms_v3_codec"] = self.chk_nms_v3.isChecked()
        c["nms_album_art_dedup"] = self.chk_nms_art.isChecked()
        c["nms_loop_dedup"] = self.chk_nms_loop.isChecked()
        c["nms_cross_track_dedup"] = self.chk_nms_xtrack.isChecked()
        c["nms_stem_remaster_dedup"] = self.chk_nms_stem.isChecked()
        c["nms_warp_remix_dedup"] = self.chk_nms_warp.isChecked()
        c["audio_enabled"] = self.chk_audio_enabled.isChecked()
        c["audio_splice"] = self.chk_audio_splice.isChecked()
        c["audio_lowq_match"] = self.chk_audio_lowq.isChecked()
        c["audio_exclude"] = [self.list_audio_excl.item(i).text() for i in range(self.list_audio_excl.count())]
        return c

    def save_ui_to_cfg(self):
        self.cfg = self.collect_ui_cfg()
        nma_cfg.save_cfg(self.cfg, self.cfg_path)
        self._update_dynamic_banners()
        self.status_bar.showMessage(f"Saved config to {self.cfg_path}", 4000)

    def _on_profile_selected(self):
        if self._loading_ui:
            return
        pid = self.cmb_profile.currentData()
        if pid in nma_cfg.PROFILES:
            self.cfg = nma_cfg.apply_profile(self.collect_ui_cfg(), pid)
            self._load_cfg_into_ui()
        else:
            self._update_dynamic_banners()

    def action_save_custom_profile(self):
        c = self.collect_ui_cfg()
        fp, _ = QFileDialog.getSaveFileName(self, "Save Custom NMA Profile", os.path.expanduser("~/.config/nma/custom-profile.json"), "JSON (*.json)")
        if not fp:
            return
        profile_keys = [k for k in nma_cfg.DEFAULT if k not in ("cipher", "plain", "view", "cache", "sources")]
        payload = {k: c.get(k) for k in profile_keys}
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self.status_bar.showMessage(f"Saved custom profile to {fp}", 4000)

    def action_load_custom_profile(self):
        fp, _ = QFileDialog.getOpenFileName(self, "Load Custom NMA Profile", os.path.expanduser("~/.config/nma"), "JSON (*.json)")
        if not fp:
            return
        try:
            data = json.load(open(fp, "r", encoding="utf-8"))
            c = self.collect_ui_cfg()
            for k, v in data.items():
                if k in nma_cfg.DEFAULT and k not in ("cipher", "plain", "view", "cache", "sources"):
                    c[k] = v
            c["profile"] = "custom"
            self.cfg = c
            self._load_cfg_into_ui()
            self.status_bar.showMessage(f"Loaded custom profile from {fp}", 4000)
        except Exception as ex:
            QMessageBox.warning(self, "Load Profile Failed", str(ex))

    def _on_img_preset_selected(self):
        if self._loading_ui:
            return
        preset = self.cmb_img_preset.currentData()
        if preset in img_settings.PRESETS:
            p = img_settings.PRESETS[preset]
            self._loading_ui = True
            try:
                self._set_combo_data(self.cmb_chain, str(p.get("chain", 1)))
                self.chk_cross_folder.setChecked(p.get("cross_folder", "yes") == "yes")
                self._set_combo_data(self.cmb_search, p.get("search", "normal"))
                self.sld_effort.setValue(int(p.get("effort", 7)))
                self.lbl_effort.setText(str(int(p.get("effort", 7))))
                self.spn_min_gain.setValue(int(p.get("min_gain", 10)))
            finally:
                self._loading_ui = False
        self._on_setting_changed()

    def _on_vid_quality_changed(self):
        if self._loading_ui:
            return
        q = self.cmb_vid_quality.currentData()
        if q == "good":
            self.spn_vid_step.setValue(12.375)
        elif q == "economy":
            self.spn_vid_step.setValue(27.25)
        self._on_setting_changed()

    def _on_audio_toggle(self):
        if self._loading_ui:
            return
        self._update_dynamic_banners()

    def _on_setting_changed(self):
        if self._loading_ui:
            return
        self._update_dynamic_banners()

    def _update_dynamic_banners(self):
        c = self.collect_ui_cfg()
        est = nma_cfg.estimate_config_impact(c)

        # Profile description
        pid = c.get("profile", "custom")
        if pid in nma_cfg.PROFILES:
            self.lbl_profile_desc.setText(nma_cfg.PROFILES[pid]["description"])
        else:
            self.lbl_profile_desc.setText(
                "Custom configuration active — mix any .nml (lossless images), .nmb (joint lossy images+video), "
                ".nms (Hi-Fi audio), and .nmp (packages) settings, and save your own reusable profile JSON."
            )

        # Enable/disable dependent scoping controls cleanly
        sr_img = bool(c.get("img_downscale_sr", False))
        self.cmb_img_sr_scope.setEnabled(sr_img)
        self.spn_img_sr_min_px.setEnabled(sr_img)
        self.spn_vid_sr_min_h.setEnabled(c.get("video_resolution", "native") != "native")
        nms_on = bool(c.get("nms_enabled", True))
        for w in (self.chk_nms_v3, self.chk_nms_art, self.chk_nms_loop, self.chk_nms_xtrack, self.chk_nms_stem, self.chk_nms_warp):
            w.setEnabled(nms_on)

        # Live Estimator Cards
        self.est_size_val.setText(f"~{est['total_gb']:.1f} GB  ({est['pct_of_ref']:.0f}% of {est['ref_label']})")
        self.est_size_sub.setText(f"{est['pct_of_raw']:.0f}% of 88 GB raw · img ~{est['img_gb']:.1f} GB + vid ~{est['vid_gb']:.1f} GB")

        if c["video_mode"] == "passthrough":
            self.est_enc_val.setText("Instant pass-through (~15 min)")
            self.est_enc_sub.setText(f"Images only (.nml effort={c['img_effort']}) + SHA-256 MP4 dedup")
        else:
            hrs = est["enc_hours"]
            t_str = f"~{hrs:.1f} hrs" if hrs < 48 else f"~{hrs/24.0:.1f} days"
            hint_tag = "+hints" if c.get("video_source_hints") else "no-hints"
            self.est_enc_val.setText(f"~{est['enc_fps']:.1f} fps @ 720p ({t_str})")
            self.est_enc_sub.setText(f"{c['video_speed']} · {c['video_threads']}T · {hint_tag}")

        self.est_dec_val.setText(f"Desktop ~{est['dec_desk_fps']:.1f} fps · Phone ~{est['dec_phone_fps']:.1f} fps")
        pnet_lbl = f"Set {c.get('shared_pnet_id', 17)}" if c.get("shared_model_enabled", True) else "pnet OFF"
        sr_tag = " + NRef SR" if (sr_img or c.get("video_resolution") != "native") else ""
        self.est_dec_sub.setText(f"720p .nmb C++ libblkdec ({pnet_lbl}{sr_tag})")

        self.est_nms_val.setText(est["nms_summary"])
        art_tag = "art dedup ON" if (nms_on and c.get("nms_album_art_dedup", True)) else "art raw"
        loop_tag = "loops ON" if (nms_on and c.get("nms_loop_dedup", True)) else "loops OFF"
        self.est_nms_sub.setText(f".nml + .nmb + .nms ({art_tag}, {loop_tag}) + .nmp")

        # Edge-device warning banner inside live estimator
        if est["edge_warnings"]:
            self.banner_edge_warn.set_text(" • ".join(est["edge_warnings"]), est["edge_level"])
            self.banner_edge_warn.setVisible(True)
        else:
            self.banner_edge_warn.setVisible(False)

        # Video Android pill + banner
        if c["video_mode"] == "unified_blk":
            pnet_id = int(c.get("shared_pnet_id", 17) or 0) if c.get("shared_model_enabled", True) else 0
            self.banner_video_android.set_text(
                f"Joint .nmb neural+block video (NVBV0001 + Set {pnet_id} SNN-Coeff + LOAD_FILE delta): supported on desktop `nma mount` "
                "AND Android `DroidFS-v2.3.2-nma4` (native C11/C++17 libblkdec linked in APK).",
                "ok" if pnet_id != 14 else "warn",
            )
        else:
            self.banner_video_android.set_text(
                "Pass-through MP4 + SHA-256 & remux-twin dedup: streams directly in DroidFS NMA on Android with instant seeking.",
                "ok",
            )
        # Audio warnings
        au_on = c["audio_enabled"]
        self.chk_audio_splice.setEnabled(au_on)
        self.chk_audio_lowq.setEnabled(au_on)
        self.banner_splice.setVisible(au_on and c["audio_splice"])
        self.banner_lowq.setVisible(au_on and c["audio_lowq_match"])

        # Top Android badge
        android_ok = (c["image_mode"] == "lossless") and (not c["audio_enabled"]) and (int(c.get("shared_pnet_id", 17) or 0) != 14)
        if android_ok:
            tags = []
            if c["video_mode"] == "unified_blk":
                tags.append(".nmb")
            if nms_on:
                tags.append(".nms")
            extra = f" (DroidFS nma4: {'+'.join(tags)})" if tags else ""
            self.lbl_android.setText(f"Android DroidFS: Compatible{extra}")
            self.lbl_android.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #164428; color: #d3f5d6;")
        else:
            reasons = []
            if c["image_mode"] != "lossless":
                reasons.append("lossy .nmb img")
            if c["audio_enabled"]:
                reasons.append("legacy audio stage")
            if int(c.get("shared_pnet_id", 17) or 0) == 14:
                reasons.append("Set 14 MLP")
            self.lbl_android.setText(f"Android DroidFS: Check ({', '.join(reasons)})")
            self.lbl_android.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #4a340b; color: #f8e3b0;")

    # ------------------------------------------------------------------ State refresh
    def refresh_state(self):
        self.cfg = nma_cfg.load_cfg(self.cfg_path)
        snap = nma_cfg.archive_snapshot(self.cfg)

        if snap["store_open"]:
            self.lbl_store.setText("Store: UNLOCKED")
            self.lbl_store.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #164428; color: #d3f5d6;")
        elif snap["store_init"]:
            self.lbl_store.setText("Store: LOCKED")
            self.lbl_store.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #4a340b; color: #f8e3b0;")
        else:
            self.lbl_store.setText("Store: NOT INITIALIZED")
            self.lbl_store.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #521b1b; color: #fad1d1;")

        if snap["view_mounted"]:
            self.lbl_mount.setText(f"View: MOUNTED ({self.cfg['view']})")
            self.lbl_mount.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #164428; color: #d3f5d6;")
            self.btn_mount.setText("Unmount View")
        else:
            self.lbl_mount.setText("View: UNMOUNTED")
            self.lbl_mount.setStyleSheet("padding: 3px 8px; border-radius: 4px; background: #262b33; color: #cbd5e1;")
            self.btn_mount.setText("Mount View")

        self.btn_init.setEnabled(not snap["store_init"])
        self.btn_open.setEnabled(snap["store_init"] and not snap["store_open"])
        self.btn_mount.setEnabled(snap["store_open"])
        self.btn_stamp.setEnabled(snap["archive_ready"])

        # Stats summary
        lines = []
        if not snap["store_open"]:
            lines.append("Store is locked. Click 'Unlock' to inspect archive stats, settings, and audio review.")
        elif snap["error"]:
            lines.append(f"Error reading archive: {snap['error']}")
        elif not snap["archive_ready"]:
            lines.append("Store is unlocked, but no imgarc archive exists yet. Click 'Build / Compress Vault' to start.")
        else:
            st = snap["stats"] or {}
            lines.append(f"Archive root: {self.cfg['plain']}")
            lines.append(f"Total names:  {st.get('names', 0):,}")
            if "stored_bytes" in st or "stored" in st:
                stored = st.get("stored_bytes", st.get("stored", 0))
                raw = st.get("raw_bytes", st.get("source_bytes", st.get("original", 0)))
                lines.append(f"Stored size:  {fmt_bytes(stored)}")
                if raw:
                    lines.append(f"Source size:  {fmt_bytes(raw)}  (ratio: {100.0 * stored / raw:.1f}%)")
            if snap["imgarc_defaults"]:
                d = snap["imgarc_defaults"]
                lines.append(
                    "Active imgarc.toml: "
                    + ", ".join(f"{k}={img_settings.show(k, d[k])}" for k in ("chain", "cross_folder", "search", "effort", "jpeg", "png", "dedup") if k in d)
                )
        self.txt_stats.setPlainText("\n".join(lines))

        # Sync classes table
        self.tbl_classes.setRowCount(len(snap["class_rows"]))
        for r, (cl, cnt, sz) in enumerate(snap["class_rows"]):
            self.tbl_classes.setItem(r, 0, QTableWidgetItem(cl))
            self.tbl_classes.setItem(r, 1, QTableWidgetItem(f"{cnt:,}"))
            self.tbl_classes.setItem(r, 2, QTableWidgetItem(fmt_bytes(sz) if sz else "-"))

        # Models table
        models = nma_cfg.list_shared_models(self.cfg)
        self.tbl_models.setRowCount(len(models))
        for r, m in enumerate(models):
            self.tbl_models.setItem(r, 0, QTableWidgetItem(m["kind"]))
            self.tbl_models.setItem(r, 1, QTableWidgetItem(m["id"]))
            self.tbl_models.setItem(r, 2, QTableWidgetItem(fmt_bytes(m["size_bytes"])))
            self.tbl_models.setItem(r, 3, QTableWidgetItem(m["note"] or m["sha256"]))

        # Audio status + review table
        self.txt_audio_status.setPlainText(snap["audio_status"] or "Store locked.")
        self._review_data = snap["review_data"]
        items = (self._review_data or {}).get("items", [])
        self.tbl_review.setRowCount(len(items))
        for r, e in enumerate(items):
            flags = []
            if e.get("low_quality_match"):
                flags.append("LOWQ")
            if e.get("upgrade"):
                flags.append("UPGRADE")
            if e.get("error"):
                flags.append("ERROR")
            self.tbl_review.setItem(r, 0, QTableWidgetItem(e.get("path", "")))
            self.tbl_review.setItem(r, 1, QTableWidgetItem(e.get("mode", "")))
            self.tbl_review.setItem(r, 2, QTableWidgetItem(", ".join(flags) or "ok"))
            self.tbl_review.setItem(r, 3, QTableWidgetItem(e.get("what", "")))
            chk = e.get("check") or (f"FAILED: {e.get('error')}" if e.get("error") else "")
            self.tbl_review.setItem(r, 4, QTableWidgetItem(f"{len(e.get('clips', []))} clip(s) | {chk}"))

        self._update_dynamic_banners()

    # ------------------------------------------------------------------ Subprocess runner
    def _env(self):
        env = dict(os.environ)
        env["NMA_CONFIG"] = self.cfg_path
        return env

    def _run_cmd(self, cmd, label, stdin_text=None, switch_tab=True):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(self, "Job Busy", "A job is already running. Wait for it or cancel it first.")
            return False
        if switch_tab:
            self.tabs.setCurrentIndex(4)
        self.lbl_job.setText(f"Running: {label}")
        self.prog.setRange(0, 0)
        self.btn_cancel.setEnabled(True)
        self.worker = CommandWorker(cmd, label=label, env=self._env(), stdin_text=stdin_text)
        self.worker.line.connect(self._append_log)
        self.worker.finished_rc.connect(self._on_job_done)
        self.worker.start()
        return True

    def _run_nma(self, args, label):
        self.save_ui_to_cfg()
        return self._run_cmd([sys.executable, "-W", "ignore", "-u", NMA_SCRIPT, *args], label)

    def _run_imgarc(self, args, label):
        self.save_ui_to_cfg()
        os.makedirs(self.cfg["cache"], exist_ok=True)
        cmd = [sys.executable, "-W", "ignore", "-u", IMGARC_SCRIPT, "-a", self.cfg["plain"], "--cache", self.cfg["cache"]]
        if self.chk_dry_run.isChecked():
            cmd.append("-n")
        cmd.extend(args)
        return self._run_cmd(cmd, label)

    def _append_log(self, text):
        self.txt_log.appendPlainText(text)
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_job_done(self, rc, label):
        self.prog.setRange(0, 1)
        self.prog.setValue(1 if rc == 0 else 0)
        self.btn_cancel.setEnabled(False)
        status = "DONE" if rc == 0 else f"FAILED (exit {rc})"
        self.lbl_job.setText(f"{label}: {status}")
        self._append_log(f"=== {label}: {status} ===")
        self.refresh_state()

    def action_cancel_job(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()

    # ------------------------------------------------------------------ Actions
    def _browse_dir(self, edit):
        d = QFileDialog.getExistingDirectory(self, "Select Folder", edit.text() or os.path.expanduser("~"))
        if d:
            edit.setText(d)

    def action_add_source(self):
        d = QFileDialog.getExistingDirectory(self, "Add Source Folder", os.path.expanduser("~/Vault"))
        if not d:
            return
        d = os.path.realpath(d)
        existing = [self.list_sources.item(i).text() for i in range(self.list_sources.count())]
        if d not in existing:
            self.list_sources.addItem(d)
            self.save_ui_to_cfg()

    def action_remove_source(self):
        for item in self.list_sources.selectedItems():
            self.list_sources.takeItem(self.list_sources.row(item))
        self.save_ui_to_cfg()

    def action_init_store(self):
        self.save_ui_to_cfg()
        if nma_cfg.store_initialized(self.cfg):
            QMessageBox.information(self, "Already Initialized", f"{self.cfg['cipher']} already has gocryptfs.conf.")
            return
        pw1, ok1 = QInputDialog.getText(self, "Init Encrypted Store", "Choose a new gocryptfs password:", QLineEdit.Password)
        if not ok1 or not pw1:
            return
        pw2, ok2 = QInputDialog.getText(self, "Confirm Password", "Re-enter the password:", QLineEdit.Password)
        if not ok2 or pw1 != pw2:
            QMessageBox.warning(self, "Mismatch", "Passwords did not match.")
            return
        os.makedirs(self.cfg["cipher"], exist_ok=True)
        self._run_cmd(
            ["gocryptfs", "-init", "-plaintextnames", self.cfg["cipher"]],
            "Init gocryptfs store",
            stdin_text=pw1 + "\n" + pw2 + "\n",
        )

    def action_open_store(self):
        self.save_ui_to_cfg()
        if nma_cfg.is_mounted(self.cfg["plain"]):
            self.refresh_state()
            return
        pw, ok = QInputDialog.getText(self, "Unlock Store", f"Password for {self.cfg['cipher']}:", QLineEdit.Password)
        if not ok or not pw:
            return
        os.makedirs(self.cfg["plain"], exist_ok=True)
        self._run_cmd(["gocryptfs", self.cfg["cipher"], self.cfg["plain"]], "Unlock store", stdin_text=pw + "\n")

    def action_close_store(self):
        if self.mount_proc is not None and self.mount_proc.poll() is None:
            subprocess.run(["fusermount3", "-u", self.cfg["view"]], check=False)
            self.mount_proc = None
        self._run_nma(["close"], "Unmount & lock store")

    def action_toggle_mount(self):
        self.save_ui_to_cfg()
        if nma_cfg.is_mounted(self.cfg["view"]):
            self._run_cmd(["fusermount3", "-u", self.cfg["view"]], "Unmount view")
            return
        if not nma_cfg.is_mounted(self.cfg["plain"]):
            QMessageBox.warning(self, "Store Locked", "Unlock the store first.")
            return
        os.makedirs(self.cfg["view"], exist_ok=True)
        self.mount_proc = subprocess.Popen(
            [sys.executable, "-W", "ignore", "-u", NMA_SCRIPT, "mount", self.cfg["view"]],
            env=self._env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._append_log(f"Started FUSE view at {self.cfg['view']} (pid {self.mount_proc.pid})")
        QTimer.singleShot(800, self.refresh_state)

    def action_stamp_classes(self):
        self._run_nma(["classes", "--stamp"], "Stamp Syncthing pull order")

    def action_apply_imgarc_settings(self):
        self.save_ui_to_cfg()
        if not nma_cfg.is_mounted(self.cfg["plain"]):
            QMessageBox.warning(self, "Store Locked", "Unlock the store first to apply settings to imgarc.toml.")
            return
        if not nma_cfg.archive_initialized(self.cfg):
            self._run_imgarc(["init"], "Init imgarc archive")
            return
        self._run_imgarc(["set", *nma_cfg.imgarc_kv_args(self.cfg)], "Apply imgarc settings")

    def action_run_archive_op(self, op):
        self.save_ui_to_cfg()
        if not nma_cfg.is_mounted(self.cfg["plain"]):
            QMessageBox.warning(self, "Store Locked", "Unlock the store first.")
            return
        if not self.cfg.get("sources"):
            QMessageBox.warning(self, "No Sources", "Add at least one source folder (e.g. ~/MyMedia) first.")
            return
        warnings, blocking = nma_cfg.preflight_warnings(self.cfg)
        label = {"build": "Build / Compress Sources", "update": "Update Archive", "update_prune": "Update + Prune Archive"}[op]
        dlg = PreflightDialog(label, self.cfg, warnings, blocking, dry_run=self.chk_dry_run.isChecked(), parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        if self.chk_dry_run.isChecked():
            src = self.cfg["sources"][0]
            self._run_imgarc(["pack", src, "--root", src], f"Dry-run pack {src}")
            return
        if op == "build":
            src = self.cfg["sources"][0]
            self._run_nma(["build", src], f"Build {src}")
        elif op == "update":
            self._run_nma(["update"], "Update archive")
        else:
            self._run_nma(["update", "--prune"], "Update + prune archive")

    def action_explain(self):
        self.save_ui_to_cfg()
        if not self.cfg.get("sources"):
            QMessageBox.warning(self, "No Sources", "Add a source folder first.")
            return
        src = self.cfg["sources"][0]
        self._run_imgarc(["explain", src, "--root", src], f"Explain {src}")

    def action_verify(self):
        self._run_imgarc(["verify", "--quick"], "Verify archive (quick)")

    def action_repack(self):
        self._run_imgarc(["repack"], "Repack archive")

    def action_gc(self):
        self._run_imgarc(["gc"], "Garbage collect archive")

    def action_save_audio_toggles(self):
        self.save_ui_to_cfg()
        sp = "on" if self.cfg["audio_splice"] else "off"
        lq = "on" if self.cfg["audio_lowq_match"] else "off"
        if nma_cfg.is_mounted(self.cfg["plain"]):
            self._run_nma(["audio", "set", f"splice={sp}", f"lowq={lq}"], "Save audio settings")
        else:
            self.status_bar.showMessage("Audio settings saved to config.json.", 4000)

    def action_audio_exclude_add(self):
        p, ok = QInputDialog.getText(self, "Exclude Archive Path", "Relative archive path to keep its own audio:")
        if ok and p.strip():
            p = p.strip().strip("/")
            cur = [self.list_audio_excl.item(i).text() for i in range(self.list_audio_excl.count())]
            if p not in cur:
                self.list_audio_excl.addItem(p)
                self.save_ui_to_cfg()

    def action_audio_exclude_remove(self):
        for item in self.list_audio_excl.selectedItems():
            self.list_audio_excl.takeItem(self.list_audio_excl.row(item))
        self.save_ui_to_cfg()

    def action_exclude_selected_review(self):
        rows = self.tbl_review.selectionModel().selectedRows()
        if not rows:
            return
        p = self.tbl_review.item(rows[0].row(), 0).text().strip()
        if p:
            self._run_nma(["audio", "exclude", p], f"Exclude {p}")

    def action_play_review_clip(self, which):
        rows = self.tbl_review.selectionModel().selectedRows()
        if not rows or not self._review_data:
            QMessageBox.information(self, "Select Row", "Select a file in the review table first.")
            return
        idx = rows[0].row()
        items = self._review_data.get("items", [])
        if idx >= len(items) or not items[idx].get("clips"):
            QMessageBox.information(self, "No Clips", "No preview clips generated for this row yet. Click 'Build Review Clips'.")
            return
        fname = items[idx]["clips"][0].get(which)
        fpath = os.path.join(self._review_data["folder"], fname)
        if not os.path.exists(fpath):
            QMessageBox.warning(self, "Missing Clip", f"Clip not found: {fpath}")
            return
        player = shutil.which("mpv") or shutil.which("ffplay") or shutil.which("vlc") or shutil.which("xdg-open")
        if not player:
            QMessageBox.warning(self, "No Player", f"Could not find mpv/ffplay/vlc. File: {fpath}")
            return
        subprocess.Popen([player, fpath], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def action_open_review_folder(self):
        d = os.path.join(self.cfg["plain"], "local", "audio-review")
        if not os.path.isdir(d):
            QMessageBox.information(self, "No Review Folder", "No review folder exists yet.")
            return
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def run_gui(argv=None):
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Neural Media Archive")
    win = NmaMainWindow()
    win.show()
    return app.exec()
