"""Paths and constants.

IMPORTANT: this repo lives inside a Syncthing folder (~/Sync/AI-Research).
Anything derived from the vault (frames, mezzanines, checkpoints, reconstructions,
face boxes, logs with thumbnails) must go to WORK, which is NOT synced.
"""
import os
from pathlib import Path

VAULT = Path(os.environ.get("NVC_VAULT", str(Path.home() / "Vault")))
WORK = Path(os.environ.get("NVC_WORK", str(Path.home() / "nvc-work")))

MEZZ = WORK / "mezz"            # 720p30 reference clips (the "source" for all comparisons)
BASE = WORK / "baselines"       # x265 / SVT-AV1 encodes
FACES = WORK / "faces"          # per-clip face boxes
RUNS = WORK / "runs"            # training runs
CASCADE = WORK / "models" / "lbpcascade_animeface.xml"

W, H, FPS = 1280, 720, 30
VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}

for p in (MEZZ, BASE, FACES, RUNS):
    p.mkdir(parents=True, exist_ok=True)


def assert_not_synced(p: Path):
    p = Path(p).resolve()
    if str(p).startswith(str(Path.home() / "Sync")):
        raise RuntimeError(f"refusing to write vault-derived data into a synced folder: {p}")
