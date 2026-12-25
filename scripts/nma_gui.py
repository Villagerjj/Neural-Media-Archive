#!/usr/bin/env python3
"""Launch the Neural Media Archive (nma) Compression GUI."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from nvc.nma.gui import run_gui

if __name__ == "__main__":
    sys.exit(run_gui(sys.argv))
