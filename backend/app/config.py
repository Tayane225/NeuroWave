"""Paths and limits for the laboratory service."""
from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parent
if str(ROOT) not in sys.path:  # allow `uvicorn app.main:app` from backend/
    sys.path.insert(0, str(ROOT))

PLATFORM_DATA = ROOT / "platform_data"
RUNS_DIR = PLATFORM_DATA / "runs"
DB_PATH = Path(os.environ.get("NEUROWAVE_LAB_DB", PLATFORM_DATA / "neurowave_lab.db"))

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# Interactive-run bounds (protect the API worker from unbounded simulations).
MAX_INTERACTIVE_SYMBOLS = 200_000
MAX_TRACE_SAMPLES = 5_000
MAX_SWEEP_POINTS = 64
MAX_TRAIN_SAMPLES = 2_000_000
MAX_TRAIN_EPOCHS = 200
SQUARE_ORDERS = (4, 16, 64, 256)
FADINGS = ("rayleigh", "rician", "awgn")
CSI_MODES = ("perfect", "ls")
