"""Small shared helpers: project paths, logging and JSON I/O."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data"
LOGS = ROOT / "logs"


def make_logger(path: str | Path | None = None):
    """Return ``log(msg)`` that prints and, if ``path`` is given, appends to a file."""
    fh = None
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a", encoding="utf-8")

    def log(msg: str = "") -> None:
        """Timestamped log sink: print and optionally append to a file."""
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        if fh is not None:
            fh.write(line + "\n")
            fh.flush()

    return log


def _to_jsonable(o):
    """Convert numpy values to JSON-native Python types (recursive)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj, path: str | Path) -> None:
    """Write an object as indented JSON (creates parent directories)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_jsonable)


def load_json(path: str | Path):
    """Read a JSON file written by save_json()."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
