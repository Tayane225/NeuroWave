"""Readers for the cached, measured study results under results/ (served verbatim)."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import RESULTS_DIR
from .engine_service import EngineError

BER_SCENARIOS = ("main", "spec", "qpsk")


def _load(name: str) -> dict:
    """Load a cached results JSON (EngineError with regeneration hint if missing)."""
    path = RESULTS_DIR / name
    if not path.exists():
        raise EngineError(f"cached result not available: results/{name} "
                          "(run scripts/part4_evaluate.py to generate it)")
    return json.loads(path.read_text(encoding="utf-8"))


def ber_result(scenario: str) -> dict:
    """Cached BER study for a scenario, verbatim, with provenance."""
    if scenario not in BER_SCENARIOS:
        raise EngineError(f"unknown BER scenario {scenario!r}; choose from {list(BER_SCENARIOS)}")
    data = _load(f"p4_ber_{scenario}.json")
    return {"scenario": scenario, "source_file": f"results/p4_ber_{scenario}.json",
            "provenance": "cached Monte Carlo study (scripts/part4_evaluate.py), common random numbers",
            "result": data}


def alpha_result() -> dict:
    """Cached power-allocation sweep, verbatim, with provenance."""
    return {"source_file": "results/p4_alpha.json",
            "provenance": "cached power-allocation sweep (exact theory + Monte Carlo)",
            "result": _load("p4_alpha.json")}


def complexity_result() -> dict:
    """Cached complexity study, verbatim, with provenance."""
    return {"source_file": "results/p4_complexity.json",
            "provenance": "cached complexity study (parameter/op counts + measured CPU latency)",
            "result": _load("p4_complexity.json")}


def error_propagation_result() -> dict:
    """Cached SIC error-propagation study, verbatim, with provenance."""
    return {"source_file": "results/part2_error_propagation.json",
            "provenance": "cached SIC error-propagation analysis (scripts/part2_sic_baseline.py)",
            "result": _load("part2_error_propagation.json")}


def training_curves() -> dict:
    """Per-checkpoint histories from models/<scenario>/<name>.json sidecars."""
    from .engine_service import list_models

    curves = {}
    for entry in list_models():
        if entry["has_checkpoint"] and entry["n_params"] is not None:
            curves[entry["id"]] = {"display_name": entry["display_name"],
                                   "scenario": entry["scenario"], "name": entry["name"],
                                   "test_metrics": entry["test_metrics"]}
    # histories are large; fetch individually via /api/models/{scenario}/{name}
    return {"checkpoints": curves,
            "note": "Full per-epoch histories are served by GET /api/models/{scenario}/{name} "
                    "(meta.history) to keep this payload small."}
