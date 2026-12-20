"""Markdown report generation from a stored experiment + its measured results.

Sections without measurements state that explicitly — the generator never fills gaps
with expected or illustrative numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

from neurowave import __version__ as ENGINE_VERSION

from . import engine_service
from ..schemas import SimulationConfigIn


def _fmt(v) -> str:
    """Compact cell formatting for report tables."""
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def build_report(experiment: dict, run_result: dict | None) -> str:
    """Build the Markdown report from an experiment snapshot and optional run result."""
    cfg = SimulationConfigIn(**experiment["config"])
    alloc = engine_service.validate_config(cfg)["allocation"]
    L: list[str] = []
    L.append(f"# NeuroWave Laboratory Report — {experiment['name']}")
    L.append("")
    L.append(f"- Experiment ID: `{experiment['id']}`")
    L.append(f"- Status: {experiment['status']} · Created: {experiment['created_at']} · "
             f"Updated: {experiment['updated_at']}")
    L.append(f"- Scenario preset: {experiment.get('scenario_key') or 'custom'} · "
             f"Seed: {experiment['seed']} · Engine version: {ENGINE_VERSION}")
    if experiment.get("description"):
        L += ["", "## Objectives", "", experiment["description"]]

    L += ["", "## System architecture and mathematical model", "",
          "Two-user downlink power-domain NOMA. User 1 (weak) transmits `s1`, User 2 (strong) "
          "transmits `s2`; both are unit-average-energy Gray-QAM symbols (`E|s_i|² = 1`).", "",
          "```", "x = sqrt(alpha1*P)*s1 + sqrt(alpha2*P)*s2,   alpha1 + alpha2 = 1",
          "y_k = h_k*x + n_k,   n_k ~ CN(0, sigma²),   sigma² = P * 10^(-SNR/10)", "```", "",
          "SNR denotes complex-symbol SNR `10·log10(P/sigma²)` throughout (not `Eb/N0`).",
          "Receiver 1 performs direct detection of User 1; Receiver 2 performs SIC: slice "
          "`(y2/h2)/sqrt(alpha1*P)`, cancel, then slice the residual divided by `sqrt(alpha2*P)`."]

    L += ["", "## Simulation parameters", "", "| Parameter | Value |", "|---|---|"]
    for key, val in experiment["config"].items():
        L.append(f"| {key} | {_fmt(val)} |")
    L += ["", f"- alpha2 (derived) = {_fmt(alloc['alpha2'])}",
          f"- SIC separability threshold alpha1 > {_fmt(alloc['separability_alpha1'])} · "
          f"this configuration separable: **{alloc['sic_separable']}** "
          f"(guard margin {_fmt(alloc['sic_guard_margin'])})",
          f"- Uniform-grid (max-min-distance) alpha1 = {_fmt(alloc['uniform_grid_alpha1'])}",
          f"- Composite min distance = {_fmt(alloc['composite_min_distance'])}"]

    if run_result and run_result.get("detectors"):
        L += ["", "## Measured results (live run attached to this experiment)", "",
              f"Single seeded run at SNR = {_fmt(run_result.get('snr_db'))} dB with "
              f"{_fmt(run_result.get('n_symbols'))} symbols "
              f"(seed {run_result.get('seed')}). BER/SER with 95% Wilson intervals:", "",
              "| Detector | User | BER | SER | Bit errors / trials | 95% CI |", "|---|---|---|---|---|---|"]
        for det_id, det in run_result["detectors"].items():
            for user in ("user1", "user2"):
                r = det[user]
                L.append(f"| {det['name']} ({det_id}) | {'1' if user == 'user1' else '2'} | "
                         f"{r['ber']:.3e} | {r['ser']:.3e} | {r['bit_errors']} / {r['trials_bits']} | "
                         f"[{r['ber_ci95'][0]:.2e}, {r['ber_ci95'][1]:.2e}] |")
        L += ["", "Points with fewer than 30 observed bit errors have low statistical "
                  "confidence (flagged in the laboratory UI)."]
    else:
        L += ["", "## Measured results", "",
              "_No measured run is attached to this experiment yet. Execute a simulation or a "
              "BER sweep from the laboratory, then regenerate this report. No values have been "
              "estimated or filled in._"]

    L += ["", "## Limitations", "",
          "- The engine implements exactly two users with square QAM orders {4, 16, 64, 256}.",
          "- Classical SIC is hard-decision SIC; soft cancellation is not implemented.",
          "- Channel knowledge is perfect CSI or single/multi-pilot LS estimates (see configuration).",
          "- Fading is flat (per-symbol or block); no geometric propagation model is implemented, "
          "so any spatial diagram in the laboratory is conceptual.",
          "- Training pause/resume is not supported by the training engine; training jobs can be "
          "cancelled between epochs and the best-so-far weights are checkpointed.",
          "- This report was generated from stored configuration snapshots and measured result "
          "files only; sections without measurements say so explicitly.",
          "", "---", "_Generated by the NeuroWave Visual Laboratory report service "
          f"(engine v{ENGINE_VERSION}). Re-running with the same configuration and seed "
          "reproduces the same simulated samples within the underlying numerical libraries._", ""]
    return "\n".join(L)
