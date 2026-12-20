"""Experiment scenarios shared by all scripts.

* ``main``  64-QAM + 256-QAM with the max-min-distance power allocation
            alpha1* = 0.98444 (superimposed constellation = uniform 16384-QAM grid).
            This is the smallest-error SIC-separable design and the headline scenario.
* ``spec``  64-QAM + 256-QAM with the specification's example alpha1 = 0.8. The
            256-QAM cloud overlaps the 64-QAM decision cells, so SIC has an error floor.
* ``qpsk``  QPSK + QPSK with alpha1 = 0.8: the specification's convergence checkpoint.
* ``a090`` / ``a095``  intermediate (non-separable) allocations for the power sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .system.noma import NomaConfig
from .system.power_allocation import uniform_grid_alpha1

ALPHA1_UNIFORM = uniform_grid_alpha1(64, 256)


@dataclass(frozen=True)
class Scenario:
    """A named preset: system configuration plus evaluation/training SNR ranges."""
    key: str
    config: NomaConfig
    snr_eval_db: tuple            # SNR grid for BER curves
    snr_train_db: tuple = (0.0, 60.0)   # training SNR range (uniform in dB)
    description: str = field(default="", compare=False)

    @property
    def snr_eval(self) -> np.ndarray:
        """Evaluation SNR grid as a float array."""
        return np.asarray(self.snr_eval_db, dtype=float)


_SNR_HIGH = tuple(float(s) for s in range(0, 61, 5))
_SNR_QPSK = tuple(float(s) for s in range(0, 41, 4))

SCENARIOS: dict[str, Scenario] = {
    "main": Scenario(
        "main",
        NomaConfig(64, 256, alpha1=ALPHA1_UNIFORM, label="64/256-QAM, alpha1=0.9844"),
        _SNR_HIGH, (0.0, 60.0),
        "64-QAM + 256-QAM, alpha1* = 0.9844 (max-min-distance, SIC-separable)",
    ),
    "spec": Scenario(
        "spec",
        NomaConfig(64, 256, alpha1=0.8, label="64/256-QAM, alpha1=0.8"),
        _SNR_HIGH, (0.0, 60.0),
        "64-QAM + 256-QAM, alpha1 = 0.8 (specification example, not SIC-separable)",
    ),
    "qpsk": Scenario(
        "qpsk",
        NomaConfig(4, 4, alpha1=0.8, label="QPSK/QPSK, alpha1=0.8"),
        _SNR_QPSK, (0.0, 40.0),
        "QPSK + QPSK, alpha1 = 0.8 (convergence checkpoint)",
    ),
    "a090": Scenario(
        "a090",
        NomaConfig(64, 256, alpha1=0.90, label="64/256-QAM, alpha1=0.90"),
        _SNR_HIGH, (0.0, 60.0),
        "64-QAM + 256-QAM, alpha1 = 0.90",
    ),
    "a095": Scenario(
        "a095",
        NomaConfig(64, 256, alpha1=0.95, label="64/256-QAM, alpha1=0.95"),
        _SNR_HIGH, (0.0, 60.0),
        "64-QAM + 256-QAM, alpha1 = 0.95",
    ),
}


def get_scenario(key: str) -> Scenario:
    """Look up a scenario preset by key (KeyError listing valid keys if unknown)."""
    try:
        return SCENARIOS[key]
    except KeyError:
        raise KeyError(f"unknown scenario {key!r}; choose from {sorted(SCENARIOS)}") from None
