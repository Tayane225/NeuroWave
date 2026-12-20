"""Part 1 / Part 4 - Geometry of the superimposed constellation and power allocation.

Per axis, the superimposed signal takes the values

    u[a, b] = A1 * c1 * (2a - L1 + 1) + A2 * c2 * (2b - L2 + 1)

with A_i = sqrt(alpha_i P), c_i = 1/sqrt(2(M_i - 1)/3) and L_i = sqrt(M_i). Each User-1
level is surrounded by a "cloud" of L2 User-2 levels whose half-width is
A2 c2 (L2 - 1). Conventional SIC first slices User 1 with the 64-QAM decision
thresholds placed half-way between User-1 levels (A1 c1 away from each level).

* Separability: the clouds stay inside their own User-1 decision cell iff
      A2 c2 (L2 - 1) < A1 c1   <=>   alpha1/alpha2 > (L2 - 1)^2 (M1 - 1)/(M2 - 1).
  Otherwise SIC makes errors even without noise (an error floor).
* Uniform grid: when the gap between neighbouring clouds equals the spacing inside
  a cloud, i.e. A1 c1 = L2 A2 c2  <=>  alpha1/alpha2 = L2^2 (M1 - 1)/(M2 - 1),
  the superimposed constellation is a regular (L1 L2)^2-QAM. This choice maximises
  the minimum distance of the superimposed constellation.

For 64-QAM + 256-QAM: separability needs alpha1 > 0.98233, the uniform grid is at
alpha1 = 0.98444 (a 16384-QAM grid), while the specification's example alpha1 = 0.8
violates separability by a wide margin.
"""
from __future__ import annotations

import numpy as np

from .modulation import SquareQAM
from .noma import NomaConfig, NomaDownlink

__all__ = [
    "separability_alpha1",
    "uniform_grid_alpha1",
    "sic_guard_margin",
    "composite_min_distance",
    "allocation_report",
]


def _ratio_to_alpha1(ratio: float) -> float:
    """Convert a power ratio alpha1/alpha2 into alpha1."""
    return ratio / (1.0 + ratio)


def separability_alpha1(m1: int, m2: int) -> float:
    """Smallest alpha1 for which noiseless SIC is error-free (clouds do not cross)."""
    l2 = int(round(np.sqrt(m2)))
    return _ratio_to_alpha1((l2 - 1) ** 2 * (m1 - 1) / (m2 - 1))


def uniform_grid_alpha1(m1: int, m2: int) -> float:
    """alpha1 that turns the superimposed constellation into a uniform square QAM grid."""
    l2 = int(round(np.sqrt(m2)))
    return _ratio_to_alpha1(l2 ** 2 * (m1 - 1) / (m2 - 1))


def sic_guard_margin(config: NomaConfig) -> float:
    """Distance (per axis) between the outermost point of a cloud and the nearest
    User-1 decision threshold. Negative => the superposition is not SIC-separable."""
    q1, q2 = SquareQAM(config.m1), SquareQAM(config.m2)
    return config.amp1 * q1.scale - config.amp2 * q2.scale * (q2.levels_per_axis - 1)


def composite_min_distance(config: NomaConfig) -> float:
    """Minimum Euclidean distance between distinct superimposed points.

    The 2-D constellation is a product of two identical per-axis level sets, so the
    minimum distance equals the smallest gap between distinct per-axis levels.
    """
    u = np.sort(NomaDownlink(config).composite_axis_levels().ravel())
    return float(np.diff(u).min())


def allocation_report(config: NomaConfig) -> dict:
    """Key geometric quantities of a power allocation, for logging and the report."""
    return {
        "alpha1": config.alpha1,
        "alpha2": config.alpha2,
        "separability_alpha1": separability_alpha1(config.m1, config.m2),
        "uniform_grid_alpha1": uniform_grid_alpha1(config.m1, config.m2),
        "sic_guard_margin": sic_guard_margin(config),
        "sic_separable": sic_guard_margin(config) > 0,
        "composite_min_distance": composite_min_distance(config),
        "user1_min_distance_scaled": config.amp1 * SquareQAM(config.m1).min_distance,
        "user2_min_distance_scaled": config.amp2 * SquareQAM(config.m2).min_distance,
    }
