"""Part 1 - Downlink NOMA system simulation (modulation, channel, superposition)."""
from .channel import awgn, complex_normal, noise_variance, rayleigh_fading, rician_fading
from .modulation import SquareQAM, bits_to_int, gray_encode, int_to_bits
from .noma import NomaBatch, NomaConfig, NomaDownlink
from .power_allocation import (
    allocation_report,
    composite_min_distance,
    separability_alpha1,
    sic_guard_margin,
    uniform_grid_alpha1,
)

__all__ = [
    "SquareQAM", "gray_encode", "int_to_bits", "bits_to_int",
    "noise_variance", "complex_normal", "rayleigh_fading", "rician_fading", "awgn",
    "NomaConfig", "NomaBatch", "NomaDownlink",
    "separability_alpha1", "uniform_grid_alpha1", "sic_guard_margin",
    "composite_min_distance", "allocation_report",
]
