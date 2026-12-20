"""Part 1 - Flat-fading channel models, AWGN and SNR bookkeeping.

SNR convention (specification, Part 1.3)::

    SNR_dB = 10 log10(P / sigma^2)   ->   sigma^2 = P * 10^(-SNR_dB / 10)

with P = 1 the normalised total transmit power and ``sigma^2`` the variance of
the circularly-symmetric complex noise n ~ CN(0, sigma^2) (sigma^2 / 2 per real
dimension). Because E|h|^2 = 1, this transmit SNR is also the mean received SNR.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "noise_variance",
    "complex_normal",
    "rayleigh_fading",
    "rician_fading",
    "awgn",
    "repeat_per_frame",
]


def noise_variance(snr_db: np.ndarray | float, total_power: float = 1.0) -> np.ndarray:
    """Complex noise variance sigma^2 for a given SNR (dB) and total power P."""
    return total_power * 10.0 ** (-np.asarray(snr_db, dtype=np.float64) / 10.0)


def complex_normal(shape, variance, rng: np.random.Generator) -> np.ndarray:
    """Samples of CN(0, variance); ``variance`` may be a scalar or broadcastable array."""
    std = np.sqrt(np.asarray(variance, dtype=np.float64) / 2.0)
    return std * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def repeat_per_frame(values: np.ndarray, n: int, frame_len: int) -> np.ndarray:
    """Hold one value per frame for ``frame_len`` consecutive symbols (block fading)."""
    if frame_len == 1:
        return values[:n]
    return np.repeat(values, frame_len)[:n]


def _n_frames(n: int, frame_len: int) -> int:
    """Number of frames needed for n symbols at the given frame length."""
    if frame_len < 1:
        raise ValueError("frame_len must be >= 1")
    return -(-n // frame_len)


def rayleigh_fading(n: int, rng: np.random.Generator, variance: float = 1.0,
                    frame_len: int = 1) -> np.ndarray:
    """h ~ CN(0, variance): |h| is Rayleigh distributed and arg(h) uniform on [0, 2pi).

    ``frame_len`` = 1 gives an independent coefficient per symbol (fast fading);
    ``frame_len`` > 1 keeps h constant over frames of that many symbols (block fading).
    """
    h = complex_normal(_n_frames(n, frame_len), variance, rng)
    return repeat_per_frame(h, n, frame_len)


def rician_fading(n: int, rng: np.random.Generator, k_factor_db: float = 10.0,
                  variance: float = 1.0, frame_len: int = 1) -> np.ndarray:
    """Rician fading with K-factor ``k_factor_db`` and E|h|^2 = ``variance``.

    The line-of-sight phase is drawn uniformly per frame (unknown geometry).
    Used only for robustness tests (train on Rayleigh, test on Rician).
    """
    k = 10.0 ** (k_factor_db / 10.0)
    m = _n_frames(n, frame_len)
    los = np.sqrt(k / (k + 1.0)) * np.exp(2j * np.pi * rng.random(m))
    nlos = np.sqrt(1.0 / (k + 1.0)) * complex_normal(m, 1.0, rng)
    return repeat_per_frame(np.sqrt(variance) * (los + nlos), n, frame_len)


def awgn(n: int, noise_var: np.ndarray | float, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise n ~ CN(0, sigma^2); sigma^2 scalar or per-sample."""
    return complex_normal(n, noise_var, rng)
