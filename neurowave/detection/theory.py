"""Part 2 - Exact (semi-analytic) BER of the conventional detectors.

These closed-form computations validate the Monte Carlo simulator: for a given
instantaneous SNR gamma = |h|^2 / sigma^2 the per-rail error events are Gaussian
intervals, so every probability is a difference of normal CDFs. Averaging over
Rayleigh fading is done by numerical integration over the exponential
distribution of gamma (log-spaced grid, trapezoidal rule).

Notation: after equalisation each rail is z_r = u + w with w ~ N(0, s^2),
s^2 = sigma^2 / (2|h|^2) = 1 / (2 gamma).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from ..system.modulation import SquareQAM
from ..system.noma import NomaConfig, NomaDownlink

__all__ = [
    "hamming_table",
    "qam_ber_awgn",
    "qam_ser_awgn",
    "noma_sic_ber",
    "noma_joint_ml_ber",
    "noma_perfect_sic_user2_ber",
    "fading_average",
    "rayleigh_curve",
]


def hamming_table(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    """Number of differing bits between every row of ``bits_a`` and of ``bits_b``."""
    return (bits_a[:, None, :] != bits_b[None, :, :]).sum(axis=-1)


def _rail_std(gamma) -> np.ndarray:
    """Per-rail Gaussian noise std for instantaneous SNR gamma: sqrt(1/(2*gamma))."""
    return np.sqrt(1.0 / (2.0 * np.atleast_1d(np.asarray(gamma, dtype=np.float64))))


def _chunks(n: int, size: int):
    """Yield consecutive slices of length `size` covering range(n)."""
    for k in range(0, n, size):
        yield slice(k, min(k + size, n))


# --------------------------------------------------------------- single user
def qam_ber_awgn(order: int, esn0) -> np.ndarray:
    """Exact BER of Gray-mapped square M-QAM in AWGN at Es/N0 = ``esn0`` (linear)."""
    q = SquareQAM(order)
    s = _rail_std(esn0)
    t = np.concatenate([[-np.inf], q.axis_thresholds, [np.inf]])
    cdf = ndtr((t[None, None, :] - q.axis_levels[None, :, None]) / s[:, None, None])
    p = np.diff(cdf, axis=-1)                                     # (G, L_true, L_dec)
    h = hamming_table(q.axis_bits, q.axis_bits)
    return (p * h).sum(axis=(1, 2)) / (q.levels_per_axis * q.bits_per_axis)


def qam_ser_awgn(order: int, esn0) -> np.ndarray:
    """Exact SER of square M-QAM in AWGN: 1 - (1 - P_pam)^2."""
    L = int(round(np.sqrt(order)))
    esn0 = np.atleast_1d(np.asarray(esn0, dtype=np.float64))
    p_pam = 2.0 * (1.0 - 1.0 / L) * (1.0 - ndtr(np.sqrt(3.0 * esn0 / (order - 1))))
    return 1.0 - (1.0 - p_pam) ** 2


# ---------------------------------------------------------------------- NOMA
def noma_sic_ber(config: NomaConfig, gamma, chunk: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Exact BER of conventional SIC at instantaneous SNR ``gamma`` = |h|^2/sigma^2.

    Returns (BER of User 1 decoded at its own receiver - i.e. the first SIC stage,
    BER of User 2 after cancellation). Both stages share the same noise sample,
    so the joint event {s1_hat = j, s2_hat = k} is the intersection of two
    intervals of the rail noise.
    """
    sysm = NomaDownlink(config)
    q1, q2 = sysm.qam1, sysm.qam2
    A1, A2 = config.amp1, config.amp2
    L1, L2, m1, m2 = q1.levels_per_axis, q2.levels_per_axis, q1.bits_per_axis, q2.bits_per_axis
    u = sysm.composite_axis_levels()                               # (a, b)
    t1 = np.concatenate([[-np.inf], A1 * q1.axis_thresholds, [np.inf]])
    t2 = np.concatenate([[-np.inf], A2 * q2.axis_thresholds, [np.inf]])
    shift = A1 * q1.axis_levels                                    # subtracted for s1_hat = j
    # interval of the noise w for (true a,b ; decided j,k): shape (a, b, j, k)
    lo = np.maximum(t1[:-1][:, None], t2[:-1][None, :] + shift[:, None])
    hi = np.minimum(t1[1:][:, None], t2[1:][None, :] + shift[:, None])
    valid = hi > lo
    lo = np.where(valid, lo, 0.0)[None, None] - u[:, :, None, None]
    hi = np.where(valid, hi, 0.0)[None, None] - u[:, :, None, None]
    lo = lo[:, :, valid]                                           # (a, b, V) - keep feasible (j,k)
    hi = hi[:, :, valid]
    jj, kk = np.nonzero(valid)
    h1 = hamming_table(q1.axis_bits, q1.axis_bits)[:, jj]          # (a, V)
    h2 = hamming_table(q2.axis_bits, q2.axis_bits)[:, kk]          # (b, V)
    s = _rail_std(gamma)
    ber1, ber2 = np.empty(len(s)), np.empty(len(s))
    for sl in _chunks(len(s), chunk):
        sk = s[sl][:, None, None, None]
        p = ndtr(hi[None] / sk) - ndtr(lo[None] / sk)              # (G, a, b, V)
        ber1[sl] = np.einsum("gabv,av->g", p, h1) / (L1 * L2 * m1)
        ber2[sl] = np.einsum("gabv,bv->g", p, h2) / (L1 * L2 * m2)
    return ber1, ber2


def noma_joint_ml_ber(config: NomaConfig, gamma, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Exact BER of joint ML detection (nearest superimposed point)."""
    sysm = NomaDownlink(config)
    q1, q2 = sysm.qam1, sysm.qam2
    L2, m1, m2 = q2.levels_per_axis, q1.bits_per_axis, q2.bits_per_axis
    u = sysm.composite_axis_levels().ravel()
    order = np.argsort(u, kind="stable")
    us = u[order]
    t = np.concatenate([[-np.inf], 0.5 * (us[:-1] + us[1:]), [np.inf]])
    n_pts = len(u)
    a_true, b_true = np.arange(n_pts) // L2, np.arange(n_pts) % L2
    a_dec, b_dec = order // L2, order % L2
    h1 = hamming_table(q1.axis_bits, q1.axis_bits)[a_true[:, None], a_dec[None, :]]
    h2 = hamming_table(q2.axis_bits, q2.axis_bits)[b_true[:, None], b_dec[None, :]]
    s = _rail_std(gamma)
    ber1, ber2 = np.empty(len(s)), np.empty(len(s))
    for sl in _chunks(len(s), chunk):
        cdf = ndtr((t[None, None, :] - u[None, :, None]) / s[sl][:, None, None])
        p = np.diff(cdf, axis=-1)                                  # (G, true, decided-sorted)
        ber1[sl] = (p * h1).sum(axis=(1, 2)) / (n_pts * m1)
        ber2[sl] = (p * h2).sum(axis=(1, 2)) / (n_pts * m2)
    return ber1, ber2


def noma_perfect_sic_user2_ber(config: NomaConfig, gamma) -> np.ndarray:
    """User 2 BER with genie-aided (error-free) cancellation: M2-QAM at alpha2*gamma."""
    return qam_ber_awgn(config.m2, config.alpha2 * config.total_power * np.asarray(gamma))


# ------------------------------------------------------------ fading average
def fading_average(fn, mean_gamma, grid_db=(-60.0, 140.0), step_db: float = 0.05):
    """E[fn(gamma)] for gamma ~ Exp(mean_gamma) (Rayleigh fading), for each mean.

    ``fn`` maps an array of instantaneous SNRs to an array, or a tuple of arrays,
    of the same length. It is evaluated once on a log-spaced grid that is reused for
    every mean SNR. The integral is taken in x = ln(gamma), where the integrand
    f(gamma) (gamma/mu) exp(-gamma/mu) is smooth; the mass below the grid is added
    with f held at its first grid value.
    """
    g_db = np.arange(grid_db[0], grid_db[1] + step_db / 2, step_db)
    gamma = 10.0 ** (g_db / 10.0)
    x = np.log(gamma)
    values = fn(gamma)
    single = not isinstance(values, tuple)
    values = (values,) if single else values
    mu = np.atleast_1d(np.asarray(mean_gamma, dtype=np.float64))
    w = (gamma[None, :] / mu[:, None]) * np.exp(-gamma[None, :] / mu[:, None])   # (S, G)
    tail = 1.0 - np.exp(-gamma[0] / mu)
    out = tuple(np.trapezoid(w * f[None, :], x, axis=1) + f[0] * tail for f in values)
    return out[0] if single else out


def rayleigh_curve(fn, snr_db, var_h: float = 1.0, total_power: float = 1.0, **kw):
    """Average ``fn`` over h ~ CN(0, var_h) at transmit SNRs ``snr_db``.

    sigma^2 = P 10^(-SNR/10) and gamma = |h|^2 / sigma^2, so E[gamma] = var_h / sigma^2
    (the power P is already inside the amplitudes sqrt(alpha_i P))."""
    sigma2 = total_power * 10.0 ** (-np.asarray(snr_db, dtype=np.float64) / 10.0)
    return fading_average(fn, var_h / sigma2, **kw)
