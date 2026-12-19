"""Part 4 - Monte Carlo BER engine.

All detectors are evaluated on the *same* simulated symbols, channels and noise
(common random numbers), so differences between curves are not sampling noise
between independent runs. For each SNR the simulation runs batches until every
detector has seen at least ``min_errors`` bit errors for both users (or
``max_symbols`` symbols have been simulated).

Receiver 1 provides User 1's estimate and receiver 2 provides User 2's:
    BER_1 = errors(bits1_hat from y1) / bits,   BER_2 = errors(bits2_hat from y2) / bits.
"""
from __future__ import annotations

import time

import numpy as np

from ..detection.classical import Detector
from ..system.noma import NomaConfig, NomaDownlink

__all__ = ["ber_vs_snr", "wilson_interval"]


def wilson_interval(errors: float, trials: float, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion (bit-level, indicative)."""
    if trials == 0:
        return 0.0, 1.0
    p = errors / trials
    den = 1 + z * z / trials
    c = (p + z * z / (2 * trials)) / den
    h = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    return max(0.0, c - h), min(1.0, c + h)


def ber_vs_snr(config: NomaConfig, detectors: list[Detector], snr_db, *, seed: int = 2026,
               min_errors: int = 300, min_symbols: int = 100_000, max_symbols: int = 600_000,
               batch: int = 100_000, sim_kwargs: dict | None = None, log=None, should_cancel=None) -> dict:
    """BER of every detector, for both users, at each SNR in ``snr_db``.

    Returns ``{"snr_db": [...], "config": {...}, "detectors": {name: {"ber1": [...],
    "ber2": [...], "err1": [...], "err2": [...]}}, "n_symbols": [...]}``.

    ``should_cancel()`` (optional) is consulted before each SNR point; when it returns
    True the sweep stops early, ``"cancelled": True`` is added, and the arrays hold the
    completed points only. Default (None) preserves the original behavior exactly.
    """
    system = NomaDownlink(config)
    sim_kwargs = sim_kwargs or {}
    k1, k2 = system.qam1.bits_per_symbol, system.qam2.bits_per_symbol
    out = {"snr_db": [float(s) for s in snr_db], "config": config.to_dict(), "sim_kwargs": sim_kwargs,
           "n_symbols": [], "seconds": [],
           "detectors": {d.name: {"ber1": [], "ber2": [], "err1": [], "err2": []} for d in detectors}}
    for i, snr in enumerate(snr_db):
        if should_cancel is not None and should_cancel():
            out["cancelled"] = True
            out["snr_db"] = out["snr_db"][:i]
            log and log(f"  sweep cancelled before SNR {snr} dB ({i} points completed)")
            break
        rng = np.random.default_rng([seed, i])
        err = {d.name: np.zeros(2, dtype=np.int64) for d in detectors}
        n, t0 = 0, time.time()
        while n < max_symbols:
            b = system.simulate(batch, snr, rng, **sim_kwargs)
            for d in detectors:
                b1, _ = d.detect(b.y1, b.h1_est, b.noise_var)
                _, b2 = d.detect(b.y2, b.h2_est, b.noise_var)
                err[d.name] += [np.count_nonzero(b1 != b.bits1), np.count_nonzero(b2 != b.bits2)]
            n += batch
            if n >= min_symbols and min(int(e.min()) for e in err.values()) >= min_errors:
                break
        out["n_symbols"].append(n)
        out["seconds"].append(time.time() - t0)
        for d in detectors:
            r = out["detectors"][d.name]
            e1, e2 = (int(v) for v in err[d.name])
            r["err1"].append(e1)
            r["err2"].append(e2)
            r["ber1"].append(e1 / (n * k1))
            r["ber2"].append(e2 / (n * k2))
        if log:
            cells = "  ".join(f"{d.name}: {out['detectors'][d.name]['ber1'][-1]:.2e}/"
                              f"{out['detectors'][d.name]['ber2'][-1]:.2e}" for d in detectors)
            log(f"  SNR {snr:5.1f} dB  n={n:>7d}  {cells}  ({time.time() - t0:.0f}s)")
    return out
