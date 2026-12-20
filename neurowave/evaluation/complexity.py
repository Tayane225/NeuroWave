"""Part 4 - Computational complexity: operation counts and measured CPU latency."""
from __future__ import annotations

import time

import numpy as np

from ..detection.classical import Detector
from ..system.noma import NomaConfig, NomaDownlink

__all__ = ["classical_op_counts", "torch_macs_per_symbol", "measure_latency"]


def classical_op_counts(config: NomaConfig) -> dict[str, dict]:
    """Per received symbol (both rails) after equalisation z = y / h."""
    L1 = int(round(np.sqrt(config.m1)))
    L2 = int(round(np.sqrt(config.m2)))
    n = L1 * L2
    m = int(np.log2(L1)) + int(np.log2(L2))
    return {
        "SIC": {"comparisons": 2 * (np.log2(L1) + np.log2(L2)), "mults": 2 * 2, "exp": 0,
                "formula": "2 rails x (log2 L1 + log2 L2) comparisons + cancellation"},
        "Joint ML": {"comparisons": 2 * np.ceil(np.log2(n)), "mults": 0, "exp": 0,
                     "formula": "2 rails x log2(L1 L2) comparisons (sorted thresholds)"},
        "Bitwise MAP": {"comparisons": 0, "mults": 2 * (3 * n + 2 * n * m), "exp": 2 * n,
                        "formula": "2 rails x (L1 L2 metrics + exp + 2 (L1 L2) x (m1+m2) sums)"},
    }


def torch_macs_per_symbol(model, n_inputs: int = 3) -> dict:
    """Multiply-accumulates (Linear layers) and transcendental ops per symbol."""
    import torch
    from torch import nn

    from ..dl.models import DeepSICNet, FourierEmbedding

    macs = {"n": 0}
    trans = {"n": 0}

    def lin_hook(mod, inp, out):
        """Count multiply-accumulates of one Linear layer for the probe batch."""
        macs["n"] += inp[0].shape[0] * mod.in_features * mod.out_features

    def four_hook(mod, inp, out):
        """Count sin/cos evaluations of the Fourier embedding for the probe batch."""
        trans["n"] += inp[0].shape[0] * 2 * mod.freq.numel()

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, FourierEmbedding):
            hooks.append(mod.register_forward_hook(four_hook))
    with torch.no_grad():
        x = torch.zeros(1, n_inputs)
        if n_inputs > 2:
            x[:, 2] = 30.0
        model.eval()(x)
    for h in hooks:
        h.remove()
    n_params = sum(p.numel() for p in model.parameters())
    out = {"macs": int(macs["n"]), "transcendental": int(trans["n"]), "params": int(n_params)}
    if isinstance(model, DeepSICNet):
        out["note"] = "stage 1 + stage 2"
    return out


def measure_latency(detector: Detector, config: NomaConfig, n: int = 200_000, repeats: int = 7,
                    seed: int = 0) -> float:
    """Best-of-``repeats`` wall-clock time per symbol (microseconds) for one receiver and a
    batch of ``n`` symbols. The minimum is the least sensitive statistic to other load
    on the machine."""
    b = NomaDownlink(config).simulate(n, 40.0, np.random.default_rng(seed))
    detector.detect(b.y1[:1000], b.h1[:1000], b.noise_var[:1000])       # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        detector.detect(b.y1, b.h1, b.noise_var)
        times.append(time.perf_counter() - t)
    return float(np.min(times) / n * 1e6)
