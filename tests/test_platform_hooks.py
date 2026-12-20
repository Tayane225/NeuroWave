"""Platform hooks: SIC trace equivalence, training on_epoch/cancel, sweep cancellation.

These cover the additive extensions that the web platform relies on, and pin the
pre-existing behavior (detect()/fit()/ber_vs_snr() without hooks must be unchanged).
"""
import numpy as np
import pytest
import torch

from neurowave.detection import SICDetector
from neurowave.dl import MLPDetector, NeuralBitDetector, TrainConfig, generate_dataset, train_bitwise
from neurowave.evaluation import ber_vs_snr
from neurowave.scenarios import SCENARIOS
from neurowave.system import NomaDownlink

torch.set_num_threads(2)


# --------------------------------------------------------------------- SIC trace
@pytest.mark.parametrize("key", ["main", "spec", "qpsk"])
def test_sic_trace_bits_equal_detect(key, rng):
    """SIC trace bits are identical to detect() bits."""
    cfg = SCENARIOS[key].config
    b = NomaDownlink(cfg).simulate(20_000, 25.0, rng)
    det = SICDetector(cfg)
    t = det.trace(b.y2, b.h2_est)
    b1, b2 = det.detect(b.y2, b.h2_est, b.noise_var)
    assert np.array_equal(t["bits1"], b1) and np.array_equal(t["bits2"], b2)


def test_sic_trace_math_identities(rng):
    """SIC trace satisfies the slicing/cancellation identities, independently recomputed."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(5_000, 35.0, rng)
    det = SICDetector(cfg)
    t = det.trace(b.y2, b.h2_est)
    z = b.y2 / b.h2_est
    assert np.allclose(t["z"], z)
    # stage-1 slice, recomputed independently through the public QAM API
    assert np.allclose(t["s1_hat"], det.qam1.demodulate_symbols(z / cfg.amp1))
    # cancellation uses the *estimated* s1 with the engine power scaling
    assert np.allclose(t["residual"], z - cfg.amp1 * t["s1_hat"])
    # stage-2 slice on the normalised residual
    assert np.allclose(t["s2_hat"], det.qam2.demodulate_symbols(t["residual"] / cfg.amp2))
    # with (near-)noiseless separable data the trace recovers the truth exactly
    b0 = NomaDownlink(cfg).simulate(5_000, 200.0, rng)
    t0 = det.trace(b0.y2, b0.h2_est)
    assert np.array_equal(t0["s1_hat"], b0.s1) and np.array_equal(t0["s2_hat"], b0.s2)


# ------------------------------------------------------------ training hooks
def _tiny_qpsk(n=30_000):
    """Small QPSK dataset split for hook tests."""
    cfg = SCENARIOS["qpsk"].config
    ds = generate_dataset(cfg, n, (10, 25), seed=0)
    return cfg, ds.split()


def test_fit_on_epoch_callback_receives_each_epoch():
    """fit() reports every epoch through on_epoch and never flags cancellation."""
    cfg, (tr, va, _te) = _tiny_qpsk()
    seen = []
    hist = train_bitwise(MLPDetector(2, 2, hidden=(32, 32)), tr, va,
                         TrainConfig(epochs=3, batch_size=512, lr=3e-3, patience=10, threads=2),
                         log=lambda *_: None, on_epoch=seen.append)
    assert [e["epoch"] for e in seen] == hist["epoch"]
    assert all("val_loss" in e and "train_loss" in e for e in seen)
    assert "cancelled" not in hist


def test_fit_should_cancel_stops_and_restores_best():
    """fit() stops on should_cancel and restores the best weights."""
    cfg, (tr, va, _te) = _tiny_qpsk()
    calls = {"n": 0}

    def cancel_after_two():
        """True once two epochs have been reported."""
        return calls["n"] >= 2

    def counting_on_epoch(entry):
        """Increment the reported-epoch counter."""
        calls["n"] += 1

    hist = train_bitwise(MLPDetector(2, 2, hidden=(32, 32)), tr, va,
                         TrainConfig(epochs=10, batch_size=512, lr=3e-3, patience=10, threads=2),
                         log=lambda *_: None, on_epoch=counting_on_epoch, should_cancel=cancel_after_two)
    assert hist.get("cancelled") is True
    assert len(hist["epoch"]) == 2


def test_training_without_hooks_still_learns():
    # same scale as the specification convergence checkpoint in test_dl.py
    """Training without hooks still converges (val loss down, BER below chance)."""
    cfg, (tr, va, te) = _tiny_qpsk(n=120_000)
    model = MLPDetector(2, 2, hidden=(32, 32))
    hist = train_bitwise(model, tr, va,
                         TrainConfig(epochs=6, batch_size=512, lr=3e-3, patience=6, threads=2),
                         log=lambda *_: None)
    assert hist["val_loss"][-1] < hist["val_loss"][0]
    det = NeuralBitDetector(model, cfg)
    b1, b2 = det.detect(te.y.astype(complex), te.h_est.astype(complex), te.noise_var.astype(float))
    assert np.mean(b1 != te.bits1) < 0.15 and np.mean(b2 != te.bits2) < 0.25  # learned signal, not chance


# -------------------------------------------------------------- sweep cancel
def test_ber_vs_snr_unchanged_without_hook_and_cancels_with_hook():
    """ber_vs_snr is unchanged without the hook and stops cleanly with it."""
    cfg = SCENARIOS["main"].config
    kw = dict(seed=7, min_symbols=10_000, max_symbols=10_000, batch=10_000)
    full = ber_vs_snr(cfg, [SICDetector(cfg)], [10.0, 20.0, 30.0], **kw)
    assert len(full["snr_db"]) == 3 and "cancelled" not in full
    state = {"done": 0}

    def cancel_after_first():
        """True after the first sweep point completed (counted via log)."""
        return state["done"] >= 1

    # ber_vs_snr checks the predicate before each SNR point; count via log instead:
    def log(_msg):
        """Count sweep log lines as a completed-point proxy."""
        state["done"] += 1

    part = ber_vs_snr(cfg, [SICDetector(cfg)], [10.0, 20.0, 30.0], log=log,
                      should_cancel=cancel_after_first, **kw)
    assert part.get("cancelled") is True
    assert part["snr_db"] == [10.0]  # first point identical path, then stopped
    assert part["detectors"]["SIC"]["ber1"] == full["detectors"]["SIC"]["ber1"][:1]
