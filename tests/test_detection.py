"""Part 2 checkpoints: SIC / joint ML / MAP correctness and agreement with exact theory."""
import numpy as np
import pytest
from _helpers import within
from scipy.special import ndtr

from neurowave.detection import (BitwiseMAPDetector, JointMLDetector, SICDetector, noma_joint_ml_ber,
                                 noma_perfect_sic_user2_ber, noma_sic_ber, qam_ber_awgn, qam_ser_awgn,
                                 rayleigh_curve)
from neurowave.scenarios import SCENARIOS
from neurowave.system import NomaConfig, NomaDownlink, SquareQAM, complex_normal

ALL = [SICDetector, JointMLDetector, BitwiseMAPDetector]


def _ber(det, batch):
    """BER of a detector on a batch: User 1 at Rx1, User 2 at Rx2."""
    b1, _ = det.detect(batch.y1, batch.h1_est, batch.noise_var)
    _, b2 = det.detect(batch.y2, batch.h2_est, batch.noise_var)
    return np.mean(b1 != batch.bits1), np.mean(b2 != batch.bits2)


# --------------------------------------------------------------- noiseless
@pytest.mark.parametrize("key", ["main", "qpsk"])
@pytest.mark.parametrize("det_cls", ALL)
def test_noiseless_detection_is_error_free_when_separable(key, det_cls, rng):
    """All classical detectors are error-free without noise on separable allocations."""
    cfg = SCENARIOS[key].config
    b = NomaDownlink(cfg).simulate(50_000, 200.0, rng)
    assert _ber(det_cls(cfg), b) == (0.0, 0.0)


def test_sic_has_error_floor_for_spec_allocation(rng):
    """alpha1 = 0.8 with 64/256-QAM: the 256-QAM cloud crosses the 64-QAM decision
    thresholds, so SIC errs even without noise - exactly as the theory predicts."""
    cfg = SCENARIOS["spec"].config
    b = NomaDownlink(cfg).simulate(100_000, 200.0, rng)
    sic = _ber(SICDetector(cfg), b)
    floor1, floor2 = noma_sic_ber(cfg, [1e20])
    assert sic[0] > 0.2 and sic[1] > 0.2
    assert sic[0] == pytest.approx(floor1[0], rel=0.03)
    assert sic[1] == pytest.approx(floor2[0], rel=0.03)
    # joint ML / MAP still resolve the (tiny but non-zero) composite distances
    assert _ber(JointMLDetector(cfg), b) == (0.0, 0.0)


# ---------------------------------------------------------- equivalences
@pytest.mark.parametrize("key", ["main", "qpsk"])
def test_sic_equals_joint_ml_on_uniform_grid(key, rng):
    """With the max-min-distance allocation the superimposed constellation is a
    regular grid and the SIC decision regions coincide with the joint-ML ones."""
    cfg = SCENARIOS[key].config
    b = NomaDownlink(cfg).simulate(100_000, 35.0, rng)
    for y, h in ((b.y1, b.h1), (b.y2, b.h2)):
        s = SICDetector(cfg).detect(y, h, b.noise_var)
        j = JointMLDetector(cfg).detect(y, h, b.noise_var)
        assert np.array_equal(s[0], j[0]) and np.array_equal(s[1], j[1])


def test_bitwise_map_beats_sic_and_ml_when_constellation_overlaps(rng):
    """On overlapping constellations MAP beats SIC and is no worse than joint ML."""
    cfg = SCENARIOS["spec"].config
    b = NomaDownlink(cfg).simulate(100_000, 45.0, rng)
    sic, ml, mp = (_ber(d(cfg), b) for d in ALL)
    for u in (0, 1):
        assert mp[u] < sic[u]
        assert mp[u] <= ml[u] * 1.01


def test_map_llr_signs_and_shapes(rng):
    """Bitwise-MAP LLR shapes, finiteness, and sign-to-bit consistency."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(2000, 40.0, rng)
    det = BitwiseMAPDetector(cfg)
    llr1, llr2 = det.llrs(b.y1, b.h1, b.noise_var)
    assert llr1.shape == (2000, 6) and llr2.shape == (2000, 8)
    assert np.all(np.isfinite(llr1)) and np.all(np.isfinite(llr2))
    bits1, bits2 = det.detect(b.y1, b.h1, b.noise_var)
    assert bits1.dtype == np.uint8 and np.array_equal(bits1, (llr1 < 0).astype(np.uint8))


# --------------------------------------------------------------- theory
def test_qpsk_theory_closed_forms():
    """QPSK exact BER/SER closed forms reduce to Gaussian Q-function expressions."""
    esn0 = np.logspace(-1, 2, 20)
    assert np.allclose(qam_ber_awgn(4, esn0), 1 - ndtr(np.sqrt(esn0)))
    p = 1 - ndtr(np.sqrt(esn0))
    assert np.allclose(qam_ser_awgn(4, esn0), 1 - (1 - p) ** 2)


def test_rayleigh_integrator_matches_closed_form():
    """Rayleigh averaging integrator matches the QPSK closed form."""
    snr_db = np.arange(0, 61, 10.0)
    gb = 10 ** (snr_db / 10) / 2
    closed = 0.5 * (1 - np.sqrt(gb / (1 + gb)))
    num = rayleigh_curve(lambda g: qam_ber_awgn(4, g), snr_db)
    assert np.allclose(num, closed, rtol=2e-3)


@pytest.mark.parametrize("order,esn0_db", [(64, 18.0), (64, 22.0), (256, 24.0), (256, 28.0)])
def test_single_user_qam_awgn_monte_carlo(order, esn0_db, rng):
    """Single-user QAM Monte Carlo agrees with exact AWGN theory (within 4 sigma)."""
    q = SquareQAM(order)
    n = 400_000
    bits = q.random_bits(n, rng)
    z = q.modulate(bits) + complex_normal(n, 10 ** (-esn0_db / 10), rng)
    sim = np.mean(q.demodulate(z) != bits)
    assert within(sim, qam_ber_awgn(order, 10 ** (esn0_db / 10))[0], n)


@pytest.mark.parametrize("key,snr_db", [("main", 30.0), ("main", 50.0), ("spec", 30.0), ("qpsk", 20.0)])
def test_sic_and_ml_monte_carlo_match_exact_theory(key, snr_db, rng):
    """NOMA SIC/Joint-ML Monte Carlo agrees with exact fading-averaged theory."""
    cfg = SCENARIOS[key].config
    n = 300_000
    b = NomaDownlink(cfg).simulate(n, snr_db, rng)
    for det, fn in ((SICDetector(cfg), noma_sic_ber), (JointMLDetector(cfg), noma_joint_ml_ber)):
        sim = _ber(det, b)
        th = rayleigh_curve(lambda g, fn=fn: fn(cfg, g), [snr_db])
        assert within(sim[0], th[0][0], n), (det.name, sim, th)
        assert within(sim[1], th[1][0], n), (det.name, sim, th)


def test_perfect_sic_bound_is_below_real_sic():
    """Genie-aided perfect SIC bounds real SIC User-2 BER from below."""
    cfg = SCENARIOS["main"].config
    g = np.logspace(1, 7, 30)
    _, ber2 = noma_sic_ber(cfg, g)
    assert np.all(noma_perfect_sic_user2_ber(cfg, g) <= ber2 + 1e-15)


def test_sic_theory_reduces_to_single_user_when_user2_power_vanishes():
    """alpha2 -> 0: User 1 sees plain 64-QAM at alpha1 * gamma."""
    cfg = NomaConfig(alpha1=1 - 1e-9)
    g = np.logspace(0.5, 3, 10)
    ber1, _ = noma_sic_ber(cfg, g)
    assert np.allclose(ber1, qam_ber_awgn(64, cfg.alpha1 * g), rtol=1e-5)
