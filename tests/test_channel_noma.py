"""Part 1 checkpoints: superposition power, channel statistics, SNR definition."""
import numpy as np
import pytest

from neurowave.scenarios import SCENARIOS
from neurowave.system import (NomaConfig, NomaDownlink, allocation_report, composite_min_distance,
                              noise_variance, rayleigh_fading, rician_fading, separability_alpha1,
                              sic_guard_margin, uniform_grid_alpha1)


@pytest.mark.parametrize("key", ["main", "spec", "qpsk"])
def test_superimposed_power_is_alpha1_plus_alpha2(key, rng):
    """Superposition power splits exactly as alpha1 + alpha2."""
    cfg = SCENARIOS[key].config
    sysm = NomaDownlink(cfg)
    # exact over the full constellation ...
    assert np.mean(np.abs(sysm.composite_constellation()) ** 2) == pytest.approx(1.0, abs=1e-12)
    # ... and empirically, with each user's power at alpha_i
    _, _, s1, s2, x = sysm.transmit(400_000, rng)
    assert np.mean(np.abs(x) ** 2) == pytest.approx(cfg.alpha1 + cfg.alpha2, rel=0.01)
    assert np.mean(np.abs(cfg.amp1 * s1) ** 2) == pytest.approx(cfg.alpha1, rel=0.01)
    assert np.mean(np.abs(cfg.amp2 * s2) ** 2) == pytest.approx(cfg.alpha2, rel=0.02)


def test_noise_variance_matches_snr_definition(rng):
    """Empirical noise variance matches sigma^2 = P*10^(-SNR/10); circular symmetry holds."""
    sysm = NomaDownlink(NomaConfig())
    for snr_db in (0.0, 10.0, 25.0):
        b = sysm.simulate(300_000, snr_db, rng, fading="awgn")
        n1 = b.y1 - b.h1 * b.x
        assert np.mean(np.abs(n1) ** 2) == pytest.approx(10 ** (-snr_db / 10), rel=0.02)
        # circular symmetry: equal power on I and Q, uncorrelated
        assert np.var(n1.real) == pytest.approx(np.var(n1.imag), rel=0.03)
    assert noise_variance(10.0, total_power=2.0) == pytest.approx(0.2)


def test_rayleigh_statistics(rng):
    """Rayleigh fading: unit mean power, exponential |h|^2, uniform phase."""
    h = rayleigh_fading(500_000, rng)
    assert np.mean(np.abs(h) ** 2) == pytest.approx(1.0, rel=0.01)
    # |h|^2 ~ Exp(1): P(|h|^2 < 0.1) = 1 - e^-0.1
    assert np.mean(np.abs(h) ** 2 < 0.1) == pytest.approx(1 - np.exp(-0.1), rel=0.03)
    # uniform phase
    hist, _ = np.histogram(np.angle(h), bins=8, range=(-np.pi, np.pi))
    assert np.allclose(hist / len(h), 1 / 8, atol=0.003)


def test_block_fading_holds_coefficient_per_frame(rng):
    """Block fading holds one coefficient constant per frame."""
    h = rayleigh_fading(1000, rng, frame_len=50)
    blocks = h.reshape(20, 50)
    assert np.all(blocks == blocks[:, :1])
    assert len(np.unique(h)) == 20


def test_rician_power(rng):
    """Rician fading keeps unit mean power."""
    h = rician_fading(300_000, rng, k_factor_db=10.0)
    assert np.mean(np.abs(h) ** 2) == pytest.approx(1.0, rel=0.01)


def test_received_signal_model(rng):
    """Received samples follow y = h*x + n with perfect-CSI estimates equal to h."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(10_000, 30.0, rng)
    assert np.allclose(b.x, cfg.amp1 * b.s1 + cfg.amp2 * b.s2)
    assert np.allclose(b.h1_est, b.h1) and np.allclose(b.h2_est, b.h2)
    assert np.std((b.y1 - b.h1 * b.x)) ** 2 == pytest.approx(1e-3, rel=0.1)


def test_ls_channel_estimation_error_variance(rng):
    """LS estimation error variance equals sigma^2 / n_pilots."""
    b = NomaDownlink(NomaConfig()).simulate(400_000, 20.0, rng, csi="ls", n_pilots=4)
    assert np.mean(np.abs(b.h1_est - b.h1) ** 2) == pytest.approx(0.01 / 4, rel=0.02)


def test_power_allocation_geometry():
    """Separability/uniform-grid thresholds and guard-margin sign change."""
    a_sep = separability_alpha1(64, 256)
    a_uni = uniform_grid_alpha1(64, 256)
    assert a_sep == pytest.approx(225 * 63 / 255 / (1 + 225 * 63 / 255))
    assert a_sep < a_uni < 1
    # uniform grid -> 16384-QAM with d_min = sqrt(6 / (M - 1))
    assert composite_min_distance(NomaConfig(alpha1=a_uni)) == pytest.approx(np.sqrt(6 / 16383), rel=1e-9)
    # guard margin changes sign at the separability limit
    assert sic_guard_margin(NomaConfig(alpha1=a_sep + 1e-6)) > 0 > sic_guard_margin(NomaConfig(alpha1=a_sep - 1e-6))
    assert not allocation_report(SCENARIOS["spec"].config)["sic_separable"]
    assert allocation_report(SCENARIOS["main"].config)["sic_separable"]
    # QPSK + QPSK at alpha1 = 0.8 is exactly a uniform 16-QAM grid
    assert uniform_grid_alpha1(4, 4) == pytest.approx(0.8)


def test_uniform_grid_maximises_min_distance():
    """The uniform-grid allocation maximises composite min distance."""
    a_uni = uniform_grid_alpha1(64, 256)
    d_uni = composite_min_distance(NomaConfig(alpha1=a_uni))
    for a in np.linspace(0.9, 0.999, 60):
        assert composite_min_distance(NomaConfig(alpha1=a)) <= d_uni + 1e-12
