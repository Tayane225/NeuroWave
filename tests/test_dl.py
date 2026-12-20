"""Part 3 checkpoints: datasets, model I/O conventions, a small convergence test,
checkpoint round trip."""
import numpy as np
import pytest
import torch

from neurowave.detection import BitwiseMAPDetector
from neurowave.dl import (AxisNet, DeepSICDetector, DeepSICNet, MLPDetector, NeuralBitDetector, TrainConfig,
                          csi_inputs, detector_from_checkpoint, generate_dataset, save_checkpoint, train_bitwise)
from neurowave.scenarios import SCENARIOS
from neurowave.system import NomaDownlink

torch.set_num_threads(2)


def test_dataset_generation_and_split():
    """Dataset shapes, split sizes, input/label formats and seed reproducibility."""
    cfg = SCENARIOS["main"].config
    ds = generate_dataset(cfg, 10_000, (0, 60), seed=3, chunk=4000)
    assert len(ds) == 10_000 and ds.bits1.shape == (10_000, 6) and ds.bits2.shape == (10_000, 8)
    assert 0 <= ds.snr_db.min() and ds.snr_db.max() <= 60
    tr, va, te = ds.split()
    assert (len(tr), len(va), len(te)) == (8000, 1000, 1000)
    x = ds.inputs("csi")
    assert x.shape == (10_000, 3) and x.dtype == np.float32
    assert ds.labels().shape == (10_000, 14)
    # reproducible
    ds2 = generate_dataset(cfg, 10_000, (0, 60), seed=3, chunk=4000)
    assert np.array_equal(ds.y, ds2.y) and np.array_equal(ds.bits2, ds2.bits2)


def test_csi_inputs_are_equalised_samples(rng):
    """CSI inputs are [Re z, Im z, effective SNR] with z = y/h."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(1000, 200.0, rng)
    x = csi_inputs(b.y1, b.h1, b.noise_var)
    assert np.allclose(x[:, 0] + 1j * x[:, 1], b.x, atol=1e-6)
    assert np.allclose(x[:, 2], 10 * np.log10(np.abs(b.h1) ** 2 / b.noise_var), rtol=1e-5)


def test_axisnet_output_order_follows_iq_symmetry():
    """Swapping I and Q at the input must swap the I- and Q-bits of each user."""
    torch.manual_seed(0)
    net = AxisNet(6, 8, width=16, depth=1, n_freq=4).eval()
    x = torch.randn(64, 3)
    x_swapped = x[:, [1, 0, 2]]
    out, out_s = net(x), net(x_swapped)
    perm = [3, 4, 5, 0, 1, 2] + [6 + i for i in (4, 5, 6, 7, 0, 1, 2, 3)]
    assert torch.allclose(out[:, perm], out_s, atol=1e-6)


def test_model_shapes():
    """MLP/DeepSIC output shapes for CSI and no-CSI configurations."""
    x = torch.randn(10, 3)
    assert MLPDetector(6, 8).forward(x).shape == (10, 14)
    assert MLPDetector(6, 8, input_kind="no_csi").forward(x[:, :2]).shape == (10, 14)
    cfg = SCENARIOS["main"].config
    l1, l2 = DeepSICNet(64, 256, cfg.amp1, cfg.amp2)(x)
    assert l1.shape == (10, 64) and l2.shape == (10, 256)


def test_deepsic_cancellation_with_correct_decisions(rng):
    """DeepSIC stage-2 inputs recover s2 exactly under correct stage-1 decisions."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(500, 200.0, rng)
    net = DeepSICNet(64, 256, cfg.amp1, cfg.amp2)
    x = torch.from_numpy(csi_inputs(b.y1, b.h1, b.noise_var))
    labels1 = torch.from_numpy(NomaDownlink(cfg).qam1.bits_to_labels(b.bits1))
    r = net.stage2_inputs(x, labels1).numpy()
    assert np.allclose(r[:, 0] + 1j * r[:, 1], b.s2, atol=1e-4)


def test_small_network_learns_qpsk_noma(tmp_path):
    """Specification checkpoint: on the QPSK case a small MLP converges to the
    optimal (bit-wise MAP) error rate."""
    cfg = SCENARIOS["qpsk"].config
    ds = generate_dataset(cfg, 120_000, (10, 25), seed=0)
    tr, va, te = ds.split()
    model = MLPDetector(2, 2, hidden=(32, 32))
    train_bitwise(model, tr, va, TrainConfig(epochs=6, batch_size=512, lr=3e-3, patience=6, threads=2),
                  log=lambda *_: None)
    det = NeuralBitDetector(model, cfg)
    y, h, nv = te.y.astype(complex), te.h_est.astype(complex), te.noise_var.astype(float)
    dnn = det.detect(y, h, nv)
    opt = BitwiseMAPDetector(cfg).detect(y, h, nv)
    for u, bits in enumerate((te.bits1, te.bits2)):
        ber_dnn, ber_opt = np.mean(dnn[u] != bits), np.mean(opt[u] != bits)
        assert ber_dnn <= 1.15 * ber_opt + 2e-3, (u, ber_dnn, ber_opt)

    # checkpoint round trip reproduces the decisions
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, "mlp", {"n_bits1": 2, "n_bits2": 2, "hidden": [32, 32]}, cfg)
    det2 = detector_from_checkpoint(path, "reloaded")
    again = det2.detect(y, h, nv)
    assert np.array_equal(again[0], dnn[0]) and np.array_equal(again[1], dnn[1])


def test_deepsic_detector_wrapper_outputs_bits(rng):
    """DeepSICDetector wrapper emits valid bit arrays of the right shape."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(100, 30.0, rng)
    det = DeepSICDetector(DeepSICNet(64, 256, cfg.amp1, cfg.amp2), cfg)
    b1, b2 = det.detect(b.y1, b.h1, b.noise_var)
    assert b1.shape == (100, 6) and b2.shape == (100, 8)
    assert set(np.unique(b1)) <= {0, 1}


def test_no_csi_input_cannot_beat_chance_under_random_phase(rng):
    """Information-theoretic sanity check behind the no-CSI ablation: with a uniform
    random channel phase, the received sample alone carries no information about the
    sign bits of each rail, so their error rate must be 1/2 for any detector."""
    cfg = SCENARIOS["main"].config
    b = NomaDownlink(cfg).simulate(200_000, 60.0, rng)
    # sign bit of the I rail of user 1 (first Gray bit) vs the sign of Re(y): chance level
    guess = (b.y1.real > 0).astype(np.uint8)
    true_msb = b.bits1[:, 0]
    assert np.mean(guess == true_msb) == pytest.approx(0.5, abs=0.01)
