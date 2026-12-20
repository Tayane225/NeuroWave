"""Part 1 checkpoints: constellation normalisation, Gray mapping, (de)modulation."""
import numpy as np
import pytest

from neurowave.system.modulation import SquareQAM, bits_to_int, gray_encode, int_to_bits

ORDERS = [4, 16, 64, 256]


@pytest.mark.parametrize("order", ORDERS)
def test_unit_average_energy(order):
    """Every square-QAM constellation has exactly unit average energy."""
    q = SquareQAM(order)
    assert np.mean(np.abs(q.points) ** 2) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("order", ORDERS)
def test_points_are_distinct_and_square_grid(order):
    """Constellation points are distinct, on a square grid, with expected min distance."""
    q = SquareQAM(order)
    assert len(np.unique(np.round(q.points, 12))) == order
    assert q.min_distance == pytest.approx(np.sqrt(6.0 / (order - 1)))


@pytest.mark.parametrize("order", ORDERS)
def test_gray_property_neighbours_differ_in_one_bit(order):
    """Horizontally/vertically adjacent points must differ in exactly one bit."""
    q = SquareQAM(order)
    bits = q.labels_to_bits(np.arange(order))
    d = np.abs(q.points[:, None] - q.points[None, :])
    neighbours = np.isclose(d, q.min_distance)
    hamming = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    assert np.all(hamming[neighbours] == 1)
    # every interior point has 4 neighbours, so the count is 2*L*(L-1)*2
    L = q.levels_per_axis
    assert neighbours.sum() == 4 * L * (L - 1)


@pytest.mark.parametrize("order", ORDERS)
def test_modulate_demodulate_roundtrip(order, rng):
    """Modulate/demodulate round trip is exact, also under in-cell perturbations."""
    q = SquareQAM(order)
    bits = q.random_bits(20000, rng)
    s = q.modulate(bits)
    assert np.array_equal(q.demodulate(s), bits)
    # small perturbations inside the decision region do not change decisions
    noise = 0.49 * q.min_distance / np.sqrt(2) * (rng.uniform(-1, 1, s.shape) + 1j * rng.uniform(-1, 1, s.shape))
    assert np.array_equal(q.demodulate(s + noise), bits)


@pytest.mark.parametrize("order", ORDERS)
def test_points_ordering_matches_labels(order, rng):
    """points[label] reproduces modulate(bits) for random bits."""
    q = SquareQAM(order)
    bits = q.random_bits(1000, rng)
    assert np.allclose(q.points[q.bits_to_labels(bits)], q.modulate(bits))


def test_standard_64qam_levels():
    """64-QAM axis levels are the odd integers scaled by 1/sqrt(42)."""
    q = SquareQAM(64)
    assert np.allclose(q.axis_levels * np.sqrt(42), [-7, -5, -3, -1, 1, 3, 5, 7])


def test_bit_helpers():
    """Bit/int conversions round-trip; Gray code flips one bit per step."""
    v = np.arange(256)
    assert np.array_equal(bits_to_int(int_to_bits(v, 8)), v)
    g = gray_encode(v)
    assert np.all(np.unpackbits((g[1:] ^ g[:-1]).astype(np.uint8)).reshape(-1, 8).sum(1) == 1)


def test_rejects_non_square_orders():
    """Non-square constellation orders are rejected."""
    for m in (2, 8, 32, 100):
        with pytest.raises(ValueError):
            SquareQAM(m)
