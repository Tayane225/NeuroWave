"""Part 1 - Square M-QAM with binary-reflected Gray mapping.

Bit layout of one symbol (k = log2(M) bits, most significant bit first)::

    [ b_0 ... b_{k/2-1} | b_{k/2} ... b_{k-1} ]
      in-phase (I) bits   quadrature (Q) bits

Each half is the Gray label of the PAM level index on that axis, so the
constellation is the Cartesian product of two Gray-coded sqrt(M)-PAMs:
horizontally or vertically adjacent points differ in exactly one bit.
Points are scaled so that E|s|^2 = 1 for equiprobable symbols.

Because the I and Q axes are independent and carry disjoint bits, every
detector in this project can work axis by axis. ``SquareQAM`` therefore exposes
both the 2-D view (``modulate`` / ``demodulate``) and the per-axis view
(``axis_levels``, ``axis_bits``, ``decide_axis``).
"""
from __future__ import annotations

import numpy as np

__all__ = ["SquareQAM", "gray_encode", "int_to_bits", "bits_to_int"]


def gray_encode(n: np.ndarray | int) -> np.ndarray | int:
    """Binary-reflected Gray code of ``n``."""
    return n ^ (n >> 1)


def int_to_bits(values: np.ndarray, n_bits: int) -> np.ndarray:
    """Integers -> bit arrays of shape (..., n_bits), MSB first, dtype uint8."""
    values = np.asarray(values, dtype=np.int64)
    shifts = np.arange(n_bits - 1, -1, -1, dtype=np.int64)
    return ((values[..., None] >> shifts) & 1).astype(np.uint8)


def bits_to_int(bits: np.ndarray) -> np.ndarray:
    """Bit arrays of shape (..., n_bits), MSB first -> integers."""
    bits = np.asarray(bits)
    n_bits = bits.shape[-1]
    weights = (1 << np.arange(n_bits - 1, -1, -1, dtype=np.int64))
    return bits.astype(np.int64) @ weights


class SquareQAM:
    """Unit-average-energy square M-QAM (M = 4, 16, 64, 256, ...) with Gray mapping."""

    def __init__(self, order: int):
        """Build Gray-coded square QAM of the given order (must be 4^n, E|s|^2 = 1)."""
        k = int(round(np.log2(order)))
        if order < 4 or 2 ** k != order or k % 2:
            raise ValueError(f"square QAM needs M = 4^n (4, 16, 64, 256, ...), got {order}")
        self.order = order
        self.bits_per_symbol = k
        self.bits_per_axis = k // 2
        self.levels_per_axis = 2 ** (k // 2)
        # Odd-integer PAM levels -(L-1), ..., -1, 1, ..., L-1 have mean energy
        # (L^2-1)/3 per axis, i.e. 2(M-1)/3 per complex symbol.
        self.scale = 1.0 / np.sqrt(2.0 * (order - 1) / 3.0)
        L = self.levels_per_axis
        self.axis_levels = (2.0 * np.arange(L) - (L - 1)) * self.scale
        self.axis_thresholds = 0.5 * (self.axis_levels[:-1] + self.axis_levels[1:])
        self.min_distance = 2.0 * self.scale

        gray = gray_encode(np.arange(L))
        self.axis_bits = int_to_bits(gray, self.bits_per_axis)  # (L, m): label of level i
        self._index_of_label = np.empty(L, dtype=np.int64)
        self._index_of_label[gray] = np.arange(L)

        # Constellation indexed by the symbol's integer label (bits read MSB first).
        labels = np.arange(order)
        i_idx = self._index_of_label[labels >> self.bits_per_axis]
        q_idx = self._index_of_label[labels & (L - 1)]
        self.points = self.axis_levels[i_idx] + 1j * self.axis_levels[q_idx]

    # ------------------------------------------------------------------ naming
    @property
    def name(self) -> str:
        """Human-readable constellation name (QPSK for order 4, else M-QAM)."""
        return "QPSK" if self.order == 4 else f"{self.order}-QAM"

    def __repr__(self) -> str:
        """Compact representation, e.g. SquareQAM(64)."""
        return f"SquareQAM({self.order})"

    # ------------------------------------------------------------- bits <-> idx
    def random_bits(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw uniform random bit blocks for this constellation."""
        return rng.integers(0, 2, size=(n, self.bits_per_symbol), dtype=np.uint8)

    def bits_to_axis_indices(self, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bits (..., k) -> PAM level indices (i_idx, q_idx), each in [0, sqrt(M))."""
        m = self.bits_per_axis
        i_idx = self._index_of_label[bits_to_int(bits[..., :m])]
        q_idx = self._index_of_label[bits_to_int(bits[..., m:])]
        return i_idx, q_idx

    def axis_indices_to_bits(self, i_idx: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        """PAM level indices -> Gray bit labels on both axes."""
        return np.concatenate([self.axis_bits[i_idx], self.axis_bits[q_idx]], axis=-1)

    def axis_indices_to_symbols(self, i_idx: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        """PAM level indices -> complex constellation symbols."""
        return self.axis_levels[i_idx] + 1j * self.axis_levels[q_idx]

    def bits_to_labels(self, bits: np.ndarray) -> np.ndarray:
        """Bits -> integer symbol label in [0, M) (index into ``points``)."""
        return bits_to_int(bits)

    def labels_to_bits(self, labels: np.ndarray) -> np.ndarray:
        """Integer symbol labels -> MSB-first bit arrays."""
        return int_to_bits(labels, self.bits_per_symbol)

    # ----------------------------------------------------------- (de)modulation
    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """Bits (N, k) -> unit-energy complex symbols (N,)."""
        return self.axis_indices_to_symbols(*self.bits_to_axis_indices(bits))

    def decide_axis(self, r: np.ndarray) -> np.ndarray:
        """Nearest PAM level index for real samples ``r`` (ML decision in AWGN)."""
        return np.searchsorted(self.axis_thresholds, r, side="right")

    def demodulate(self, z: np.ndarray) -> np.ndarray:
        """Hard ML demodulation (nearest constellation point) of equalised samples."""
        return self.axis_indices_to_bits(self.decide_axis(z.real), self.decide_axis(z.imag))

    def demodulate_symbols(self, z: np.ndarray) -> np.ndarray:
        """Hard ML decisions as constellation symbols (nearest point per axis)."""
        return self.axis_indices_to_symbols(self.decide_axis(z.real), self.decide_axis(z.imag))
