"""Part 2 - Conventional detectors for the two-user downlink.

Every detector maps what one receiver observes, (y, h_est, sigma^2), to that
receiver's hard estimates of *both* users' bits::

    bits1_hat, bits2_hat = detector.detect(y, h, noise_var)

Receiver 1 keeps ``bits1_hat`` and receiver 2 keeps ``bits2_hat``. All detectors
use the receiver's CSI (perfect by default, as the specification assumes).

* ``SICDetector``         - conventional hard successive interference cancellation
                            (the baseline of Part 2).
* ``JointMLDetector``     - joint maximum-likelihood detection over the M1*M2
                            superimposed points ("ideal" reference, Part 2.3).
* ``BitwiseMAPDetector``  - per-bit maximum a-posteriori detection, the BER-optimal
                            symbol-by-symbol detector. A DNN trained with binary
                            cross-entropy approximates exactly this rule, so it is
                            the bound the DL detector is measured against.

Because square QAM is a product of two PAMs, the I and Q rails are processed
separately: per rail the superimposed signal has L1*L2 = 128 levels.
"""
from __future__ import annotations

import numpy as np

from ..system.noma import NomaConfig, NomaDownlink

__all__ = ["Detector", "SICDetector", "JointMLDetector", "BitwiseMAPDetector"]


class Detector:
    """Base class: ``detect(y, h, noise_var) -> (bits1_hat, bits2_hat)``."""

    name = "detector"

    def __init__(self, config: NomaConfig):
        """Store the configuration and build the shared system/QAM helpers."""
        self.config = config
        self.system = NomaDownlink(config)
        self.qam1 = self.system.qam1
        self.qam2 = self.system.qam2

    def detect(self, y: np.ndarray, h: np.ndarray, noise_var) -> tuple[np.ndarray, np.ndarray]:
        """Detect both users' bits from one receiver observation (implemented by subclasses)."""
        raise NotImplementedError

    @staticmethod
    def equalize(y: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Zero-forcing equalisation z = y / h = x + n / h (single-tap channel)."""
        return y / h

    def _rails_to_bits(self, a_i, b_i, a_q, b_q):
        """Assemble per-rail PAM indices into [bits1 | bits2] in specification order."""
        bits1 = self.qam1.axis_indices_to_bits(a_i, a_q)
        bits2 = self.qam2.axis_indices_to_bits(b_i, b_q)
        return bits1, bits2


class SICDetector(Detector):
    """Conventional SIC (specification, Part 2.2) with correct power scaling.

    Receiver 2 (strong user):
        1) s1_hat = Q_64( (y2/h2) / sqrt(alpha1 P) )     # treat s2 as noise
        2) y2_res = y2 - sqrt(alpha1 P) s1_hat h2       # cancel User 1
        3) s2_hat = Q_256( (y2_res/h2) / sqrt(alpha2 P) )
    Receiver 1 (weak user) only performs step 1.

    Note: the specification's pseudocode writes Decoder64_QAM(y2/h2); the slicer
    must be applied to the signal divided by sqrt(alpha_i P), otherwise the decision
    thresholds do not match the scaled constellation.
    """

    name = "SIC"

    def _run(self, y, h):
        """Core SIC steps shared by ``detect`` and ``trace`` (single implementation)."""
        c = self.config
        z = self.equalize(y, h)
        a_i = self.qam1.decide_axis(z.real / c.amp1)
        a_q = self.qam1.decide_axis(z.imag / c.amp1)
        s1_hat = self.qam1.axis_indices_to_symbols(a_i, a_q)
        residual = z - c.amp1 * s1_hat
        b_i = self.qam2.decide_axis(residual.real / c.amp2)
        b_q = self.qam2.decide_axis(residual.imag / c.amp2)
        s2_hat = self.qam2.axis_indices_to_symbols(b_i, b_q)
        bits1, bits2 = self._rails_to_bits(a_i, b_i, a_q, b_q)
        return {"z": z, "s1_hat": s1_hat, "residual": residual, "s2_hat": s2_hat,
                "bits1": bits1, "bits2": bits2}

    def detect(self, y, h, noise_var=None):
        """Run hard SIC and return both users' bit estimates."""
        out = self._run(y, h)
        return out["bits1"], out["bits2"]

    def trace(self, y, h) -> dict:
        """Step-by-step SIC intermediates for visualization (same arithmetic as ``detect``).

        Returns equalised observation ``z = y/h``, stage-1 decision ``s1_hat`` (unit-energy
        64-QAM symbols), equalised residual ``z - sqrt(alpha1 P) s1_hat``, stage-2 decision
        ``s2_hat`` and the resulting bits. All arrays have the shape of ``y`` (bits: (N, k)).
        """
        return self._run(y, h)


class JointMLDetector(Detector):
    """Joint ML: nearest of the M1*M2 superimposed points, i.e. per rail the
    nearest of the L1*L2 composite levels."""

    name = "Joint ML"

    def __init__(self, config: NomaConfig):
        """Precompute sorted composite levels and their decision thresholds."""
        super().__init__(config)
        u = self.system.composite_axis_levels().ravel()          # index p = a*L2 + b
        self._order = np.argsort(u, kind="stable")
        us = u[self._order]
        self._thresholds = 0.5 * (us[:-1] + us[1:])
        self._l2 = self.qam2.levels_per_axis

    def _rail(self, r):
        """Nearest composite level for one rail, split back into (user1, user2) indices."""
        p = self._order[np.searchsorted(self._thresholds, r, side="right")]
        return p // self._l2, p % self._l2

    def detect(self, y, h, noise_var=None):
        """Joint-ML detection: nearest superimposed point per rail."""
        z = self.equalize(y, h)
        a_i, b_i = self._rail(z.real)
        a_q, b_q = self._rail(z.imag)
        return self._rails_to_bits(a_i, b_i, a_q, b_q)


class BitwiseMAPDetector(Detector):
    """Bit-wise MAP detection (minimum-BER symbol-by-symbol detector).

    Per rail: z_r = u[a, b] + w, w ~ N(0, s^2) with s^2 = sigma^2 / (2|h|^2).
    For each of the m1 + m2 rail bits, LLR = log P(bit=0 | z) / P(bit=1 | z),
    marginalising over all L1*L2 equiprobable composite levels.
    """

    name = "Bitwise MAP"

    def __init__(self, config: NomaConfig, chunk: int = 65536):
        """Precompute composite levels and per-level bit indicators for LLR marginalisation."""
        super().__init__(config)
        self.chunk = chunk
        L1, L2 = self.qam1.levels_per_axis, self.qam2.levels_per_axis
        self._levels = self.system.composite_axis_levels().ravel()   # (L1*L2,)
        a = np.repeat(np.arange(L1), L2)
        b = np.tile(np.arange(L2), L1)
        # bit-is-one indicator for every (composite level, rail bit): (L1*L2, m1+m2)
        self._ones = np.concatenate([self.qam1.axis_bits[a], self.qam2.axis_bits[b]], axis=1).astype(np.float32)
        self._zeros = 1.0 - self._ones
        self._m1 = self.qam1.bits_per_axis

    def rail_llrs(self, r: np.ndarray, s2: np.ndarray) -> np.ndarray:
        """LLRs (N, m1+m2) of the rail bits [User-1 bits, User-2 bits]."""
        out = np.empty((len(r), self._ones.shape[1]))
        for k in range(0, len(r), self.chunk):
            rk, sk = r[k:k + self.chunk], s2[k:k + self.chunk]
            w = -((rk[:, None] - self._levels[None, :]) ** 2) / (2.0 * sk[:, None])
            w -= w.max(axis=1, keepdims=True)
            # Terms below e^-80 cannot change any decision; clipping keeps the
            # float32 exponentials normal (fast) and the LLRs finite (|LLR| <~ 85).
            e = np.exp(np.maximum(w, -80.0).astype(np.float32))
            p1 = e @ self._ones
            p0 = e @ self._zeros
            out[k:k + self.chunk] = np.log(p0) - np.log(p1)
        return out

    def llrs(self, y, h, noise_var):
        """(LLR1 (N, k1), LLR2 (N, k2)) in the standard bit order of each user."""
        z = self.equalize(y, h)
        s2 = np.broadcast_to(np.asarray(noise_var, dtype=np.float64), z.shape) / (2.0 * np.abs(h) ** 2)
        li, lq = self.rail_llrs(z.real, s2), self.rail_llrs(z.imag, s2)
        m1 = self._m1
        llr1 = np.concatenate([li[:, :m1], lq[:, :m1]], axis=1)
        llr2 = np.concatenate([li[:, m1:], lq[:, m1:]], axis=1)
        return llr1, llr2

    def detect(self, y, h, noise_var):
        """Bit-wise MAP decisions from the exact LLRs (bit = 1 where LLR < 0)."""
        llr1, llr2 = self.llrs(y, h, noise_var)
        return (llr1 < 0).astype(np.uint8), (llr2 < 0).astype(np.uint8)
