"""Part 1 - Two-user downlink NOMA transmitter and link simulator.

Signal model (specification, Part 1)::

    x   = sqrt(alpha1 P) s1 + sqrt(alpha2 P) s2,      alpha1 + alpha2 = 1
    y_i = h_i x + n_i,   h_i ~ CN(0, var_hi),  n_i ~ CN(0, sigma^2),   i = 1, 2

User 1 is the weak (far) user with 64-QAM and the larger power share alpha1;
User 2 is the strong (near) user with 256-QAM and alpha2 = 1 - alpha1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .channel import awgn, complex_normal, noise_variance, rayleigh_fading, repeat_per_frame, rician_fading
from .modulation import SquareQAM

__all__ = ["NomaConfig", "NomaBatch", "NomaDownlink"]


@dataclass(frozen=True)
class NomaConfig:
    """System parameters of the two-user downlink."""

    m1: int = 64            # User 1 (weak user) modulation order
    m2: int = 256           # User 2 (strong user) modulation order
    alpha1: float = 0.8     # power fraction of User 1 (alpha2 = 1 - alpha1)
    total_power: float = 1.0
    var_h1: float = 1.0     # E|h1|^2
    var_h2: float = 1.0     # E|h2|^2
    label: str = field(default="", compare=False)

    def __post_init__(self):
        """Validate alpha1 in (0, 1) and positive total power."""
        if not 0.0 < self.alpha1 < 1.0:
            raise ValueError("alpha1 must lie in (0, 1)")
        if self.total_power <= 0:
            raise ValueError("total_power must be positive")

    @property
    def alpha2(self) -> float:
        """User 2 power fraction (1 - alpha1)."""
        return 1.0 - self.alpha1

    @property
    def amp1(self) -> float:
        """Amplitude sqrt(alpha1 P) applied to the unit-energy s1."""
        return float(np.sqrt(self.alpha1 * self.total_power))

    @property
    def amp2(self) -> float:
        """Amplitude sqrt(alpha2 * P) applied to the unit-energy s2."""
        return float(np.sqrt(self.alpha2 * self.total_power))

    @property
    def bits1(self) -> int:
        """Bits per symbol of User 1 (log2 of its modulation order)."""
        return int(np.log2(self.m1))

    @property
    def bits2(self) -> int:
        """Bits per symbol of User 2 (log2 of its modulation order)."""
        return int(np.log2(self.m2))

    def describe(self) -> str:
        """One-line human-readable system description."""
        q1, q2 = SquareQAM(self.m1).name, SquareQAM(self.m2).name
        return f"U1 {q1} (a1={self.alpha1:.4f}) + U2 {q2} (a2={self.alpha2:.4f})"

    def to_dict(self) -> dict:
        """Serialise the configuration to a plain dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NomaConfig":
        """Rebuild a configuration from its dict form."""
        return cls(**d)


@dataclass
class NomaBatch:
    """One block of simulated downlink transmissions (all arrays have length N)."""

    bits1: np.ndarray       # (N, log2 M1) uint8
    bits2: np.ndarray       # (N, log2 M2) uint8
    s1: np.ndarray
    s2: np.ndarray
    x: np.ndarray
    h1: np.ndarray
    h2: np.ndarray
    h1_est: np.ndarray      # CSI available at receiver 1 (== h1 for perfect CSI)
    h2_est: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    noise_var: np.ndarray   # sigma^2 per sample
    snr_db: np.ndarray

    def __len__(self) -> int:
        """Number of symbols in the batch."""
        return len(self.x)

    def receiver(self, user: int) -> tuple[np.ndarray, np.ndarray]:
        """(y_i, h_i_est) observed by receiver ``user`` (1 or 2)."""
        if user == 1:
            return self.y1, self.h1_est
        if user == 2:
            return self.y2, self.h2_est
        raise ValueError("user must be 1 or 2")


class NomaDownlink:
    """Bit generation, Gray QAM mapping, superposition, fading and AWGN."""

    FADING_MODELS = ("rayleigh", "rician", "awgn")
    CSI_MODES = ("perfect", "ls")

    def __init__(self, config: NomaConfig):
        """Bind a configuration and its two QAM modulators."""
        self.config = config
        self.qam1 = SquareQAM(config.m1)
        self.qam2 = SquareQAM(config.m2)

    # ------------------------------------------------------------ transmitter
    def superpose(self, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        """x = sqrt(alpha1 P) s1 + sqrt(alpha2 P) s2."""
        return self.config.amp1 * s1 + self.config.amp2 * s2

    def transmit(self, n: int, rng: np.random.Generator):
        """Draw bits, modulate both users and return the superimposed signal."""
        bits1 = self.qam1.random_bits(n, rng)
        bits2 = self.qam2.random_bits(n, rng)
        s1 = self.qam1.modulate(bits1)
        s2 = self.qam2.modulate(bits2)
        return bits1, bits2, s1, s2, self.superpose(s1, s2)

    def composite_axis_levels(self) -> np.ndarray:
        """Per-axis levels of the superimposed constellation, shape (L1, L2).

        Entry [a, b] = sqrt(alpha1 P) * level1[a] + sqrt(alpha2 P) * level2[b];
        the 2-D superimposed constellation is the product of this set with itself.
        """
        c = self.config
        return c.amp1 * self.qam1.axis_levels[:, None] + c.amp2 * self.qam2.axis_levels[None, :]

    def composite_constellation(self) -> np.ndarray:
        """All M1*M2 superimposed points x (unit average energy)."""
        return (self.config.amp1 * self.qam1.points[:, None] + self.config.amp2 * self.qam2.points[None, :]).ravel()

    # ---------------------------------------------------------------- channel
    def _fading(self, n, rng, variance, fading, rician_k_db, frame_len):
        """Generate per-link fading coefficients for the requested model."""
        if fading == "rayleigh":
            return rayleigh_fading(n, rng, variance, frame_len)
        if fading == "rician":
            return rician_fading(n, rng, rician_k_db, variance, frame_len)
        if fading == "awgn":
            return np.full(n, np.sqrt(variance), dtype=np.complex128)
        raise ValueError(f"unknown fading model {fading!r}; choose from {self.FADING_MODELS}")

    @staticmethod
    def _estimate(h, noise_var, csi, n_pilots, frame_len, rng):
        """Receiver CSI. 'ls': least-squares estimate from ``n_pilots`` unit-power
        pilots per frame, h_est = h + e with e ~ CN(0, sigma^2 / n_pilots)."""
        if csi == "perfect":
            return h.copy()
        if csi == "ls":
            nv_frame = np.asarray(noise_var)[::frame_len] if np.ndim(noise_var) else noise_var
            m = -(-len(h) // frame_len)
            err = complex_normal(m, np.asarray(nv_frame) / n_pilots, rng)
            return h + repeat_per_frame(err, len(h), frame_len)
        raise ValueError(f"unknown CSI mode {csi!r}; choose from {NomaDownlink.CSI_MODES}")

    def simulate(self, n: int, snr_db, rng: np.random.Generator, *, fading: str = "rayleigh",
                 rician_k_db: float = 10.0, frame_len: int = 1, csi: str = "perfect",
                 n_pilots: int = 1) -> NomaBatch:
        """Simulate ``n`` superimposed symbols through both users' links.

        ``snr_db`` is a scalar or an array of length ``n`` (per-sample SNR, used to
        build training sets that span the whole SNR range).
        """
        c = self.config
        snr_db = np.broadcast_to(np.asarray(snr_db, dtype=np.float64), (n,)).copy()
        nv = noise_variance(snr_db, c.total_power)
        bits1, bits2, s1, s2, x = self.transmit(n, rng)
        h1 = self._fading(n, rng, c.var_h1, fading, rician_k_db, frame_len)
        h2 = self._fading(n, rng, c.var_h2, fading, rician_k_db, frame_len)
        y1 = h1 * x + awgn(n, nv, rng)
        y2 = h2 * x + awgn(n, nv, rng)
        h1_est = self._estimate(h1, nv, csi, n_pilots, frame_len, rng)
        h2_est = self._estimate(h2, nv, csi, n_pilots, frame_len, rng)
        return NomaBatch(bits1, bits2, s1, s2, x, h1, h2, h1_est, h2_est, y1, y2, nv, snr_db)
