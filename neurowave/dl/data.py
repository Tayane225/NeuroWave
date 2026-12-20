"""Part 3 - Training / validation / test datasets for the neural detectors.

One sample = one received superimposed symbol at one receiver:

    y = h x + n,   x = sqrt(alpha1 P) s1 + sqrt(alpha2 P) s2,
    h ~ CN(0, var_h)  (random per sample),   SNR ~ U[snr_min, snr_max] dB,

with labels = the 6 + 8 transmitted bits [bits1 | bits2]. Samples are drawn from
receiver 1 or receiver 2 at random, so the same detector serves both users and
covers unequal channel variances if ``var_h1 != var_h2``.

Inputs (``DetectionDataset.inputs``):
* ``"csi"``    [Re z, Im z, SNR_eff_dB] with z = y / h_est and
               SNR_eff = |h_est|^2 / sigma^2 (receiver CSI, as SIC uses).
* ``"no_csi"`` [Re y, Im y] only - the literal reading of the specification
               (h not given to the network); used as an ablation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..system.noma import NomaConfig, NomaDownlink

__all__ = ["DetectionDataset", "generate_dataset", "csi_inputs", "no_csi_inputs", "INPUT_KINDS"]

INPUT_KINDS = ("csi", "no_csi")


def csi_inputs(y: np.ndarray, h: np.ndarray, noise_var) -> np.ndarray:
    """(N, 3) float32 features [Re z, Im z, 10 log10(|h|^2 / sigma^2)], z = y / h."""
    z = y / h
    nv = np.broadcast_to(np.asarray(noise_var, dtype=np.float64), z.shape)
    snr_eff_db = 10.0 * np.log10(np.abs(h) ** 2 / nv)
    return np.stack([z.real, z.imag, snr_eff_db], axis=1).astype(np.float32)


def no_csi_inputs(y: np.ndarray, h=None, noise_var=None) -> np.ndarray:
    """(N, 2) float32 features [Re y, Im y]; scaling is done inside the model."""
    return np.stack([y.real, y.imag], axis=1).astype(np.float32)


def make_inputs(kind: str, y, h, noise_var) -> np.ndarray:
    """Build model input features of the requested kind from (y, h_est, noise_var)."""
    if kind == "csi":
        return csi_inputs(y, h, noise_var)
    if kind == "no_csi":
        return no_csi_inputs(y)
    raise ValueError(f"unknown input kind {kind!r}; choose from {INPUT_KINDS}")


@dataclass
class DetectionDataset:
    """Stored labelled samples: received signals, receiver CSI, noise, SNR and true bits."""
    y: np.ndarray          # complex64 (N,)
    h_est: np.ndarray      # complex64 (N,) receiver CSI
    noise_var: np.ndarray  # float32 (N,)
    snr_db: np.ndarray     # float32 (N,)
    bits1: np.ndarray      # uint8 (N, k1)
    bits2: np.ndarray      # uint8 (N, k2)

    def __len__(self) -> int:
        """Number of samples in the dataset."""
        return len(self.y)

    def inputs(self, kind: str = "csi") -> np.ndarray:
        """Model-ready feature matrix for the requested input kind."""
        return make_inputs(kind, self.y.astype(np.complex128), self.h_est.astype(np.complex128),
                           self.noise_var.astype(np.float64))

    def labels(self) -> np.ndarray:
        """(N, k1 + k2) float32 bit targets in the order [bits1 | bits2]."""
        return np.concatenate([self.bits1, self.bits2], axis=1).astype(np.float32)

    def subset(self, idx) -> "DetectionDataset":
        """Row-slice copy of the dataset (used for train/validation/test splits)."""
        return DetectionDataset(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))

    def split(self, fractions=(0.8, 0.1, 0.1)):
        """Contiguous train / validation / test split (samples are already i.i.d.)."""
        n = len(self)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        return (self.subset(slice(0, n_train)), self.subset(slice(n_train, n_train + n_val)),
                self.subset(slice(n_train + n_val, n)))

    def save(self, path: str | Path) -> None:
        """Persist the dataset to an .npz file (creates parent directories)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f: getattr(self, f) for f in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> "DetectionDataset":
        """Load a dataset previously written by save()."""
        with np.load(path) as d:
            return cls(**{f: d[f] for f in cls.__dataclass_fields__})


def generate_dataset(config: NomaConfig, n: int, snr_range_db=(0.0, 60.0), seed: int = 0, *,
                     fading: str = "rayleigh", csi: str = "perfect", n_pilots: int = 1,
                     chunk: int = 500_000) -> DetectionDataset:
    """Simulate ``n`` labelled received symbols with SNR uniform (in dB) over the range."""
    rng = np.random.default_rng(seed)
    system = NomaDownlink(config)
    parts = []
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        snr = rng.uniform(snr_range_db[0], snr_range_db[1], size=m)
        b = system.simulate(m, snr, rng, fading=fading, csi=csi, n_pilots=n_pilots)
        rx1 = rng.random(m) < 0.5
        parts.append(DetectionDataset(
            y=np.where(rx1, b.y1, b.y2).astype(np.complex64),
            h_est=np.where(rx1, b.h1_est, b.h2_est).astype(np.complex64),
            noise_var=b.noise_var.astype(np.float32),
            snr_db=b.snr_db.astype(np.float32),
            bits1=b.bits1, bits2=b.bits2,
        ))
    return DetectionDataset(*(np.concatenate([getattr(p, f) for p in parts])
                              for f in DetectionDataset.__dataclass_fields__))
