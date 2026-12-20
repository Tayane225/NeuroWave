"""Part 3 - Neural network detectors.

All bit-output models map an input batch (N, F) to logits (N, k1 + k2) ordered
[bits1 | bits2] (bit = 1 <=> logit > 0) and are trained with binary
cross-entropy, so their outputs approximate the bit posteriors P(b = 1 | y, h).

* ``MLPDetector``  Option A exactly as suggested by the specification: a plain
                   fully-connected network on the 2-D received sample (+ the
                   effective SNR when CSI is used) with 14 sigmoid outputs.
* ``AxisNet``      NeuroWave's improved Option-A detector. It exploits two facts:
                   (1) I/Q separability - square QAM with independent I/Q noise
                       carries disjoint bits on each rail, so one shared sub-network
                       processes both rails (half the input dimension, twice the data);
                   (2) spectral bias - the User-2 bits flip every ~0.02 along a rail,
                       a high-frequency function that plain ReLU MLPs learn very
                       slowly; a learnable Fourier-feature embedding fixes this.
                   The effective SNR modulates the hidden layers (FiLM), letting the
                   network sharpen its posteriors as the noise shrinks.
* ``DeepSICNet``   Option B: two cascaded classifiers. Net 1 decides s1 (64-way
                   softmax), s1 is cancelled with the known power split, and Net 2
                   decides s2 (256-way softmax) from the residual.
"""
from __future__ import annotations

import math

import torch
from torch import nn

__all__ = ["MLPDetector", "AxisNet", "SymbolClassifier", "DeepSICNet", "build_model", "MODEL_REGISTRY"]

SNR_CLIP_DB = (-20.0, 100.0)
SNR_CENTER_DB, SNR_SCALE_DB = 40.0, 25.0


def _snr_feature(snr_db: torch.Tensor) -> torch.Tensor:
    """Normalise effective SNR (dB): clip to [-20, 100], centre 40 dB, scale 25 dB."""
    return (snr_db.clamp(*SNR_CLIP_DB) - SNR_CENTER_DB) / SNR_SCALE_DB


def _mlp(in_dim: int, hidden: list[int], out_dim: int, act=nn.ReLU) -> nn.Sequential:
    """Build a plain MLP: Linear+activation hidden layers followed by a linear head."""
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class MLPDetector(nn.Module):
    """Plain fully-connected detector (specification Option A).

    ``input_kind='csi'``: input [Re z, Im z, SNR_eff_dB];
    ``input_kind='no_csi'``: input [Re y, Im y] divided by its global standard
    deviation (``input_std``, measured on the training set).
    """

    def __init__(self, n_bits1: int, n_bits2: int, hidden=(64, 64), input_kind: str = "csi",
                 z_clip: float = 3.0, input_std: float = 1.0):
        """Build the fully-connected bit detector for the given input kind."""
        super().__init__()
        self.n_bits1, self.n_bits2 = n_bits1, n_bits2
        self.input_kind = input_kind
        self.z_clip = z_clip
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        in_dim = 3 if input_kind == "csi" else 2
        self.net = _mlp(in_dim, list(hidden), n_bits1 + n_bits2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (N, F) inputs to (N, k1+k2) bit logits in [bits1 | bits2] order."""
        if self.input_kind == "csi":
            z = x[:, :2].clamp(-self.z_clip, self.z_clip)
            feats = torch.cat([z, _snr_feature(x[:, 2:3])], dim=1)
        else:
            feats = x / self.input_std
        return self.net(feats)


class FourierEmbedding(nn.Module):
    """[u, sin(w u + p), cos(w u + p)] with learnable frequencies w and phases p.

    Frequencies start on a geometric grid from ``f_min`` to ``f_max`` (radians per
    unit of u), i.e. periods from ~6 down to ~0.005 - generic, not tuned to the
    constellation; training then moves them where they are useful.
    """

    def __init__(self, n_freq: int = 24, f_min: float = 1.0, f_max: float = 1200.0, learnable: bool = True):
        """Initialise learnable frequencies on a geometric grid with zero phases."""
        super().__init__()
        w = torch.exp(torch.linspace(math.log(f_min), math.log(f_max), n_freq))
        self.freq = nn.Parameter(w, requires_grad=learnable)
        self.phase = nn.Parameter(torch.zeros(n_freq), requires_grad=learnable)
        self.out_dim = 1 + 2 * n_freq

    def forward(self, u: torch.Tensor) -> torch.Tensor:      # u: (N, 1)
        """Embed scalar u as [u, sin(w*u + p), cos(w*u + p)] with learned w and p."""
        a = u * self.freq + self.phase
        return torch.cat([u, torch.sin(a), torch.cos(a)], dim=1)


class FiLMBlock(nn.Module):
    """Residual block whose hidden activations are scaled/shifted by the SNR."""

    def __init__(self, width: int, cond_dim: int):
        """Residual linear block whose scale/shift are predicted from the conditioning input."""
        super().__init__()
        self.lin = nn.Linear(width, width)
        self.film = nn.Linear(cond_dim, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Apply the FiLM-conditioned residual update h + SiLU(Linear(h)*(1+gamma) + beta)."""
        gamma, beta = self.film(c).chunk(2, dim=1)
        return h + self.act(self.lin(h) * (1.0 + gamma) + beta)


class AxisNet(nn.Module):
    """Rail-wise (I/Q-shared) Fourier-feature detector with SNR conditioning.

    Input (N, 3) = [Re z, Im z, SNR_eff_dB]. Each rail r in {Re z, Im z} is mapped
    by the same network to the m1 + m2 bits it carries; outputs are reassembled
    into the [bits1 | bits2] order of the specification (14 logits for 64/256-QAM).
    """

    def __init__(self, n_bits1: int, n_bits2: int, width: int = 128, depth: int = 3, n_freq: int = 24,
                 z_clip: float = 3.0, f_max: float = 1200.0, fourier: bool = True, input_kind: str = "csi"):
        """Build the rail-shared Fourier/FiLM detector (CSI inputs, even bit counts)."""
        super().__init__()
        if input_kind != "csi":
            raise ValueError("AxisNet needs CSI-equalised inputs")
        if n_bits1 % 2 or n_bits2 % 2:
            raise ValueError("square QAM expected")
        self.n_bits1, self.n_bits2 = n_bits1, n_bits2
        self.m1, self.m2 = n_bits1 // 2, n_bits2 // 2
        self.input_kind = input_kind
        self.z_clip = z_clip
        self.embed = FourierEmbedding(n_freq, f_max=f_max) if fourier else None
        emb_dim = self.embed.out_dim if fourier else 1
        self.inp = nn.Linear(emb_dim + 1, width)
        self.blocks = nn.ModuleList(FiLMBlock(width, 1) for _ in range(depth))
        self.head = nn.Linear(width, self.m1 + self.m2)
        self.act = nn.SiLU()

    def rail_logits(self, r: torch.Tensor, snr_feat: torch.Tensor) -> torch.Tensor:
        """Logits (N, m1 + m2) of the bits carried by one rail."""
        u = r.clamp(-self.z_clip, self.z_clip)
        e = self.embed(u) if self.embed is not None else u
        h = self.act(self.inp(torch.cat([e, snr_feat], dim=1)))
        for blk in self.blocks:
            h = blk(h, snr_feat)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process both rails through the shared sub-network and reassemble [bits1 | bits2] logits."""
        n = x.shape[0]
        v = _snr_feature(x[:, 2:3])
        out = self.rail_logits(torch.cat([x[:, 0:1], x[:, 1:2]], dim=0), torch.cat([v, v], dim=0))
        li, lq = out[:n], out[n:]
        m1 = self.m1
        return torch.cat([li[:, :m1], lq[:, :m1], li[:, m1:], lq[:, m1:]], dim=1)


class SymbolClassifier(nn.Module):
    """2-D input [Re, Im, SNR_dB] -> M-way softmax logits (one DeepSIC stage)."""

    def __init__(self, n_classes: int, hidden=(128, 128), z_clip: float = 3.0):
        """Build one DeepSIC classification stage (3 inputs -> n_classes logits)."""
        super().__init__()
        self.z_clip = z_clip
        self.net = _mlp(3, list(hidden), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify (N, 3) inputs into n_classes logits."""
        z = x[:, :2].clamp(-self.z_clip, self.z_clip)
        return self.net(torch.cat([z, _snr_feature(x[:, 2:3])], dim=1))


class DeepSICNet(nn.Module):
    """Option B (deep SIC): stage-1 classifier for s1, model-based cancellation,
    stage-2 classifier for s2 on the residual normalised by sqrt(alpha2 P).

    ``amp1`` and ``amp2`` are sqrt(alpha_i P). Stage-2 input is
    [(z - amp1 s1_hat) / amp2, SNR_eff_dB + 10 log10(alpha2 P)], i.e. a normalised
    M2-QAM observation. Class index = integer value of the symbol's Gray bits.
    """

    input_kind = "csi"

    def __init__(self, m1: int, m2: int, amp1: float, amp2: float,
                 hidden1=(128, 128), hidden2=(256, 256)):
        """Build the two-stage cascade and cache User-1 constellation points for cancellation."""
        super().__init__()
        from ..system.modulation import SquareQAM

        self.m1, self.m2 = m1, m2
        self.amp1, self.amp2 = float(amp1), float(amp2)
        points1 = torch.as_tensor(SquareQAM(m1).points, dtype=torch.complex64)
        self.register_buffer("points1", torch.view_as_real(points1).clone())
        self.stage1 = SymbolClassifier(m1, hidden1)
        self.stage2 = SymbolClassifier(m2, hidden2, z_clip=6.0)

    def stage2_inputs(self, x: torch.Tensor, labels1: torch.Tensor) -> torch.Tensor:
        """Normalised stage-2 inputs after cancelling the stage-1 hard decision."""
        s1 = self.points1[labels1]                                  # (N, 2)
        r = (x[:, :2] - self.amp1 * s1) / self.amp2
        snr2 = x[:, 2:3] + 20.0 * math.log10(self.amp2)
        return torch.cat([r, snr2], dim=1)

    def forward(self, x: torch.Tensor):
        """Stage-1 argmax, model-based cancellation, then stage-2 classification."""
        logits1 = self.stage1(x)
        labels1 = logits1.argmax(dim=1)
        logits2 = self.stage2(self.stage2_inputs(x, labels1))
        return logits1, logits2


MODEL_REGISTRY = {"mlp": MLPDetector, "axisnet": AxisNet, "deepsic": DeepSICNet}


def build_model(kind: str, **kwargs) -> nn.Module:
    """Instantiate a detector by registry name (see MODEL_REGISTRY)."""
    try:
        return MODEL_REGISTRY[kind](**kwargs)
    except KeyError:
        raise KeyError(f"unknown model {kind!r}; choose from {sorted(MODEL_REGISTRY)}") from None
