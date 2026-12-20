"""Part 3 - Named detector variants (architecture + training recipe).

Every variant is trained by ``scripts/part3_train_dl.py --model <name>``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..system.noma import NomaConfig

__all__ = ["ModelSpec", "MODEL_SPECS", "model_kwargs_for"]


@dataclass(frozen=True)
class ModelSpec:
    """Named detector variant: architecture kind, constructor kwargs and training recipe."""
    kind: str                       # key of models.MODEL_REGISTRY
    display_name: str
    kwargs: dict = field(default_factory=dict)
    epochs: int = 20
    batch_size: int = 2048
    lr: float = 2e-3
    patience: int = 4
    n_samples: int = 1_000_000      # total samples (80 % train / 10 % val / 10 % test)
    description: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "mlp_spec": ModelSpec(
        "mlp", "DNN-MLP 2x64 (spec)", {"hidden": (64, 64)},
        epochs=20, batch_size=1024, lr=1e-3, patience=4,
        description="Specification Option A: [Re z, Im z, SNR] -> Dense(64,ReLU) x2 -> 14 sigmoid",
    ),
    "mlp_large": ModelSpec(
        "mlp", "DNN-MLP 3x256", {"hidden": (256, 256, 256)},
        epochs=20, batch_size=2048, lr=1e-3, patience=4,
        description="Wider/deeper plain MLP, same inputs/outputs (capacity ablation)",
    ),
    "axisnet": ModelSpec(
        "axisnet", "NeuroWave AxisNet", {"width": 128, "depth": 3, "n_freq": 24},
        epochs=20, batch_size=2048, lr=2e-3, patience=4,
        description="Rail-shared network, learnable Fourier features, SNR-FiLM residual blocks",
    ),
    "axisnet_nofourier": ModelSpec(
        "axisnet", "AxisNet w/o Fourier", {"width": 128, "depth": 3, "fourier": False},
        epochs=20, batch_size=2048, lr=2e-3, patience=4,
        description="AxisNet ablation without the Fourier-feature embedding",
    ),
    "deepsic": ModelSpec(
        "deepsic", "DeepSIC (Option B)", {"hidden1": (128, 128), "hidden2": (256, 256)},
        epochs=15, batch_size=2048, lr=2e-3, patience=4,
        description="Specification Option B: 64-way stage-1 net, cancellation, 256-way stage-2 net",
    ),
    "mlp_nocsi": ModelSpec(
        "mlp", "DNN no-CSI", {"hidden": (128, 128, 128), "input_kind": "no_csi"},
        epochs=10, batch_size=2048, lr=1e-3, patience=3, n_samples=500_000,
        description="Literal spec reading: input [Re y, Im y] only, h never given (ablation)",
    ),
}


def model_kwargs_for(spec: ModelSpec, config: NomaConfig, input_std: float | None = None) -> dict:
    """Full constructor kwargs for a variant on a given system configuration."""
    kw = dict(spec.kwargs)
    if spec.kind == "deepsic":
        kw.update(m1=config.m1, m2=config.m2, amp1=config.amp1, amp2=config.amp2)
    else:
        kw.update(n_bits1=config.bits1, n_bits2=config.bits2)
    if kw.get("input_kind") == "no_csi" and input_std is not None:
        kw["input_std"] = float(input_std)
    for key in ("hidden", "hidden1", "hidden2"):
        if key in kw:
            kw[key] = list(kw[key])
    return kw
