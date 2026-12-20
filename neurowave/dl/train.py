"""Part 3 - Training loops, checkpoints and the evaluation-time detector wrappers.

Training recipe (specification, Part 3.3): Adam, learning rate ~1e-3, mini-batches
of 128-4096, binary cross-entropy summed over the 14 bits (bit-output models) or
categorical cross-entropy (DeepSIC softmax stages), early stopping on the
validation loss with the best weights restored, and a cosine learning-rate decay.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..detection.classical import Detector
from ..system.noma import NomaConfig
from .data import DetectionDataset, make_inputs
from .models import AxisNet, DeepSICNet, MLPDetector, build_model

__all__ = [
    "TrainConfig", "fit", "train_bitwise", "train_deepsic", "predict_logits",
    "save_checkpoint", "load_checkpoint", "NeuralBitDetector", "DeepSICDetector", "detector_from_checkpoint",
]


@dataclass
class TrainConfig:
    """Hyperparameters and stopping rules for fit()/train_bitwise()/train_deepsic()."""
    epochs: int = 30
    batch_size: int = 2048
    lr: float = 2e-3
    min_lr: float = 2e-5
    weight_decay: float = 0.0
    patience: int = 6
    seed: int = 0
    max_minutes: float | None = None
    threads: int | None = None
    extra: dict = field(default_factory=dict)


def _set_seed(seed: int, threads: int | None):
    """Seed torch/numpy RNGs and optionally cap torch threads."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if threads:
        torch.set_num_threads(threads)


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray | torch.Tensor, batch: int = 131072) -> torch.Tensor:
    """Batched eval-mode forward pass returning concatenated logits."""
    model.eval()
    x = torch.as_tensor(x)
    return torch.cat([model(x[k:k + batch]) for k in range(0, len(x), batch)])


def fit(model: nn.Module, loss_fn, x_train: torch.Tensor, y_train: torch.Tensor,
        validate, cfg: TrainConfig, log=print, tag: str = "", *, on_epoch=None, should_cancel=None) -> dict:
    """Generic mini-batch training loop with cosine LR decay and early stopping.

    ``loss_fn(model, xb, yb) -> scalar``; ``validate(model) -> dict`` must contain
    ``val_loss``. Returns the history; the best (lowest val_loss) weights are restored.

    Optional hooks (used by the web platform; defaults preserve the original behavior):
    ``on_epoch(entry)`` is called after each epoch with a dict of that epoch's metrics;
    ``should_cancel()`` is consulted before each epoch — when it returns True the loop
    stops, restores the best weights so far, and marks ``history["cancelled"] = True``.
    """
    _set_seed(cfg.seed, cfg.threads)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(x_train)
    steps_per_epoch = math.ceil(n / cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(s, total) / total))) / cfg.lr)
    hist = {"epoch": [], "train_loss": [], "lr": [], "time_s": []}
    best, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    cancelled = False
    for epoch in range(1, cfg.epochs + 1):
        if should_cancel is not None and should_cancel():
            cancelled = True
            log(f"[{tag}] cancelled by request at epoch {epoch}")
            break
        model.train()
        perm = torch.randperm(n)
        running, count = 0.0, 0
        for k in range(0, n, cfg.batch_size):
            idx = perm[k:k + cfg.batch_size]
            loss = loss_fn(model, x_train[idx], y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(idx)
            count += len(idx)
        metrics = validate(model)
        hist["epoch"].append(epoch)
        hist["train_loss"].append(running / count)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["time_s"].append(time.time() - t0)
        for key, val in metrics.items():
            hist.setdefault(key, []).append(float(val))
        msg = " ".join(f"{k}={v:.4g}" for k, v in metrics.items())
        log(f"[{tag}] epoch {epoch:3d}  train_loss={running / count:.5f}  {msg}  ({time.time() - t0:.0f}s)")
        if on_epoch is not None:
            on_epoch({"epoch": epoch, "train_loss": running / count,
                      "lr": hist["lr"][-1], "time_s": hist["time_s"][-1],
                      **{k: float(v) for k, v in metrics.items()}})
        if metrics["val_loss"] < best - 1e-6:
            best, bad = metrics["val_loss"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"[{tag}] early stopping at epoch {epoch} (best val_loss={best:.5f})")
                break
        if cfg.max_minutes and (time.time() - t0) / 60 > cfg.max_minutes:
            log(f"[{tag}] time budget reached at epoch {epoch}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_loss"] = best
    hist["train_minutes"] = (time.time() - t0) / 60
    if cancelled:
        hist["cancelled"] = True
    return hist


def train_bitwise(model: nn.Module, train: DetectionDataset, val: DetectionDataset, cfg: TrainConfig,
                  log=print, tag: str = "", *, on_epoch=None, should_cancel=None) -> dict:
    """Train a bit-output model (MLPDetector / AxisNet) with summed BCE."""
    kind = model.input_kind
    x_tr = torch.from_numpy(train.inputs(kind))
    y_tr = torch.from_numpy(train.labels())
    x_va = torch.from_numpy(val.inputs(kind))
    y_va = torch.from_numpy(val.labels())
    k1 = train.bits1.shape[1]
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss_fn(m, xb, yb):
        """Summed binary cross-entropy over all bits, averaged over the batch."""
        return bce(m(xb), yb).sum(dim=1).mean()

    def validate(m):
        """Validation loss plus per-user BER of the current model."""
        logits = predict_logits(m, x_va)
        loss = bce(logits, y_va).sum(dim=1).mean().item()
        err = ((logits > 0).float() != y_va).float()
        return {"val_loss": loss, "val_ber1": err[:, :k1].mean().item(), "val_ber2": err[:, k1:].mean().item()}

    return fit(model, loss_fn, x_tr, y_tr, validate, cfg, log, tag, on_epoch=on_epoch, should_cancel=should_cancel)


def train_deepsic(model: DeepSICNet, train: DetectionDataset, val: DetectionDataset, cfg: TrainConfig,
                  log=print, tag: str = "", *, on_epoch=None, should_cancel=None) -> dict:
    """Sequential DeepSIC training: stage 1 on (y, s1); then stage 2 on residuals
    produced with stage 1's *own* hard decisions, so it learns the statistics of
    imperfect cancellation."""
    from ..system.modulation import bits_to_int

    x_tr = torch.from_numpy(train.inputs("csi"))
    x_va = torch.from_numpy(val.inputs("csi"))
    l1_tr, l2_tr = (torch.from_numpy(bits_to_int(b)) for b in (train.bits1, train.bits2))
    l1_va, l2_va = (torch.from_numpy(bits_to_int(b)) for b in (val.bits1, val.bits2))
    ce = nn.CrossEntropyLoss()

    for p in model.stage2.parameters():
        p.requires_grad_(False)

    def val1(m):
        """Stage-1 validation cross-entropy and symbol error rate."""
        lg = predict_logits(m.stage1, x_va)
        return {"val_loss": ce(lg, l1_va).item(), "val_ser1": (lg.argmax(1) != l1_va).float().mean().item()}

    h1 = fit(model, lambda m, xb, yb: ce(m.stage1(xb), yb), x_tr, l1_tr, val1, cfg, log, tag + "/stage1",
             on_epoch=(lambda e: on_epoch({"stage": 1, **e})) if on_epoch else None, should_cancel=should_cancel)

    for p in model.stage1.parameters():
        p.requires_grad_(False)
    for p in model.stage2.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        x2_tr = model.stage2_inputs(x_tr, predict_logits(model.stage1, x_tr).argmax(1))
        x2_va = model.stage2_inputs(x_va, predict_logits(model.stage1, x_va).argmax(1))

    def val2(m):
        """Stage-2 validation cross-entropy and symbol error rate."""
        lg = predict_logits(m.stage2, x2_va)
        return {"val_loss": ce(lg, l2_va).item(), "val_ser2": (lg.argmax(1) != l2_va).float().mean().item()}

    h2 = fit(model, lambda m, xb, yb: ce(m.stage2(xb), yb), x2_tr, l2_tr, val2, cfg, log, tag + "/stage2",
             on_epoch=(lambda e: on_epoch({"stage": 2, **e})) if on_epoch else None, should_cancel=should_cancel)
    for p in model.parameters():
        p.requires_grad_(True)
    return {"stage1": h1, "stage2": h2, "train_minutes": h1["train_minutes"] + h2["train_minutes"]}


# ------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: nn.Module, kind: str, model_kwargs: dict,
                    noma_config: NomaConfig, meta: dict | None = None) -> None:
    """Save model weights plus kind/kwargs/config/metadata (.pt + .json sidecar)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "model_kwargs": model_kwargs, "state_dict": model.state_dict(),
                "noma_config": noma_config.to_dict(), "meta": meta or {}}, path)
    with open(path.with_suffix(".json"), "w") as f:
        json.dump({"kind": kind, "model_kwargs": model_kwargs, "noma_config": noma_config.to_dict(),
                   "meta": meta or {}}, f, indent=2, default=float)


def load_checkpoint(path: str | Path):
    """Rebuild a model from a checkpoint; returns (model, NomaConfig, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["kind"], **ck["model_kwargs"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, NomaConfig.from_dict(ck["noma_config"]), ck


# ------------------------------------------------------- detector wrappers
class NeuralBitDetector(Detector):
    """Wraps a bit-output model as a ``Detector``: bits = 1 where logit > 0."""

    def __init__(self, model: nn.Module, config: NomaConfig, name: str = "DNN", batch: int = 131072):
        """Wrap a bit-output model with its system configuration."""
        super().__init__(config)
        self.model, self.name, self.batch = model.eval(), name, batch
        self.k1 = self.qam1.bits_per_symbol

    def detect(self, y, h, noise_var):
        """Predict bits from receiver observables via the wrapped network."""
        x = make_inputs(self.model.input_kind, y, h, noise_var)
        bits = (predict_logits(self.model, x, self.batch) > 0).numpy().astype(np.uint8)
        return bits[:, :self.k1], bits[:, self.k1:]


class DeepSICDetector(Detector):
    """Wraps a ``DeepSICNet``: argmax of each stage -> Gray bits."""

    def __init__(self, model: DeepSICNet, config: NomaConfig, name: str = "DeepSIC", batch: int = 131072):
        """Wrap a DeepSICNet with its system configuration."""
        super().__init__(config)
        self.model, self.name, self.batch = model.eval(), name, batch

    @torch.no_grad()
    def detect(self, y, h, noise_var):
        """Argmax both cascade stages and map labels back to Gray bits."""
        x = torch.from_numpy(make_inputs("csi", y, h, noise_var))
        l1, l2 = [], []
        for k in range(0, len(x), self.batch):
            a, b = self.model(x[k:k + self.batch])
            l1.append(a.argmax(1))
            l2.append(b.argmax(1))
        return (self.qam1.labels_to_bits(torch.cat(l1).numpy()),
                self.qam2.labels_to_bits(torch.cat(l2).numpy()))


def detector_from_checkpoint(path: str | Path, name: str | None = None) -> Detector:
    """Load a checkpoint and wrap it as a Detector with its display name."""
    model, cfg, ck = load_checkpoint(path)
    label = name or ck["meta"].get("display_name", Path(path).stem)
    if isinstance(model, DeepSICNet):
        return DeepSICDetector(model, cfg, label)
    return NeuralBitDetector(model, cfg, label)
