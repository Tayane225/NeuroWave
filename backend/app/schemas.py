"""Typed API contracts. SimulationConfig mirrors neurowave NomaConfig + simulate() kwargs 1:1.

The frontend never invents parameters: every field here maps to an engine parameter,
and validation delegates the physics (separability, normalisation) to the engine.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from neurowave.system.noma import NomaConfig

from .config import CSI_MODES, FADINGS, SQUARE_ORDERS

Fading = Literal["rayleigh", "rician", "awgn"]
CsiMode = Literal["perfect", "ls"]


class SimulationConfigIn(BaseModel):
    """One two-user downlink configuration (the only system the engine implements)."""

    m1: int = 64
    m2: int = 256
    alpha1: float = Field(default=0.98443508514924, gt=0.0, lt=1.0)
    total_power: float = Field(default=1.0, gt=0.0, le=1_000.0)
    var_h1: float = Field(default=1.0, gt=0.0, le=1_000.0)   # E|h1|^2 (average strength)
    var_h2: float = Field(default=1.0, gt=0.0, le=1_000.0)   # E|h2|^2
    fading: Fading = "rayleigh"
    rician_k_db: float = Field(default=10.0, ge=-20.0, le=60.0)
    frame_len: int = Field(default=1, ge=1, le=100_000)       # 1 = per-symbol fast fading
    csi: CsiMode = "perfect"
    n_pilots: int = Field(default=1, ge=1, le=10_000)
    label: str = ""

    @field_validator("m1", "m2")
    @classmethod
    def _square_order(cls, v: int) -> int:
        """Validator: only square QAM orders {4, 16, 64, 256} are accepted."""
        if v not in SQUARE_ORDERS:
            raise ValueError(f"square QAM order must be one of {SQUARE_ORDERS}, got {v}")
        return v

    def to_config(self) -> NomaConfig:
        """Convert the API model to the engine NomaConfig."""
        return NomaConfig(m1=self.m1, m2=self.m2, alpha1=self.alpha1,
                          total_power=self.total_power, var_h1=self.var_h1, var_h2=self.var_h2,
                          label=self.label)

    def sim_kwargs(self) -> dict:
        """Engine simulate() keyword arguments encoded by this configuration."""
        return {"fading": self.fading, "rician_k_db": self.rician_k_db,
                "frame_len": self.frame_len, "csi": self.csi, "n_pilots": self.n_pilots}

    def as_preset_dict(self) -> dict:
        """Plain-dict form of the configuration (JSON serialisable)."""
        return self.model_dump()


class ValidateRequest(BaseModel):
    """Request body for POST /api/simulations/validate."""
    config: SimulationConfigIn


class RunRequest(BaseModel):
    """One bounded interactive simulation. Detectors: sic|joint_ml|map or dl:<scenario>/<name>."""

    config: SimulationConfigIn
    snr_db: float = Field(default=30.0, ge=-40.0, le=120.0)
    n_symbols: int = Field(default=20_000, ge=100, le=200_000)
    seed: int = 0
    detectors: list[str] = Field(default_factory=lambda: ["sic"])
    sample_count: int = Field(default=2_000, ge=10, le=5_000)


class SweepRequest(BaseModel):
    """Request body for a background BER-vs-SNR sweep job."""
    config: SimulationConfigIn
    snr_db: list[float] = Field(default=[0, 10, 20, 30, 40, 50, 60])
    detectors: list[str] = Field(default_factory=lambda: ["sic", "map"])
    seed: int = 2026
    min_errors: int = Field(default=300, ge=1, le=100_000)
    min_symbols: int = Field(default=100_000, ge=1_000, le=2_000_000)
    max_symbols: int = Field(default=600_000, ge=1_000, le=5_000_000)
    experiment_id: str | None = None

    @field_validator("snr_db")
    @classmethod
    def _snr_bounds(cls, v: list[float]) -> list[float]:
        """Validator: between 1 and 64 SNR points per sweep."""
        if not 1 <= len(v) <= 64:
            raise ValueError("snr_db must contain between 1 and 64 points")
        return [float(s) for s in v]


class TrainingRequest(BaseModel):
    """Request body for a background training job."""
    scenario: str = "main"
    model: str = "axisnet"            # key of neurowave.dl.zoo.MODEL_SPECS
    name: str | None = None           # checkpoint name (default: model key)
    n_samples: int | None = None
    epochs: int | None = None
    lr: float | None = None
    batch_size: int | None = None
    snr_min: float | None = None
    snr_max: float | None = None
    csi: CsiMode = "perfect"
    n_pilots: int = Field(default=1, ge=1, le=10_000)
    seed: int = 0
    threads: int = Field(default=4, ge=1, le=32)
    quick: bool = False
    experiment_id: str | None = None

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str | None) -> str | None:
        """Validator: checkpoint names use a restricted, filename-safe alphabet."""
        if v is not None and (not v.isalnum() and not all(c.isalnum() or c in "_-" for c in v)):
            raise ValueError("checkpoint name may contain letters, digits, '_' and '-' only")
        return v


class ExperimentIn(BaseModel):
    """Request body for creating an experiment."""
    name: str = Field(min_length=1, max_length=300)
    description: str = ""
    config: SimulationConfigIn
    workflow: dict | None = None
    scenario_key: str | None = None
    seed: int = 0


class ExperimentPatch(BaseModel):
    """Partial update body for an existing experiment."""
    name: str | None = None
    description: str | None = None
    config: SimulationConfigIn | None = None
    workflow: dict | None = None
    status: str | None = None
