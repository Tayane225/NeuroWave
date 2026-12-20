"""Engine-facing services: config validation, live simulation runs, model inspection.

Everything numeric originates from `neurowave` (NomaDownlink, detectors, checkpoints).
This module only validates, samples, tags provenance (receiver-observable vs diagnostic),
and serialises. It contains no detection/BER mathematics of its own beyond counting
errors in detector outputs and Wilson intervals from `neurowave.evaluation`.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from neurowave.detection import BitwiseMAPDetector, JointMLDetector, SICDetector
from neurowave.dl import detector_from_checkpoint, load_checkpoint
from neurowave.evaluation.complexity import torch_macs_per_symbol
from neurowave.evaluation.montecarlo import wilson_interval
from neurowave.system import NomaConfig, NomaDownlink, SquareQAM, allocation_report
from neurowave.system.modulation import bits_to_int

from ..config import MAX_TRACE_SAMPLES, MODELS_DIR
from ..schemas import SimulationConfigIn

CLASSICAL_DETECTORS = {"sic": SICDetector, "joint_ml": JointMLDetector, "map": BitwiseMAPDetector}
CLASSICAL_NAMES = {"sic": "SIC", "joint_ml": "Joint ML", "map": "Bitwise MAP"}
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class EngineError(ValueError):
    """User-facing engine/config problem (mapped to HTTP 422 by the API layer)."""


def to_jsonable(obj):
    """Recursively convert numpy scalars/arrays to native Python types for JSON encoding."""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# ------------------------------------------------------------------ validation
def validate_config(cfg_in: SimulationConfigIn) -> dict:
    """Validate a configuration; attach allocation geometry and warnings (engine-computed)."""
    cfg = cfg_in.to_config()
    system = NomaDownlink(cfg)
    report = to_jsonable(allocation_report(cfg))
    warnings: list[dict] = []

    if not report["sic_separable"]:
        warnings.append({
            "code": "sic_not_separable",
            "level": "error",
            "message": (
                f"alpha1={cfg.alpha1:.4f} is below the SIC separability threshold "
                f"{report['separability_alpha1']:.4f}: the {cfg.m2}-QAM cloud crosses the "
                f"User-1 decision thresholds, so classical SIC has an error floor even "
                f"without noise (guard margin {report['sic_guard_margin']:.4f}). "
                f"A learned detector can still resolve the superposition."
            ),
        })
    if cfg.var_h1 != cfg.var_h2:
        warnings.append({
            "code": "unequal_average_channel",
            "level": "info",
            "message": (
                f"Average channel strengths differ (E|h1|²={cfg.var_h1:g}, E|h2|²={cfg.var_h2:g}). "
                "With per-symbol fading the instantaneous ordering |h1| vs |h2| still varies "
                "sample by sample; user strength here is an average statement."
            ),
        })
    if cfg.m1 >= cfg.m2:
        warnings.append({
            "code": "order_note",
            "level": "info",
            "message": (
                f"User 1 modulation ({cfg.m1}-QAM) is not weaker than User 2 ({cfg.m2}-QAM). "
                "The engine still runs the same two-stage SIC equations, but the usual "
                "'weak user decoded first' interpretation may not hold."
            ),
        })
    if cfg_in.frame_len > 1 and cfg_in.csi == "perfect":
        warnings.append({
            "code": "block_fading",
            "level": "info",
            "message": f"Block fading: h is held constant over frames of {cfg_in.frame_len} symbols.",
        })
    if cfg_in.csi == "ls" and cfg_in.frame_len == 1 and cfg_in.n_pilots == 1:
        warnings.append({
            "code": "ls_single_pilot",
            "level": "info",
            "message": "Single-pilot LS channel estimates (one pilot per symbol): CSI error "
                       "variance equals sigma², which is severe at low SNR.",
        })

    constellation = {}
    for key, qam in (("m1", system.qam1), ("m2", system.qam2)):
        constellation[key] = {
            "order": qam.order, "name": qam.name, "bits_per_symbol": qam.bits_per_symbol,
            "axis_levels": [float(v) for v in qam.axis_levels],
            "thresholds": [float(v) for v in qam.axis_thresholds],
            "mean_energy_exact": float(np.mean(np.abs(qam.points) ** 2)),
            "min_distance": float(qam.min_distance),
        }
    return {
        "valid": True,
        "config": cfg_in.as_preset_dict(),
        "allocation": report,
        "warnings": warnings,
        "constellation": constellation,
        "composite_axis_levels": [float(v) for v in system.composite_axis_levels().ravel()],
        "notes": [
            "alpha1 + alpha2 = 1 (alpha2 is derived, not independent).",
            "Constellation symbols are normalised to E|s|² = 1 per user.",
            "SNR means complex-symbol SNR 10*log10(P/sigma²) (sigma² = CN(0,sigma²) total, sigma²/2 per rail).",
            "The engine implements exactly two users; multi-user (>2) superposition is not supported.",
        ],
    }


# ------------------------------------------------------------------ detectors
def _resolve_checkpoint(det_id: str) -> Path:
    """Resolve a dl:<scenario>/<name> detector id to a safe checkpoint path."""
    rest = det_id[len("dl:"):]
    parts = rest.split("/")
    if len(parts) != 2 or not all(_NAME_RE.match(p) for p in parts):
        raise EngineError(f"invalid detector id {det_id!r}; expected dl:<scenario>/<name>")
    scenario, name = parts
    path = MODELS_DIR / scenario / f"{name}.pt"
    if not path.exists():
        raise EngineError(f"checkpoint not found: models/{scenario}/{name}.pt")
    return path


def build_detector(det_id: str, cfg: NomaConfig):
    """Instantiate a detector by API id, checking DL checkpoint/config compatibility."""
    if det_id in CLASSICAL_DETECTORS:
        return CLASSICAL_DETECTORS[det_id](cfg)
    if det_id.startswith("dl:"):
        path = _resolve_checkpoint(det_id)
        _model, ck_cfg, _ck = load_checkpoint(path)
        problems = []
        if ck_cfg.m1 != cfg.m1 or ck_cfg.m2 != cfg.m2:
            problems.append(f"modulation orders differ (checkpoint {ck_cfg.m1}/{ck_cfg.m2}-QAM "
                            f"vs requested {cfg.m1}/{cfg.m2}-QAM)")
        if abs(ck_cfg.alpha1 - cfg.alpha1) > 1e-6:
            problems.append(f"alpha1 differs (checkpoint {ck_cfg.alpha1:.6f} vs requested "
                            f"{cfg.alpha1:.6f}); the network was trained for a different superposition geometry")
        if abs(ck_cfg.total_power - cfg.total_power) > 1e-9:
            problems.append(f"total_power differs (checkpoint {ck_cfg.total_power:g} vs requested {cfg.total_power:g})")
        if problems:
            raise EngineError(f"detector {det_id!r} is incompatible with this configuration: "
                              + "; ".join(problems))
        return detector_from_checkpoint(path)
    raise EngineError(f"unknown detector id {det_id!r}; use one of "
                      f"{sorted(CLASSICAL_DETECTORS)} or dl:<scenario>/<name>")


def detector_display_name(det_id: str, detector) -> str:
    """Display name for a detector id (canonical classical name or checkpoint metadata)."""
    return CLASSICAL_NAMES.get(det_id, detector.name)


# ------------------------------------------------------------------ live runs
def _cplx(arr: np.ndarray) -> list:
    """Serialise complex samples as [re, im] pairs."""
    arr = np.asarray(arr)
    return [[float(v.real), float(v.imag)] for v in arr]


def _sample_idx(n: int, count: int) -> np.ndarray:
    """Evenly spaced sample indices (all rows if n <= count, else unique linspace)."""
    if n <= count:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, count).astype(int))


def _ber_ser(true_bits: np.ndarray, hat_bits: np.ndarray) -> dict:
    """BER/SER with error counts and a Wilson 95% interval from true vs detected bits."""
    n, k = true_bits.shape
    errors = int(np.count_nonzero(hat_bits != true_bits))
    trials = n * k
    sym_errors = int(np.count_nonzero(bits_to_int(hat_bits) != bits_to_int(true_bits)))
    lo, hi = wilson_interval(errors, trials)
    return {"ber": errors / trials, "ser": sym_errors / n,
            "bit_errors": errors, "symbol_errors": sym_errors,
            "trials_bits": trials, "n_symbols": n,
            "ber_ci95": [lo, hi], "low_confidence": errors < 30}


def run_simulation(cfg_in: SimulationConfigIn, snr_db: float, n_symbols: int, seed: int,
                   detector_ids: list[str], sample_count: int) -> dict:
    """Run NomaDownlink once and return BER/SER per detector + sampled, tagged traces."""
    sample_count = min(sample_count, MAX_TRACE_SAMPLES)
    cfg = cfg_in.to_config()
    system = NomaDownlink(cfg)
    rng = np.random.default_rng(seed)
    batch = system.simulate(n_symbols, snr_db, rng, **cfg_in.sim_kwargs())
    idx = _sample_idx(n_symbols, sample_count)

    detectors: dict[str, dict] = {}
    detections: dict[str, dict] = {}
    for det_id in detector_ids:
        det = build_detector(det_id, cfg)
        b1_at_rx1, _ = det.detect(batch.y1, batch.h1_est, batch.noise_var)
        _, b2_at_rx2 = det.detect(batch.y2, batch.h2_est, batch.noise_var)
        name = detector_display_name(det_id, det)
        detectors[det_id] = {
            "name": name,
            "user1": _ber_ser(batch.bits1, b1_at_rx1),
            "user2": _ber_ser(batch.bits2, b2_at_rx2),
        }
        detections[det_id] = {
            "bits1_hat_rx1": b1_at_rx1[idx].astype(int).tolist(),
            "bits2_hat_rx2": b2_at_rx2[idx].astype(int).tolist(),
        }

    # Classical SIC traces (both receivers) — the visualisation source of truth for SIC steps.
    sic = SICDetector(cfg)
    tr1 = sic.trace(batch.y1, batch.h1_est)
    tr2 = sic.trace(batch.y2, batch.h2_est)
    s1_correct_rx2 = np.all(tr2["bits1"] == batch.bits1, axis=1)

    noise_var = batch.noise_var
    snr_eff1 = 10.0 * np.log10(np.abs(batch.h1_est) ** 2 / noise_var)
    snr_eff2 = 10.0 * np.log10(np.abs(batch.h2_est) ** 2 / noise_var)
    # Derived stage-1 SINR (User-1 signal vs User-2 interference + noise), per receiver.
    def _sinr1(h):
        """Stage-1 SINR diagnostic: User-1 power vs User-2 interference + noise."""
        sig = cfg.alpha1 * cfg.total_power * np.abs(h) ** 2
        interf = cfg.alpha2 * cfg.total_power * np.abs(h) ** 2 + noise_var
        return 10.0 * np.log10(sig / interf)

    def _sic_block(tr: dict) -> dict:
        """Sampled SIC trace block (z, s1_hat, residual, s2_hat) as [re, im] pairs."""
        return {"z": _cplx(tr["z"][idx]), "s1_hat": _cplx(tr["s1_hat"][idx]),
                "residual": _cplx(tr["residual"][idx]), "s2_hat": _cplx(tr["s2_hat"][idx])}

    series = {
        "s1": _cplx(batch.s1[idx]), "s2": _cplx(batch.s2[idx]), "x": _cplx(batch.x[idx]),
        "y1": _cplx(batch.y1[idx]), "y2": _cplx(batch.y2[idx]),
        "z1": _cplx(tr1["z"][idx]), "z2": _cplx(tr2["z"][idx]),
        "h1": _cplx(batch.h1[idx]), "h2": _cplx(batch.h2[idx]),
        "h1_est": _cplx(batch.h1_est[idx]), "h2_est": _cplx(batch.h2_est[idx]),
        "noise1_true": _cplx((batch.y1 - batch.h1 * batch.x)[idx]),
        "noise2_true": _cplx((batch.y2 - batch.h2 * batch.x)[idx]),
        "snr_eff1_db": [float(v) for v in snr_eff1[idx]],
        "snr_eff2_db": [float(v) for v in snr_eff2[idx]],
        "sinr1_stage1_rx1_db": [float(v) for v in _sinr1(batch.h1)[idx]],
        "sinr1_stage1_rx2_db": [float(v) for v in _sinr1(batch.h2)[idx]],
        "sic_rx1": _sic_block(tr1),
        "sic_rx2": _sic_block(tr2),
        "s1_correct_at_rx2": [bool(v) for v in s1_correct_rx2[idx]],
        "bits1": batch.bits1[idx].astype(int).tolist(),
        "bits2": batch.bits2[idx].astype(int).tolist(),
        "label1": bits_to_int(batch.bits1[idx]).astype(int).tolist(),
        "label2": bits_to_int(batch.bits2[idx]).astype(int).tolist(),
    }
    return to_jsonable({
        "config": cfg_in.as_preset_dict(),
        "snr_db": float(snr_db),
        "seed": int(seed),
        "n_symbols": int(n_symbols),
        "sample_indices": idx.astype(int).tolist(),
        "allocation": validate_config(cfg_in)["allocation"],
        "detectors": detectors,
        "detections": detections,
        "field_classes": {
            "y1": "receiver_observable", "y2": "receiver_observable",
            "h1_est": "receiver_observable", "h2_est": "receiver_observable",
            "z1": "receiver_observable", "z2": "receiver_observable",
            "snr_eff1_db": "receiver_observable", "snr_eff2_db": "receiver_observable",
            "sic_rx1": "receiver_computed", "sic_rx2": "receiver_computed",
            "s1": "simulation_diagnostic", "s2": "simulation_diagnostic", "x": "simulation_diagnostic",
            "h1": "simulation_diagnostic", "h2": "simulation_diagnostic",
            "noise1_true": "simulation_diagnostic", "noise2_true": "simulation_diagnostic",
            "bits1": "simulation_diagnostic", "bits2": "simulation_diagnostic",
            "sinr1_stage1_rx1_db": "derived_diagnostic", "sinr1_stage1_rx2_db": "derived_diagnostic",
        },
        "series": series,
        "provenance": "live run: neurowave.system.NomaDownlink.simulate + detectors (seeded); "
                      "diagnostic fields are ground truth available only inside the simulator.",
    })


# ------------------------------------------------------------------ model registry
def list_models() -> list[dict]:
    """Scan models/ sidecars into registry summaries (without loading checkpoints)."""
    out = []
    if not MODELS_DIR.exists():
        return out
    for scenario_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and p.name != "quick"):
        for sidecar in sorted(scenario_dir.glob("*.json")):
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                meta = data.get("meta", {})
                hist = meta.get("history", {})
                n_epochs = len(hist.get("epoch", [])) if isinstance(hist, dict) else 0
                if isinstance(hist, dict) and "stage1" in hist:
                    n_epochs = f"{len(hist['stage1'].get('epoch', []))}+{len(hist['stage2'].get('epoch', []))}"
                out.append({
                    "id": f"dl:{scenario_dir.name}/{sidecar.stem}",
                    "scenario": scenario_dir.name, "name": sidecar.stem,
                    "display_name": meta.get("display_name", sidecar.stem),
                    "kind": data.get("kind", "?"),
                    "model_variant": meta.get("model_variant", "?"),
                    "description": meta.get("description", ""),
                    "n_params": meta.get("n_params"),
                    "n_samples": meta.get("n_samples"),
                    "snr_train_db": meta.get("snr_train_db"),
                    "csi": meta.get("csi"), "seed": meta.get("seed"),
                    "epochs": n_epochs,
                    "test_metrics": meta.get("test_metrics", {}),
                    "has_checkpoint": (scenario_dir / f"{sidecar.stem}.pt").exists(),
                    "trained_for": data.get("noma_config", {}),
                })
            except (json.JSONDecodeError, OSError):
                continue
    return out


def inspect_model(scenario: str, name: str) -> dict:
    """Inspect the *actually loaded* checkpoint: layers, tensor shapes/stats, history."""
    if not _NAME_RE.match(scenario) or not _NAME_RE.match(name):
        raise EngineError("invalid scenario/name")
    pt = MODELS_DIR / scenario / f"{name}.pt"
    sidecar = MODELS_DIR / scenario / f"{name}.json"
    if not pt.exists() or not sidecar.exists():
        raise EngineError(f"checkpoint not found: models/{scenario}/{name}.pt")
    model, ck_cfg, ck = load_checkpoint(pt)
    meta = ck.get("meta", {})

    type_by_prefix: dict[str, str] = {}
    for mod_name, module in model.named_modules():
        type_by_prefix[mod_name] = type(module).__name__
    layers: dict[str, dict] = {}
    tensor_stats = []
    for pname, tensor in model.named_parameters():
        prefix = pname.rsplit(".", 1)[0] if "." in pname else ""
        entry = layers.setdefault(prefix, {
            "module": prefix or "(root)", "type": type_by_prefix.get(prefix, "?"),
            "parameters": [], "n_params": 0})
        t = tensor.detach().float()
        entry["parameters"].append({"name": pname, "shape": list(tensor.shape),
                                    "numel": int(tensor.numel())})
        entry["n_params"] += int(tensor.numel())
        if t.numel():
            tensor_stats.append({"name": pname, "shape": list(tensor.shape),
                                 "numel": int(t.numel()), "mean": float(t.mean()),
                                 "std": float(t.std()), "min": float(t.min()), "max": float(t.max())})
    buffers = [{"name": bname, "shape": list(buf.shape), "dtype": str(buf.dtype)}
               for bname, buf in model.named_buffers()]
    try:
        n_inputs = 2 if getattr(model, "input_kind", "csi") == "no_csi" else 3
        macs = torch_macs_per_symbol(model, n_inputs)
    except Exception as exc:  # pragma: no cover - defensive; measured structure reported honestly
        macs = {"error": f"MAC count unavailable: {exc}"}

    extra = {}
    # Architecture-specific facts read from the live objects (never from documentation).
    if hasattr(model, "amp1") and hasattr(model, "amp2"):
        extra = {"kind_detail": "DeepSIC cascade: 64-way stage-1 classifier, model-based "
                                "cancellation, 256-way stage-2 classifier",
                 "amp1": float(model.amp1), "amp2": float(model.amp2)}
    elif type(model).__name__ == "AxisNet":
        extra = {"kind_detail": "Rail-shared AxisNet: one sub-network for I and Q rails, "
                                "learnable Fourier features, SNR-FiLM residual blocks",
                 "width": model.inp.out_features, "depth": len(model.blocks),
                 "has_fourier_embedding": model.embed is not None}
    elif type(model).__name__ == "MLPDetector":
        extra = {"kind_detail": "Plain MLP bit detector",
                 "input_kind": model.input_kind,
                 "hidden": [m.out_features for m in model.net if hasattr(m, "out_features")]}

    return {
        "id": f"dl:{scenario}/{name}", "scenario": scenario, "name": name,
        "kind": ck.get("kind"), "model_kwargs": ck.get("model_kwargs"),
        "trained_for": ck_cfg.to_dict(), "meta": meta,
        "layers": list(layers.values()), "tensor_stats": tensor_stats, "buffers": buffers,
        "n_params_total": int(sum(p.numel() for p in model.parameters())),
        "macs_per_symbol": macs, "architecture": extra,
        "activation_stats_note": "Per-layer activation statistics are not computed in v1; "
                                 "weight statistics above are measured from the loaded tensors.",
    }
