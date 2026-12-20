"""Background job manager: BER sweeps and training runs in worker threads.

Long-running work never blocks HTTP handlers. Each job owns a threading.Event used for
cancellation (consulted by the engine hooks), an in-memory event log streamed over SSE,
and a JobRecord row whose status/progress mirror the in-memory state.
"""
from __future__ import annotations

import datetime as _dt
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..config import DATA_DIR, MODELS_DIR, RUNS_DIR
from ..db import SessionLocal
from ..models_db import JobRecord
from ..schemas import SimulationConfigIn, SweepRequest, TrainingRequest
from . import engine_service


def _now():
    """Current UTC time with timezone."""
    return _dt.datetime.now(_dt.timezone.utc)


@dataclass
class Job:
    """In-memory background job: status, event log, cancellation flag and DB mirror."""
    id: str
    kind: str
    experiment_id: str | None
    status: str = "queued"
    created_at: _dt.datetime = field(default_factory=_now)
    started_at: _dt.datetime | None = None
    finished_at: _dt.datetime | None = None
    progress: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    error: str | None = None
    result_path: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def event(self, payload: dict) -> None:
        """Append an event, refresh progress for epoch events, then persist."""
        with self._lock:
            self.events.append({"t": time.time(), **payload})
            if payload.get("type") == "epoch":
                self.progress = payload
        self._persist()

    def set_status(self, status: str, error: str | None = None, result_path: str | None = None) -> None:
        """Transition status (timestamps/error/result), then persist."""
        with self._lock:
            self.status = status
            if error:
                self.error = error
            if result_path:
                self.result_path = result_path
            if status == "running" and self.started_at is None:
                self.started_at = _now()
            if status in ("completed", "failed", "cancelled"):
                self.finished_at = _now()
        self._persist()

    def _persist(self) -> None:
        """Mirror the in-memory job state into the jobs table (best-effort)."""
        try:
            with SessionLocal() as db:
                row = db.get(JobRecord, self.id)
                if row is None:
                    return
                row.status = self.status
                row.error = self.error
                row.progress_json = json.dumps(self.progress) if self.progress else None
                row.started_at = self.started_at
                row.finished_at = self.finished_at
                db.commit()
        except Exception:
            pass  # in-memory state stays authoritative for this process

    def view(self, since: int = 0) -> dict:
        """JSON view of the job, optionally only events since a given offset."""
        with self._lock:
            return {
                "id": self.id, "kind": self.kind, "experiment_id": self.experiment_id,
                "status": self.status, "created_at": self.created_at.isoformat(),
                "started_at": self.started_at.isoformat() if self.started_at else None,
                "finished_at": self.finished_at.isoformat() if self.finished_at else None,
                "progress": self.progress, "error": self.error,
                "result_path": self.result_path,
                "events": self.events[since:], "n_events": len(self.events),
                "can_cancel": self.status in ("queued", "running"),
            }


class JobManager:
    """Owns jobs and a small thread pool; persists status transitions to SQLite."""
    def __init__(self) -> None:
        """Initialise the job registry and the worker pool."""
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nw-job")

    def create(self, kind: str, experiment_id: str | None) -> Job:
        """Register a new queued job in memory and in the database."""
        job = Job(id=uuid.uuid4().hex, kind=kind, experiment_id=experiment_id)
        with self._lock:
            self._jobs[job.id] = job
        with SessionLocal() as db:
            db.add(JobRecord(id=job.id, kind=kind, experiment_id=experiment_id, status="queued"))
            db.commit()
        return job

    def get(self, job_id: str) -> Job | None:
        """Look up a job by id (None if unknown)."""
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        """Request cancellation (engine hooks poll the event between work units)."""
        job = self.get(job_id)
        if job is not None:
            job.cancel_event.set()
            job.event({"type": "log", "message": "cancellation requested"})
        return job

    def submit(self, job: Job, fn) -> None:
        """Schedule a worker; settle completion/failure/cancellation afterwards."""
        def runner():
            """Thread body: run the worker and settle the job's final status."""
            job.set_status("running")
            try:
                fn(job)
                if job.cancel_event.is_set() and job.status == "running":
                    job.set_status("cancelled")
                elif job.status == "running":
                    job.set_status("completed")
            except Exception as exc:  # surface, never swallow
                job.event({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                job.set_status("failed", error=f"{type(exc).__name__}: {exc}")

        self._pool.submit(runner)


JOBS = JobManager()


# --------------------------------------------------------------------- workers
def _save_run_json(job_id: str, payload: dict) -> Path:
    """Write a sweep result payload to platform_data/runs/<job_id>.json."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{job_id}.json"
    path.write_text(json.dumps(payload, default=float), encoding="utf-8")
    return path


def sweep_worker(job: Job, req: SweepRequest) -> None:
    """Worker: run ber_vs_snr in the job thread, streaming log events."""
    from neurowave.evaluation import ber_vs_snr

    cfg_in: SimulationConfigIn = req.config
    cfg = cfg_in.to_config()
    detectors = [engine_service.build_detector(d, cfg) for d in req.detectors]
    job.event({"type": "log", "message": f"BER sweep: {len(req.snr_db)} SNR points, "
                                         f"detectors={[d.name for d in detectors]}"})
    result = ber_vs_snr(
        cfg, detectors, req.snr_db, seed=req.seed,
        min_errors=req.min_errors, min_symbols=req.min_symbols, max_symbols=req.max_symbols,
        sim_kwargs=cfg_in.sim_kwargs(),
        log=lambda m: job.event({"type": "log", "message": m}),
        should_cancel=job.cancel_event.is_set,
    )
    path = _save_run_json(job.id, result)
    job.set_status("cancelled" if result.get("cancelled") else "completed", result_path=str(path))
    job.event({"type": "done", "result_path": str(path), "cancelled": bool(result.get("cancelled"))})


def _dataset_cache_path(req: TrainingRequest, n: int, snr: tuple) -> Path:
    """Cache filename for a training dataset (mirrors scripts/part3_train_dl.py)."""
    tag = f"{req.scenario}_n{n}_snr{snr[0]:g}-{snr[1]:g}_{req.csi}{req.n_pilots if req.csi == 'ls' else ''}_s{req.seed}"
    return DATA_DIR / f"{tag}.npz"


def training_worker(job: Job, req: TrainingRequest) -> None:
    """Worker: generate/load data, train, evaluate and checkpoint a detector."""
    import numpy as np
    import torch

    from neurowave.detection import BitwiseMAPDetector, SICDetector
    from neurowave.dl import (DetectionDataset, DeepSICDetector, NeuralBitDetector, TrainConfig,
                              build_model, generate_dataset, save_checkpoint,
                              train_bitwise, train_deepsic)
    from neurowave.dl.zoo import MODEL_SPECS, model_kwargs_for
    from neurowave.scenarios import get_scenario

    if req.model not in MODEL_SPECS:
        raise ValueError(f"unknown model variant {req.model!r}; choose from {sorted(MODEL_SPECS)}")
    torch.set_num_threads(req.threads)
    sc = get_scenario(req.scenario)
    spec = MODEL_SPECS[req.model]
    name = req.name or req.model
    n = 60_000 if req.quick else (req.n_samples or spec.n_samples)
    epochs = 2 if req.quick else (req.epochs or spec.epochs)
    snr = (req.snr_min if req.snr_min is not None else sc.snr_train_db[0],
           req.snr_max if req.snr_max is not None else sc.snr_train_db[1])
    job.event({"type": "log", "message": f"training {req.model} on scenario {req.scenario} "
                                         f"({sc.config.describe()}), n={n}, epochs={epochs}, SNR={snr} dB"})

    cache = _dataset_cache_path(req, n, snr)
    if cache.exists() and not req.quick:
        job.event({"type": "log", "message": f"loading cached dataset {cache.name}"})
        ds = DetectionDataset.load(cache)
    else:
        ds = generate_dataset(sc.config, n, snr, seed=req.seed, csi=req.csi, n_pilots=req.n_pilots)
        if not req.quick:
            ds.save(cache)
        job.event({"type": "log", "message": f"generated {n} samples (seed {req.seed})"})
    if job.cancel_event.is_set():
        return
    train, val, test = ds.split((0.8, 0.1, 0.1))

    input_std = None
    if spec.kwargs.get("input_kind") == "no_csi":
        input_std = float(np.std(np.concatenate([train.y.real, train.y.imag])))
    kwargs = model_kwargs_for(spec, sc.config, input_std)
    torch.manual_seed(req.seed)
    model = build_model(spec.kind, **kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    job.event({"type": "log", "message": f"{spec.display_name}: {n_params} parameters"})

    cfg = TrainConfig(epochs=epochs, batch_size=req.batch_size or spec.batch_size,
                      lr=req.lr or spec.lr, patience=spec.patience, seed=req.seed, threads=req.threads)

    def on_epoch(entry):
        """Forward one epoch of training metrics as a job event."""
        job.event({"type": "epoch", "model": name, **entry})

    log = lambda m: job.event({"type": "log", "message": m})  # noqa: E731
    if spec.kind == "deepsic":
        history = train_deepsic(model, train, val, cfg, log, name,
                                on_epoch=on_epoch, should_cancel=job.cancel_event.is_set)
        det = DeepSICDetector(model, sc.config, spec.display_name)
    else:
        history = train_bitwise(model, train, val, cfg, log, name,
                                on_epoch=on_epoch, should_cancel=job.cancel_event.is_set)
        det = NeuralBitDetector(model, sc.config, spec.display_name)

    cancelled = bool(history.get("cancelled")) if isinstance(history, dict) else False
    # Held-out test metrics (same protocol as scripts/part3_train_dl.py).
    y = test.y.astype(np.complex128); h = test.h_est.astype(np.complex128); nv = test.noise_var.astype(float)
    metrics = {}
    for d in (SICDetector(sc.config), BitwiseMAPDetector(sc.config), det):
        b1, b2 = d.detect(y, h, nv)
        metrics[d.name] = {"ber1": float(np.mean(b1 != test.bits1)), "ber2": float(np.mean(b2 != test.bits2))}
    meta = {
        "display_name": spec.display_name if name == req.model else f"{spec.display_name} [{name}]",
        "model_variant": req.model, "description": spec.description, "scenario": sc.key,
        "n_params": n_params, "n_samples": n, "split": [len(train), len(val), len(test)],
        "snr_train_db": list(snr), "csi": req.csi, "n_pilots": req.n_pilots, "seed": req.seed,
        "train_config": {"epochs": epochs, "batch_size": cfg.batch_size, "lr": cfg.lr, "patience": cfg.patience},
        "history": history, "test_metrics": metrics,
        "cancelled": cancelled, "source": "NeuroWave Visual Laboratory training job",
    }
    out = MODELS_DIR / ("quick" if req.quick else "") / sc.key / f"{name}.pt"
    save_checkpoint(out, model, spec.kind, kwargs, sc.config, meta)
    job.event({"type": "log", "message": f"saved checkpoint {out} (cancelled={cancelled})"})
    job.set_status("cancelled" if cancelled else "completed", result_path=str(out))
