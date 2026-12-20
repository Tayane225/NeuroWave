"""NeuroWave Visual Laboratory API.

Thin HTTP layer over the service layer; all mathematics lives in `neurowave`.
Run: `python backend/run.py`  (http://127.0.0.1:8000, OpenAPI at /docs)
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from sqlalchemy.orm import Session

from .config import CSI_MODES, FADINGS, MAX_INTERACTIVE_SYMBOLS, RUNS_DIR, SQUARE_ORDERS  # noqa: E402  (adds repo root to sys.path)

import neurowave  # noqa: E402
from neurowave.dl.zoo import MODEL_SPECS  # noqa: E402
from neurowave.scenarios import SCENARIOS, get_scenario  # noqa: E402

import datetime as _dt  # noqa: E402
from .db import get_db, init_db
from .models_db import Experiment, Project
from .schemas import (ExperimentIn, ExperimentPatch, RunRequest, SimulationConfigIn,
                      SweepRequest, TrainingRequest, ValidateRequest)
from .services import engine_service, jobs as jobs_svc, learn_service, report_service, results_service
from .services.engine_service import EngineError

from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(_app):
    """Startup lifespan: create tables and ensure the default project exists."""
    init_db()
    from .db import SessionLocal
    with SessionLocal() as db:
        if db.get(Project, 1) is None:
            db.add(Project(id=1, name="NeuroWave Laboratory"))
            db.commit()
    yield


app = FastAPI(title="NeuroWave Visual Laboratory API", version="0.1.0", lifespan=_lifespan,
              description="Interactive wireless intelligence laboratory over the neurowave engine.")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _err(exc: EngineError, status: int = 422) -> HTTPException:
    """Build an HTTPException with a {message} detail payload."""
    return HTTPException(status_code=status, detail={"message": str(exc)})


# --------------------------------------------------------------------- system
@app.get("/api/health")
def health():
    """Liveness probe: engine version, torch threads and CUDA availability."""
    import torch
    return {"status": "ok", "engine_version": neurowave.__version__,
            "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()}


@app.get("/health", include_in_schema=False)
def health_alias():
    """Unprefixed alias for generic health checkers."""
    return health()


@app.get("/api/time")
def server_time():
    """Server UTC time (compatibility endpoint for local tooling that polls it)."""
    now = _dt.datetime.now(_dt.timezone.utc)
    return {"time": now.isoformat(), "timestamp": now.timestamp(), "timezone": "UTC"}


@app.get("/api/system/info")
def system_info():
    """Static capability/limit description driving the frontend option lists."""
    return {
        "engine_version": neurowave.__version__,
        "supported": {
            "square_qam_orders": list(SQUARE_ORDERS),
            "fadings": list(FADINGS), "csi_modes": list(CSI_MODES),
            "users": 2,
            "classical_detectors": {"sic": "SIC", "joint_ml": "Joint ML", "map": "Bitwise MAP"},
            "model_variants": {k: {"kind": v.kind, "display_name": v.display_name,
                                   "description": v.description} for k, v in MODEL_SPECS.items()},
        },
        "limits": {"max_interactive_symbols": MAX_INTERACTIVE_SYMBOLS},
        "unsupported": [
            "more than two simultaneous users (engine implements exactly two)",
            "non-square constellations",
            "training pause/resume (engine loop cannot pause safely)",
            "geometric propagation / spatial channel geometry (no such model is implemented)",
        ],
    }


@app.get("/api/scenarios")
def list_scenarios():
    """All scenario presets with their configurations and SNR grids."""
    out = []
    for key, sc in SCENARIOS.items():
        c = sc.config
        out.append({"key": key, "description": sc.description,
                    "config": SimulationConfigIn(m1=c.m1, m2=c.m2, alpha1=c.alpha1,
                                                 total_power=c.total_power, var_h1=c.var_h1,
                                                 var_h2=c.var_h2, label=c.label).model_dump(),
                    "snr_eval_db": list(sc.snr_eval_db), "snr_train_db": list(sc.snr_train_db)})
    return out


@app.get("/api/scenarios/{key}")
def get_scenario_endpoint(key: str):
    """One scenario preset plus its full validation report."""
    try:
        sc = get_scenario(key)
    except KeyError as exc:
        raise HTTPException(404, detail={"message": str(exc)})
    c = sc.config
    cfg_in = SimulationConfigIn(m1=c.m1, m2=c.m2, alpha1=c.alpha1, total_power=c.total_power,
                                var_h1=c.var_h1, var_h2=c.var_h2, label=c.label)
    return {"key": key, "description": sc.description, "config": cfg_in.model_dump(),
            "snr_eval_db": list(sc.snr_eval_db), "snr_train_db": list(sc.snr_train_db),
            "validation": engine_service.validate_config(cfg_in)}


# ------------------------------------------------------------------ simulation
@app.post("/api/simulations/validate")
def validate(req: ValidateRequest):
    """Validate a configuration (allocation geometry + warnings)."""
    return engine_service.validate_config(req.config)


@app.post("/api/simulations/run")
def run_simulation(req: RunRequest):
    """One bounded interactive simulation run (trace + BER/SER)."""
    try:
        return engine_service.run_simulation(req.config, req.snr_db, req.n_symbols,
                                             req.seed, req.detectors, req.sample_count)
    except EngineError as exc:
        raise _err(exc)


@app.post("/api/sweeps/ber")
def submit_sweep(req: SweepRequest):
    """Submit a background BER-vs-SNR sweep job."""
    job = jobs_svc.JOBS.create("sweep", req.experiment_id)
    jobs_svc.JOBS.submit(job, lambda j: jobs_svc.sweep_worker(j, req))
    return job.view()


# ------------------------------------------------------------------------ jobs
@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, since: int = 0):
    """Job status/progress with events since an offset."""
    job = jobs_svc.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, detail={"message": f"unknown job {job_id!r}"})
    return job.view(since=since)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    """Request cancellation of a queued/running job."""
    job = jobs_svc.JOBS.cancel(job_id)
    if job is None:
        raise HTTPException(404, detail={"message": f"unknown job {job_id!r}"})
    return job.view()


@app.get("/api/jobs/{job_id}/events")
def job_events(job_id: str):
    """Server-Sent Events stream of a job's event log."""
    job = jobs_svc.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, detail={"message": f"unknown job {job_id!r}"})

    def gen():
        """SSE generator streaming new events until the job finishes."""
        offset = 0
        idle = 0
        while True:
            view = job.view(since=offset)
            new = view["events"]
            for ev in new:
                yield f"data: {json.dumps(ev, default=float)}\n\n"
            offset += len(new)
            if job.status in ("completed", "failed", "cancelled") and not new:
                yield f"data: {json.dumps({'type': 'end', 'status': job.status})}\n\n"
                return
            if new:
                idle = 0
            else:
                idle += 1
                if idle % 20 == 0:
                    yield ": heartbeat\n\n"
            time.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str):
    """Numeric result payload (or binary-artifact note) of a finished job."""
    job = jobs_svc.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, detail={"message": f"unknown job {job_id!r}"})
    if not job.result_path:
        raise HTTPException(409, detail={"message": "job has no result yet", "status": job.status})
    path = Path(job.result_path)
    if path.suffix == ".json" and path.exists():
        return {"result_path": str(path), "result": json.loads(path.read_text(encoding="utf-8"))}
    return {"result_path": str(path), "note": "binary artifact (checkpoint); see DL Studio model registry"}


# --------------------------------------------------------------------- training
@app.post("/api/training/jobs")
def submit_training(req: TrainingRequest):
    """Submit a background training job."""
    if req.model not in MODEL_SPECS:
        raise HTTPException(422, detail={"message": f"unknown model variant {req.model!r}"})
    if req.scenario not in SCENARIOS:
        raise HTTPException(422, detail={"message": f"unknown scenario {req.scenario!r}"})
    job = jobs_svc.JOBS.create("training", req.experiment_id)
    jobs_svc.JOBS.submit(job, lambda j: jobs_svc.training_worker(j, req))
    return job.view()


# ---------------------------------------------------------------------- models
@app.get("/api/models")
def list_models():
    """Model registry summaries from models/ sidecars."""
    return engine_service.list_models()


@app.get("/api/models/{scenario}/{name}")
def inspect_model(scenario: str, name: str):
    """Full inspection of one checkpoint (layers, stats, history)."""
    try:
        return engine_service.inspect_model(scenario, name)
    except EngineError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


# ------------------------------------------------------------------- experiments
def _exp_view(row: Experiment) -> dict:
    """Serialise an Experiment row to its API dict (JSON fields parsed)."""
    return {
        "id": row.id, "project_id": row.project_id, "name": row.name,
        "description": row.description, "status": row.status,
        "config": json.loads(row.config_json), "workflow": json.loads(row.workflow_json) if row.workflow_json else None,
        "scenario_key": row.scenario_key, "seed": row.seed,
        "software_version": row.software_version, "result_path": row.result_path,
        "error": row.error, "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


@app.get("/api/experiments")
def list_experiments(db: Session = Depends(get_db)):
    """All experiments, most recently updated first."""
    rows = db.query(Experiment).order_by(Experiment.updated_at.desc()).all()
    return [_exp_view(r) for r in rows]


@app.post("/api/experiments")
def create_experiment(body: ExperimentIn, db: Session = Depends(get_db)):
    """Create a draft experiment from a config/workflow snapshot."""
    row = Experiment(name=body.name, description=body.description,
                     config_json=json.dumps(body.config.model_dump()),
                     workflow_json=json.dumps(body.workflow) if body.workflow else None,
                     scenario_key=body.scenario_key, seed=body.seed,
                     software_version=neurowave.__version__, status="draft")
    db.add(row)
    db.commit()
    db.refresh(row)
    return _exp_view(row)


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str, db: Session = Depends(get_db)):
    """Fetch one experiment by id."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    return _exp_view(row)


@app.patch("/api/experiments/{exp_id}")
def patch_experiment(exp_id: str, body: ExperimentPatch, db: Session = Depends(get_db)):
    """Partially update an experiment (name/config/workflow/status)."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    if body.name is not None:
        row.name = body.name
    if body.description is not None:
        row.description = body.description
    if body.config is not None:
        row.config_json = json.dumps(body.config.model_dump())
    if body.workflow is not None:
        row.workflow_json = json.dumps(body.workflow)
    if body.status is not None:
        row.status = body.status
    db.commit()
    db.refresh(row)
    return _exp_view(row)


@app.post("/api/experiments/{exp_id}/duplicate")
def duplicate_experiment(exp_id: str, db: Session = Depends(get_db)):
    """Clone an experiment as a new draft (fresh id, same snapshots)."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    clone = Experiment(name=f"{row.name} (copy)", description=row.description,
                       config_json=row.config_json, workflow_json=row.workflow_json,
                       scenario_key=row.scenario_key, seed=row.seed,
                       software_version=row.software_version, status="draft")
    db.add(clone)
    db.commit()
    db.refresh(clone)
    return _exp_view(clone)


@app.post("/api/experiments/{exp_id}/archive")
def archive_experiment(exp_id: str, db: Session = Depends(get_db)):
    """Mark an experiment as archived."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    row.status = "archived"
    db.commit()
    db.refresh(row)
    return _exp_view(row)


@app.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str, db: Session = Depends(get_db)):
    """Delete an experiment record."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    db.delete(row)
    db.commit()
    return {"deleted": exp_id}


@app.post("/api/experiments/{exp_id}/run")
def run_experiment(exp_id: str, req: RunRequest, db: Session = Depends(get_db)):
    """Run one simulation for a stored experiment and attach the result."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    try:
        result = engine_service.run_simulation(req.config, req.snr_db, req.n_symbols,
                                               req.seed, req.detectors, req.sample_count)
    except EngineError as exc:
        raise _err(exc)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"exp_{exp_id}_{uuid.uuid4().hex[:8]}.json"
    path.write_text(json.dumps(result, default=float), encoding="utf-8")
    row.status = "completed"
    row.result_path = str(path)
    row.seed = req.seed
    db.commit()
    db.refresh(row)
    return {"experiment": _exp_view(row), "result": result}


@app.get("/api/experiments/{exp_id}/report.md", response_class=PlainTextResponse)
def experiment_report(exp_id: str, db: Session = Depends(get_db)):
    """Generated Markdown report for an experiment."""
    row = db.get(Experiment, exp_id)
    if row is None:
        raise HTTPException(404, detail={"message": "experiment not found"})
    run_result = None
    if row.result_path and Path(row.result_path).exists():
        try:
            loaded = json.loads(Path(row.result_path).read_text(encoding="utf-8"))
            run_result = loaded.get("result", loaded)  # experiments/{id}/run nests under "result"
            if "detectors" not in run_result and "result" in loaded:
                run_result = loaded["result"]
        except (json.JSONDecodeError, OSError):
            run_result = None
    return report_service.build_report(_exp_view(row), run_result)


# --------------------------------------------------------------------- results
@app.get("/api/results/ber/{scenario}")
def cached_ber(scenario: str):
    """Cached BER study for a scenario, served verbatim with provenance."""
    try:
        return results_service.ber_result(scenario)
    except EngineError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.get("/api/results/alpha")
def cached_alpha():
    """Cached power-allocation sweep, served verbatim with provenance."""
    try:
        return results_service.alpha_result()
    except EngineError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.get("/api/results/complexity")
def cached_complexity():
    """Cached complexity study, served verbatim with provenance."""
    try:
        return results_service.complexity_result()
    except EngineError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.get("/api/results/error-propagation")
def cached_error_propagation():
    """Cached SIC error-propagation study, served verbatim."""
    try:
        return results_service.error_propagation_result()
    except EngineError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.get("/api/results/training-curves")
def cached_training_curves():
    """Checkpoint index for training histories (full histories via model detail)."""
    return results_service.training_curves()


# ------------------------------------------------------------------------ docs
@app.get("/api/docs/content")
def docs_index():
    """Learning-topic index (id + title)."""
    return learn_service.list_content()


@app.get("/api/docs/content/{key}")
def docs_item(key: str):
    """One learning topic at all explanation levels."""
    item = learn_service.get_content(key)
    if item is None:
        raise HTTPException(404, detail={"message": f"unknown docs key {key!r}"})
    return {"id": key, **item}
