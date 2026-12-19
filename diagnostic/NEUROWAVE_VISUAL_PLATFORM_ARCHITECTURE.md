# NeuroWave Visual Laboratory — Architecture Proposal & Implementation Plan

Companion to `NEUROWAVE_VISUAL_PLATFORM_AUDIT.md` (Phase 1). Decisions marked **[owner]**
were taken with the project owner on 2026-12-12.

## 1. Principles

1. **Engine is authoritative.** All math (modulation, channel, superposition, detection,
   BER/SER, training) stays in `neurowave/`. The backend is a validating/serializing
   wrapper; the frontend renders what the backend returns and computes nothing about the link.
2. **Additive-only engine changes.** Three small, tested extensions (audit §4, §5.3):
   `SICDetector.trace()`, `fit(... on_epoch, should_cancel)`, `ber_vs_snr(... should_cancel)`.
   Each ships with a test proving pre-existing behavior (`detect()` bits, training outcome
   on a tiny run, BER values) is unchanged when the new hooks are unused.
3. **Honesty by construction.** Every trace field is tagged `receiver_observable` or
   `simulation_diagnostic`; every chart carries provenance (live/cached, config hash,
   `n_symbols`, error counts). Unsupported capabilities render as explicit "not supported
   by the current engine" states.
4. **Bounded work.** Interactive simulation: `n_symbols ≤ 200_000`, trace sampled to
   `≤ 2_000` points. Sweeps and training: background jobs with status, logs, cancellation
   where the engine loop supports it.
5. **No new heavy infra.** SQLite file + in-process worker threads + SSE. No Redis/Celery/
   Docker/Postgres in v1 (single-user local lab **[owner]**).

## 2. Components

### 2.1 `backend/` — FastAPI service (new)

```
backend/
  requirements.txt          fastapi, uvicorn[standard], sqlalchemy, pydantic>=2 (pinned ranges)
  run.py                    uvicorn entrypoint (adds repo root to sys.path)
  app/
    __init__.py
    config.py               paths (ROOT, DB_PATH=platform_data/neurowave_lab.db, MODELS, RESULTS)
    db.py                   SQLAlchemy engine/session/Base, init_db()
    models_db.py            Project, Experiment, JobRecord (tables below)
    schemas.py              Pydantic contracts (single source; frontend mirrors them)
    services/
      engine_service.py     validate_config · run_simulation (trace+BER/SER) · list/inspect models
      jobs.py               JobManager: thread-per-job, event log, cancel flags, SSE feed
      results_service.py    cached p4_*.json readers (ber/alpha/robust/complexity/error-propagation)
      report_service.py     Markdown report from Experiment + linked results
    main.py                 FastAPI app + routers
```

**API surface (v1):**

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness + engine version + torch threads |
| `GET /api/system/info` | scenarios, supported orders/fadings/CSI, limits (drives UI option lists — no hardcoding) |
| `GET /api/scenarios`, `GET /api/scenarios/{key}` | presets from `neurowave.scenarios` (+ derived allocation report) |
| `POST /api/simulations/validate` | `SimulationConfig → {valid, errors[], warnings[], allocation_report, constellation_check}` |
| `POST /api/simulations/run` | bounded live run → sampled trace (tagged), per-detector BER/SER, per-receiver stage stats |
| `POST /api/sweeps/ber` | background BER-vs-SNR job over `ber_vs_snr` (common random numbers) |
| `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events` (SSE), `POST /api/jobs/{id}/cancel` | job status/progress/cancel |
| `GET /api/models`, `GET /api/models/{scenario}/{name}`, `POST /api/models/{scenario}/{name}/inspect` | registry scan of `models/`; layer/shape/param/history/test-metric inspection from the real checkpoint; optional activation/weight stats on a supplied sample batch |
| `GET/POST /api/experiments`, `GET/PUT/DELETE /api/experiments/{id}`, `POST .../duplicate`, `POST .../archive`, `POST .../run` | Experiment Manager CRUD + workflow JSON + config snapshot + seed |
| `GET /api/results/ber/{scenario}`, `/api/results/alpha`, `/api/results/complexity`, `/api/results/error-propagation`, `/api/results/training-curves` | cached measured results, served verbatim with provenance |
| `POST /api/training/jobs` | background training (`train_bitwise`/`train_deepsic` in a thread; per-epoch SSE events; checkpoint to `models/<scenario>/`) |
| `GET /api/experiments/{id}/report.md` | generated Markdown report (missing data stated) |
| `GET /api/docs/content` | contextual learning content (levels) keyed by node/param id |

**Simulation config contract** (`schemas.SimulationConfigIn`, mirrors the engine 1:1):
`m1, m2 ∈ {4,16,64,256}` · `alpha1 ∈ (0,1)` · `total_power > 0` · `var_h1, var_h2 > 0` ·
`fading ∈ {rayleigh, rician, awgn}` · `rician_k_db` · `frame_len ≥ 1` · `csi ∈ {perfect, ls}` ·
`n_pilots ≥ 1` · `snr_db` (interactive run) · `n_symbols` (bounded) · `seed` ·
`detectors[]` (classical names + checkpoint ids). Validation additionally returns the
engine's `allocation_report` (separability α*, uniform-grid α*, guard margin,
`sic_separable`, min distances) as structured warnings — e.g. α1 below separability →
`"SIC error floor expected: alpha1=0.8000 < separability threshold 0.9823"`.

**Trace contract** (from `NomaBatch` + `SICDetector.trace()`): arrays sampled at a stride,
each complex value as `{re, im}`; fields tagged in a `field_classes` map:
receiver-observable (`y1,y2,h1_est,h2_est,noise_var,snr_eff_db`) vs diagnostic
(`bits*,s*,x,h*,noise_true`). SIC trace fields for receiver 2: `z2, s1_hat, residual_eq,
s2_hat, bits1_hat@rx2, bits2_hat@rx2, s1_correct`; receiver 1: direct-detection fields.
BER/SER per detector per user with error counts, `n_symbols`, Wilson 95% intervals.

### 2.2 Database (`platform_data/neurowave_lab.db`, SQLite via SQLAlchemy)

| Table | Columns (essentials) | Notes |
|---|---|---|
| `projects` | id, name, created_at | one default project auto-created; no auth **[owner]** |
| `experiments` | id (uuid), project_id FK, name, description, status (`draft/queued/running/completed/failed/cancelled/archived`), config_json (full snapshot), workflow_json (React Flow graph), scenario_key, seed, software_version, result_path, error, created_at, updated_at | config snapshot immutable per run; workflow saved separately |
| `jobs` | id (uuid), experiment_id FK nullable, kind (`simulation/sweep/training`), status, progress_json (last event + counters), log_path, error, created/started/finished_at | events streamed via SSE from in-memory log + persisted tail |

Large arrays are **never** stored in SQLite: run payloads → `platform_data/runs/<experiment_id>.json`;
datasets stay in `data/*.npz`; checkpoints in `models/`. `create_all` on startup for v1
(Alembic deferred; schema is small and the lab is local — documented as a known simplification).

### 2.3 `frontend/` — React + Vite + TypeScript **[owner]**

```
frontend/
  package.json        react, react-dom, @xyflow/react, plotly.js-dist-min, typescript, vite,
                      tailwindcss + @tailwindcss/vite, lucide-react (icons)
  vite.config.ts      dev proxy /api → http://127.0.0.1:8000
  src/
    main.tsx  App.tsx            shell: sidebar nav (12 workspaces), header (experiment, job badge)
    api/client.ts                typed fetch wrappers mirroring schemas.py
    types.ts                     SimulationConfig, Trace, BerResult, ModelInfo, Experiment, Job
    context/LabContext.tsx       shared config + last run + selected experiment state
    components/PlotlyChart.tsx   Plotly.react wrapper (lazy-loaded plotly.js-dist-min)
    components/Field.tsx         labeled form controls, tooltips, validation states
    studio/nodes.tsx             custom React Flow node components (21 node kinds)
    studio/defaultWorkflow.ts    predefined two-user downlink graph (main preset)
    studio/Studio.tsx            canvas + palette + config panel + validate/run controls
    workspaces/
      Overview.tsx      Designer.tsx   SignalViz.tsx   ChannelLab.tsx   SicViz.tsx
      DlStudio.tsx      TrainingCenter.tsx   Performance.tsx   Experiments.tsx
      Reports.tsx       Docs.tsx
```

**Studio node kinds** (prompt §4) map to engine capabilities as follows; every node carries
title, param summary, status dot, and its config fields edit the *same* `SimulationConfig`
sent to the backend (single source — no per-node shadow state):

`source-u1/u2` (bits/user) → `mod-u1 (64-QAM)` / `mod-u2 (256-QAM)` (m1/m2) →
`power` (alpha1, P) → `superposition` → `tx` → `channel-u1/u2` (fading shared per engine,
`var_h1/var_h2`, frame_len, CSI) → `rx-u1` → `direct` · `rx-u2` → `sic` and/or
`dl-detector` (checkpoint select) → `reconstruct`/`cancel` (SIC sub-steps, informational
nodes bound to `SICDetector.trace()` fields) → `ber` → `analyzer`.
Graph validation (client): required path source→mod→power→superposition→tx→channel→rx
present, exactly the engine's two-user chain; detector nodes enabled ⇔ detectors requested
in the run. Save/restore = `workflow_json` on the experiment; PNG export via React Flow's
own rendering (html-to-image under the hood in @xyflow/react examples) — labeled as a
*diagram* export, distinct from data export.

**Charts:** Plotly throughout — constellations (scatter, ideal points + samples +
thresholds), BER/SER log curves, training curves, channel histograms, α-sweep.
All chart data arrives from the API; Plotly's built-in PNG/SVG/CSV export is enabled.
Dark scientific theme with light-mode toggle (CSS variables + Tailwind `dark:` classes);
reduced-motion respected; keyboard-focusable controls; `aria-label`s on icon buttons.

### 2.4 Engine extensions (additive, in `neurowave/`)

| Change | File | Guarantee |
|---|---|---|
| `SICDetector.trace(y, h)` returning intermediates | `detection/classical.py` | test: bits == `detect()` on random + edge batches |
| `fit(..., on_epoch=None, should_cancel=None)`; thread through `train_bitwise/train_deepsic` | `dl/train.py` | test: tiny training run without hooks still converges; with cancel hook stops early and restores best |
| `ber_vs_snr(..., should_cancel=None)` checked per SNR point | `evaluation/montecarlo.py` | test: uncanceled call returns identical structure/values on fixed seed |

## 3. Data flow (one live run)

```
Studio/Designer ──SimulationConfig──▶ POST /api/simulations/validate ──▶ allocation_report + warnings
        │
        └──────────▶ POST /api/simulations/run ──▶ NomaDownlink.simulate(seed)
                        ├─▶ classical/DL detectors ──▶ BER/SER + counts + Wilson
                        ├─▶ SICDetector.trace ──▶ stage intermediates (sampled)
                        └─▶ sampled, tagged trace JSON ──▶ SignalViz · ChannelLab · SicViz · Performance(live)
Background: POST /api/sweeps/ber ──▶ JobManager thread ──▶ ber_vs_snr ──▶ platform_data/runs/*.json ──▶ Performance
Training:   POST /api/training/jobs ──▶ JobManager thread ──▶ train_* (on_epoch→SSE) ──▶ models/<scenario>/<name>.pt
```

## 4. Implementation phases & acceptance (this session: P1–P4 + P5/P6 views + P9-from-cache)

| Phase | Deliverable | Exit test |
|---|---|---|
| **P1 Audit/architecture** | this doc + audit doc | owner sign-off on stack/scope (done) |
| **P2 Foundation** | `backend/` skeleton (health, system/info, scenarios, validate), DB + Experiment CRUD, frontend shell + nav + theme | API tests green; app shell renders; CRUD round-trip test |
| **P3 Studio canvas** | 21 node kinds, default workflow, palette, config panel bound to shared config, graph validation, save/restore/duplicate/reset/export-diagram | component/unit tests for graph validation + config mapping; manual canvas check |
| **P4 Simulation integration** | `POST /run` live traces + BER/SER; Signal/Channel/SIC workspaces fed by traces; DL detector inclusion by checkpoint | integration test: API run BER matches direct `ber_vs_snr` on same seed subset within tolerance; SIC trace ≡ `detect()` |
| **P5/P6 views** (within P4 scope) | constellation/waveform playback + sample inspector; channel histograms; SIC step panels with correct/incorrect cancellation | visual check on main + spec presets; inspector values cross-checked vs independent recomputation in test |
| **P7-lite DL Studio** | model registry + inspection (layers/params/history/test metrics; weight stats) | test: inspected AxisNet params == `meta.n_params` |
| **P8-lite Training Center** | job start/status/SSE/cancel; checkpoints via existing `save_checkpoint` | test: tiny training job completes, checkpoint loads, SSE emits ≥1 epoch event |
| **P9 Performance (cached)** | BER/α/complexity/error-propagation charts from `results/p4_*.json`; CSV/PNG export | test: served payloads equal on-disk JSON |
| **P10-lite Reports/Learning** | Markdown report endpoint; contextual docs content API + Docs workspace | report contains config snapshot + measured numbers; missing sections explicit |
| **P11 Testing/optimization** | backend pytest suite (`tests_api/`), engine-extension tests, frontend unit tests, build check | `pytest` (engine + api) green; `npm run build` green; e2e acceptance walkthrough (prompt §18) executed via API + UI smoke |

Explicitly **deferred / unsupported in v1** (labeled in UI, recorded in final report):
N>2 users · training pause/resume · GPU/CPU utilization graphs beyond elapsed time ·
PDF reports · geometric propagation · soft-cancellation SIC (engine is hard SIC; DeepSIC
stage-2 is the learned soft alternative and is shown as such) · auth/multi-user.

## 5. Risks & mitigations

- **Plotly bundle size / React Flow version churn** → `plotly.js-dist-min` lazy-loaded;
  `@xyflow/react` pinned to a current 12.x.
- **Long jobs starve API** → thread-per-job with capped concurrency (1 training + 2 sims),
  CPU thread caps per job, request-level timeouts on interactive runs.
- **Checkpoint pickle safety** → loader accepts only registry-relative ids under `models/`.
- **Numerical drift between trace and detect** → single implementation (`trace()` used by
  the API; `detect()` delegates to the same core) + equality tests.
- **Scope creep** → phase exit tests above; DL/training/report features ship minimal-but-real
  and are deepened only after P4 acceptance passes.
