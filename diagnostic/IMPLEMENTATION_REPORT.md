# NeuroWave Visual Laboratory — Implementation Report

**Session scope (owner-approved):** Phase 1 (audit + architecture) and foundation through simulation
integration (Phases 2–4), with signal/channel/SIC visualization, DL inspection, a minimal-but-real
Training Center, performance from cached studies, experiment persistence, Markdown reports, and learning
content. Stack: React + Vite + TypeScript + React Flow + Plotly frontend, FastAPI backend, SQLite via
SQLAlchemy, single-user (no auth — none existed to preserve).

## Completed

**Phase 1 — Audit & architecture**
- `diagnostic/NEUROWAVE_VISUAL_PLATFORM_AUDIT.md` — full repo audit (engine capabilities and hard limits,
  results inventory, risk register, prompt→reality capability map). All 65 pre-existing tests verified passing.
- `diagnostic/NEUROWAVE_VISUAL_PLATFORM_ARCHITECTURE.md` — target architecture, API surface, data model,
  phase plan with exit tests.

**Engine extensions (additive only, behavior-preserving, tested)**
- `SICDetector.trace()` in `neurowave/detection/classical.py` — step intermediates sharing one core with
  `detect()`; test proves identical bits + independent slicing identities.
- `fit(..., on_epoch, should_cancel)` threaded through `train_bitwise`/`train_deepsic`
  (`neurowave/dl/train.py`) — per-epoch progress + between-epoch cancellation with best-weight restore.
- `ber_vs_snr(..., should_cancel)` (`neurowave/evaluation/montecarlo.py`) — per-SNR-point cancellation.
- `tests/test_platform_hooks.py` (8 tests). Engine suite: **73 passed** (65 original + 8 new).

**Phase 2 — Foundation**
- `backend/` FastAPI service: health/system-info (option lists served from the engine, nothing hardcoded
  in the UI), scenarios, config validation (engine `allocation_report`: separability, uniform-grid α*,
  guard margin, exact constellation normalization), SQLite store (projects/experiments/jobs) with
  Experiment CRUD + duplicate/archive/delete, background `JobManager` (thread pool, SSE event streams,
  DB-persisted status), cached-results readers, Markdown report service, learning-content service.
- `frontend/` React app shell: 12-workspace navigation, dark/light theme, backend status, shared
  `LabContext` (single `SimulationConfig`, last run, selected sample, detectors, workflow).

**Phase 3 — Visual Simulation Studio**
- React Flow canvas with 22 custom node kinds (prompt §4 list), node palette (click/drag), live parameter
  summaries, enable/disable for detector nodes, graph validation (required chain, connectivity, duplicates),
  config panel bound to the shared config, preset switching, reset-to-NOMA-preset, fit view, diagram PNG
  export, save-workflow-to-experiment. Default graph: the connected two-user downlink chain including
  SIC sub-steps (decode ŝ₁ → reconstruct → cancel → decode ŝ₂) and an optional DL detector branch.
- Pure graph logic unit-tested (`frontend/src/studio/workflow.test.ts`, 7 tests).

**Phase 4 — Simulation integration**
- `POST /api/simulations/run`: bounded seeded live runs (`NomaDownlink.simulate`) returning sampled,
  provenance-tagged traces (receiver-observable vs simulation-diagnostic vs derived), BER **and SER** per
  detector/user with error counts and Wilson 95% intervals, SIC traces for both receivers, DL checkpoints
  validated for config compatibility (mismatched α₁/orders/power refused with reasons).
- `POST /api/sweeps/ber` background jobs over the real `ber_vs_snr` (common random numbers) with SSE/cancel.
- Integration test proves API BER/SER bit-identical to direct engine computation on the same seed
  (`tests_api/test_api.py`, 11 tests, all passing).

**Views (Phases 5–6 + 7-lite + 9-from-cache)**
- Signal Visualization: 8 constellation views (s₁, s₂, x, y₂, z₂, ŝ₁, residual, ŝ₂) with ideal grids,
  waveform/sample playback (play/pause/step/speed/timeline), click-to-inspect sample inspector with
  observable-vs-diagnostic tagging, per-detector BER/SER table.
- Channel Laboratory: conceptual link diagram (labeled not-to-scale; no geometry model exists),
  |h|/phase histograms, gain-over-time, effective-SNR and stage-1 SINR traces, AWGN-only comparison run.
- SIC Visualization: 7 steps driven by `SICDetector.trace()` (receive → equalise → decode ŝ₁ →
  reconstruct → cancel → decode ŝ₂ → errors), correct/incorrect cancellation counters, cached
  error-propagation study at nearest SNR.
- Deep Learning Studio: registry of 15 checkpoints; inspection from the **loaded** models (layer tables,
  tensor shapes, measured weight statistics, MACs/params, recorded histories incl. DeepSIC stages,
  held-out test metrics, config-compatibility vs current Designer config).
- Training Center: start/cancel background training (all 6 zoo variants, scenarios, quick smoke mode),
  live epoch charts via SSE+polling fallback, engine `save_checkpoint` output; pause/resume shown disabled
  with the engine reason. Verified end-to-end with a real quick training job producing a loadable checkpoint.
- Performance Analysis: BER-vs-SNR (cached main/spec/qpsk, exact-theory overlay, error-count confidence
  flags, CSV export), α-sweep with exact curves + MC markers + SIC-optimum table, complexity table,
  error-propagation table, live-run BER/SER, live sweep start/load. Plotly PNG/SVG export via toolbar.
- Experiment Manager: create (config+workflow snapshot), list/detail, load-into-Studio, single-run,
  duplicate, archive, reset, delete, two-experiment config comparison.
- Reports: backend-generated Markdown (objectives, model, parameters, separability, measured table when a
  run is attached — otherwise an explicit "not measured" statement), preview + download; live-run CSV export.
- Learning Center: 12 backend-served topics × beginner/intermediate/advanced, written against the code,
  with contextual "Explain" entry points from Designer/Studio/Signal/Channel/SIC/Training/Performance.

**Verification performed**
- `python -m pytest tests tests_api -q` → engine 73 + API 11 passed (API run after final backend edits).
- `npm test` → 7 passed. `npm run build` → production build succeeds (Plotly lazy chunk ~4.8 MB).
- Live acceptance walkthrough against running servers (backend :8011 in this environment because :8000 was
  occupied by an unrelated pre-existing service; frontend :5173 through the Vite proxy): health, scenarios,
  validation (main separable; α₁=0.8 flagged `sic_not_separable`), experiment CRUD, live run
  (SIC 8.35e-03/9.07e-02 vs AxisNet 8.26e-03/9.05e-02 @40 dB — consistent with cached study), spec-preset
  error floor reproduced (0.277/0.332), sweep job completion, model registry (AxisNet 58,551 params),
  experiment run + report generation, cleanup. **ACCEPTANCE OK.**
- Browser verification (Overview, Studio, run execution, Signal constellation) with zero console errors;
  one real bug found and fixed by this pass (hooks-order violation in SignalViz) plus constellation
  axis-range/aspect fix. Screenshots: `docs/screenshots/01-overview.jpeg`, `02-studio.jpeg`,
  `03-signal-constellation.jpeg`.

## Partial (minimal-but-real v1)

- **Training Center**: no pause/resume (engine cannot), no GPU/CPU utilization graphs (CPU-only host;
  elapsed time + losses only), job list is per-session (jobs table persists status in SQLite but there is
  no cross-session job browser yet).
- **Reports**: Markdown only; no PDF. Report sections cover model/parameters/results/limitations;
  training-result and complexity sections appear only when attached data exists (stated otherwise).
- **DL Studio**: weight statistics measured; per-layer **activation** statistics deferred (backend says so
  explicitly in the UI). Gradient inspection not implemented.
- **Channel Laboratory SINR**: stage-1 SINR is a labeled derived diagnostic (formula shown); post-SIC
  SINR is not plotted (depends on ŝ₁ correctness sample-by-sample).
- **SER for cached studies**: cached `p4_*.json` stored BER only; SER is computed for live runs/sweeps
  only and labeled as such (never back-filled).
- **Database migrations**: `create_all` on startup (Alembic deferred; documented simplification).
  Job events are held in memory with DB status mirroring (full event replay after restart not available).

## Unimplemented / unsupported (labeled in the UI, per prompt honesty rules)

- **N > 2 users** and **non-square constellations**: not in the engine; Designer shows an explicit notice.
- **Training pause/resume**: engine loop has no safe pause (cancel-between-epochs implemented instead).
- **Geometric propagation** (distances/angles/path loss): no such model; diagram is conceptual.
- **Soft-cancellation SIC**: engine is hard SIC (+ learned DeepSIC cascade); UI says so.
- **PDF reports**: not generated in v1.
- **Authentication/multi-user**: single-user local lab by owner decision (none existed).
- **Per-link independent fading model/CSI**: engine applies one model to both links; UI edits it once and says so.

## Run it

```powershell
pip install -r backend/requirements.txt   # plus repo-root requirements.txt for the engine
python backend/run.py                     # http://127.0.0.1:8000 (NEUROWAVE_API_PORT to override)
cd frontend; npm install; npm run dev     # http://127.0.0.1:5173
```

Existing CLI workflows (`scripts/run_all.py`, `part1..part4`) are untouched and still reproduce all
cached results; the platform reads those artifacts and writes new ones only via its documented paths
(`platform_data/`, `models/<scenario>/` training checkpoints, `data/` dataset cache).
