# NeuroWave — Visual Platform Audit

**Date:** 2026-12-12
**Scope:** Full repository audit prior to building the NeuroWave Interactive Wireless
Intelligence Laboratory (master prompt, Phase 1). Every claim below was verified by
reading the code and running it. File references are exact.

**Decisions taken with the project owner (2026-12-12):**

| Decision | Choice |
|---|---|
| Frontend stack | React + Vite + TypeScript + React Flow (`@xyflow/react`) + Plotly |
| Backend | FastAPI (new `backend/` package wrapping the existing `neurowave` library) |
| Persistence | SQLite via SQLAlchemy (single-file, local lab) |
| Authentication | None — single-user local laboratory (no auth exists today) |
| Session scope | Phase 1 + foundation through simulation integration (Phases 1–4), with Signal/Channel/SIC visualization and DL inspection from real data; Training Center and Report generation minimal-but-real; anything unsupported is labeled as such |

---

## 1. Executive summary

NeuroWave today is a **mature, well-tested Python research library** — not a web
application. It simulates a two-user downlink power-domain NOMA system (User 1:
64-QAM, User 2: 256-QAM, flat Rayleigh/Rician/AWGN, perfect or LS channel knowledge),
implements classical detectors (SIC, joint ML, bit-wise MAP) with **exact semi-analytic
BER theory**, trains three families of PyTorch neural detectors, and evaluates them with a
common-random-numbers Monte Carlo engine. Results, trained checkpoints, datasets and
publication figures are all present on disk.

What does **not** exist: any frontend, any HTTP API, any database, any job queue, any
authentication, any experiment-management system. The entire gap between the current
repository and the requested Visual Laboratory is therefore *new platform code around a
preserved engine* — exactly the architecture the master prompt prescribes. No functioning
component needs to be replaced.

All 65 existing tests pass (`python -m pytest -q` → `65 passed in 124s`, Python 3.11.9,
torch 2.14.0+cpu, numpy 2.4.6 — note numpy is ahead of the `>=1.26` floor in
`requirements.txt`; code is compatible).

## 2. Repository inventory

```
neurowave/                 the engine (preserve; extend additively only)
  system/                  modulation.py  channel.py  noma.py  power_allocation.py
  detection/               classical.py (SIC, Joint ML, Bitwise MAP)  theory.py (exact BER)
  dl/                      data.py  models.py (MLP, AxisNet, DeepSIC)  train.py  zoo.py
  evaluation/              montecarlo.py  plotting.py (matplotlib)  complexity.py
  scenarios.py             shared experiment configurations (5 scenarios)
  utils.py                 paths, logging, JSON I/O
scripts/                   part1_system_checks.py  part2_sic_baseline.py
                           part3_train_dl.py  part4_evaluate.py  run_all.py
tests/                     test_modulation.py  test_channel_noma.py
                           test_detection.py  test_dl.py  conftest.py
data/                      9 cached .npz datasets (6.8–31 MB each, seed 0)
models/                    15 full + 15 quick checkpoints (.pt + .json sidecars)
results/                   p4_*.json measured results (+ quick/ mirror), summary.md
figures/                   18 publication PNGs (+ quick/ mirror)
logs/                      training/evaluation logs
docs/                      presentation outline + HTML deck
REPORT.md                  45 KB full scientific report (Parts 1–4 + appendices)
README.md                  headline results, structure, quick-start, deviations
```

**Missing entirely:** `frontend/` (any web UI), `backend/` (any API), database files,
Docker/CI config, `diagnostic/` (created by this audit).

## 3. The simulation engine — what it actually implements

### 3.1 Modulation (`neurowave/system/modulation.py`)
`SquareQAM(order)` supports **square orders only: 4, 16, 64, 256, … (M = 4ⁿ, even bits)**;
anything else raises `ValueError`. Binary-reflected Gray mapping per axis; constellation
scaled to `E|s|² = 1` exactly (`scale = 1/sqrt(2(M−1)/3)`). Bit layout is MSB-first
`[I bits | Q bits]`. Provides `modulate`, `demodulate` (ML axis slicer), `demodulate_symbols`,
`decide_axis`, labels↔bits. **Verified** by `tests/test_modulation.py` (unit energy to 1e-12,
Gray neighbour property, round-trip).

### 3.2 Channel & noise (`neurowave/system/channel.py`)
- SNR convention (documented, consistent everywhere): `SNR = 10·log10(P/σ²)`, `σ² = P·10^(−SNR/10)`,
  `n ~ CN(0, σ²)` split σ²/2 per real dimension. This is **complex-symbol SNR** (equivalently
  `Es/N0` at the transmitter since `E|x|² = P`); it is **not** `Eb/N0`.
- `rayleigh_fading(n, rng, variance, frame_len)`: `h ~ CN(0, variance)`; `frame_len=1` is
  per-symbol fast fading, `>1` is block fading.
- `rician_fading(..., k_factor_db)`: Rician with unit mean power, random LOS phase per frame.
- `awgn`: the "AWGN-only" channel is modeled inside `NomaDownlink._fading` as constant
  `h = sqrt(variance)` (real, unit phase).

### 3.3 NOMA system (`neurowave/system/noma.py`)
`NomaConfig(m1=64, m2=256, alpha1=0.8, total_power=1.0, var_h1=1.0, var_h2=1.0)` — frozen
dataclass, validates `0 < alpha1 < 1`, `total_power > 0`. Signal model
`x = sqrt(alpha1·P)·s1 + sqrt(alpha2·P)·s2`, `y_k = h_k·x + n_k`, exactly as the master
prompt requires. `NomaDownlink.simulate(n, snr_db, rng, *, fading, rician_k_db, frame_len,
csi, n_pilots)` returns a `NomaBatch` with ground truth (`bits1/2, s1, s2, x, h1/2`) **and**
receiver observables (`y1/2, h1_est/2`), `noise_var`, `snr_db`. CSI modes: `"perfect"`,
`"ls"` (LS estimate from `n_pilots` pilots, error `CN(0, σ²/n_pilots)` per frame).

**Hard limits that the platform must respect (not work around silently):**
1. **Exactly two users.** No N-user superposition exists anywhere in the codebase.
   The NOMA System Designer can expose the full two-user parameter set; "number of users"
   beyond 2 is an *unimplemented capability* and will be labeled as such in the UI.
2. **Square QAM only** (4/16/64/256). Per-user orders are configurable within that set.
3. `var_h1`/`var_h2` **do** support unequal average channel strengths — but with per-symbol
   independent fading, the *instantaneous* ordering `|h2| > |h1|` is **not** guaranteed
   sample-by-sample. The UI must distinguish average strength from instantaneous gain
   (the master prompt explicitly requires this).
4. One fading model / CSI mode applies to both links in a single simulation call.

### 3.4 Power allocation (`neurowave/system/power_allocation.py`)
Closed-form geometry, already implemented and tested:
- SIC separability threshold: `alpha1/alpha2 > (L2−1)²·(M1−1)/(M2−1)` → for 64/256-QAM,
  **alpha1 > 0.98233** is required for error-free noiseless SIC.
- Uniform-grid (max-min-distance) allocation: **alpha1\* = 0.98444**, where the superposition
  is a uniform 16384-QAM grid.
- `sic_guard_margin`, `composite_min_distance`, `allocation_report` give all quantities the
  Designer workspace needs for validation/warnings.

> **Critical product implication:** the master prompt's suggested defaults
> (alpha = 0.8/0.2) produce an **SIC error floor** for 64/256-QAM (measured: BER ≈ 0.28/0.33
> at 60 dB — see `results/summary.md`). The platform default preset is therefore the engine's
> `main` scenario (alpha1\* = 0.9844), with alpha1 = 0.8 available as the `spec` preset and a
> prominent separability warning computed from the formulas above. This preserves scientific
> integrity instead of shipping a visually pleasing but broken default.

### 3.5 Scenarios (`neurowave/scenarios.py`)
Five frozen presets: `main` (64/256, α1\*), `spec` (64/256, 0.8), `qpsk` (QPSK/QPSK, 0.8),
`a090`, `a095`. SNR grids: eval 0–60 dB step 5 (qpsk 0–40 step 4); training ranges per scenario.

## 4. Detection (`neurowave/detection/`)

| Detector | Implementation | Notes |
|---|---|---|
| `SICDetector` | Hard SIC, correct √α scaling (spec pseudocode omits it — documented deviation) | Stage 1 slices `(y/h)/√(α1P)`; cancel; stage 2 slices residual/`√(α2P)` |
| `JointMLDetector` | Nearest of M1·M2 superimposed points via sorted per-axis thresholds | Exact reference |
| `BitwiseMAPDetector` | Per-bit LLRs marginalising all L1·L2 composite levels; BER-optimal bound | Chunked, float32-clipped exponentials |
| Exact theory | `noma_sic_ber`, `noma_joint_ml_ber`, `qam_ber_awgn`, `qam_ser_awgn`, `fading_average`/`rayleigh_curve` | Semi-analytic; Monte Carlo matches within 4σ (tested) |

**Gaps relevant to the platform:**
- `SICDetector.detect()` returns only bits. **Step-by-step SIC visualization needs the
  intermediates** (equalised observation, stage-1 slice, reconstruction, residual, stage-2
  slice). Fix: add an additive `SICDetector.trace(y, h)` method that runs the identical
  arithmetic and returns intermediates, with a test asserting bit-equality with `detect()`.
  DeepSIC has the analogous need (stage-1 argmax → cancellation → stage-2 input); its
  `stage2_inputs()` already exposes the residual computation.
- **SER (symbol error rate) is not computed by the Monte Carlo engine** (`ber_vs_snr`
  returns BER + error counts only). SER is trivially derived from symbol-label mismatch
  and will be computed in the service layer for live runs; cached `results/p4_*.json`
  files contain BER only and the Performance workspace will label SER accordingly
  (available from live runs, not invented for cached results).

## 5. Deep learning (`neurowave/dl/`)

### 5.1 Architectures actually implemented (`models.py`, `zoo.py`)
| Variant key | Class | Inputs | Outputs | Loss |
|---|---|---|---|---|
| `mlp_spec` | `MLPDetector` 2×64 ReLU | `[Re z, Im z, SNR_eff dB]` (CSI) | 14 bit logits `[bits1|bits2]` | Summed BCE |
| `mlp_large` | `MLPDetector` 3×256 | CSI | 14 bit logits | Summed BCE |
| `mlp_nocsi` | `MLPDetector` 3×128 | `[Re y, Im y]` only (ablation) | 14 bit logits | Summed BCE |
| `axisnet` | `AxisNet` (proposed) | CSI | 14 bit logits (rail-shared, Fourier features, SNR-FiLM) | Summed BCE |
| `axisnet_nofourier` | `AxisNet` ablation | CSI | 14 bit logits | Summed BCE |
| `deepsic` | `DeepSICNet` (Option B) | CSI | Stage-1 64-way softmax → cancel → stage-2 256-way softmax | Categorical CE per stage |

There is **no** 16384-class joint head (correctly — the prompt advises against forcing one),
and no separate per-user detector heads beyond DeepSIC's cascade. Checkpoint sidecars
(`models/<scenario>/<name>.json`) store `kind`, `model_kwargs`, `noma_config`, and `meta`
with `display_name`, `n_params`, training history (`epoch, train_loss, lr, time_s, val_loss,
val_ber1, val_ber2` — DeepSIC: `stage1`/`stage2` sub-histories), and held-out `test_metrics`.
`load_checkpoint` rebuilds the real model; `detector_from_checkpoint` wraps it as a
`Detector`. **The DL Studio can therefore inspect genuine architectures** (layer list and
shapes from the loaded `state_dict`, parameter counts, stored histories) with zero fabrication.

### 5.2 Data (`data.py`)
`generate_dataset(config, n, snr_range_db, seed, fading, csi, n_pilots)` draws SNR uniform in
dB, picks receiver 1 or 2 at random per sample, stores `y, h_est, noise_var, snr_db, bits1,
bits2` (`.npz`). Inputs: `csi` → `[Re z, Im z, 10·log10(|h_est|²/σ²)]` with `z = y/h_est`;
`no_csi` → `[Re y, Im y]`. The no-CSI ablation is provably at chance under random per-symbol
phase (tested) — the platform must keep CSI visible in the input definition, not hide it.

### 5.3 Training (`train.py`)
`fit()` — Adam + cosine LR decay + early stopping with best-weight restore; per-epoch `log`
callback only. **No pause, no resume, no mid-training checkpoint, no cancellation hook, no
progress callback object.** Training is synchronous CPU work (a 1M-sample AxisNet run takes
~17 min; the full queue ~3 h). For the Training Center, `fit`/`train_bitwise`/`train_deepsic`
gain *additive optional* parameters (`on_epoch` callback, `should_cancel` predicate) with
identical default behavior; pause/resume remain **unsupported by the engine and will be
reported as such** (no fake pause button that does nothing). GPU utilization is unavailable
(torch CUDA absent; CPU-only host) — the UI will show CPU timing/memory only when measurable
and omit the rest.

### 5.4 Evaluation (`evaluation/montecarlo.py`, `complexity.py`)
`ber_vs_snr(config, detectors, snr_db, ...)` — common random numbers, batches until every
detector/user reaches `min_errors` (default 300) or `max_symbols`. Returns per-detector
`ber1/ber2, err1/err2`, `n_symbols`, `seconds`, `config`. `wilson_interval` exists for
confidence intervals (unused by scripts so far — the platform will use it). Complexity:
`torch_macs_per_symbol` (hooks on Linear/Fourier layers), `measure_latency` (best-of-repeats
µs/symbol), `classical_op_counts`. Results cached in `results/p4_ ber_*.json` embed the full
config — **ready to serve verbatim to the Performance workspace**.

## 6. Existing results inventory (measured data the platform can display immediately)

- `results/p4_ber_main.json` — 9 detectors × BER vs SNR (0–60 dB), + exact SIC theory,
  error counts, symbols/point. `p4_ber_spec.json`, `p4_ber_qpsk.json` likewise.
- `results/p4_alpha.json` — power-allocation sweep: exact SIC/ML over 54 α values,
  Monte Carlo MAP/AxisNet at 9 allocations, SIC-optimal α per SNR.
- `results/p4_robust_{snr,rician,csi}.json` — robustness studies.
- `results/p4_complexity.json` — params/MACs/latency per detector (measured on this host).
- `results/part2_error_propagation.json` — SIC error-propagation decomposition (main/spec).
- `models/*/*.json` — per-checkpoint training histories + test BERs (30 checkpoints incl. quick).
- `figures/*.png` — 18 matplotlib publication figures (constellations, SIC, BER, training).

**Statistical honesty infrastructure already exists:** error counts + `n_symbols` per point
allow Wilson intervals and "insufficient confidence" flags in the UI without inventing data.

## 7. Tests

`tests/` — 65 tests, all passing (verified this session):
- `test_modulation.py` (13): energy, Gray property, round-trip, levels, rejection of non-square orders.
- `test_channel_noma.py` (16): superposition power, noise/SNR convention, Rayleigh/Rician
  statistics, block fading, LS estimation error, allocation geometry (separability sign change,
  uniform-grid max-min-distance).
- `test_detection.py` (22): noiseless error-free (separable), spec error floor vs theory,
  SIC≡ML on uniform grid, MAP dominance, MC-vs-exact-theory within 4σ, QPSK closed forms.
- `test_dl.py` (14): dataset generation/reproducibility, CSI input definition, AxisNet I/Q
  symmetry, model shapes, DeepSIC cancellation identity, small-net convergence vs MAP bound,
  checkpoint round-trip, no-CSI chance-level sanity.

Coverage is strong on the engine; **zero coverage exists for any web/API/presentation layer**
(because none exists). New platform tests must not weaken these.

## 8. Architectural weaknesses & integration risks (for the new platform to respect)

1. **No API boundary.** Scripts (`scripts/part*.py`) are the only entry points; they write
   files and print logs. The platform needs a service layer; scripts must keep working.
2. **Synchronous, CPU-bound work.** Simulations of 10⁵–10⁶ symbols and training take
   minutes–hours. Serving them inline would block HTTP workers → background jobs required.
3. **Large arrays.** `data/*.npz` are 7–31 MB; a 1M-symbol batch in float64 complex is
   ~16 MB per array. The API must sample/paginate traces, never stream raw batches wholesale.
4. **`weights_only=False` checkpoint loading** (`train.py:193`) — arbitrary pickle execution
   on load. Acceptable for a local single-user lab loading its own checkpoints; the API must
   only ever load paths from the `models/` registry, never user-supplied paths.
5. **No cancellation/pause in training or Monte Carlo loops** (see §5.3) — additive hooks needed.
6. **Global torch thread settings** mutate process state; background jobs must set threads
   explicitly per job.
7. **`ber_vs_snr` records only BER** — SER, per-point confidence, and detector symbol errors
   must be added at the service layer for live runs/consumed honestly for cached results.
8. **Ground-truth leakage risk in visualization:** `NomaBatch` contains true bits/symbols/
   channels/noise. The UI must visually separate *receiver-observable* quantities
   (`y, h_est, σ², z`) from *simulation diagnostics* (true `h`, true noise, transmitted
   symbols) — the API response schema will tag every trace field with its class.
9. **Duplication risk:** plotting logic exists in matplotlib (`evaluation/plotting.py`).
   The web charts are a *new presentation of the same numbers*, not a reimplementation of
   the math. Frontend must never recompute BER/SER/detection locally.
10. **No dependency pinning discipline:** `requirements.txt` uses `>=` floors; FastAPI/
    SQLAlchemy/uvicorn are installed globally here but absent from the repo files. The
    platform adds its own `backend/requirements.txt`; the library requirements stay untouched.
11. **No version control:** the directory is not a git repository (`Is directory a git repo: no`).
    No `.gitignore` entries exist for the planned `platform_data/` database or frontend
    `node_modules/` — the implementation will add them.

## 9. Capability map: master prompt → reality

| Prompt workspace / feature | Engine support today | Platform action |
|---|---|---|
| Overview Dashboard | Results JSONs + checkpoints on disk | Read-only aggregation endpoints; real numbers only |
| Visual Simulation Studio (React Flow) | Config + `simulate()` + detectors | New canvas; node params map 1:1 to `NomaConfig`/sim kwargs; detector nodes toggle real detectors in runs |
| NOMA System Designer | Full two-user parameter set (§3) | Form + live `allocation_report` validation; N>2 users **unsupported — labeled** |
| Signal Visualization | `NomaBatch` arrays + SIC intermediates (after §4 `trace()` addition) | Sampled traces from live `simulate()`; receiver-vs-diagnostic tagging |
| Channel Laboratory | `h1/h2` samples, fading variants | Histograms/trace plots from live runs; spatial diagram labeled *conceptual* (no geometry model exists) |
| SIC Visualization | `SICDetector` math + new `trace()` | Step panels driven by actual slices; correct/incorrect cancellation from ground truth (diagnostic) |
| Deep Learning Studio | `models.py` classes + checkpoints + `zoo.py` | Inspect loaded checkpoints: layers, shapes, params, histories, test metrics; weight/activation stats computed from real tensors |
| Model Training Center | `fit`/`train_*` (sync, no pause) | Background job + per-epoch SSE progress; cancel via additive hook; pause/resume **unsupported — labeled** |
| Performance Analysis | `p4_*.json`, `p4_alpha`, complexity | Plotly charts straight from cached JSON; live-run BER/SER; export PNG/SVG/CSV client-side from served data |
| Experiment Manager | Nothing (files only) | New SQLite store: configs, workflow graphs, job/result refs, seed, status |
| Reports & Export | `REPORT.md` (static), `summary.md` (generated) | Markdown report generated from stored experiment + results; missing measurements stated, never filled |
| Documentation & Learning | Engine docstrings, `REPORT.md` appendices | Contextual explanations keyed to nodes/params, written against the real implementation |

## 10. Recommended target architecture (summary; full proposal in `NEUROWAVE_VISUAL_PLATFORM_ARCHITECTURE.md`)

```
frontend/  React+Vite+TS, Tailwind, @xyflow/react, Plotly (presentational only)
    │  HTTP/JSON + SSE (training/job progress)
backend/   FastAPI service layer (NEW; thin wrappers, no math of its own)
    ├── schemas.py        Pydantic contracts mirroring NomaConfig/sim kwargs
    ├── services/         engine_service (run/trace/inspect), jobs (threads), results, reports
    ├── db.py/models_db.py SQLAlchemy → platform_data/neurowave_lab.db (experiments, jobs, projects)
    └── main.py           routers: scenarios · validate · simulate · sweeps · models · experiments · results · training · reports
neurowave/ UNCHANGED except additive: SICDetector.trace(), fit() on_epoch/should_cancel hooks,
           ber_vs_snr() should_cancel hook  (+ tests proving detect()/training behavior identical)
data/ models/ results/ figures/   existing assets, read (models/ also written by training jobs)
```

Non-negotiable invariants carried into implementation:
1. The frontend never computes detection/BER/SER; every number comes from `neurowave`.
2. Interactive runs are size-capped and seeded; large sweeps/training run as background jobs.
3. Every result view shows its provenance (live run vs cached study, config snapshot,
   `n_symbols`, error counts, Wilson interval where counts exist).
4. Unsupported prompt items (N>2 users, training pause/resume, GPU metrics on this host,
   geometric propagation) are surfaced in the UI as unavailable — never simulated decoratively.

## 11. Verification performed for this audit

- Read every source file in `neurowave/`, `scripts/`, `tests/` (line counts in §2 inventory).
- `python -m pytest -q` → **65 passed** (124 s).
- Inspected checkpoint sidecars (`models/main/axisnet.json`, `deepsic.json`, `mlp_nocsi.json`),
  result payloads (`p4_ber_main.json`, `p4_alpha.json`, `p4_complexity.json`,
  `part2_error_propagation.json`), and dataset schema (`data/main_n500000_*.npz` keys/shapes).
- Environment: Python 3.11.9, Node 22.14.0 / npm 11.16.0, torch 2.14.0+cpu (no CUDA),
  fastapi 0.128.8 / uvicorn 0.47.0 / SQLAlchemy 2.0.49 present globally (to be pinned in
  `backend/requirements.txt`).
