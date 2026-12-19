# NeuroWave — a deep-learning detector for two-user downlink NOMA

NeuroWave simulates a two-user power-domain NOMA downlink, where User 1 (weak) uses
64-QAM and User 2 (strong) uses 256-QAM over flat Rayleigh fading with AWGN. It
compares the conventional **successive interference cancellation (SIC)** receiver with
**deep-learning detectors**, measuring bit error rate (BER) against SNR. The full
write-up, with every figure and table, is in **[REPORT.md](REPORT.md)**. A slide-by-slide
presentation outline is in [docs/presentation_outline.md](docs/presentation_outline.md),
and every generated table is in [results/summary.md](results/summary.md).

## Headline results

| BER at 60 dB (User 1 / User 2) | alpha1* = 0.9844 (headline) | alpha1 = 0.8 (spec example) |
|---|---|---|
| SIC (baseline) | 1.26e-4 / 1.48e-3 | 0.281 / 0.328 (error floor) |
| Bitwise MAP (optimal bound) | 1.26e-4 / 1.48e-3 | 0.088 / 0.119 |
| **NeuroWave AxisNet (proposed)** | **1.27e-4 / 1.49e-3** | **0.088 / 0.120** |
| DeepSIC (spec Option B) | 9.3e-4 / 1.9e-3 | 0.294 / 0.292 |
| DNN-MLP 2x64 (spec Option A) | 3.3e-3 / 0.46 | 0.270 / 0.441 |

- AxisNet reaches the bit-wise MAP bound, to within 0.1 dB at every simulated SNR, in every scenario.
- With a properly designed power split, SIC is already optimal and AxisNet matches it.
- With the spec's alpha1 = 0.8, SIC has an error floor; AxisNet removes it and cuts BER
  2.7-3.2x at 60 dB.
- The specification's 2x64 MLP cannot learn the 256-QAM user.
- Without channel knowledge (CSI), a single-symbol detector over fading is at chance.

![BER comparison](figures/p4_ber_spec.png)

## Project structure (one package per project part)

| Part | Owner area | Code | Script | Main outputs |
|---|---|---|---|---|
| 1. Wireless system simulation | Gray 64/256-QAM, power allocation and superposition, Rayleigh and AWGN, SNR | [`neurowave/system/`](neurowave/system) | [`scripts/part1_system_checks.py`](scripts/part1_system_checks.py) | `figures/p1_*.png`, `results/part1_checks.json` |
| 2. Classical detection: SIC | SIC receiver, joint ML and bit-wise MAP references, exact BER theory | [`neurowave/detection/`](neurowave/detection) | [`scripts/part2_sic_baseline.py`](scripts/part2_sic_baseline.py) | `figures/p2_*.png`, `results/part2_*.json` |
| 3. Deep-learning detector | datasets, network architectures, training, test-set evaluation | [`neurowave/dl/`](neurowave/dl) | [`scripts/part3_train_dl.py`](scripts/part3_train_dl.py) | `models/<scenario>/*.pt` (+ `.json` with history and test metrics) |
| 4. Evaluation and analysis | Monte Carlo BER engine, comparisons, power sweep, robustness, complexity | [`neurowave/evaluation/`](neurowave/evaluation) | [`scripts/part4_evaluate.py`](scripts/part4_evaluate.py) | `figures/p4_*.png`, `results/p4_*.json`, `results/summary.md` |

Shared experiment settings are in [`neurowave/scenarios.py`](neurowave/scenarios.py). The tests in
[`tests/`](tests) cover every specification checkpoint.

```
neurowave/
  system/      modulation.py  channel.py  noma.py  power_allocation.py
  detection/   classical.py (SIC, Joint ML, Bitwise MAP)  theory.py (exact BER)
  dl/          data.py  models.py (MLP, AxisNet, DeepSIC)  train.py  zoo.py
  evaluation/  montecarlo.py  plotting.py  complexity.py
scripts/       part1_... part2_... part3_... part4_...  run_all.py
tests/         test_modulation.py  test_channel_noma.py  test_detection.py  test_dl.py
```

## Quick start

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest -q
```

```powershell
python scripts/run_all.py --quick
```

`--quick` runs the whole pipeline on tiny sample sizes as a smoke test. It writes only to
`results/quick`, `figures/quick` and `models/quick`, so the real results are never
touched. Reproduce the real results stage by stage:

```powershell
python scripts/part1_system_checks.py
```

```powershell
python scripts/part2_sic_baseline.py
```

```powershell
python scripts/run_all.py --stage train
```

```powershell
python scripts/part4_evaluate.py
```

Train a single detector with
`python scripts/part3_train_dl.py --scenario main --model axisnet`. The models are
`mlp_spec`, `mlp_large`, `axisnet`, `axisnet_nofourier`, `deepsic` and `mlp_nocsi`. The scenarios
are `main`, `spec`, `qpsk`, `a090` and `a095`. Every run is seeded. On a 2-core laptop
CPU the training queue takes roughly 3 hours and the evaluation roughly 1 hour.

## Visual Laboratory (interactive platform)

A web laboratory wraps the engine without changing it: a node-based **Simulation Studio**, NOMA Designer,
signal/channel/SIC visualizations from live seeded runs, DL model inspection and training, cached-measurement
performance charts, experiment management (SQLite), Markdown reports, and contextual learning content.
Every number is produced by `neurowave/` (backend) or served verbatim from the cached studies; the frontend
never recomputes detection/BER/SER.

```powershell
# 1) backend (FastAPI, port 8000 by default)
pip install -r backend/requirements.txt
python backend/run.py

# 2) frontend (Vite dev server on port 5173; proxies /api to the backend)
cd frontend
npm install
npm run dev
```

Then open <http://127.0.0.1:5173>. If port 8000 is already taken on your machine, run the backend with
`$env:NEUROWAVE_API_PORT=8011` and start the frontend with `$env:VITE_API_TARGET="http://127.0.0.1:8011"`.

Workspaces: Overview · Simulation Studio (React Flow canvas, default two-user NOMA graph) · NOMA Designer ·
Signal Visualization · Channel Laboratory · SIC Visualization · Deep Learning Studio · Training Center ·
Performance Analysis · Experiment Manager · Reports & Export · Documentation & Learning.
API docs (OpenAPI) are served at <http://127.0.0.1:8000/docs>. Experiments persist in
`platform_data/neurowave_lab.db`; run payloads land in `platform_data/runs/`.

Tests for the platform:

```powershell
python -m pytest tests tests_api -q   # engine (73) + API integration (11)
cd frontend; npm test                 # workflow-graph unit tests (7)
```

Design/audit documents: [diagnostic/NEUROWAVE_VISUAL_PLATFORM_AUDIT.md](diagnostic/NEUROWAVE_VISUAL_PLATFORM_AUDIT.md),
[diagnostic/NEUROWAVE_VISUAL_PLATFORM_ARCHITECTURE.md](diagnostic/NEUROWAVE_VISUAL_PLATFORM_ARCHITECTURE.md),
[diagnostic/IMPLEMENTATION_REPORT.md](diagnostic/IMPLEMENTATION_REPORT.md). Screenshots: [`docs/screenshots/`](docs/screenshots/).

Known v1 limits (shown honestly in the UI): exactly two users and square QAM orders {4,16,64,256} (engine);
training pause/resume unsupported (cancel between epochs works); no GPU metrics on CPU-only hosts; Markdown
reports only (no PDF); channel geometry diagram is conceptual (no propagation model exists).

## Scenarios

| Key | System | Why |
|---|---|---|
| `main` | 64-QAM + 256-QAM, α1 = 0.9844 | Max-min-distance allocation: the superposition is a uniform 16384-QAM grid and SIC is error-free without noise |
| `spec` | 64-QAM + 256-QAM, α1 = 0.8 | The specification's example. The 256-QAM cloud overlaps the 64-QAM decision regions, so SIC has an error floor |
| `qpsk` | QPSK + QPSK, α1 = 0.8 | The specification's convergence checkpoint |
| `a090`, `a095` | 64-QAM + 256-QAM, α1 = 0.90 / 0.95 | Extra points for the power-allocation sweep |

## Detectors

| Name | Kind | Description |
|---|---|---|
| SIC | conventional | Hard SIC: decode s1 from y/(h·√α1), cancel it, decode s2 from the residual/(h·√α2) |
| Joint ML | reference | Nearest of the 16384 superimposed points |
| Bitwise MAP | reference | Exact bit posteriors, the minimum-BER symbol-by-symbol detector |
| DNN-MLP 2x64 (spec) | DL, Option A | Specification architecture: Dense(64)-Dense(64)-14 sigmoid outputs |
| DNN-MLP 3x256 | DL, Option A | Larger plain MLP (capacity ablation) |
| **NeuroWave AxisNet** | DL, Option A | Proposed detector: one network shared by the I and Q rails, learnable Fourier features, SNR-conditioned residual blocks |
| AxisNet w/o Fourier | DL, Option A | Ablation without the Fourier features |
| DeepSIC (Option B) | DL, Option B | 64-class network, then cancellation, then 256-class network |
| DNN no-CSI | DL ablation | Sees only (Re y, Im y), the literal reading of the specification |

## Deviations from the specification

1. **Power split.** The example α1 = 0.8 cannot work with 64/256-QAM. SIC needs
   α1/α2 > 225·63/255, i.e. α1 > 0.9823. Below that limit the 256-QAM cloud crosses the
   64-QAM decision thresholds and SIC fails even without noise. The α1 = 0.8 case is still
   simulated and analysed (scenario `spec`), but the headline design uses
   α1* = 0.9844.
2. **SIC slicer scaling.** The pseudocode `Decoder64_QAM(y2/h2)` omits the factor √α1.
   The implementation slices `(y2/h2)/√α1`, and `(residual/h2)/√α2` for User 2.
3. **Channel knowledge for the network.** With independent Rayleigh fading per symbol, one
   received sample without h carries no usable information: the random phase makes the
   sign bits exactly 50/50. This is shown both by a test and by the `mlp_nocsi`
   ablation. The networks therefore receive the same receiver CSI that SIC uses, in the
   form z = y/h and the effective SNR |h|²/σ². "Implicit" channel estimation as in the
   cited works needs pilots within block-fading frames.

## Reproducibility

- Seeds: training data uses seed 0 (datasets cached in `data/`); Monte Carlo evaluation
  uses fixed seeds per SNR point.
- Common random numbers: every detector sees the same symbols, channels and noise.
- Tests compare Monte Carlo BER with exact semi-analytic theory (within 4 standard
  errors) and check every checkpoint in the specification.
