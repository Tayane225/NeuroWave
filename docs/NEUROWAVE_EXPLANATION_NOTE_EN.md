# Detailed explanation note — NeuroWave: the code and the user interface

## 1. What NeuroWave is

NeuroWave is an **interactive laboratory platform** for wireless communications, built around an
existing, scientifically validated Python simulation engine. It simulates a two-user power-domain
downlink NOMA (*Non-Orthogonal Multiple Access*) system: User 1 (weak) transmits 64-QAM, User 2
(strong) transmits 256-QAM. Both share the same frequency; the transmitted signal is their superposition:

**x = √(α₁P)·s₁ + √(α₂P)·s₂,  α₁ + α₂ = 1**

where s₁ and s₂ are unit-average-energy QAM symbols (E|s|² = 1). Each receiver sees
**yₖ = hₖ·x + nₖ** through its own fading channel hₖ (Rayleigh by default) plus complex Gaussian
noise nₖ. The project compares the classical **SIC** (*Successive Interference Cancellation*) receiver
against trained **neural detectors**, measuring bit error rate (BER) versus SNR. The experimentally
verified headline: with the right power split, SIC is already optimal and the best network (AxisNet)
reaches the theoretical optimum (bit-wise MAP); with α₁ = 0.8 (the original specification's example),
SIC exhibits an **error floor** that AxisNet removes.

The interface obeys a strict principle: **every visualization is fed by the real engine**
(`neurowave/`). No decorative charts, no fabricated values: the frontend only displays data returned
by the FastAPI backend or read from the measured studies cached under `results/`.

## 2. Code architecture

### 2.1 The engine (`neurowave/` — mathematics unchanged)

- **`system/modulation.py`** — square QAM (orders 4, 16, 64, 256 only), binary-reflected Gray coding
  per axis, exact normalization E|s|² = 1. Bits are MSB-first [I|Q]; I and Q carry disjoint bits, so
  detection separates per rail.
- **`system/channel.py`** — one SNR convention everywhere: SNR = 10·log₁₀(P/σ²), hence
  σ² = P·10^(−SNR/10) and n ~ CN(0, σ²) (σ²/2 per dimension). This is **complex-symbol SNR**
  (= E_s/N₀), not E_b/N₀. Rayleigh fading (`h ~ CN(0, var_h)`), Rician (K-factor), AWGN-only mode
  (constant h), perfect CSI or pilot-based least-squares estimates.
- **`system/noma.py`** — `NomaConfig` (m1, m2, α₁, P, var_h1, var_h2) and `NomaDownlink.simulate()`,
  which generates bits, symbols, superposition, channels, noise and estimated CSI from one seeded draw (reproducible).
- **`system/power_allocation.py`** — superposition geometry. For 64/256-QAM, noiseless SIC is
  error-free only when **α₁ > 0.9823** (the 256-QAM "clouds" must stay inside the 64-QAM decision
  cells). At **α₁\* = 0.9844** the superimposed constellation is a uniform 16384-QAM grid
  (max-min distance).
- **`detection/classical.py`** — three classical detectors: **SIC** (decode s₁, reconstruct, subtract,
  decode s₂ — with the √α scaling the specification's pseudocode omitted), **Joint ML** (nearest of
  the 16384 superimposed points) and **Bitwise MAP** (exact per-bit posteriors: the BER-optimal bound
  that any BCE-trained network approximates). The added `trace()` method exposes SIC intermediates
  (z, ŝ₁, residual, ŝ₂) with exactly the same arithmetic.
- **`detection/theory.py`** — exact semi-analytic BER (Gaussian-CDF interval probabilities averaged
  over fading), against which the Monte-Carlo tests validate within 4σ.
- **`dl/`** — data (SNR uniform in dB, randomly chosen receiver, inputs `[Re z, Im z, SNR_eff]` with
  z = y/ĥ), models: the specification's MLP (2×64), 3×256 MLP, **AxisNet** (I/Q-shared sub-network,
  learnable Fourier features, SNR-FiLM residual blocks), **DeepSIC** (64-way classifier → cancellation
  → 256-way classifier), and the no-CSI ablation (capped at chance 0.5: without known phase, one symbol
  carries no sign-bit information). Training: Adam + cosine decay + early stopping.
- **`evaluation/``** — common-random-numbers Monte-Carlo engine (every detector sees identical symbols,
  channels and noise), Wilson intervals, complexity (parameters, MACs, measured latency).

### 2.2 The platform (new code around the engine)

- **`backend/`** (FastAPI) — a thin service layer: physical validation (power-geometry reports),
  bounded seeded interactive runs returning sampled traces **tagged by provenance**
  (receiver-observable / simulator diagnostic / derived), background BER sweeps and training jobs
  (SSE + between-epoch cancellation), a model registry inspecting **actually loaded** checkpoints,
  SQLite persistence (experiments: configuration snapshots + Studio graph + seed + status),
  Markdown reports generated from measured data, and backend-served learning content.
- **`frontend/`** (React + TypeScript + Tailwind, React Flow, Plotly) — presentation only: it never
  recomputes a detection or a BER. Shared state (one `SimulationConfig`) is edited by both the canvas
  and the Designer; enabled detector nodes determine the next run's detectors.

## 3. What you observe in the interface — guided tour

**Overview.** Status cards (backend, engine version, checkpoint count — 15 — scenario count), the
cached measured BER table at 60 dB (`main`: SIC ≈ MAP ≈ AxisNet ≈ 1.3e-4 / 1.5e-3), the last live
run summary if any, and the platform's explicit limits.

**Simulation Studio (the central screen).** The system block diagram as a manipulable node graph:
sources → modulators → power allocation → superposition → transmitter → channels → receivers →
(direct detection | SIC in 4 sub-steps: decode ŝ₁, reconstruct, cancel, decode ŝ₂) → BER calculator →
analyzer. Drag, connect, zoom/pan; click a node to edit its parameters (the side panel writes into
the same configuration the backend validates); enable/disable SIC or the DL detector; pick a checkpoint;
reset the NOMA preset; export the diagram as PNG; save the experiment. Validation is twofold —
structural (complete connected chain) and physical ("SIC-separable" vs "error floor" badge, guard
margin, uniform-grid α\*), recomputed by the engine on every change.

**NOMA Designer.** The full physical parameter form: per-user orders, average channel strengths
E|h₁|²/E|h₂|² (with the key reminder: *average* strength does not order *instantaneous* gains),
the α₁ slider with derived α₂, live separability threshold and α\*, fading model, frame length,
CSI mode and pilot count, contextual equations. An explicit notice states the limits: exactly two
users, square QAM only.

**Signal Visualization.** After a run (SNR/symbols/seed in the Studio run bar), eight constellation
views: s₁, s₂, superimposed x, raw y₂, equalized z₂, ŝ₁, SIC residual, ŝ₂ — ideal grid points plus
real samples. The sample player (play/pause/step/speed/timeline) synchronizes constellation and
inspector table: bits, symbols, ĥ (observable), true h and true noise (badged "diagnostic" — a real
receiver never sees them), correctness verdicts. Below, the measured per-detector BER/SER table with
error counts and Wilson intervals (points under 30 errors flagged low-confidence).

**Channel Laboratory.** Conceptual BS→U1/U2 diagram (labelled not-to-scale; no geometric model exists
in the engine), real amplitude/phase histograms from the run, gain over time, observable effective
SNR, labelled derived stage-1 SINR, and an "AWGN-only comparison" button that genuinely re-runs the
same configuration without fading.

**SIC Visualization.** The 7 mathematical steps driven by real `trace()` data: receive → equalize →
decode ŝ₁ (red × marks true s₁, diagnostic) → reconstruct → cancel → decode ŝ₂ → errors. Correct vs
incorrect cancellation counters on the run, plus the cached error-propagation study (share of User-2
errors caused by a wrong ŝ₁, genie-aided comparison). This is where you see why only the strong
receiver performs SIC.

**Deep Learning Studio.** The registry of 15 trained checkpoints; per checkpoint: architecture read
from the loaded model (modules, tensor shapes, parameter counts — AxisNet: 58,551), measured weight
statistics, MACs, training configuration, recorded histories (loss/validation BER, or DeepSIC's two
stages), held-out test metrics, and a compatibility verdict against the current Designer configuration.
"Evaluate on current config" runs the network immediately.

**Training Center.** The job form (scenario, zoo variant, epochs, lr, batch, samples, seed, quick
smoke mode), background execution with live loss charts over SSE, job log, cancellation between
epochs (best weights checkpointed). Pause/resume buttons are shown disabled with the engine reason —
never faked.

**Performance Analysis.** The cached measured studies: BER vs SNR per scenario (log scale, exact
theory dashed, error-count confidence flags), the power-allocation sweep (exact SIC/ML curves +
Monte-Carlo MAP/AxisNet markers + SIC-optimal α table), complexity, error propagation; plus a Live
tab with single-run BER/SER and runnable/loaded BER sweeps. PNG/SVG export via the Plotly toolbar, CSV export.

**Experiment Manager.** Immutable snapshots (configuration + graph + seed + version), load-into-Studio,
single-run execution, duplicate/archive/delete, and two-experiment field-by-field comparison.
**Reports & Export** generates the Markdown report from the snapshot and its measured results
(sections without measurements say so explicitly). **Documentation & Learning** serves 12 topics at
three levels (beginner/intermediate/advanced), written against the actual code.

## 4. Recommended 5-minute walkthrough

1. **Studio → `main` preset → Run** (30 dB, 20,000 symbols, SIC) → **Signal**: observe the clean
   equalized z₂ grid, then the SIC-residual tab. **SIC**: step through all 7 stages on one sample.
2. **Designer → α₁ = 0.8**: the badge turns red ("error floor", threshold 0.9823) → **Run**: BER stays
   ≈ 0.28/0.33 even at 40 dB. Enable the DL node (AxisNet) and re-run: BER drops to ≈ 0.09/0.12.
3. **Performance → BER vs SNR (`main`)**: SIC, MAP and AxisNet lie on top of each other; switch to
   `spec` to see the SIC floor while AxisNet stays on the MAP curve.
4. **DL Studio → main AxisNet**: check the 58,551 parameters and validation curve; compare with
   `mlp_spec` (User 2 stuck ≈ 0.46) and `mlp_nocsi` (≈ chance) to understand the architecture choices.

## 5. Stated limits (shown in the interface)

Two users and square QAM only; hard SIC (no soft cancellation); perfect or LS CSI; no geometric
propagation model; training pause unsupported; no GPU metrics on CPU hosts; Markdown reports only
(no PDF in v1); SER computed for live runs but not back-filled for cached studies (BER only was stored).

## 6. Running the platform

```powershell
# Terminal 1 (backend; port 8000 by default — NEUROWAVE_API_PORT to change)
pip install -r backend/requirements.txt
python backend/run.py
# Terminal 2 (frontend)
cd frontend; npm install; npm run dev   # http://127.0.0.1:5173
```

Tests: `python -m pytest tests tests_api -q` (73 + 11) and `npm test` in `frontend/` (7).
Audit, architecture and implementation-report documents: `diagnostic/`. Screenshots: `docs/screenshots/`.
