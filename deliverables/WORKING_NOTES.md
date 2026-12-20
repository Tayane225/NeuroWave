# NeuroWave — working notes (verified facts, decisions)

## Source of truth
- Local project: C:\NeuroWave (git branch main, HEAD ad35da243b2e1782c6099f2dd45d422a19d2a52b, remote https://github.com/Tayane225/NeuroWave.git)
- Public repo confirmed reachable: https://github.com/Tayane225/NeuroWave (README matches local README; created 2026-12-19, 3 commits, default branch main)
- Two untracked local docs: docs/EXPLICATION_SIMPLE_FR.md, docs/SIMPLE_EXPLANATION_EN.md

## Task requirements
- English report in Word (.docx) AND PDF, 22–25 pages, course "AII452 - AI APPLICATION"
- Page 1: GitHub link https://github.com/Tayane225/NeuroWave + authors:
  Christian Malonga — 20226324; Bi Doué Modeste TIAN — 20215127; Nazifi Gambo Mustapha — 20235851; Elamin — 20232462
- PowerPoint: 10 slides, English, outstanding; alternate light/dark, warm/cool, high-quality authentic app images
- Deliverable dir on device: C:\NeuroWave\deliverables ; deck project dir: C:\NeuroWave\manus-slides\neurowave-aii452-ai-application-mxvdbs75-74866d18

## System model
x = sqrt(a1 P) s1 + sqrt(a2 P) s2, a1+a2 = 1, E|s_i|^2 = 1; y_i = h_i x + n_i, h_i ~ CN(0,var_hi), n_i ~ CN(0,sigma^2)
SNR_dB = 10log10(P/sigma^2) (complex-symbol SNR = Es/N0), sigma^2 = P 10^(-SNR/10)
U1 = weak, 64-QAM; U2 = strong, 256-QAM; flat Rayleigh (default), Rician (K), AWGN; CSI perfect or LS (n_pilots)
Gray-coded square QAM (4,16,64,256), I/Q rails carry disjoint bits, E|s|^2=1

## Power-allocation geometry (64/256-QAM)
- SIC separability: a1/a2 > (L2-1)^2 (M1-1)/(M2-1)  => a1 > 0.98233
- Uniform 16384-QAM grid at a1* = 0.98444 (max-min distance)
- a1 = 0.8 (spec example) violates separability => SIC error floor even without noise

## Detectors implemented
SIC (hard, sqrt(alpha) scaling fix), Joint ML (16384 points), Bitwise MAP (exact posteriors, BER bound),
DNN-MLP 2x64 (5,326 params), DNN-MLP 3x256 (136,206), DeepSIC (157,888; 64-way -> cancel -> 256-way),
AxisNet (58,551 params, 114,432 MACs, 96 exp/sin), AxisNet w/o Fourier (52,359), DNN no-CSI (35,214)

## Results — main scenario a1*=0.9844, BER at 60 dB (U1/U2)
SIC 1.26e-4 / 1.48e-3; Joint ML 1.26e-4 / 1.48e-3; Bitwise MAP 1.26e-4 / 1.48e-3; AxisNet 1.27e-4 / 1.49e-3;
DeepSIC 9.32e-4 / 1.88e-3; MLP 3x256 6.43e-4 / 0.212; MLP 2x64 3.34e-3 / 0.459; no-CSI 0.432 / 0.500

## Results — spec scenario a1=0.8, BER at 60 dB (U1/U2)
SIC 0.281 / 0.328; Joint ML 0.0904 / 0.121; Bitwise MAP 0.0878 / 0.119; AxisNet 0.0882 / 0.120;
DeepSIC 0.294 / 0.292; MLP 2x64 0.270 / 0.441
=> AxisNet vs SIC improvement 3.19x (U1) and 2.73x (U2) at 60 dB

## Other measured facts
- QPSK scenario (a1=0.8): all detectors ~identical (e.g. 36 dB: SIC 3.51e-4/8.33e-4; AxisNet 3.52e-4/8.31e-4)
- SNR to reach BER 1e-3 (main): SIC 50.7/– ; AxisNet 50.8/– ; DeepSIC 52.3/– ; MLP 2x64 not reached
- Robustness: AxisNet trained 0–60 dB generalizes to Rician K=10 dB and single-pilot LS CSI;
  trained only 20–30 dB degrades at 60 dB (2.26e-2 vs 1.29e-4)
- Complexity latency (i5-7200U, 1 thread, 200k symbols): SIC 0.915 us/sym; Joint ML 0.736; MAP 21.541;
  AxisNet 31.277; DeepSIC 22.045; MLP 2x64 1.002; MLP 3x256 8.864; AxisNet-noFourier 24.512
- Monte Carlo: common random numbers; 100k–600k symbols/point; >=300 errors; Wilson 95% intervals; exact semi-analytic theory validation within 4 sigma
- Held-out test: 10% split; e.g. main AxisNet test BER 8.64e-2 / 0.2567 vs MAP 8.62e-2 / 0.2562
- 5 scenarios (main, spec, qpsk, a090, a095), 15 checkpoints; datasets 1e6 symbols (data/*.npz)

## Platform architecture
Engine neurowave/ (system, detection, dl, evaluation) -> FastAPI backend (validation, bounded runs <=200k symbols,
sampled traces <=2000, background sweeps/training with SSE + between-epoch cancel, model registry, SQLite
platform_data/neurowave_lab.db, Markdown reports) -> React 19 + TS + Vite + React Flow + Plotly frontend
(11 workspaces: Overview, Simulation Studio, NOMA Designer, Signal Visualization, Channel Laboratory,
SIC Visualization, Deep Learning Studio, Training Center, Performance Analysis, Experiment Manager,
Reports & Export, Documentation & Learning). Frontend never recomputes BER.

## Verification done here
- Frontend vitest: 7/7 passed (verified in this session)
- Python: NOT available on the device (py launcher reports no installed Pythons) => engine 73 + API 11 tests
  reported by the repository were NOT re-run here; state this honestly.

## Environment constraints discovered
- Device has NO outbound network (npm registry and manuscdn unreachable); Edge headless crashes on GPU
- Slides image generation fails ("fetch failed") => use authentic local figures/screenshots only
- No Python, no LibreOffice, no pandoc, no officecli; Word COM unavailable (session mismatch)
- Plan: build deck on device (Slides local); build DOCX+PDF in Manus Sandbox (has Python/network),
  fetching the same figures from the public GitHub raw URLs.
