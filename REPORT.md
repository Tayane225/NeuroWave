# NeuroWave: A Deep-Learning Detector for a Two-User Downlink NOMA System

*AII452 course project report. All numbers in this report are produced by the code in
this repository and can be regenerated with `python scripts/run_all.py`.*

## Executive summary

We simulate a two-user power-domain NOMA downlink. User 1 (weak) uses 64-QAM and User 2
(strong) uses 256-QAM, both over Rayleigh fading with AWGN. We compare the conventional
SIC receiver with deep-learning detectors on bit error rate. Every Monte Carlo result is
checked against exact semi-analytic theory, and every checkpoint of the specification is
an automated test (65 tests).

1. **The specification's example power split does not work with 64/256-QAM.** At
   α1 = 0.8 the 256-QAM signal spills across the 64-QAM decision regions, so SIC fails
   even without noise (BER floor 0.28 / 0.33). SIC needs α1 > 0.9823. The headline
   design uses **α1\* = 0.9844**, which makes the superposition a uniform 16384-QAM grid
   (maximum minimum distance) and the min-max-fair SIC optimum at 40–60 dB.
2. **The proposed detector, NeuroWave AxisNet, reaches the theoretical optimum.**
   AxisNet is a 59 k-parameter network with one sub-network shared by the I and Q rails,
   learnable Fourier features and SNR conditioning. It matches the bit-wise MAP detector
   (the lowest BER any symbol-by-symbol detector can achieve) to within 0.1 dB at every
   simulated SNR, and to within 0.3 % BER on the held-out test sets of both 64/256-QAM
   scenarios.
3. **Deep learning beats SIC exactly when SIC is mismatched.**
   - **With α1\*:** SIC is already identical to joint ML, so AxisNet matches it, e.g.
     User 1 BER 1.27·10⁻⁴ vs 1.26·10⁻⁴ at 60 dB.
   - **With α1 = 0.8:** AxisNet removes SIC's error floor. At 60 dB it cuts BER by 3.2×
     for User 1 (0.281 → 0.088) and 2.7× for User 2 (0.328 → 0.120), and the gap keeps
     growing with SNR. This is entirely SIC's error-propagation loss.
4. **The architecture suggested in the specification is not enough.**
   - The plain 2×64 MLP never learns the 256-QAM user (BER ≈ 0.46). A 3×256 MLP with
     25× more parameters still stalls at 0.21.
   - DeepSIC (Option B) inherits SIC's hard cancellation and its limitations.
   - A network without channel knowledge is at chance (BER ≈ 0.5), as theory predicts.
5. **Robustness.**
   - Training data must cover the whole SNR range: a model trained on 20–30 dB is 180×
     worse at 60 dB.
   - AxisNet is unaffected by a change of channel model (trained on Rayleigh, tested
     on Rician fading with K = 10 dB).
   - It is equally unaffected by least-squares channel-estimation errors. Every detector
     loses the same 3 dB there, and retraining on estimated channels brings no gain.
6. **Power allocation is the largest lever.** Choosing α1 correctly changes BER by 1–2
   orders of magnitude, while the detector changes it by at most about 3×. On a CPU,
   AxisNet costs about 31 µs per symbol against about 1 µs for SIC.

| BER at 60 dB (User 1 / User 2) | α1\* = 0.9844 (headline) | α1 = 0.8 (spec example) |
|---|---|---|
| SIC (baseline) | 1.26e-4 / 1.48e-3 | 0.281 / 0.328 (floor) |
| Bit-wise MAP (optimal bound) | 1.26e-4 / 1.48e-3 | 0.088 / 0.119 |
| **NeuroWave AxisNet** | **1.27e-4 / 1.49e-3** | **0.088 / 0.120** |
| DeepSIC (spec Option B) | 9.3e-4 / 1.9e-3 | 0.294 / 0.292 |
| DNN-MLP 2x64 (spec Option A) | 3.3e-3 / 0.46 | 0.270 / 0.441 |

---

## Contents

1. [Part 1: Downlink NOMA system simulation](#part-1-downlink-noma-system-simulation)
2. [Part 2: Conventional detection (SIC baseline)](#part-2-conventional-detection-sic-baseline)
3. [Part 3: Deep-learning detector](#part-3-deep-learning-detector)
4. [Part 4: Performance evaluation and analysis](#part-4-performance-evaluation-and-analysis)
5. [Improvements, extensions and limitations](#5-improvements-extensions-and-limitations)
6. [Conclusions](#6-conclusions)
7. [Reproducibility and team organisation](#7-reproducibility-and-team-organisation)
8. [Appendix: derivations](#appendix-derivations)

---

## Part 1: Downlink NOMA system simulation

### 1.1 Signal model

The base station superimposes the two users' symbols with power fractions
$\alpha_1+\alpha_2=1$ and total power $P=1$:

$$x=\sqrt{\alpha_1P}\,s_1+\sqrt{\alpha_2P}\,s_2,\qquad y_i=h_i\,x+n_i,\quad h_i\sim\mathcal{CN}(0,1),\ n_i\sim\mathcal{CN}(0,\sigma^2).$$

User 1 (weak, far) uses 64-QAM and receives the larger power share. User 2 (strong,
near) uses 256-QAM. The noise variance follows the specified SNR definition
$\mathrm{SNR}=10\log_{10}(P/\sigma^2)$, i.e. $\sigma^2=10^{-\mathrm{SNR}/10}$. Because
$E|h_i|^2=1$, this is also the mean received SNR. By default the channel is drawn
independently for every symbol. Block fading (`frame_len > 1`), Rician fading and
least-squares channel estimates are also available.

**Modulation** ([`neurowave/system/modulation.py`](neurowave/system/modulation.py)). Square
$M$-QAM is the product of two $\sqrt M$-PAMs with odd-integer levels, scaled by
$1/\sqrt{2(M-1)/3}$: $1/\sqrt{42}$ for 64-QAM and $1/\sqrt{170}$ for 256-QAM, so
$E|s|^2=1$. The first $\tfrac12\log_2M$ bits select the in-phase level through a
binary-reflected Gray code and the remaining bits select the quadrature level. Every
horizontally or vertically adjacent pair of points therefore differs in exactly one bit.

### 1.2 Checkpoints

| Check | Result |
|---|---|
| $E\lvert s\rvert^2$ over the constellation (QPSK, 16, 64, 256-QAM) | 1.000000 exactly; empirical 1.0000 / 1.0003 / 0.9998 / 0.9993 (10⁶ symbols) |
| Gray property | every one of the 4 / 24 / 112 / 480 neighbouring pairs differs in exactly 1 bit |
| Modulate → demodulate round trip | 0 bit errors for all orders |
| $E\lvert x\rvert^2=\alpha_1+\alpha_2$ | 1.000000 exactly for every scenario; empirical 1.0001 (α1 = 0.9844), 0.9984 (α1 = 0.8) |
| Per-user powers | measured 0.9846 / 0.0156 for α1 = 0.9844, and 0.7988 / 0.2001 for α1 = 0.8 |
| Noise variance vs SNR | measured σ² = 0.9986, 0.009997, 9.994·10⁻⁵ at 0 / 20 / 40 dB; measured received SNR 0.00 / 19.99 / 40.00 dB |
| Rayleigh statistics | $E\lvert h\rvert^2$ = 0.999; $P(\lvert h\rvert^2<0.1)$ = 0.0955 (theory 0.0952) |

The unit tests ([`tests/test_modulation.py`](tests/test_modulation.py),
[`tests/test_channel_noma.py`](tests/test_channel_noma.py)) check all of these
automatically.

![constellations](figures/p1_constellations.png)

### 1.3 The power split must respect the geometry of the superposition

The specification suggests α1 = 0.8 / α2 = 0.2, a value taken from QPSK examples.
With 64-QAM and 256-QAM this split does not give a working SIC receiver. On each rail
(I or Q) the superimposed signal takes the values

$$u(a,b)=\sqrt{\alpha_1}\,\tfrac{2a-7}{\sqrt{42}}+\sqrt{\alpha_2}\,\tfrac{2b-15}{\sqrt{170}},\qquad a\in\{0..7\},\ b\in\{0..15\},$$

so each 64-QAM point carries a cloud of 16 × 16 User-2 points of half-width
$15\sqrt{\alpha_2/170}$. The first SIC stage slices with the 64-QAM thresholds, which lie
$\sqrt{\alpha_1/42}$ from each User-1 level. Two conditions follow (derived in the
appendix):

* **SIC separability**: the cloud stays inside its own decision cell iff
  $\alpha_1/\alpha_2 > 15^2\cdot 42/170 = 55.6$, i.e. **α1 > 0.98233**. Below this, SIC
  makes errors even with no noise.
* **Uniform grid (max-min distance)**: with $\sqrt{\alpha_1/42}=16\sqrt{\alpha_2/170}$,
  i.e. **α1* = 0.98444**, the gap between neighbouring clouds equals the spacing
  inside a cloud. The superposition is then a uniform 16384-QAM grid with
  $d_{\min}=\sqrt{6/16383}=0.0191$, the largest achievable minimum distance (verified
  by a test against a sweep of α1).

| α1 | SIC guard margin | min distance of x | Consequence |
|---|---|---|---|
| 0.8 (spec example) | −0.376 (clouds overlap) | 0.0016 | SIC error floor; near-coincident superimposed points |
| 0.98233 | 0 | – | separability limit |
| **0.98444 (used)** | +0.0096 | **0.0191** | SIC error-free without noise; uniform grid |

![geometry](figures/p1_power_geometry.png)
![zoom](figures/p1_superposition_zoom.png)

The minimum distance oscillates with α1 (blue curve), because individual
superimposed points collide whenever $\sqrt{\alpha_1/42}\,(a-a')=\sqrt{\alpha_2/170}\,(b'-b)$
for some integers. **All results are reported for both splits.** α1* = 0.9844 (scenario
`main`) is the headline design. The specification's α1 = 0.8 (scenario `spec`) is the
case where SIC is structurally mismatched. The cost of the correct split is that User 2
receives only α2 = 1.56 % of the power (−18.1 dB). Since both users have the same
average channel gain, User 2 needs a high SNR, so all curves extend to 60 dB.

![received](figures/p1_received.png)

The figure above shows the processing chain at 45 dB. The raw received sample has a
random gain and phase. Equalising with $h$ restores the 16384-point grid. After the
User-1 symbol is cancelled, a clean (scaled) 256-QAM remains.

---

## Part 2: Conventional detection (SIC baseline)

### 2.1 Receivers ([`neurowave/detection/classical.py`](neurowave/detection/classical.py))

All receivers assume perfect CSI and first equalise, $z=y/h=x+n/h$. Per rail the
noise is $\mathcal N(0,\sigma^2/2|h|^2)$.

* **SIC (baseline).** User 2's receiver computes
  $\hat s_1=Q_{64}\big(z/\sqrt{\alpha_1P}\big)$, cancels it with
  $r=z-\sqrt{\alpha_1P}\,\hat s_1$ (identical to $y_2-\sqrt{\alpha_1}\hat s_1h_2$ divided
  by $h_2$), then computes $\hat s_2=Q_{256}\big(r/\sqrt{\alpha_2P}\big)$. User 1's
  receiver only performs the first step and treats $s_2$ as noise. $Q_M$ is the
  nearest-point (ML) slicer. *Correction to the specification:* its pseudocode applies
  `Decoder64_QAM(y2/h2)` without dividing by $\sqrt{\alpha_1}$. That misplaces the
  decision thresholds of the scaled constellation, so the implementation includes the
  scaling.
* **Joint ML (ideal reference, Part 2.3).** Picks the nearest of the 64 × 256
  superimposed points. Per rail this means the nearest of 128 levels, found with a
  binary search on sorted thresholds.
* **Bit-wise MAP (BER-optimal reference).** Computes
  $\mathrm{LLR}_k=\log\sum_{u:b_k=0}e^{-(z_r-u)^2/2s^2}-\log\sum_{u:b_k=1}e^{-(z_r-u)^2/2s^2}$
  over all 128 rail levels. It minimises the BER of every bit, so **no symbol-by-symbol
  detector, learned or not, can do better**. It is the yardstick for the DL detector.

### 2.2 Exact BER theory ([`neurowave/detection/theory.py`](neurowave/detection/theory.py))

For a fixed instantaneous SNR $\gamma=|h|^2/\sigma^2$, every error event of the SIC
and joint-ML receivers is an interval of the Gaussian rail noise:

* SIC: $\{\hat a=j,\hat b=k\}$ is the intersection of the stage-1 cell $j$ with the
  stage-2 cell $k$ shifted by $\sqrt{\alpha_1}\,\ell_1(j)$. The noise sample is shared,
  so error propagation is modelled exactly.
* Joint ML: intervals between the midpoints of the sorted 128 rail levels.

BER is then a weighted sum of $\Phi(\cdot)$ differences times Hamming distances. The
Rayleigh average $E_\gamma[\cdot]$ is a numerical integral over $\ln\gamma$ (0.05 dB grid,
−60…140 dB). The integrator reproduces the closed-form Rayleigh QPSK BER to 0.2 %.
Monte Carlo and theory agree within four standard errors at every tested point
([`tests/test_detection.py`](tests/test_detection.py)).

**Checkpoint (single-user QAM, no superposition)**: Monte Carlo and exact BER match for
64- and 256-QAM over AWGN and Rayleigh, which validates the mapping and the SNR
normalisation.

![single user](figures/p2_single_user_validation.png)

### 2.3 SIC baseline results

![SIC main](figures/p2_sic_main.png)

**α1 = 0.9844.** The Monte Carlo points (10⁶ symbols per point at high SNR) lie on the
exact curves. SIC and joint ML make **identical decisions on every sample**. On the
uniform grid the joint-ML decision regions factor into a 64-QAM cell times a 256-QAM
sub-cell, which is exactly SIC's partition (proved in the appendix and checked by
`test_sic_equals_joint_ml_on_uniform_grid`). Reference values:

| SNR | 20 dB | 30 dB | 40 dB | 50 dB | 60 dB |
|---|---|---|---|---|---|
| User 1 BER (SIC = joint ML) | 8.61e-2 | 2.89e-2 | 7.71e-3 | 1.13e-3 | 1.23e-4 |
| User 2 BER (SIC = joint ML) | 4.33e-1 | 2.64e-1 | 9.07e-2 | 1.40e-2 | 1.53e-3 |

Above 20 dB the BER of both users falls by about 10× per 10 dB, the diversity-1 slope of
uncoded Rayleigh fading. User 2 sits about 18 dB to the right of a stand-alone 256-QAM
link, because it only receives α2 = 1.56 % of the power.

![SIC spec](figures/p2_sic_spec.png)

**α1 = 0.8 (specification example).** SIC hits **error floors of 0.281 (User 1) and
0.328 (User 2)**. These are the exact noiseless limits predicted by the theory, and a
test reproduces them with no noise. Joint ML has no floor: the superimposed points stay
distinct, though only 0.0016 apart, and it reaches 8.9e-2 / 1.2e-1 at 60 dB. Below
about 40 dB, however, joint ML is *worse* than SIC for User 1. It minimises the error
rate of the 14-bit joint symbol, not each user's BER, and the near-coincident pairs carry
different User-1 bits.

### 2.4 Error propagation at the strong user

Splitting User 2's errors by whether the first SIC stage erred on the same sample
([`results/part2_error_propagation.json`](results/part2_error_propagation.json)):

| α1 | SNR | P(ŝ1 wrong at Rx 2) | BER2, ŝ1 correct | BER2, ŝ1 wrong | share of U2 errors due to propagation | BER2 SIC vs genie |
|---|---|---|---|---|---|---|
| 0.9844 | 20 dB | 0.400 | 0.391 | 0.497 | 46 % | 0.434 vs 0.389 |
| 0.9844 | 40 dB | 0.044 | 0.082 | 0.280 | 14 % | 9.09e-2 vs 8.46e-2 |
| 0.9844 | 60 dB | 7.4e-4 | 1.27e-3 | 0.233 | 12 % | 1.44e-3 vs 1.34e-3 |
| 0.8 | 40 dB | 0.882 | 1.07e-2 | 0.377 | 100 % | 0.334 vs 1.06e-2 |
| 0.8 | 60 dB | 0.881 | 1.13e-4 | 0.372 | 100 % | 0.328 vs 1.11e-4 |

When a wrong User-1 symbol is cancelled, User 2's BER jumps to 0.23–0.50. With the
correct split this affects few samples: User 2 loses only about 7 % in BER (≈0.3 dB)
compared with genie-aided cancellation. With α1 = 0.8 the first stage fails 88 % of the
time, so propagation causes essentially all of User 2's errors. This is the regime in
which the specification expects a learned detector to help.

---

## Part 3: Deep-learning detector

### 3.1 What the network should learn

Every network is trained with binary cross-entropy on the 14 transmitted bits
(6 for User 1, 8 for User 2). The minimiser of expected BCE is the true posterior
$P(b_k=1\mid\text{input})$, so a perfectly trained network *is* the bit-wise MAP
detector. Two consequences shape this part:

1. The DNN cannot do better than the bit-wise MAP curve of Part 2. Any apparent
   win over MAP on a finite test set is sampling noise.
2. The DNN beats SIC exactly where SIC is far from MAP: with the overlapping α1 = 0.8
   superposition, and, by a small margin, at low SNR. With α1 = 0.9844, SIC = joint ML and
   is within a few percent of MAP, so the best possible DNN can only match it. The
   experiment tests whether learning gets there without being told the model.

### 3.2 Inputs: why the network needs CSI

The specification suggests the input $(\Re y_i,\Im y_i)$ without $h$, with the network
"learning to estimate the channel implicitly". With an independent $h\sim\mathcal{CN}(0,1)$
per symbol this is impossible. Conditioned on $x$, the observation is
$y=hx+n\sim\mathcal{CN}(0,|x|^2+\sigma^2)$, so $y$ depends on $x$ **only through
$|x|$**. The phase, and hence every sign bit, carries no information at all. The test
`test_no_csi_input_cannot_beat_chance_under_random_phase` and the `DNN no-CSI`
ablation (Part 4) confirm this. The cited DL-NOMA works estimate the channel implicitly
from **pilot symbols in block-fading frames**, which is a different input.

NeuroWave therefore gives the network the same side information that SIC uses:

$$\text{input}=\big[\Re z,\ \Im z,\ 10\log_{10}(|h|^2/\sigma^2)\big],\qquad z=y/h .$$

The equalised sample carries the decision geometry. The effective SNR tells the
network how sharp its posteriors should be. Inside the model, $z$ is clipped to ±3
(deep fades) and the SNR is scaled to $(\mathrm{dB}-40)/25$. These inputs replace the
"divide by the global standard deviation" normalisation of the specification, which the
no-CSI ablation uses.

### 3.3 Architectures ([`neurowave/dl/models.py`](neurowave/dl/models.py))

| Variant | Option | Structure | Parameters |
|---|---|---|---|
| **DNN-MLP 2x64 (spec)** | A | `[Re z, Im z, SNR] → Dense(64,ReLU) → Dense(64,ReLU) → 14 sigmoid`, exactly the suggested architecture | 5,326 |
| DNN-MLP 3x256 | A | same, three hidden layers of 256 | 136,206 |
| **NeuroWave AxisNet** | A | see below | 58,551 |
| AxisNet w/o Fourier | A | AxisNet with the raw rail value instead of Fourier features | 52,359 |
| DeepSIC (Option B) | B | stage 1: `[z, SNR] → 128 → 128 → softmax(64)`; hard cancellation $r=(z-\sqrt{\alpha_1}\hat s_1)/\sqrt{\alpha_2}$; stage 2: `[r, SNR+10log α2] → 256 → 256 → softmax(256)` | 157,888 |
| DNN no-CSI | A (ablation) | `[Re y, Im y]/std → 128 → 128 → 128 → 14` | 35,214 |

**AxisNet** (the proposed detector) applies three domain insights to the spec's Option A:

1. **I/Q separability.** For square QAM with circular noise, the I-rail bits depend only
   on $\Re z$ and the Q-rail bits only on $\Im z$. One sub-network, shared by both
   rails, maps $(z_r,\ \mathrm{SNR})$ to the 3 + 4 bits the rail carries. The outputs are
   reassembled into the specification's 14-bit order. The input dimension halves and
   every symbol gives two training examples.
2. **Spectral bias → Fourier features.** Along one rail, User 2's least significant Gray
   bit flips about every 0.02 (64 flips across the rail). That is a high-frequency target,
   and plain ReLU MLPs are known to learn such targets extremely slowly. AxisNet
   embeds the rail value as $[u,\sin(\omega_k u+\phi_k),\cos(\omega_k u+\phi_k)]_{k=1..24}$
   with learnable frequencies initialised on a geometric grid from 1 to 1200 rad/unit.
   The grid is generic, not tuned to the constellation.
3. **SNR conditioning (FiLM).** Three residual SiLU blocks of width 128 whose
   pre-activations are scaled and shifted by a learned function of the effective SNR
   (initialised to identity). This lets the logit magnitudes track $1/s^2$.

DeepSIC realises the specification's Option B. Each stage is a softmax classifier over
the target constellation. Stage 2 is trained on residuals produced with stage 1's
*own* decisions, so it sees realistic cancellation errors.

### 3.4 Data and training ([`neurowave/dl/data.py`](neurowave/dl/data.py), [`train.py`](neurowave/dl/train.py))

* **Dataset.** 10⁶ labelled received symbols per scenario (1.25·10⁶ for α1 = 0.8;
  3·10⁵ for QPSK). For each sample: fresh bits for both users, fresh $h\sim\mathcal{CN}(0,1)$,
  SNR drawn uniformly over 0–60 dB (0–40 dB for QPSK), and a receiver (1 or 2) chosen at
  random. One network therefore serves both users. Datasets are generated from a fixed
  seed and cached in `data/`. Generation and training are separate steps.
* **Split.** 80 % training, 10 % validation (early stopping), 10 % held-out test.
* **Recipe.** Adam with a cosine learning-rate decay to 2·10⁻⁵. AxisNet and DeepSIC start
  at 2·10⁻³; the MLPs start at 10⁻³, the specification's suggested value. Batch size is
  1024 for the spec MLP and 2048 otherwise. The loss is summed BCE over the 14 bits, or
  cross-entropy for the DeepSIC stages. Training runs for up to 20 epochs: 24 for AxisNet
  at α1 = 0.8, 15 per DeepSIC stage, and 10 for QPSK and the no-CSI ablation (5·10⁵
  samples). Early stopping uses patience 4 on the validation loss and restores the best
  weights; every run used its full epoch budget.
* **QPSK checkpoint.** As the specification recommends, the pipeline was first checked on
  QPSK + QPSK with α1 = 0.8, a uniform 16-QAM superposition. Both the 2×64 MLP and AxisNet
  converge to the MAP bound (Part 4.1).

### 3.5 Training outcome

![training](figures/p4_training_main.png)

Learning curves for α1 = 0.9844 (validation split, BER averaged over 0–60 dB):

* **AxisNet** reaches a validation loss of 4.20 nats/symbol after a *single* epoch and
  ends at 4.14. Validation and training losses coincide throughout. Every sample is
  freshly simulated and the network has only 59 k parameters, so it does not overfit.
* **AxisNet without Fourier features** has the same body but needs all 20 epochs to get
  to 4.36 and is still improving. The Fourier embedding cuts training time by more than
  an order of magnitude.
* **The plain MLPs plateau.** The 2×64 network of the specification stalls at 6.5 with
  User 2 BER ≈ 0.48 (chance level). The 3×256 network (25× more parameters) stalls at
  5.3 with User 2 BER ≈ 0.34. This is the "network too small" pitfall the specification
  warns about, but the larger network shows that the cause is spectral bias rather than
  capacity.

**Held-out test split** (10 % of each dataset, SNR uniform over the training range; the
reference detectors are evaluated on the same samples):

| Scenario | Detector | test BER U1 | test BER U2 |
|---|---|---|---|
| QPSK, α1 = 0.8 | SIC / bit-wise MAP | 0.05433 / 0.05433 | 0.1085 / 0.1071 |
| | DNN-MLP 2x64 (spec) | 0.05592 | 0.1095 |
| | AxisNet | 0.05405 | 0.1072 |
| 64/256, α1 = 0.9844 | SIC / bit-wise MAP | 0.08714 / 0.08622 | 0.2568 / 0.2562 |
| | DNN-MLP 2x64 (spec) | 0.08839 | 0.4768 |
| | DNN-MLP 3x256 | 0.08656 | 0.3439 |
| | AxisNet w/o Fourier | 0.08645 | 0.2594 |
| | DeepSIC (Option B) | 0.08819 | 0.2588 |
| | **AxisNet** | **0.08644** | **0.2567** |
| | DNN no-CSI | 0.4366 | 0.4995 |
| 64/256, α1 = 0.8 (10⁶-sample set) | SIC / bit-wise MAP | 0.2976 / 0.2591 | 0.3908 / 0.3446 |
| | DNN-MLP 2x64 (spec) | 0.2885 | 0.4493 |
| | DeepSIC (Option B) | 0.3068 | 0.3825 |
| 64/256, α1 = 0.8 (1.25·10⁶-sample set) | SIC / bit-wise MAP | 0.2964 / 0.2581 | 0.3903 / 0.3444 |
| | **AxisNet** | **0.2583** | **0.3446** |
| 64/256, α1 = 0.90 | SIC / bit-wise MAP | 0.2174 / 0.2002 | 0.4258 / 0.3505 |
| | AxisNet | 0.2010 | 0.3519 |

On every split AxisNet is within 0.7 % of the bit-wise MAP bound, and within 0.3 % in
the two main scenarios. The QPSK figure of 0.05405 against MAP's 0.05433 is within the
sampling noise of 30 k test symbols.


---

## Part 4: Performance evaluation and analysis

All curves come from [`scripts/part4_evaluate.py`](scripts/part4_evaluate.py). For each SNR
point, every detector processes **the same** symbols, channels and noise (common random
numbers). Simulation continues until every detector has made at least 400 bit errors
per user, with 10⁵ to 6·10⁵ symbols per point. Training and evaluation data use
different seeds. Full tables are in [`results/summary.md`](results/summary.md).

### 4.1 Checkpoint: QPSK + QPSK

![qpsk](figures/p4_ber_qpsk.png)

Both networks reach the MAP bound. To reach BER 10⁻³, all detectors need the same SNR
within 0.1 dB: 31.5 dB for User 1 and 35.2 dB for User 2. The pipeline therefore
converges as intended before moving to 64/256-QAM.

### 4.2 Headline: 64-QAM + 256-QAM with α1* = 0.9844

![main](figures/p4_ber_main.png)

| Detector | U1 @40 dB | U1 @50 dB | U1 @60 dB | U2 @40 dB | U2 @50 dB | U2 @60 dB | SNR for U1 BER 10⁻³ | SNR for U2 BER 10⁻² |
|---|---|---|---|---|---|---|---|---|
| SIC (= joint ML) | 7.78e-3 | 1.18e-3 | 1.26e-4 | 9.03e-2 | 1.41e-2 | 1.48e-3 | 50.7 dB | 51.6 dB |
| Bitwise MAP (bound) | 7.77e-3 | 1.19e-3 | 1.26e-4 | 9.02e-2 | 1.41e-2 | 1.48e-3 | 50.8 dB | 51.6 dB |
| **NeuroWave AxisNet** | 7.85e-3 | 1.19e-3 | 1.27e-4 | 9.02e-2 | 1.41e-2 | 1.49e-3 | **50.8 dB** | **51.6 dB** |
| DeepSIC (Option B) | 8.35e-3 | 1.52e-3 | 9.32e-4 | 9.21e-2 | 1.45e-2 | 1.88e-3 | 52.3 dB (−1.6) | 51.7 dB (−0.2) |
| DNN-MLP 2x64 (spec) | 9.13e-3 | 2.76e-3 | 3.34e-3 | 4.65e-1 | 4.60e-1 | 4.59e-1 | not reached | not reached |

* **The learned detector reaches the optimum.** AxisNet is within 0.1 dB of SIC, joint
  ML and bit-wise MAP at every SNR and for both users. It also matches MAP's small
  low-SNR advantage over SIC: 0.377 vs 0.382 for User 1 at 0 dB.
* **It cannot beat SIC here, and that is the expected result.** With the max-min-distance
  split, SIC is *exactly* joint ML (§2.3), and joint ML is within 2 % of the bit-wise MAP
  bound at 0 dB and indistinguishable from it above 25 dB. Every symbol-by-symbol
  detector, learned or not, sits on the same curve.
  User 2 loses only about 0.3 dB to error propagation (§2.4), so no detector can recover
  more than that.
* **The specification's 2×64 MLP fails on User 2** (BER 0.46 at every SNR) and develops
  a User-1 error floor near 3·10⁻³: its decision boundaries are not precise to the
  0.01 scale of the superimposed grid. The BER even rises from 55 to 60 dB, because once
  noise vanishes, misplaced boundaries dominate. **DeepSIC** works but shows the same
  precision problem in a milder form: User 1 is 7× worse than SIC at 60 dB, a 1.6 dB loss
  at BER 10⁻³.

### 4.3 Where deep learning wins: the specification's α1 = 0.8

![spec](figures/p4_ber_spec.png)

| Detector | U1 @20 dB | U1 @40 dB | U1 @60 dB | U2 @20 dB | U2 @40 dB | U2 @60 dB |
|---|---|---|---|---|---|---|
| SIC | 0.287 | 0.280 | **0.281 (floor)** | 0.439 | 0.333 | **0.328 (floor)** |
| Joint ML | 0.337 | 0.291 | 0.090 | 0.442 | 0.308 | 0.121 |
| Bitwise MAP (bound) | 0.278 | 0.251 | 0.088 | 0.422 | 0.295 | 0.119 |
| **NeuroWave AxisNet** | **0.278** | **0.252** | **0.088** | **0.423** | **0.296** | **0.120** |
| DeepSIC (Option B) | 0.296 | 0.294 | 0.294 | 0.439 | 0.327 | 0.292 |
| DNN-MLP 2x64 (spec) | 0.278 | 0.270 | 0.270 | 0.450 | 0.442 | 0.441 |

* With overlapping clouds, SIC hits its noiseless floor. **AxisNet tracks the MAP bound
  at every SNR and has no floor**. At 60 dB it cuts the BER **3.2× for User 1**
  (0.281 → 0.088) and **2.7× for User 2** (0.328 → 0.120), and the gap keeps widening with
  SNR. In "dB at a target BER" terms the gain is unbounded, since SIC never reaches
  BER 0.1. This is the effect behind the large DL-over-SIC gains reported in the
  literature, such as the ≈10 dB the specification attributes to Khin (2022). Those gains
  appear when the
  conventional receiver is structurally mismatched to the superposition, not when SIC is
  already optimal.
* **The gain for User 2 is the error-propagation gain the specification asks about.**
  With α1 = 0.8 all of User 2's SIC errors are propagated (§2.4). A detector that decodes
  both users jointly, without a fixed detection order, avoids this entirely.
* AxisNet also beats joint ML, by up to 18 % for User 1 at 20 dB. Joint ML minimises
  the joint symbol error, not each user's BER, whereas BCE training targets the per-bit
  posterior.
* **DeepSIC (Option B) does not fix the problem.** Its hard cancellation step inherits
  SIC's structure: User 1 still floors (0.294) and User 2 improves only modestly
  (0.292). Learning each stage is not enough when the stage decomposition itself is
  wrong.
* Even the optimal detector leaves BER ≈ 0.09–0.12 at 60 dB. The real fix for α1 = 0.8
  is the power split (§4.5), not the detector.

### 4.4 Ablation: what makes the learned detector work

![ablation](figures/p4_ablation_main.png)

| Ingredient removed | Model | U1 @60 dB | U2 @50 dB | U2 @60 dB |
|---|---|---|---|---|
| none | AxisNet | 1.27e-4 | 1.41e-2 | 1.49e-3 |
| Fourier features | AxisNet w/o Fourier | 1.29e-4 | 1.60e-2 (+0.6 dB) | 1.75e-3 |
| rail decomposition + Fourier + FiLM (plain MLP, 136 k params) | DNN-MLP 3x256 | 6.43e-4 | 2.12e-1 | 2.12e-1 |
| ... and capacity (spec architecture) | DNN-MLP 2x64 | 3.34e-3 | 4.60e-1 | 4.59e-1 |
| channel knowledge | DNN no-CSI | 4.32e-1 | 5.00e-1 | 5.00e-1 |

In order of importance:

1. **CSI at the input is mandatory.** Without it, BER is at chance (0.43 / 0.50), as
   derived in §3.2.
2. **I/Q rail decomposition** is the biggest architectural win. It turns a 2-D problem
   with 16384 cells into a 1-D problem with 128 intervals.
3. **Fourier features** fix the last 0.6 dB on User 2 and speed up training by more
   than 10× (§3.5).

Width alone does not substitute for structure: 25× more parameters in a plain MLP
still leaves User 2 at BER 0.21.

### 4.5 Power allocation: the largest lever

![alpha](figures/p4_alpha_sweep.png)

The figure sweeps 54 power splits. Exact SIC and joint-ML curves come from the theory of
§2.2; bit-wise MAP is simulated at 9 splits, and the four trained AxisNets are shown at
α1 = 0.8, 0.9, 0.95 and 0.9844. The horizontal axis is α2 = 1 − α1 on a log scale, so
power moves to User 2 towards the right.

| α1 | SIC U1 / U2 @50 dB | joint ML U1 / U2 | bit-wise MAP U1 / U2 | AxisNet U1 / U2 |
|---|---|---|---|---|
| 0.80 (spec) | 0.281 / 0.329 | 0.211 / 0.247 | 0.196 / 0.238 | 0.197 / 0.238 |
| 0.85 | 0.248 / 0.403 | 0.026 / 0.044 | 0.025 / 0.042 | – |
| 0.90 | 0.182 / 0.383 | 0.157 / 0.266 | 0.145 / 0.246 | 0.145 / 0.247 |
| 0.95 | 0.142 / 0.272 | 0.030 / 0.062 | 0.030 / 0.062 | 0.030 / 0.062 |
| 0.98 | 0.036 / 0.064 | 0.027 / 0.050 | 0.027 / 0.050 | – |
| **0.9844 (α1\*)** | **1.20e-3 / 1.41e-2** | = SIC | 1.13e-3 / 1.41e-2 | 1.13e-3 / 1.42e-2 |
| 0.99 | 1.73e-4 / 1.99e-2 | = SIC | 1.62e-4 / 1.97e-2 | – |
| 0.995 | 9.6e-5 / 3.60e-2 | = SIC | 8.9e-5 / 3.59e-2 | – |

*SIC and joint ML are exact. MAP and AxisNet are Monte Carlo estimates from 2–3·10⁵
symbols, with about ±5 % sampling uncertainty at these error rates; in the separable
rows MAP and SIC agree within that uncertainty.*

* **User 2's BER is minimised at the uniform-grid split** at both SNRs. Giving User 2 more
  power than α2* = 1.56 % *hurts* it: the clouds start to overlap and the bit labelling
  across neighbouring superimposed points is no longer Gray-like. User 1 improves
  monotonically with α1, as expected.
* **In the separable region SIC = joint ML** (the cloud boundaries stay at the midpoints
  between User-1 levels), and **the SIC-optimal split, from exact theory, is the uniform
  grid.** The min-max fair
  split (minimise the worse user's BER) is α1 = 0.9844 at 40, 50 and 60 dB (0.9842 at
  30 dB). Minimising the sum of the two BERs gives α1 = 0.9850–0.9868, which trades a
  little User-2 BER for a lower User-1 BER.
* **Below the separability limit only joint detectors work.** SIC is floored there, while
  joint ML, MAP and AxisNet keep improving with SNR. Their BER depends on α1 in a
  jagged way, through near-collisions of superimposed points. Some "lattice-aligned"
  splits are much better than their neighbours (at 50 dB, 0.85 and 0.95 are 5–8× better
  than 0.8 and 0.9), but none comes close to α1* for User 2.
* **AxisNet sits on the MAP bound at every split it was trained for.** The learned
  detector adapts to whatever geometry the transmitter chooses, which a fixed SIC rule
  cannot do.

Practical conclusion: choosing the power split correctly is worth 1–2 orders of
magnitude in BER. A learned detector is worth up to about 3× when the split is wrong,
and nothing when it is right.


### 4.6 Robustness

**Training-SNR range.** A model trained only on 20–30 dB matches the full-range model up
to 35 dB. Beyond 40 dB it breaks down, and its BER *rises* with SNR, reaching
2.3·10⁻² vs 1.3·10⁻⁴ for User 1 at 60 dB (180× worse). At high SNR the posteriors must
be much sharper than anything seen in training, and the SNR-conditioned layers do not
extrapolate. This is the "failure to cover the SNR range" pitfall of the specification,
measured.

![robust snr](figures/p4_robust_snr.png)

**Channel-model mismatch (trained on Rayleigh, tested on Rician K = 10 dB).** AxisNet
stays on the MAP curve: User 1 6.27·10⁻⁴ for all three at 45 dB; User 2 8.90·10⁻³ vs
8.82·10⁻³. Because the input is equalised and conditioned on the effective SNR, the
detector depends on the channel only through the distribution of |h|²/σ², and that
distribution stays inside the training range. *(At 55–60 dB the Rician link makes almost
no errors, so those points carry little statistical weight.)*

![robust rician](figures/p4_robust_rician.png)

**Imperfect CSI (least-squares estimate from one pilot: ĥ = h + e, e ~ CN(0, σ²)).**
Every detector loses about 3 dB: BER roughly doubles, e.g. User 1 2.4·10⁻⁴ vs 1.3·10⁻⁴
at 60 dB. All four (SIC, MAP with mismatched CSI, AxisNet trained with perfect CSI,
AxisNet retrained on LS-estimated CSI) stay within about 3 % of each other. The estimation
error acts as additional, nearly Gaussian noise, so SIC with the estimate is still
essentially optimal and there is no structure left for the network to learn. Two useful
facts follow. A network trained with perfect CSI is *not* fragile to CSI errors. And
retraining on matched data costs nothing, but does not help either.

![robust csi](figures/p4_robust_csi.png)

### 4.7 Computational complexity

| Detector | Parameters | MACs / symbol | exp / sin | Comparisons | CPU latency [µs/symbol] |
|---|---|---|---|---|---|
| SIC | 0 | 4 | 0 | 14 | 0.92 |
| Joint ML | 0 | 0 | 0 | 14 | 0.74 |
| Bitwise MAP | 0 | 4,352 | 256 | 0 | 21.5 |
| **NeuroWave AxisNet** | 58,551 | 114,432 | 96 | 0 | 31.3 |
| DeepSIC (Option B) | 157,888 | 156,800 | 0 | 0 | 22.0 |
| DNN-MLP 2x64 (spec) | 5,326 | 5,184 | 0 | 0 | 1.0 |
| DNN-MLP 3x256 | 136,206 | 135,424 | 0 | 0 | 8.9 |
| AxisNet w/o Fourier | 52,359 | 102,144 | 0 | 0 | 24.5 |

Latency is the best of 7 runs on one core of an Intel i5-7200U, for one receiver and a
batch of 2·10⁵ symbols (NumPy for the classical detectors, PyTorch for the networks).

* SIC and joint ML cost a handful of comparisons per symbol. Even with the
  per-rail decomposition, exact MAP costs 256 exponentials. A per-symbol joint search
  without it would need 16384 metrics.
* AxisNet costs about 1.5× MAP and 35× SIC on a CPU. **For this two-user,
  single-antenna problem the network buys accuracy, not speed.** Exact MAP is
  affordable here only because each rail has just 128 levels.
* The cost picture favours learning where exact MAP explodes: more users, MIMO, or
  impairments without a tractable model. AxisNet's output depends only on (rail value,
  SNR), so it can also be distilled into a lookup table, for example 4096 rail values ×
  64 SNR bins × 7 int8 logits, about 1.8 MB, which costs O(1) per symbol.


### 4.8 Interpretation

* **Does deep learning beat SIC?** Only when SIC is suboptimal. The DNN learns the
  bit-wise MAP detector (§3.1, App. D) and reaches it to within 0.1 dB at every simulated
  SNR in every scenario. With the correct power split, SIC is already ML-optimal, so the
  learned detector matches it. With an inappropriate split (α1 = 0.8), the learned
  detector removes SIC's error floor and cuts BER 2.7–3.2× at 60 dB. The literature's
  "DL beats SIC" results should be read in this light.
* **User 2 and error propagation.** The DL gain for the strong user equals the
  error-propagation loss of SIC: about 0.3 dB with α1*, and the whole floor with α1 = 0.8.
* **Anomalies, explained.**
  - The spec 2×64 MLP and DeepSIC degrade at high SNR: their decision boundaries are
    not precise enough (underfitting through spectral bias).
  - The narrow-SNR model fails above its training range (distribution shift).
  - The no-CSI model is at chance (an information limit, not a training problem).
  - No network ever beats MAP beyond sampling noise.
* **Gap vs SNR.** With α1 = 0.8, the DL-vs-SIC gap grows with SNR because SIC is floored.
  With α1*, the gap is zero at every SNR.


---

## 5. Improvements, extensions and limitations

**Improvements demonstrated in this project**

1. **Choose the power split before choosing the detector.** For a given modulation
   pair, the max-min-distance split α1* (App. A) gives the lowest error rates for
   User 2 and makes the simple SIC receiver ML-optimal. Moving from α1 = 0.8 to α1*
   improves User 2's BER at 50 dB from 0.33 (SIC) or 0.24 (best possible detector) to
   0.014 (§4.5). No detector can match that.
2. **Structure-aware learning.** Rail decomposition, Fourier features and SNR
   conditioning take the specification's Option-A network from failure (User 2 BER 0.46)
   to the theoretical optimum, with fewer parameters than a plain MLP that still fails
   (59 k vs 136 k).
3. **Give the network channel knowledge.** CSI-equalised inputs are what make
   single-symbol detection over fading possible (§3.2). They also make the detector
   robust to the channel model (§4.6).

**Natural extensions**

* **Soft outputs for channel coding.** AxisNet's logits approximate bit LLRs
  (App. D). Feeding them to an LDPC or polar decoder, and comparing with the exact MAP
  LLRs from `BitwiseMAPDetector.llrs`, would measure coded BER and LLR calibration.
* **True implicit channel estimation.** Feed pilot and data symbols of a block-fading
  frame (`frame_len > 1` is already supported by the simulator) to a sequence model, so
  the network estimates $h$ itself, as in the cited OFDM detectors. For correlated
  channels across frames, an RNN/LSTM is the natural choice.
* **Unequal average channel gains.** `NomaConfig(var_h1, var_h2)` already models a
  near-far geometry. With a stronger User 2 channel, the same α2 = 1.56 % reaches
  User 2 at a higher SNR, which relaxes the high-SNR requirement seen here.
* **More users, MIMO.** The rail decomposition carries over per stream after linear MIMO
  equalisation. The joint constellation grows multiplicatively with the number of
  users, which is where learned, structure-aware detectors become most attractive
  compared with exhaustive MAP.
* **End-to-end design.** An autoencoder could learn the superimposed constellation and
  its labelling jointly. The power sweep (§4.5) shows that the labelling across clouds,
  not only the geometry, limits joint detection at non-separable splits.
* **Deployment.** Quantising AxisNet to 8 bits and pruning it would cut its
  arithmetic cost (§4.7). A lookup-table rail detector, i.e. the trained network sampled on a fine
  grid of rail values and SNRs, would bring the cost close to SIC's.

**Limitations.**
* Results are uncoded BER, with symbol-by-symbol detection and single-antenna flat fading.
* Both users have equal average channel gains, as specified.
* The main experiments assume perfect CSI, as specified; imperfect CSI is studied in §4.6.
* Monte Carlo resolution is limited to BER ≳ 10⁻⁵ by the CPU budget.
* The networks were trained on a 2-core laptop CPU, so dataset sizes and epoch counts
  were chosen for that budget. More data would mainly benefit the weaker baselines,
  since AxisNet is already at the bound.

---

## 6. Conclusions

* A complete, validated two-user downlink NOMA simulator with Gray 64/256-QAM, Rayleigh
  fading and AWGN was built. Every checkpoint of the specification is automated in
  the test suite, and the Monte Carlo BER matches exact semi-analytic theory.
* **The specification's example power split (α1 = 0.8) cannot be decoded by SIC with
  64/256-QAM:** SIC floors at BER 0.28 / 0.33. Separability requires α1 > 0.9823. The
  max-min-distance split α1* = 0.9844 turns the superposition into a uniform 16384-QAM
  grid, on which SIC equals joint ML.
* **NeuroWave AxisNet**, a structure-aware Option-A network (rail-shared, Fourier
  features, SNR-FiLM, 59 k parameters), **reaches the bit-wise MAP bound in every
  scenario**, within 0.1 dB or 0.3 % BER.
* With α1*, it matches SIC, which is already optimal there. With α1 = 0.8, it removes
  SIC's error floor and cuts BER 3.2× (User 1) and 2.7× (User 2) at 60 dB. Deep learning
  pays off exactly when the conventional receiver is mismatched to the signal structure.
* The specification's 2×64 MLP fails on the 256-QAM user, and DeepSIC (Option B)
  inherits SIC's limitations. A learned detector needs CSI at its input, structure in
  its architecture, and training data covering the whole SNR range.

---

## 7. Reproducibility and team organisation

| Part | Package / script | Delivers |
|---|---|---|
| 1. System simulation | `neurowave/system`, `scripts/part1_system_checks.py` | Gray QAM, superposition, channel, SNR, power geometry; Part 1 figures and checks |
| 2. SIC baseline | `neurowave/detection`, `scripts/part2_sic_baseline.py` | SIC / joint ML / MAP receivers, exact theory, error-propagation analysis |
| 3. DL detector | `neurowave/dl`, `scripts/part3_train_dl.py` | datasets, models, training, checkpoints with history and test metrics |
| 4. Evaluation | `neurowave/evaluation`, `scripts/part4_evaluate.py` | BER engine, comparisons, sweeps, robustness, complexity, `results/summary.md` |

```text
python -m pytest -q                       # checkpoint tests
python scripts/run_all.py                 # everything; or stage by stage:
python scripts/part1_system_checks.py
python scripts/part2_sic_baseline.py
python scripts/run_all.py --stage train   # 15 checkpoints (≈3 h on a 2-core laptop CPU)
python scripts/part4_evaluate.py          # ≈1 h; cached per experiment in results/p4_*.json
```

* Every random draw is seeded (dataset seed 0, evaluation seeds per SNR point). The
  software environment was Python 3.11, NumPy 2.4, SciPy 1.15, PyTorch 2.14 (CPU) and
  Matplotlib 3.10.
* Checkpoints in `models/<scenario>/` store the architecture, weights, system
  configuration, training history and test metrics, so every figure can be regenerated
  without retraining.

---

## Appendix: derivations

### A. Separability and the uniform-grid allocation

Let $c_i=1/\sqrt{2(M_i-1)/3}$, $A_i=\sqrt{\alpha_iP}$ and $L_i=\sqrt{M_i}$. On one rail, User 1's
levels are $A_1c_1(2a-L_1+1)$, spaced $2A_1c_1$ apart, and the first-stage SIC thresholds lie
halfway between them. User 2 adds $A_2c_2(2b-L_2+1)$, whose largest magnitude is
$A_2c_2(L_2-1)$. Noiseless SIC is error-free iff every cloud stays inside its cell:

$$A_2c_2(L_2-1)<A_1c_1\iff\frac{\alpha_1}{\alpha_2}>\frac{(L_2-1)^2(M_1-1)}{M_2-1}=\frac{225\cdot63}{255}=55.59\iff\alpha_1>0.98233 .$$

The minimum distance of the superposition is $\min\{2A_2c_2,\ 2A_1c_1-2A_2c_2(L_2-1)\}$
(inner spacing, gap between clouds) as long as the clouds do not cross. The first term
grows and the second shrinks with $\alpha_2$, so the maximum is where they are equal:
$A_1c_1=L_2A_2c_2$, i.e. $\alpha_1/\alpha_2=L_2^2(M_1-1)/(M_2-1)=63.25$, so
$\alpha_1^*=0.98444$. There, every rail is a uniform $L_1L_2=128$-PAM, and the
superposition is a 16384-QAM with $d_{\min}=\sqrt{6/16383}$. For QPSK + QPSK the same
formula gives $\alpha_1^*=0.8$, which is why the specification's split works for QPSK.

### B. On the uniform grid, SIC = joint ML

Write the rail value as $t=(z_r-c)/\delta$, where $\delta$ is the grid spacing, so the
composite level with indices $(a,b)$ sits at integer $p=L_2a+b$. Joint ML returns
$\hat p=\mathrm{clip}(\mathrm{round}(t),0,L_1L_2-1)$. SIC's first stage compares $t$ with
the cloud midpoints $L_2a+L_2-\tfrac12$, so $\hat a=\mathrm{clip}(\lfloor(t+\tfrac12)/L_2\rfloor,0,L_1-1)=\lfloor\hat p/L_2\rfloor$.
Its second stage returns $\hat b=\mathrm{clip}(\mathrm{round}(t)-L_2\hat a,0,L_2-1)=\hat p-L_2\hat a$.
Both receivers therefore output the same $(\hat a,\hat b)$ on every sample, up to ties of
probability zero.

### C. Exact SIC error probability

For a rail with true indices $(a,b)$, level $u_{ab}$ and noise $w\sim\mathcal N(0,s^2)$, $s^2=1/(2\gamma)$:
stage 1 returns $j$ iff $w\in[T^1_j,T^1_{j+1})-u_{ab}$. Given $j$, stage 2 returns $k$ iff
$w\in[T^2_k+A_1\ell_1(j),\,T^2_{k+1}+A_1\ell_1(j))-u_{ab}$. Hence

$$P(j,k\mid a,b)=\Big[\Phi\big(\tfrac{\min(T^1_{j+1},T^2_{k+1}+A_1\ell_1(j))-u_{ab}}{s}\big)-\Phi\big(\tfrac{\max(T^1_j,T^2_k+A_1\ell_1(j))-u_{ab}}{s}\big)\Big]^+$$

$$\mathrm{BER}_1=\frac{\sum_{a,b,j,k}P(j,k\mid a,b)\,d_H(g_1(a),g_1(j))}{L_1L_2\log_2L_1},\qquad
\mathrm{BER}_2=\frac{\sum_{a,b,j,k}P(j,k\mid a,b)\,d_H(g_2(b),g_2(k))}{L_1L_2\log_2L_2},$$

where $g_i$ is the Gray labelling. The I and Q rails are i.i.d., so the rail BER is the
user BER. The fading average is $\int\mathrm{BER}(\gamma)\,\tfrac{1}{\bar\gamma}e^{-\gamma/\bar\gamma}d\gamma$.

### D. Binary cross-entropy targets the bit-wise MAP detector

For one bit, $E[-b\log q-(1-b)\log(1-q)\mid\mathbf v]$ is minimised over $q$ by
$q=P(b=1\mid\mathbf v)$. A network trained to minimise the summed BCE over the
14 bits therefore converges, if it has enough capacity and data, to the 14 bit posteriors.
Thresholding at 1/2 then gives the bit-wise MAP decision, the minimum-BER rule for
each bit.

### E. Without CSI, one received sample is (almost) uninformative

If $h\sim\mathcal{CN}(0,1)$ is independent of $x$ and $n$, then for fixed $x$ the variable $hx$ is
$\mathcal{CN}(0,|x|^2)$. Hence $y\mid x\sim\mathcal{CN}(0,|x|^2+\sigma^2)$, and the likelihood
depends on $x$ only through $|x|$. The points $x$ and $-x$ always share the likelihood and
have opposite sign (most significant) bits on both rails. Those bits therefore have
posterior exactly 1/2, and their BER is 1/2 for **every** detector. The remaining bits are
only weakly informative through the exponentially distributed $|y|^2$. Implicit channel
estimation needs extra observations of the same $h$: pilots or neighbouring symbols in a
block-fading frame.
