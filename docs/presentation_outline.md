# NeuroWave: presentation outline (about 15 minutes, 12 slides)

Each slide lists its message (the one sentence the audience should remember), the figure
to show, and the speaker, following the four-part split of the project. Figures are in
`figures/`; numbers come from `results/summary.md`.

---

### 1. Title: NeuroWave, a deep-learning detector for two-user downlink NOMA
*Speaker: any.* Team, course, one-line goal: compare SIC with a learned detector on 64/256-QAM NOMA.

### 2. The system (Part 1)
**Message:** two users share one time-frequency resource; the base station superimposes
64-QAM (weak user, more power) and 256-QAM (strong user, less power).
Show the equation $x=\sqrt{\alpha_1}s_1+\sqrt{\alpha_2}s_2$, $y_i=h_ix+n_i$, Rayleigh +
AWGN, SNR definition. Figure: `p1_constellations.png`.

### 3. A design trap: the power split (Part 1)
**Message:** with 64/256-QAM, α1 = 0.8 makes the 256-QAM cloud cross the 64-QAM decision
lines. SIC needs α1 > 0.9823, and α1* = 0.9844 turns the superposition into a perfect
16384-QAM grid. Figures: `p1_superposition_zoom.png`, `p1_power_geometry.png`.

### 4. SIC baseline, validated by exact theory (Part 2)
**Message:** the simulator is right. Monte Carlo matches closed-form BER for single-user
QAM, for SIC and for joint ML. Figures: `p2_single_user_validation.png`, `p2_sic_main.png`.

### 5. Where SIC breaks: error propagation (Part 2)
**Message:** with α1 = 0.8, SIC hits a 0.28 / 0.33 BER floor, because the first stage
fails 88 % of the time and every one of User 2's errors is propagated. With
α1* the propagation penalty is only about 0.3 dB. Figure: `p2_sic_spec.png` + table 2.4.

### 6. Turning detection into learning (Part 3)
**Message:** BCE training makes the network approximate the bit posteriors, so the target
is the bit-wise MAP detector, and that is the bar to beat. A literal "no-CSI" input
cannot work: y | x depends only on |x|.

### 7. Architecture: NeuroWave AxisNet (Part 3)
**Message:** three ideas make it work. (1) I/Q rails are independent, so one shared
network handles both. (2) Fourier features beat the spectral bias of MLPs on the fine
256-QAM structure. (3) SNR-conditioned (FiLM) residual blocks. Diagram from REPORT §3.3.

### 8. Training (Part 3)
**Message:** 1 M simulated symbols over 0–60 dB, 80/10/10 split, Adam with cosine
decay, early stopping. QPSK checkpoint first. Figure: `p4_training_main.png`.

### 9. Headline result, α1* (Part 4)
**Message:** AxisNet reaches the MAP bound and matches SIC, which is already optimal on
the uniform grid. The specification's 2×64 MLP fails on User 2. Figure: `p4_ber_main.png`.

### 10. Where deep learning wins, α1 = 0.8 (Part 4)
**Message:** when SIC is structurally mismatched, the learned detector removes the
error floor and tracks MAP. Figure: `p4_ber_spec.png`.

### 11. What matters, robustness and cost (Part 4)
Ablation (`p4_ablation_main.png`), power sweep (`p4_alpha_sweep.png`), robustness
(`p4_robust_snr.png`, `p4_robust_rician.png`, `p4_robust_csi.png`), complexity table.

### 12. Conclusions and extensions
Takeaways from REPORT §6; extensions: coded BER/LLR output for LDPC, pilots for true
implicit CSI, more users / MIMO, joint power-allocation learning.
