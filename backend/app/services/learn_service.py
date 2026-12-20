"""Contextual learning content, served to the UI help system.

Written against the actual implementation in `neurowave/` (equations and conventions
match the code). Levels: beginner / intermediate / advanced.
"""
from __future__ import annotations

CONTENT: dict[str, dict] = {
    "noma-model": {
        "title": "Downlink NOMA superposition",
        "beginner": "One transmitter serves two users on the same frequency at the same time. "
                    "It sends a weighted sum of both users' signals; the weak user gets more "
                    "power so it can decode its own signal while treating the other as noise.",
        "intermediate": "x = sqrt(alpha1*P)*s1 + sqrt(alpha2*P)*s2 with alpha1+alpha2=1 and "
                        "E|s1|²=E|s2|²=1. Each receiver sees y_k = h_k*x + n_k through its own "
                        "fading channel h_k.",
        "advanced": "In this code (neurowave/system/noma.py) exactly two square-QAM users are "
                    "supported. Per axis the superposition is a sum of two PAM constellations; "
                    "its geometry (separability, min distance) is analysed in power_allocation.py.",
    },
    "qam": {
        "title": "Gray-coded square QAM",
        "beginner": "64-QAM and 256-QAM place points on a square grid in the complex plane. "
                    "Neighbouring points differ by only one bit (Gray coding), so a small noise "
                    "error usually flips just one bit.",
        "intermediate": "SquareQAM scales the grid so E|s|²=1. Bits are MSB-first [I|Q]; each "
                        "half Gray-labels one PAM axis, so I and Q detection separate.",
        "advanced": "Only orders 4^n (4, 16, 64, 256) exist here. Per-axis levels are odd integers "
                    "times 1/sqrt(2(M-1)/3); thresholds are midpoints, i.e. ML slicing in AWGN.",
    },
    "power-allocation": {
        "title": "Power allocation and SIC separability",
        "beginner": "Giving the weak user 80% of the power sounds fair, but with 256-QAM the "
                    "strong user's signal is so dense that it spills into the neighbour's "
                    "decision region. The weak user then needs more than 98% of the power.",
        "intermediate": "Noiseless SIC works iff alpha1/alpha2 > (L2-1)²(M1-1)/(M2-1). For "
                         "64/256-QAM that is alpha1 > 0.9823. At alpha1*=0.9844 the superposition "
                         "is a uniform 16384-QAM grid (max-min distance).",
        "advanced": "Below separability the guard margin sqrt(alpha1P)*c1 - sqrt(alpha2P)*c2*(L2-1) "
                    "is negative and SIC exhibits an error floor, while joint ML / bit-wise MAP / "
                    "learned detectors still resolve the (tiny) composite distances.",
    },
    "channel": {
        "title": "Rayleigh fading and AWGN",
        "beginner": "Wireless multipath makes the received signal randomly stronger/weaker and "
                    "rotated. Noise adds a random jitter on top. Both effects are drawn fresh "
                    "per symbol unless block fading is selected.",
        "intermediate": "h ~ CN(0, var_h) gives Rayleigh |h|; n ~ CN(0, sigma²) with sigma²/2 per "
                         "dimension. var_h is the *average* strength — instantaneous |h| varies.",
        "advanced": "frame_len>1 holds h constant over blocks. Rician fading adds a line-of-sight "
                    "component with K-factor; AWGN-only mode uses constant h=sqrt(var_h).",
    },
    "snr": {
        "title": "SNR convention", 
        "beginner": "SNR here compares total transmit power to the total complex noise power. "
                    "Higher SNR means cleaner reception.",
        "intermediate": "SNR = 10*log10(P/sigma²), sigma² = P*10^(-SNR/10). Because E|x|²=P, this "
                         "equals complex-symbol Es/N0 at the transmitter — not Eb/N0.",
        "advanced": "Instantaneous received SNR is gamma=|h|²/sigma² (exponential under Rayleigh). "
                    "Exact BER theory averages over gamma; the effective SNR fed to neural "
                    "detectors is 10*log10(|h_est|²/sigma²).",
    },
    "csi": {
        "title": "Channel knowledge (CSI)",
        "beginner": "Receivers estimate their fading channel from pilots (or are given it "
                    "perfectly in simulation). Dividing by the channel estimate undoes its "
                    "rotation and scaling.",
        "intermediate": "Perfect CSI uses h_est=h. LS CSI from n_pilots unit pilots gives "
                         "h_est = h + e, e~CN(0, sigma²/n_pilots), constant per frame.",
        "advanced": "Without CSI a single per-symbol-fading sample is uninformative about sign "
                    "bits (random phase): the no-CSI ablation sits at BER 0.5. All production "
                    "detectors here therefore consume z=y/h_est plus effective SNR.",
    },
    "sic": {
        "title": "Successive Interference Cancellation",
        "beginner": "The strong receiver first decodes the weak user's high-power signal, "
                    "recreates it, subtracts it, and only then decodes its own signal from "
                    "what remains. If the first decode is wrong, the subtraction adds error "
                    "instead of removing it (error propagation).",
        "intermediate": "s1_hat = Q64((y2/h2)/sqrt(alpha1*P)); r2 = y2 - sqrt(alpha1*P)*h2*s1_hat; "
                         "s2_hat = Q256((r2/h2)/sqrt(alpha2*P)). The weak receiver skips cancellation.",
        "advanced": "This is hard SIC exactly as in neurowave/detection/classical.py (trace() "
                    "exposes every intermediate). Soft cancellation is not implemented; DeepSIC "
                    "is the learned analogue with softmax stage decisions.",
    },
    "direct-detection": {
        "title": "Direct detection (weak user)",
        "beginner": "User 1 does not cancel anything: it equalises its received signal and "
                    "slices it to the nearest 64-QAM point, treating User 2's smaller signal "
                    "as extra noise.",
        "intermediate": "bits1_hat = demodulate((y1/h1)/sqrt(alpha1*P)); decision thresholds are "
                         "the 64-QAM axis thresholds scaled by sqrt(alpha1*P).",
        "advanced": "Correctness depends on the 256-QAM cloud staying inside the 64-QAM decision "
                    "cell — the separability condition. Otherwise stage-1 errors appear even with no noise.",
    },
    "dl-detector": {
        "title": "Deep-learning detectors",
        "beginner": "A neural network learns the optimal detection rule from simulated examples: "
                    "given the equalised sample and SNR, it predicts each transmitted bit. "
                    "AxisNet matches the theoretical optimum on this system.",
        "intermediate": "Bitwise models output 14 logits [bits1|bits2] trained with binary "
                         "cross-entropy, approximating bit-wise MAP posteriors. DeepSIC instead "
                    "classifies s1 (64-way), cancels, then classifies s2 (256-way).",
        "advanced": "AxisNet shares one sub-network across I/Q rails (square QAM separates), uses "
                    "learnable Fourier features for the high-frequency 256-QAM bit boundaries, and "
                    "FiLM conditioning on effective SNR. Inputs always include receiver CSI.",
    },
    "ber-ser": {
        "title": "BER, SER and confidence",
        "beginner": "BER counts wrong bits; SER counts wrong symbols. A result based on very "
                    "few errors is uncertain — always check the error count and interval.",
        "intermediate": "Live runs report bit/symbol error counts, trials, and 95% Wilson "
                         "intervals. Fewer than ~30 errors is flagged low-confidence.",
        "advanced": "Cached studies use common random numbers (every detector sees identical "
                    "symbols/channels/noise) and batch until min_errors per detector/user, so "
                    "curve differences are not sampling artefacts between detectors.",
    },
    "studio": {
        "title": "Visual Simulation Studio",
        "beginner": "The canvas is the communication system itself. Drag stages, connect them, "
                    "edit a stage's parameters, then run — the diagram executes exactly the "
                    "configured simulation, with no hidden defaults.",
        "intermediate": "Node parameters write into one shared SimulationConfig (the same object "
                         "validated by the backend). Enabled detector nodes become the detectors "
                         "of the next run; disabled nodes are excluded.",
        "advanced": "The graph is validated against the engine's true two-user chain "
                    "(source→modulator→power→superposition→channel→receiver→detector). Stages the "
                    "engine cannot represent independently (per-link fading model, N>2 users) are "
                    "labelled unsupported rather than faked.",
    },
    "training": {
        "title": "Training center",
        "beginner": "Training generates fresh simulated samples and adjusts the network until "
                    "its validation error stops improving. Long runs execute in the background "
                    "with live loss charts; you can cancel between epochs.",
        "intermediate": "Adam with cosine decay, early stopping on validation loss, best weights "
                         "restored. Bitwise models use summed BCE; DeepSIC trains stage 1 then "
                         "stage 2 on its own imperfect cancellations.",
        "advanced": "Pause/resume is not supported by the engine loop (fit() in neurowave/dl/train.py) "
                    "and is shown as unavailable. Cancellation checkpoints the best-so-far model "
                    "with cancelled=true in its metadata.",
    },
}


def get_content(key: str) -> dict | None:
    """Learning item by key, or None if unknown."""
    return CONTENT.get(key)


def list_content() -> list[dict]:
    """Topic index (id + title) for the Documentation workspace."""
    return [{"id": k, "title": v["title"]} for k, v in CONTENT.items()]
