"""Part 2 - Conventional SIC baseline: BER vs SNR, exact theory, error propagation.

    python scripts/part2_sic_baseline.py [--quick]

1. Checkpoint: single-user 64-/256-QAM demodulation (no superposition) over AWGN and
   Rayleigh fading - Monte Carlo vs exact theory (validates mapping + SNR scaling).
2. SIC BER vs SNR for each scenario, with the exact SIC / joint-ML curves and the
   genie-aided ("perfect SIC") bound for User 2.
3. Error propagation at the strong user's receiver: how many of User 2's bit errors
   occur because User 1's symbol was mis-detected and wrongly cancelled.
Outputs: results/part2_*.json, figures/p2_*.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from neurowave.detection import (JointMLDetector, SICDetector, noma_joint_ml_ber,  # noqa: E402
                                 noma_perfect_sic_user2_ber, noma_sic_ber, qam_ber_awgn, rayleigh_curve)
from neurowave.evaluation import ber_vs_snr  # noqa: E402
from neurowave.evaluation.plotting import SERIES, plot_ber_curves, plot_lines  # noqa: E402
from neurowave.scenarios import SCENARIOS  # noqa: E402
from neurowave.system import NomaDownlink, SquareQAM, complex_normal, rayleigh_fading  # noqa: E402
from neurowave.utils import FIGURES, RESULTS, make_logger, save_json  # noqa: E402


def single_user_validation(n, rng, log):
    """Single-user QAM Monte Carlo vs exact theory (AWGN and Rayleigh)."""
    out = {}
    series = []
    for j, order in enumerate((64, 256)):
        q = SquareQAM(order)
        for fading, snrs in (("awgn", np.arange(0, 41, 4.0)), ("rayleigh", np.arange(0, 61, 5.0))):
            sim = []
            for snr in snrs:
                bits = q.random_bits(n, rng)
                h = rayleigh_fading(n, rng) if fading == "rayleigh" else np.ones(n)
                y = h * q.modulate(bits) + complex_normal(n, 10 ** (-snr / 10), rng)
                sim.append(float(np.mean(q.demodulate(y / h) != bits)))
            fine = np.arange(snrs[0], snrs[-1] + 0.01, 0.5)
            if fading == "awgn":
                th = qam_ber_awgn(order, 10 ** (fine / 10))
            else:
                th = rayleigh_curve(lambda g, o=order: qam_ber_awgn(o, g), fine)
            out[f"{q.name}_{fading}"] = {"snr_db": snrs, "ber_mc": sim, "snr_theory": fine, "ber_theory": th}
            log(f"  {q.name:8s} {fading:8s} " + "  ".join(f"{s:.0f}dB:{b:.2e}" for s, b in zip(snrs, sim)))
            color = SERIES[j]
            series.append({"x": snrs, "y": np.where(np.array(sim) > 0, sim, np.nan),
                           "name": f"{q.name} {fading.upper() if fading == 'awgn' else 'Rayleigh'} - Monte Carlo",
                           "style": {"color": color, "marker": "o" if fading == "awgn" else "s", "ls": "none"}})
            series.append({"x": fine, "y": th, "name": f"{q.name} {'AWGN' if fading == 'awgn' else 'Rayleigh'} - exact",
                           "style": {"color": color, "marker": "", "ls": "-" if fading == "awgn" else "--"}})
    plot_lines(series, FIGURES / "p2_single_user_validation.png",
               "Checkpoint: single-user Gray QAM, Monte Carlo vs exact BER", "Es/N0 = SNR [dB]",
               "Bit error rate", logy=True, ylim=(1e-6, 0.6), figsize=(7.6, 4.8), legend_loc="lower left")
    return out


def theory_curves(cfg, snr_fine):
    """Exact SIC / joint-ML / perfect-SIC BER curves on a fine SNR grid."""
    s1, s2 = rayleigh_curve(lambda g: noma_sic_ber(cfg, g), snr_fine)
    j1, j2 = rayleigh_curve(lambda g: noma_joint_ml_ber(cfg, g), snr_fine)
    p2 = rayleigh_curve(lambda g: noma_perfect_sic_user2_ber(cfg, g), snr_fine)
    return {"SIC (exact)": {"snr_db": snr_fine, "ber1": s1, "ber2": s2},
            "Joint ML (exact)": {"snr_db": snr_fine, "ber1": j1, "ber2": j2},
            "User 2 with perfect SIC (exact)": {"snr_db": snr_fine, "ber1": np.full_like(snr_fine, np.nan), "ber2": p2}}


def error_propagation(cfg, snrs, n, rng):
    """At receiver 2: split User-2 bit errors by whether the first SIC stage erred."""
    sysm = NomaDownlink(cfg)
    sic = SICDetector(cfg)
    rows = []
    for snr in snrs:
        b = sysm.simulate(n, snr, rng)
        b1_at_rx2, b2 = sic.detect(b.y2, b.h2, b.noise_var)
        s1_wrong = np.any(b1_at_rx2 != b.bits1, axis=1)
        e2 = (b2 != b.bits2).sum(axis=1)
        # genie-aided cancellation of the *true* s1 on the same samples
        z = b.y2 / b.h2 - cfg.amp1 * b.s1
        genie = sysm.qam2.demodulate(z / cfg.amp2)
        k2 = b.bits2.shape[1]
        rows.append({
            "snr_db": float(snr),
            "P(s1 wrong at Rx2)": float(s1_wrong.mean()),
            "BER2 | s1 correct": float(e2[~s1_wrong].sum() / max(1, (~s1_wrong).sum() * k2)),
            "BER2 | s1 wrong": float(e2[s1_wrong].sum() / max(1, s1_wrong.sum() * k2)),
            "share of U2 errors caused by propagation": float(e2[s1_wrong].sum() / max(1, e2.sum())),
            "BER2 SIC": float(e2.sum() / (n * k2)),
            "BER2 genie SIC": float(np.mean(genie != b.bits2)),
        })
    return rows


def main(argv=None):
    """CLI entry point: Part-2 validation, SIC baselines and error propagation."""
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    global FIGURES, RESULTS
    if args.quick:                      # keep smoke-run output away from the real results
        FIGURES, RESULTS = FIGURES / "quick", RESULTS / "quick"
    log = make_logger()
    rng = np.random.default_rng(2)
    n_single = 40_000 if args.quick else 400_000
    mc = dict(min_symbols=20_000, max_symbols=40_000, batch=20_000) if args.quick else \
        dict(min_symbols=200_000, max_symbols=1_000_000, batch=200_000)

    log("Part 2 checkpoint - single-user QAM demodulation (no superposition)")
    single = single_user_validation(n_single, rng, log)
    save_json(single, RESULTS / "part2_single_user_validation.json")

    for key in ("main", "spec", "qpsk"):
        sc = SCENARIOS[key]
        cfg = sc.config
        log(f"Part 2 - SIC baseline, scenario '{key}': {cfg.describe()}")
        res = ber_vs_snr(cfg, [SICDetector(cfg), JointMLDetector(cfg)], sc.snr_eval, seed=11, log=log, **mc)
        fine = np.arange(sc.snr_eval[0], sc.snr_eval[-1] + 0.01, 0.5)
        th = theory_curves(cfg, fine)
        res["theory"] = th
        save_json(res, RESULTS / f"part2_sic_{key}.json")
        plot_ber_curves(res, FIGURES / f"p2_sic_{key}.png",
                        f"Part 2 - Conventional SIC, {sc.description}", order=["SIC", "Joint ML"], theory=th,
                        ylim=(1e-6 if key == "qpsk" else 1e-5, 0.6),
                        note="markers: Monte Carlo (same symbols for every detector); dotted: exact semi-analytic BER")

    log("Part 2 - error propagation at the strong user's receiver")
    prop = {}
    for key in ("main", "spec"):
        sc = SCENARIOS[key]
        prop[key] = error_propagation(sc.config, sc.snr_eval[::2], 50_000 if args.quick else 400_000, rng)
        for r in prop[key]:
            log(f"  {key:4s} {r['snr_db']:4.0f} dB  P(s1 wrong)={r['P(s1 wrong at Rx2)']:.3e}  "
                f"BER2|ok={r['BER2 | s1 correct']:.3e}  BER2|wrong={r['BER2 | s1 wrong']:.3f}  "
                f"propagation share={r['share of U2 errors caused by propagation']:.2f}  "
                f"BER2 SIC={r['BER2 SIC']:.3e} vs genie={r['BER2 genie SIC']:.3e}")
    save_json(prop, RESULTS / "part2_error_propagation.json")
    log(f"wrote {RESULTS}/part2_*.json and {FIGURES}/p2_*.png")


if __name__ == "__main__":
    main()
