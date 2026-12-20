"""Part 1 - Downlink NOMA system simulation: checkpoints and constellation figures.

    python scripts/part1_system_checks.py [--quick]

Checks (specification Part 1 checkpoints):
  * E|s1|^2 = E|s2|^2 = 1 and E|x|^2 = alpha1 + alpha2 = 1 (exact and empirical)
  * Gray mapping (neighbours differ in one bit), modulation/demodulation round trip
  * noise variance follows SNR = 10 log10(P / sigma^2); Rayleigh statistics
  * superposition geometry: SIC separability and minimum distance vs alpha1
Outputs: results/part1_checks.json, figures/p1_*.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from neurowave.evaluation.plotting import INK_2, SERIES, plot_constellations, plot_lines  # noqa: E402
from neurowave.scenarios import SCENARIOS  # noqa: E402
from neurowave.system import (NomaConfig, NomaDownlink, SquareQAM, allocation_report,  # noqa: E402
                              composite_min_distance, noise_variance, separability_alpha1,
                              sic_guard_margin, uniform_grid_alpha1)
from neurowave.utils import FIGURES, RESULTS, make_logger, save_json  # noqa: E402


def check_modulation(n, rng, log):
    """Checkpoint 1: energy, Gray property and round-trip per QAM order."""
    rows = {}
    for order in (4, 16, 64, 256):
        q = SquareQAM(order)
        bits = q.random_bits(n, rng)
        s = q.modulate(bits)
        lab = q.labels_to_bits(np.arange(order))
        d = np.abs(q.points[:, None] - q.points[None, :])
        nb = np.isclose(d, q.min_distance)
        ham = (lab[:, None] != lab[None]).sum(-1)[nb]
        rows[q.name] = {
            "exact_mean_energy": float(np.mean(np.abs(q.points) ** 2)),
            "empirical_mean_energy": float(np.mean(np.abs(s) ** 2)),
            "roundtrip_bit_errors": int(np.count_nonzero(q.demodulate(s) != bits)),
            "gray_neighbour_pairs": int(nb.sum() // 2),
            "gray_max_hamming_between_neighbours": int(ham.max()),
        }
        r = rows[q.name]
        log(f"  {q.name:8s} E|s|^2 exact={r['exact_mean_energy']:.6f} empirical={r['empirical_mean_energy']:.4f}"
            f"  round-trip errors={r['roundtrip_bit_errors']}  neighbour Hamming max={r['gray_max_hamming_between_neighbours']}")
    return rows


def check_superposition(n, rng, log):
    """Checkpoint 2: superposition power and allocation geometry per scenario."""
    rows = {}
    for key in ("main", "spec", "qpsk"):
        cfg = SCENARIOS[key].config
        sysm = NomaDownlink(cfg)
        _, _, s1, s2, x = sysm.transmit(n, rng)
        rows[key] = {
            "config": cfg.describe(),
            "exact_E|x|^2": float(np.mean(np.abs(sysm.composite_constellation()) ** 2)),
            "empirical_E|x|^2": float(np.mean(np.abs(x) ** 2)),
            "empirical_E|sqrt(a1P)s1|^2": float(np.mean(np.abs(cfg.amp1 * s1) ** 2)),
            "empirical_E|sqrt(a2P)s2|^2": float(np.mean(np.abs(cfg.amp2 * s2) ** 2)),
            "empirical_cross_correlation": float(np.abs(np.mean(s1 * np.conj(s2)))),
            **allocation_report(cfg),
        }
        r = rows[key]
        log(f"  {key:5s} {r['config']}: E|x|^2 exact={r['exact_E|x|^2']:.6f} empirical={r['empirical_E|x|^2']:.4f}"
            f"  (U1 {r['empirical_E|sqrt(a1P)s1|^2']:.4f}, U2 {r['empirical_E|sqrt(a2P)s2|^2']:.4f})"
            f"  SIC-separable={r['sic_separable']}  d_min={r['composite_min_distance']:.5f}")
    return rows


def check_channel(n, rng, log):
    """Checkpoint 3: noise variance follows the SNR definition; Rayleigh statistics."""
    sysm = NomaDownlink(NomaConfig())
    rows = {}
    for snr in (0.0, 20.0, 40.0):
        b = sysm.simulate(n, snr, rng)
        noise = b.y1 - b.h1 * b.x
        rows[f"{snr:g} dB"] = {
            "target_sigma2": float(noise_variance(snr)),
            "empirical_sigma2": float(np.mean(np.abs(noise) ** 2)),
            "E|h|^2": float(np.mean(np.abs(b.h1) ** 2)),
            "P(|h|^2<0.1) (theory 0.0952)": float(np.mean(np.abs(b.h1) ** 2 < 0.1)),
            "empirical_receive_SNR_dB": float(10 * np.log10(np.mean(np.abs(b.h1 * b.x) ** 2) / np.mean(np.abs(noise) ** 2))),
        }
        r = rows[f"{snr:g} dB"]
        log(f"  SNR {snr:4.0f} dB: sigma^2 target={r['target_sigma2']:.3e} empirical={r['empirical_sigma2']:.3e}"
            f"  E|h|^2={r['E|h|^2']:.4f}  measured receive SNR={r['empirical_receive_SNR_dB']:.2f} dB")
    return rows


def figures(rng, n_cloud):
    """Generate the Part-1 constellation and power-geometry figures."""
    q64, q256 = SquareQAM(64), SquareQAM(256)
    main, spec = SCENARIOS["main"].config, SCENARIOS["spec"].config
    sm, ss = NomaDownlink(main), NomaDownlink(spec)
    # 1) individual and superimposed constellations
    plot_constellations([
        {"points": q64.points, "title": "User 1: 64-QAM (unit energy)", "size": 14, "lim": 1.35},
        {"points": q256.points, "title": "User 2: 256-QAM (unit energy)", "size": 5, "lim": 1.35},
        {"points": sm.composite_constellation(), "size": 0.4, "lim": 1.35,
         "title": f"Superimposed x, alpha1={main.alpha1:.4f}\n(uniform 16384-point grid)"},
        {"points": ss.composite_constellation(), "size": 0.4, "lim": 1.6,
         "thresholds": spec.amp1 * q64.axis_thresholds,
         "title": "Superimposed x, alpha1=0.8 (spec)\nred: User-1 SIC thresholds"},
    ], FIGURES / "p1_constellations.png", "Part 1 - Gray-mapped constellations and NOMA superposition")

    # 2) two neighbouring User-1 points and their 256-QAM clouds vs the SIC thresholds
    panels = []
    for name, cfg in (("alpha1 = 0.9844: clouds stay inside their cell", main),
                      ("alpha1 = 0.8: clouds spill into the neighbour cell", spec)):
        c1 = cfg.amp1 * q64.axis_levels
        centres = np.array([c1[4] + 1j * c1[4], c1[5] + 1j * c1[4]])   # (+1,+1) and (+3,+1) in 64-QAM units
        clouds = [c + cfg.amp2 * q256.points for c in centres]
        half = cfg.amp1 * q64.scale + cfg.amp2 * q256.axis_levels[-1] + 0.02
        panels.append({
            "points": np.array([]), "thresholds": cfg.amp1 * q64.axis_thresholds,
            "groups": [{"points": clouds[0], "color": SERIES[0], "size": 7, "label": "cloud of 64-QAM point A"},
                       {"points": clouds[1], "color": SERIES[1], "size": 7, "face": "none",
                        "label": "cloud of 64-QAM point B"}],
            "highlight": centres, "highlight_label": "points A, B (sqrt(a1) s1)",
            "xrange": (centres[0].real - half, centres[1].real + half),
            "yrange": (centres[0].imag - half, centres[0].imag + half),
            "title": f"{name}\nred lines: User-1 SIC decision thresholds"})
    plot_constellations(panels, FIGURES / "p1_superposition_zoom.png",
                        "Part 1 - The 256-QAM cloud around each 64-QAM point", figsize=(12, 4.6),
                        shared_legend=True)

    # 3) received samples: raw y (random rotation) vs equalised z = y/h
    b = sm.simulate(n_cloud, 45.0, rng)
    plot_constellations([
        {"points": np.array([]), "cloud": b.y2, "lim": 2.5, "title": "Received y2 = h2 x + n2 (45 dB)\nraw: random gain and phase"},
        {"points": sm.composite_constellation()[::37], "cloud": b.y2 / b.h2, "size": 0.5, "lim": 1.35,
         "title": "Equalised z = y2 / h2 (perfect CSI)\nblue: samples, black: ideal points"},
        {"points": main.amp2 * q256.points,
         "cloud": (b.y2 / b.h2 - main.amp1 * q64.demodulate_symbols(b.y2 / b.h2 / main.amp1)),
         "size": 3, "lim": 0.2, "title": "After cancelling User 1 (SIC residual)\n= sqrt(alpha2) s2 + noise"},
    ], FIGURES / "p1_received.png", "Part 1 - Fading, equalisation and successive interference cancellation")

    # 4) power-allocation geometry
    a = np.linspace(0.75, 0.999, 1500)
    dmin = np.array([composite_min_distance(NomaConfig(alpha1=v)) for v in a])
    guard = np.array([sic_guard_margin(NomaConfig(alpha1=v)) for v in a])
    a_sep, a_uni = separability_alpha1(64, 256), uniform_grid_alpha1(64, 256)
    plot_lines([
        {"x": a, "y": dmin, "name": "min distance of superimposed constellation", "style": {"color": SERIES[0], "marker": ""}},
        {"x": a, "y": np.maximum(guard, 0), "name": "SIC guard margin (0 = clouds cross thresholds)",
         "style": {"color": SERIES[1], "marker": ""}},
    ], FIGURES / "p1_power_geometry.png", "Superposition geometry vs power split (64/256-QAM)",
        "alpha1 (User-1 power fraction)", "Distance (per rail, unit-power x)",
        vlines=[(0.8, "spec example 0.8", "right"), (a_sep, f"separability {a_sep:.4f}", "left"),
                (a_uni, f"uniform grid {a_uni:.4f}", "right")],
        figsize=(7.6, 4.2), legend_loc="upper left", legend_anchor=(0.26, 1.0))
    return {"alpha_sep": a_sep, "alpha_uniform": a_uni, "ink": INK_2}


def main(argv=None):
    """CLI entry point: run all Part-1 checks and figures."""
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    global FIGURES, RESULTS
    if args.quick:                      # keep smoke-run output away from the real results
        FIGURES, RESULTS = FIGURES / "quick", RESULTS / "quick"
    n = 50_000 if args.quick else 1_000_000
    rng = np.random.default_rng(1)
    log = make_logger()
    log("Part 1 checkpoint 1 - modulation (normalisation, Gray mapping, round trip)")
    mod = check_modulation(n, rng, log)
    log("Part 1 checkpoint 2 - superposition power E|x|^2 = alpha1 + alpha2")
    sup = check_superposition(n, rng, log)
    log("Part 1 checkpoint 3 - channel and noise (SNR definition)")
    ch = check_channel(n, rng, log)
    log("Figures ...")
    geo = figures(rng, 20_000 if args.quick else 60_000)
    save_json({"modulation": mod, "superposition": sup, "channel": ch, "geometry": geo}, RESULTS / "part1_checks.json")
    log(f"wrote {RESULTS / 'part1_checks.json'} and {FIGURES}/p1_*.png")


if __name__ == "__main__":
    main()
