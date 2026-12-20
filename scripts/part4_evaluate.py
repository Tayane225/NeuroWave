"""Part 4 - Performance evaluation and analysis.

    python scripts/part4_evaluate.py                 # all experiments (reuses cached results)
    python scripts/part4_evaluate.py --only ber_main alpha --force
    python scripts/part4_evaluate.py --quick         # smoke run with few symbols

Experiments (each writes results/p4_<name>.json and figures/p4_<name>*.png):
  ber_main / ber_spec / ber_qpsk   BER vs SNR of SIC, joint ML, bit-wise MAP and every
                                   trained neural detector, on common random numbers
  alpha                            power-allocation sweep (exact SIC/ML, MC MAP, AxisNet)
  robust_snr                       training-SNR mismatch (AxisNet trained on 20-30 dB only)
  robust_rician                    channel-model mismatch (Rayleigh-trained, Rician-tested)
  robust_csi                       imperfect CSI (single-pilot LS estimates)
  complexity                       parameters, MACs and measured CPU latency
  training                         learning curves
A summary with every table is written to results/summary.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neurowave.detection import (BitwiseMAPDetector, JointMLDetector, SICDetector,  # noqa: E402
                                 noma_joint_ml_ber, noma_sic_ber, rayleigh_curve)
from neurowave.dl import detector_from_checkpoint, load_checkpoint  # noqa: E402
from neurowave.evaluation import ber_vs_snr  # noqa: E402
from neurowave.evaluation.complexity import (classical_op_counts, measure_latency,  # noqa: E402
                                             torch_macs_per_symbol)
from neurowave.evaluation.plotting import (INK_2, SERIES, plot_ber_curves, plot_line_grid,  # noqa: E402
                                           plot_training_histories, style_for)
from neurowave.scenarios import SCENARIOS  # noqa: E402
from neurowave.system import NomaConfig, separability_alpha1, uniform_grid_alpha1  # noqa: E402
from neurowave.utils import FIGURES, LOGS, MODELS, RESULTS, load_json, make_logger, save_json  # noqa: E402

AXIS = "NeuroWave AxisNet"
MAIN_ORDER = ["SIC", "Joint ML", "Bitwise MAP", "DNN-MLP 2x64 (spec)", "DeepSIC (Option B)", AXIS]
ABLATION_ORDER = ["Bitwise MAP", "DNN-MLP 2x64 (spec)", "DNN-MLP 3x256", "AxisNet w/o Fourier", AXIS, "DNN no-CSI"]
OVERLAP_NOTES = {
    "main": "\nSIC, joint ML, bit-wise MAP and AxisNet lie on top of each other.",
    "spec": "\nAxisNet lies on top of the bit-wise MAP curve.",
    "qpsk": "\nSIC = joint ML here; both networks lie on the bit-wise MAP curve.",
}
SCENARIO_MODELS = {
    "main": ["axisnet", "deepsic", "mlp_spec", "mlp_large", "axisnet_nofourier", "mlp_nocsi"],
    "spec": ["axisnet", "deepsic", "mlp_spec"],
    "qpsk": ["axisnet", "mlp_spec"],
}


# ------------------------------------------------------------------ helpers
def load_detectors(scenario: str, names: list[str], log) -> list:
    """Load trained detectors for a scenario, skipping missing checkpoints."""
    dets = []
    for name in names:
        path = MODELS / scenario / f"{name}.pt"
        if path.exists():
            dets.append(detector_from_checkpoint(path))
        else:
            log(f"  (missing checkpoint {path.relative_to(MODELS.parent)} - skipped)")
    return dets


def snr_at_ber(snr, ber, target):
    """SNR (dB) at which a BER curve first reaches ``target`` (log-linear interpolation)."""
    snr, ber = np.asarray(snr, float), np.asarray(ber, float)
    for i in range(1, len(snr)):
        if ber[i] <= target < ber[i - 1] and ber[i] > 0:
            t = (np.log10(target) - np.log10(ber[i - 1])) / (np.log10(ber[i]) - np.log10(ber[i - 1]))
            return float(snr[i - 1] + t * (snr[i] - snr[i - 1]))
        if ber[i - 1] <= target:
            return float(snr[i - 1])
    return None


def cached(name: str, force: bool, fn):
    """Load a cached result file or recompute and save it."""
    path = RESULTS / f"p4_{name}.json"
    if path.exists() and not force:
        return load_json(path)
    res = fn()
    save_json(res, path)
    return load_json(path)


def fmt(v, spec=".2e"):
    """Format a float for summary tables ('-' for missing values)."""
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


# -------------------------------------------------------------- experiments
def exp_ber(key, mc, force, log):
    """BER-vs-SNR experiment for one scenario (Monte Carlo + exact SIC theory)."""
    sc = SCENARIOS[key]
    cfg = sc.config

    def run():
        """Monte-Carlo BER run for one scenario (executed via cached())."""
        dets = [SICDetector(cfg), JointMLDetector(cfg), BitwiseMAPDetector(cfg)]
        dets += load_detectors(key, SCENARIO_MODELS[key], log)
        log(f"[ber_{key}] {cfg.describe()}  detectors: {[d.name for d in dets]}")
        res = ber_vs_snr(cfg, dets, sc.snr_eval, seed=2026, log=log, **mc)
        fine = np.arange(sc.snr_eval[0], sc.snr_eval[-1] + 0.01, 0.5)
        s1, s2 = rayleigh_curve(lambda g: noma_sic_ber(cfg, g), fine)
        res["theory"] = {"SIC (exact)": {"snr_db": fine, "ber1": s1, "ber2": s2}}
        return res

    res = cached(f"ber_{key}", force, run)
    ylim = {"qpsk": (1e-6, 0.6), "spec": (3e-2, 0.6)}.get(key, (1e-5, 0.6))
    plot_ber_curves(res, FIGURES / f"p4_ber_{key}.png", f"SIC vs deep-learning detectors - {sc.description}",
                    order=MAIN_ORDER, theory=res["theory"], ylim=ylim,
                    note="All detectors use perfect CSI and see the same symbols, channels and noise. "
                         "Dotted: exact SIC BER. Bit-wise MAP = minimum achievable BER."
                         + OVERLAP_NOTES.get(key, ""))
    if key == "main":
        plot_ber_curves(res, FIGURES / "p4_ablation_main.png",
                        "Ablation - what makes the neural detector work (64/256-QAM, alpha1 = 0.9844)",
                        order=ABLATION_ORDER, ylim=(1e-5, 0.6),
                        note="DNN no-CSI receives only (Re y, Im y), as in a literal reading of the specification.")
    return res


def exp_alpha(mc_small, force, quick, log):
    """Power-allocation sweep: exact curves, Monte-Carlo points, SIC optimum."""
    snrs = [40.0, 50.0]

    def run():
        """Exact + Monte-Carlo power-allocation sweep (executed via cached())."""
        grid = np.unique(np.concatenate([np.linspace(0.75, 0.97, 23), np.linspace(0.97, 0.999, 30),
                                         [separability_alpha1(64, 256), uniform_grid_alpha1(64, 256)]]))
        if quick:
            grid = grid[::6]
        kw = dict(grid_db=(-40.0, 100.0), step_db=0.1)
        sic = np.zeros((len(grid), len(snrs), 2))
        ml = np.zeros_like(sic)
        for i, a in enumerate(grid):
            cfg = NomaConfig(alpha1=float(a))
            sic[i] = np.array(rayleigh_curve(lambda g: noma_sic_ber(cfg, g), snrs, **kw)).T
            ml[i] = np.array(rayleigh_curve(lambda g: noma_joint_ml_ber(cfg, g), snrs, **kw)).T
        log(f"[alpha] exact SIC/ML over {len(grid)} allocations done")
        # Monte Carlo: bit-wise MAP and the AxisNet trained for each allocation
        mc_alphas = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98, uniform_grid_alpha1(64, 256), 0.99, 0.995]
        trained = {0.80: "spec", 0.90: "a090", 0.95: "a095", round(uniform_grid_alpha1(64, 256), 6): "main"}
        mc_rows = []
        for a in mc_alphas:
            cfg = NomaConfig(alpha1=float(a))
            dets = [BitwiseMAPDetector(cfg)]
            key = trained.get(round(a, 6))
            if key and (MODELS / key / "axisnet.pt").exists():
                dets.append(detector_from_checkpoint(MODELS / key / "axisnet.pt"))
            r = ber_vs_snr(cfg, dets, snrs, seed=77, **mc_small)
            mc_rows.append({"alpha1": a, "results": r})
            log(f"[alpha] a1={a:.4f}: " + "  ".join(
                f"{n}: {d['ber1']}/{d['ber2']}" for n, d in r["detectors"].items()))
        # SIC power optimisation on a fine grid inside the separable region
        fine = np.linspace(separability_alpha1(64, 256) + 1e-4, 0.9995, 12 if quick else 80)
        opt_snrs = [30.0, 40.0, 50.0, 60.0]
        allb = np.array([rayleigh_curve(lambda g, c=NomaConfig(alpha1=float(a)): noma_sic_ber(c, g), opt_snrs, **kw)
                         for a in fine])                              # (alpha, user, snr)
        opt = {}
        for k, snr in enumerate(opt_snrs):
            b = allb[:, :, k]                                         # (alpha, user)
            i_max = int(np.argmin(b.max(axis=1)))
            i_sum = int(np.argmin(b.sum(axis=1)))
            opt[f"{snr:g}"] = {"minmax_alpha1": fine[i_max], "minmax_ber": b[i_max].tolist(),
                               "minsum_alpha1": fine[i_sum], "minsum_ber": b[i_sum].tolist()}
            log(f"[alpha] SIC-optimal alpha1 at {snr:g} dB: min-max {fine[i_max]:.4f} -> {b[i_max]}, "
                f"min-sum {fine[i_sum]:.4f} -> {b[i_sum]}")
        return {"snr_db": snrs, "grid": grid, "sic": sic, "ml": ml, "mc": mc_rows, "sic_optimum": opt}

    res = cached("alpha", force, run)
    grid = np.asarray(res["grid"])
    sic, ml = np.asarray(res["sic"]), np.asarray(res["ml"])
    panels = []
    for j, snr in enumerate(res["snr_db"]):
        for u in (0, 1):
            series = [{"x": 1 - grid, "y": sic[:, j, u], "name": "SIC (exact)",
                       "style": {**style_for("SIC"), "marker": ""}},
                      {"x": 1 - grid, "y": ml[:, j, u], "name": "Joint ML (exact)", "style": {**style_for("Joint ML")}}]
            for name, st in (("Bitwise MAP", {"marker": "o", "ls": "none", "color": INK_2}),
                             (AXIS, {"marker": "s", "ls": "none", "color": SERIES[1]})):
                xs, ys = [], []
                for row in res["mc"]:
                    d = row["results"]["detectors"].get(name)
                    if d:
                        xs.append(1 - row["alpha1"])
                        ys.append(d[f"ber{u + 1}"][j])
                if xs:
                    series.append({"x": xs, "y": ys, "name": f"{name} (Monte Carlo)", "style": st})
            panels.append({"title": f"User {u + 1} ({'64-QAM' if u == 0 else '256-QAM'}) at SNR = {snr:g} dB",
                           "series": series})
    plot_line_grid(panels, 2, FIGURES / "p4_alpha_sweep.png",
                   "BER vs power split (64/256-QAM, Rayleigh) - more power to User 2 towards the right",
                   "alpha2 = 1 - alpha1  (User-2 power fraction, log scale)", "Bit error rate", ylim=(1e-4, 0.6),
                   vlines=[(1 - separability_alpha1(64, 256), "SIC separability a1=0.9823"),
                           (0.2, "spec example a1=0.8")], logx=True)
    return res


def exp_robust(name, sim_kwargs, model_names, title, mc, force, log, extra_dets=(), shade=None,
               perfect_csi_reference=False, note=None):
    """Robustness experiment under a changed simulation condition."""
    cfg = SCENARIOS["main"].config

    def run():
        """Robustness Monte-Carlo run (executed via cached())."""
        dets = [SICDetector(cfg), BitwiseMAPDetector(cfg), *extra_dets]
        for m, label in model_names:
            path = MODELS / "main" / f"{m}.pt"
            if path.exists():
                dets.append(detector_from_checkpoint(path, label))
        log(f"[{name}] sim={sim_kwargs} detectors: {[d.name for d in dets]}")
        return ber_vs_snr(cfg, dets, SCENARIOS["main"].snr_eval, seed=4242, sim_kwargs=sim_kwargs, log=log, **mc)

    res = cached(name, force, run)
    theory = None
    if perfect_csi_reference:
        fine = np.arange(0.0, 60.01, 0.5)
        s1, s2 = rayleigh_curve(lambda g: noma_sic_ber(cfg, g), fine)
        theory = {"SIC with perfect CSI (exact)": {"snr_db": fine, "ber1": s1, "ber2": s2}}
    plot_ber_curves(res, FIGURES / f"p4_{name}.png", title, ylim=(1e-5, 0.6), shade=shade, theory=theory,
                    note=note)
    return res


def exp_complexity(force, log):
    """Complexity experiment: op counts, MACs and measured latency."""
    def run():
        """Complexity measurement run (executed via cached())."""
        rows = []
        cfg = SCENARIOS["main"].config
        ops = classical_op_counts(cfg)
        for det in (SICDetector(cfg), JointMLDetector(cfg), BitwiseMAPDetector(cfg)):
            o = ops[det.name]
            rows.append({"detector": det.name, "params": 0, "macs": int(o["mults"]),
                         "transcendental": int(o["exp"]), "comparisons": int(o["comparisons"]),
                         "latency_us": measure_latency(det, cfg), "formula": o["formula"]})
        for m in SCENARIO_MODELS["main"]:
            path = MODELS / "main" / f"{m}.pt"
            if not path.exists():
                continue
            model, _, ck = load_checkpoint(path)
            c = torch_macs_per_symbol(model, 2 if getattr(model, "input_kind", "csi") == "no_csi" else 3)
            det = detector_from_checkpoint(path)
            rows.append({"detector": det.name, "params": c["params"], "macs": c["macs"],
                         "transcendental": c["transcendental"], "comparisons": 0,
                         "latency_us": measure_latency(det, cfg), "formula": ck["meta"].get("description", "")})
        for r in rows:
            log(f"[complexity] {r['detector']:24s} params={r['params']:>7d} MACs={r['macs']:>7d} "
                f"exp/sin={r['transcendental']:>4d} latency={r['latency_us']:.3f} us/symbol")
        return {"threads": torch.get_num_threads(), "rows": rows}

    return cached("complexity", force, run)


def exp_training():
    """Plot recorded training histories of the main/spec checkpoints."""
    hist = {}
    for m in ("mlp_spec", "mlp_large", "axisnet_nofourier", "axisnet"):
        p = MODELS / "main" / f"{m}.json"
        if p.exists():
            meta = load_json(p)["meta"]
            hist[meta["display_name"]] = meta["history"]
    if hist:
        plot_training_histories(hist, FIGURES / "p4_training_main.png",
                                "Learning curves - 64/256-QAM, alpha1 = 0.9844 (validation split, SNR 0-60 dB)")
    hist = {}
    for m in ("mlp_spec", "axisnet"):
        p = MODELS / "spec" / f"{m}.json"
        if p.exists():
            meta = load_json(p)["meta"]
            hist[meta["display_name"]] = meta["history"]
    if hist:
        plot_training_histories(hist, FIGURES / "p4_training_spec.png",
                                "Learning curves - 64/256-QAM, alpha1 = 0.8 (validation split, SNR 0-60 dB)")


# ------------------------------------------------------------------ summary
def summary_tables(ber: dict, alpha, robust: dict, complexity, log) -> str:
    """Write results/summary.md from all cached study payloads."""
    lines = ["# NeuroWave - results summary (generated by scripts/part4_evaluate.py)", ""]
    for key, res in ber.items():
        sc = SCENARIOS[key]
        snr = res["snr_db"]
        lines += [f"## BER vs SNR - {sc.description}", ""]
        picks = [s for s in (20.0, 30.0, 40.0, 50.0, 60.0) if s in snr] if key != "qpsk" else \
            [s for s in (12.0, 20.0, 28.0, 36.0) if s in snr]
        hdr = "| Detector | " + " | ".join(f"U1 @{s:g} dB" for s in picks) + " | " + \
              " | ".join(f"U2 @{s:g} dB" for s in picks) + " |"
        lines += [hdr, "|" + "---|" * (1 + 2 * len(picks))]
        for name, d in res["detectors"].items():
            cells = [fmt(d["ber1"][snr.index(s)]) for s in picks] + [fmt(d["ber2"][snr.index(s)]) for s in picks]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "SNR needed to reach a target BER (dB; '-' = not reached in the simulated range):", ""]
        targets = (1e-2, 1e-3)
        lines += ["| Detector | " + " | ".join(f"U{u} BER={t:g}" for u in (1, 2) for t in targets) + " |",
                  "|" + "---|" * 5]
        sic_ref = res["detectors"]["SIC"]
        for name, d in res["detectors"].items():
            cells = []
            for u in (1, 2):
                for t in targets:
                    v = snr_at_ber(snr, d[f"ber{u}"], t)
                    ref = snr_at_ber(snr, sic_ref[f"ber{u}"], t)
                    gain = f" ({ref - v:+.1f} vs SIC)" if (v is not None and ref is not None and name != "SIC") else ""
                    cells.append(fmt(v, ".1f") + gain)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", f"Symbols per SNR point: {res['n_symbols']}", ""]

    if alpha:
        lines += ["## Power allocation", "", "SIC-optimal alpha1 (exact theory, separable region):", "",
                  "| SNR | min-max alpha1 | (BER1, BER2) | min-sum alpha1 | (BER1, BER2) |", "|---|---|---|---|---|"]
        for snr, o in alpha["sic_optimum"].items():
            lines.append(f"| {snr} dB | {o['minmax_alpha1']:.4f} | ({o['minmax_ber'][0]:.2e}, {o['minmax_ber'][1]:.2e})"
                         f" | {o['minsum_alpha1']:.4f} | ({o['minsum_ber'][0]:.2e}, {o['minsum_ber'][1]:.2e}) |")
        lines += ["", "Monte Carlo at 40 / 50 dB:", "", "| alpha1 | Detector | BER1 @40 | BER2 @40 | BER1 @50 | BER2 @50 |",
                  "|---|---|---|---|---|---|"]
        for row in alpha["mc"]:
            for name, d in row["results"]["detectors"].items():
                lines.append(f"| {row['alpha1']:.4f} | {name} | {fmt(d['ber1'][0])} | {fmt(d['ber2'][0])} | "
                             f"{fmt(d['ber1'][1])} | {fmt(d['ber2'][1])} |")
        lines.append("")

    for name, res in robust.items():
        snr = res["snr_db"]
        lines += [f"## Robustness - {name} ({res.get('sim_kwargs')})", "",
                  "| Detector | U1 @30 | U1 @45 | U1 @60 | U2 @30 | U2 @45 | U2 @60 |", "|---|---|---|---|---|---|---|"]
        for det, d in res["detectors"].items():
            cells = [fmt(d[f"ber{u}"][snr.index(s)]) for u in (1, 2) for s in (30.0, 45.0, 60.0) if s in snr]
            lines.append(f"| {det} | " + " | ".join(cells) + " |")
        lines.append("")

    if complexity:
        lines += [f"## Complexity (per received symbol, one receiver; best-of-7 latency on {complexity['threads']} "
                  "CPU thread(s), batch of 200k symbols, Intel i5-7200U)", "",
                  "| Detector | Parameters | MACs / mults | exp / sin | comparisons | latency [us/symbol] |",
                  "|---|---|---|---|---|---|"]
        for r in complexity["rows"]:
            lines.append(f"| {r['detector']} | {r['params']:,} | {r['macs']:,} | {r['transcendental']} | "
                         f"{r['comparisons']} | {r['latency_us']:.3f} |")
        lines.append("")

    lines += ["## Held-out test split (10 % of each training set, SNR uniform over the training range)", "",
              "| Scenario | Checkpoint | Detector | test BER U1 | test BER U2 | epochs | minutes |", "|---|---|---|---|---|---|---|"]
    for p in sorted(MODELS.glob("*/*.json")):
        meta = load_json(p)["meta"]
        h = meta["history"]
        epochs = len(h["epoch"]) if "epoch" in h else f"{len(h['stage1']['epoch'])}+{len(h['stage2']['epoch'])}"
        for det, m in meta["test_metrics"].items():
            lines.append(f"| {meta['scenario']} | {p.stem} | {det} | {m['ber1']:.4e} | {m['ber2']:.4e} | "
                         f"{epochs} | {h.get('train_minutes', 0):.1f} |")
    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    log(f"wrote {RESULTS / 'summary.md'}")
    return text


def main(argv=None):
    """CLI entry point: run the selected Part-4 experiments and summary."""
    all_exps = ["ber_main", "ber_spec", "ber_qpsk", "alpha", "robust_snr", "robust_rician", "robust_csi",
                "complexity", "training"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=all_exps, default=all_exps)
    p.add_argument("--force", action="store_true", help="recompute even if results/p4_*.json exists")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    global FIGURES, RESULTS
    if args.quick:                      # keep smoke-run output away from the real results
        FIGURES, RESULTS = FIGURES / "quick", RESULTS / "quick"
    torch.set_num_threads(args.threads)
    log = make_logger(LOGS / "part4_evaluate.log")
    if args.quick:
        mc = dict(min_errors=50, min_symbols=20_000, max_symbols=40_000, batch=20_000)
        mc_small = dict(min_errors=50, min_symbols=20_000, max_symbols=20_000, batch=20_000)
    else:
        mc = dict(min_errors=400, min_symbols=100_000, max_symbols=600_000, batch=100_000)
        mc_small = dict(min_errors=400, min_symbols=200_000, max_symbols=300_000, batch=100_000)
    force = args.force or args.quick
    ber, robust, alpha, complexity = {}, {}, None, None
    for key in ("main", "spec", "qpsk"):
        if f"ber_{key}" in args.only:
            ber[key] = exp_ber(key, mc, force, log)
    if "alpha" in args.only:
        alpha = exp_alpha(mc_small, force, args.quick, log)
    if "robust_snr" in args.only:
        robust["robust_snr"] = exp_robust(
            "robust_snr", {}, [("axisnet", AXIS + " (trained 0-60 dB)"),
                               ("axisnet_snr20_30", AXIS + " (trained 20-30 dB)")],
            "Robustness to the training SNR range (64/256-QAM, alpha1 = 0.9844)", mc, force, log,
            shade=(20.0, 30.0, "20-30 dB training band"))
    if "robust_rician" in args.only:
        robust["robust_rician"] = exp_robust(
            "robust_rician", {"fading": "rician", "rician_k_db": 10.0}, [("axisnet", AXIS + " (trained on Rayleigh)")],
            "Channel mismatch: Rayleigh-trained detectors tested on Rician K = 10 dB", mc, force, log)
    if "robust_csi" in args.only:
        robust["robust_csi"] = exp_robust(
            "robust_csi", {"csi": "ls", "n_pilots": 1},
            [("axisnet", AXIS + " (trained with perfect CSI)"), ("axisnet_ls1", AXIS + " (trained with LS CSI)")],
            "Imperfect CSI: single-pilot least-squares channel estimates", mc, force, log,
            perfect_csi_reference=True,
            note="All four detectors (using the LS estimate) lie on top of each other; "
                 "dotted: the same system with perfect CSI.")
    if "complexity" in args.only:
        complexity = exp_complexity(force, log)
    if "training" in args.only:
        exp_training()
    # fill the summary with every cached result that exists
    for key in ("main", "spec", "qpsk"):
        if key not in ber and (RESULTS / f"p4_ber_{key}.json").exists():
            ber[key] = load_json(RESULTS / f"p4_ber_{key}.json")
    for name in ("robust_snr", "robust_rician", "robust_csi"):
        if name not in robust and (RESULTS / f"p4_{name}.json").exists():
            robust[name] = load_json(RESULTS / f"p4_{name}.json")
    if alpha is None and (RESULTS / "p4_alpha.json").exists():
        alpha = load_json(RESULTS / "p4_alpha.json")
    if complexity is None and (RESULTS / "p4_complexity.json").exists():
        complexity = load_json(RESULTS / "p4_complexity.json")
    summary_tables(ber, alpha, robust, complexity, log)


if __name__ == "__main__":
    main()
