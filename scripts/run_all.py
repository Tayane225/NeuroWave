"""Reproduce every result of the project end to end.

    python scripts/run_all.py                 # everything (several hours on a laptop CPU)
    python scripts/run_all.py --stage train   # only the neural-network training queue
    python scripts/run_all.py --stage part1 part2
    python scripts/run_all.py --quick         # smoke run of the whole pipeline (minutes)

Stages: part1 (system checks), part2 (SIC baseline + theory), train (Part 3 queue),
part4 (evaluation, figures, tables). Training skips checkpoints that already exist
unless --retrain is given.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# (scenario, model variant, checkpoint name, extra CLI args) - most important first.
TRAIN_PLAN = [
    ("qpsk", "mlp_spec", "mlp_spec", ["--n-samples", "300000", "--epochs", "10"]),
    ("qpsk", "axisnet", "axisnet", ["--n-samples", "300000", "--epochs", "10"]),
    ("main", "mlp_spec", "mlp_spec", []),
    ("main", "axisnet", "axisnet", []),
    ("spec", "mlp_spec", "mlp_spec", []),
    ("spec", "axisnet", "axisnet", ["--n-samples", "1250000", "--epochs", "24"]),
    ("main", "deepsic", "deepsic", []),
    ("spec", "deepsic", "deepsic", []),
    ("main", "mlp_nocsi", "mlp_nocsi", []),
    ("main", "mlp_large", "mlp_large", []),
    ("main", "axisnet_nofourier", "axisnet_nofourier", []),
    ("a090", "axisnet", "axisnet", []),
    ("a095", "axisnet", "axisnet", []),
    ("main", "axisnet", "axisnet_snr20_30", ["--snr-min", "20", "--snr-max", "30"]),
    ("main", "axisnet", "axisnet_ls1", ["--csi", "ls", "--n-pilots", "1"]),
]


def run(cmd: list[str]) -> None:
    """Run one pipeline stage as a subprocess with timing output."""
    print(">>", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, check=True, cwd=ROOT)
    print(f"<< done in {(time.time() - t) / 60:.1f} min", flush=True)


def stage_train(quick: bool, retrain: bool) -> None:
    """Train every missing checkpoint of the training queue."""
    for scenario, model, name, extra in TRAIN_PLAN:
        ckpt = ROOT / "models" / ("quick" if quick else "") / scenario / f"{name}.pt"
        if ckpt.exists() and not retrain:
            print(f"-- skip {ckpt.relative_to(ROOT)} (exists)")
            continue
        cmd = [PY, "scripts/part3_train_dl.py", "--scenario", scenario, "--model", model, "--name", name, *extra]
        if quick:
            cmd.append("--quick")
        run(cmd)


def main() -> None:
    """CLI entry point: reproduce the full pipeline stage by stage."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+", default=["part1", "part2", "train", "part4"],
                   choices=["part1", "part2", "train", "part4"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--retrain", action="store_true")
    args = p.parse_args()
    q = ["--quick"] if args.quick else []
    for stage in args.stage:
        print(f"\n######## stage {stage}", flush=True)
        if stage == "part1":
            run([PY, "scripts/part1_system_checks.py", *q])
        elif stage == "part2":
            run([PY, "scripts/part2_sic_baseline.py", *q])
        elif stage == "train":
            stage_train(args.quick, args.retrain)
        elif stage == "part4":
            run([PY, "scripts/part4_evaluate.py", *q])


if __name__ == "__main__":
    main()
