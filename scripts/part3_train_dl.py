"""Part 3 - Generate the dataset, train one neural detector and test it.

Examples
--------
    python scripts/part3_train_dl.py --scenario main --model axisnet
    python scripts/part3_train_dl.py --scenario spec --model mlp_spec
    python scripts/part3_train_dl.py --scenario main --model axisnet --name axisnet_snr20_30 --snr-min 20 --snr-max 30
    python scripts/part3_train_dl.py --scenario main --model axisnet --name axisnet_ls4 --csi ls --n-pilots 4
    python scripts/part3_train_dl.py --scenario qpsk --model mlp_spec --quick

Outputs: models/<scenario>/<name>.pt (+ .json with history and test metrics),
datasets cached in data/, log in logs/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neurowave.detection import BitwiseMAPDetector, SICDetector  # noqa: E402
from neurowave.dl import (DeepSICDetector, DetectionDataset, NeuralBitDetector, TrainConfig,  # noqa: E402
                          build_model, generate_dataset, save_checkpoint, train_bitwise, train_deepsic)
from neurowave.dl.zoo import MODEL_SPECS, model_kwargs_for  # noqa: E402
from neurowave.scenarios import get_scenario  # noqa: E402
from neurowave.utils import DATA, LOGS, MODELS, make_logger  # noqa: E402


def dataset_path(scenario, n, snr, csi, n_pilots, seed) -> Path:
    """Cache path for a training dataset (scenario/size/SNR/CSI/seed tag)."""
    tag = f"{scenario}_n{n}_snr{snr[0]:g}-{snr[1]:g}_{csi}{n_pilots if csi == 'ls' else ''}_s{seed}"
    return DATA / f"{tag}.npz"


def load_or_generate(scenario, config, n, snr, csi, n_pilots, seed, log, cache=True) -> DetectionDataset:
    """Load a cached dataset or generate and cache it."""
    path = dataset_path(scenario, n, snr, csi, n_pilots, seed)
    if cache and path.exists():
        log(f"loading dataset {path.name}")
        return DetectionDataset.load(path)
    t = time.time()
    ds = generate_dataset(config, n, snr, seed=seed, csi=csi, n_pilots=n_pilots)
    log(f"generated {n} samples in {time.time() - t:.1f}s")
    if cache:
        ds.save(path)
        log(f"saved dataset to {path}")
    return ds


def test_metrics(detectors, test: DetectionDataset) -> dict:
    """BER of each detector on the held-out test split (SNR spread over the training range)."""
    y = test.y.astype(np.complex128)
    h = test.h_est.astype(np.complex128)
    nv = test.noise_var.astype(np.float64)
    out = {}
    for det in detectors:
        b1, b2 = det.detect(y, h, nv)
        out[det.name] = {"ber1": float(np.mean(b1 != test.bits1)), "ber2": float(np.mean(b2 != test.bits2))}
    return out


def main(argv=None):
    """CLI entry point: generate data, train one detector, test and checkpoint it."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="main")
    p.add_argument("--model", default="axisnet", choices=sorted(MODEL_SPECS))
    p.add_argument("--name", default=None, help="checkpoint name (default: model name)")
    p.add_argument("--n-samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--snr-min", type=float, default=None)
    p.add_argument("--snr-max", type=float, default=None)
    p.add_argument("--csi", default="perfect", choices=["perfect", "ls"])
    p.add_argument("--n-pilots", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--no-cache", action="store_true", help="do not cache the dataset in data/")
    p.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    args = p.parse_args(argv)

    sc = get_scenario(args.scenario)
    spec = MODEL_SPECS[args.model]
    name = args.name or args.model
    log = make_logger(LOGS / ("quick" if args.quick else "") / f"train_{args.scenario}_{name}.log")
    if args.quick:                       # smoke run: tiny data, two epochs, whatever else was asked
        n, epochs = 60_000, 2
    else:
        n = args.n_samples or spec.n_samples
        epochs = args.epochs or spec.epochs
    snr = (args.snr_min if args.snr_min is not None else sc.snr_train_db[0],
           args.snr_max if args.snr_max is not None else sc.snr_train_db[1])
    torch.set_num_threads(args.threads)
    log(f"=== scenario={sc.key} ({sc.config.describe()})  model={args.model} -> {name}")
    log(f"    samples={n} epochs={epochs} SNR={snr} dB csi={args.csi} pilots={args.n_pilots} seed={args.seed}")

    ds = load_or_generate(sc.key, sc.config, n, snr, args.csi, args.n_pilots, args.seed, log,
                          cache=not (args.no_cache or args.quick))
    train, val, test = ds.split((0.8, 0.1, 0.1))
    log(f"    split: train={len(train)} val={len(val)} test={len(test)}")

    input_std = None
    if spec.kwargs.get("input_kind") == "no_csi":
        input_std = float(np.std(np.concatenate([train.y.real, train.y.imag])))
    kwargs = model_kwargs_for(spec, sc.config, input_std)
    torch.manual_seed(args.seed)
    model = build_model(spec.kind, **kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"    {spec.display_name}: {n_params} parameters  ({spec.description})")

    cfg = TrainConfig(epochs=epochs, batch_size=spec.batch_size, lr=spec.lr, patience=spec.patience,
                      seed=args.seed, threads=args.threads, max_minutes=args.max_minutes)
    if spec.kind == "deepsic":
        history = train_deepsic(model, train, val, cfg, log, name)
        det = DeepSICDetector(model, sc.config, spec.display_name)
    else:
        history = train_bitwise(model, train, val, cfg, log, name)
        det = NeuralBitDetector(model, sc.config, spec.display_name)

    refs = [SICDetector(sc.config), BitwiseMAPDetector(sc.config), det]
    metrics = test_metrics(refs, test)
    for k, v in metrics.items():
        log(f"    test BER  {k:28s} U1={v['ber1']:.4e}  U2={v['ber2']:.4e}")

    meta = {
        "display_name": spec.display_name if name == args.model else f"{spec.display_name} [{name}]",
        "model_variant": args.model, "description": spec.description, "scenario": sc.key,
        "n_params": n_params, "n_samples": n, "split": [len(train), len(val), len(test)],
        "snr_train_db": list(snr), "csi": args.csi, "n_pilots": args.n_pilots, "seed": args.seed,
        "train_config": {"epochs": epochs, "batch_size": spec.batch_size, "lr": spec.lr,
                         "patience": spec.patience},
        "history": history, "test_metrics": metrics,
    }
    path = (MODELS / "quick" if args.quick else MODELS) / sc.key / f"{name}.pt"
    save_checkpoint(path, model, spec.kind, kwargs, sc.config, meta)
    log(f"    saved {path}")
    return path


if __name__ == "__main__":
    main()
