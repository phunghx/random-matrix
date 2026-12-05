#!/usr/bin/env python3
"""Downstream pattern-recognition demonstrations (Pattern Recognition major revision,
R#2: "at least one downstream application beyond a spectral metric").

Two demos, both under ORGANIC additive noise with a known floor (the paper's
deployment setting): the clean matrix is stored at low precision
(stochastic-rounding quantization, round-off N = C - S additive by construction,
floor var_mu = n*delta^2/6 known from the step).

1. MNIST KRR: variance-normalized linear-kernel training Gram G; observed C =
   quantize(G, bits); each method reconstructs Xi = U diag(lam_hat) U^T from C's
   eigendecomposition; KRR is fit on the reconstructed Gram (gamma by CV on that
   Gram, each method tunes its own) and scored on held-out digits.
2. WDBC LDA: training covariance of standardized UCI Wisconsin breast cancer
   features, quantized the same way; the shared covariance in Mahalanobis scoring
   is replaced by the deconvolved Xi.

Every method sees the SAME observed object; the clean matrix (oracle) is the
reference upper bound.

Usage: python experiments/scripts/run_downstream.py --config experiments/configs/downstream.yaml
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.downstream import krr_demo, lda_demo                       # noqa: E402
from src.runenv import env_text                              # noqa: E402


def mnist_split(n_tr, n_te, seed, root):
    """Standardized train/test features (training statistics) + labels."""
    from torchvision import datasets
    ds_tr = datasets.MNIST(root=root, train=True, download=False)
    ds_te = datasets.MNIST(root=root, train=False, download=False)
    rng = np.random.RandomState(seed)
    idx_tr = rng.choice(len(ds_tr.data), size=n_tr, replace=False)
    idx_te = rng.choice(len(ds_te.data), size=n_te, replace=False)
    # torchvision returns (n, 28, 28); KRR needs 2-D rows (n, 784) -- a 3-D
    # input would make `x @ x.T` a batched product, not the Gram matrix.
    x_tr = ds_tr.data[idx_tr].numpy().reshape(-1, 28 * 28).astype(float) / 255.0
    x_te = ds_te.data[idx_te].numpy().reshape(-1, 28 * 28).astype(float) / 255.0
    y_tr = ds_tr.targets[idx_tr].numpy()
    y_te = ds_te.targets[idx_te].numpy()
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd[sd == 0] = 1.0
    return ((x_tr - mu) / sd, (x_te - mu) / sd, y_tr, y_te)


def wdbc_split(frac_tr, seed):
    """Standardized train/test split of the UCI Wisconsin breast cancer features."""
    from src.ucidata import load_wdbc, standardize
    X, y = load_wdbc()
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X))
    k = int(frac_tr * len(X))
    xtr, xte = X[perm[:k]], X[perm[k:]]
    ytr, yte = y[perm[:k]], y[perm[k:]]
    return standardize(xtr, xte), ytr, yte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    hcfg = cfg["hive"]
    seeds = cfg["seeds"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(seeds) + "\n")

    t0 = time.time()
    rows = []

    if cfg.get("mnist", True):
        m = cfg["mnist_cfg"]
        root = os.environ.get("MNIST_ROOT", os.path.expanduser("~/datasets"))
        print(f"MNIST KRR: n_tr={m['n_tr']} bits={m['bits']} x {len(seeds)} seeds", flush=True)
        for seed in seeds:
            x_tr, x_te, y_tr, y_te = mnist_split(m["n_tr"], m["n_te"], seed, root)
            for bits in m["bits"]:
                accs = krr_demo(x_tr, x_te, y_tr, y_te, bits, hcfg, device, seed)
                for method, acc in accs.items():
                    rows.append({"demo": "mnist_krr", "n": m["n_tr"], "bits": bits,
                                 "method": method, "seed": seed, "acc": acc})
                print(f"[{time.time()-t0:7.1f}s] seed={seed} bits={bits} "
                      + " ".join(f"{k}={v:.3f}" for k, v in accs.items()), flush=True)

    if cfg.get("wdbc", True):
        w = cfg["wdbc_cfg"]
        print(f"WDBC LDA: bits={w['bits']} x {len(seeds)} seeds", flush=True)
        for seed in seeds:
            (xtr, xte), ytr, yte = wdbc_split(w["frac_train"], seed)
            for bits in w["bits"]:
                accs = lda_demo(xtr, ytr, xte, yte, bits, hcfg, device, seed)
                for method, acc in accs.items():
                    rows.append({"demo": "wdbc_lda", "n": int(len(xtr)), "bits": bits,
                                 "method": method, "seed": seed, "acc": acc})
                print(f"[{time.time()-t0:7.1f}s] seed={seed} bits={bits} "
                      + " ".join(f"{k}={v:.3f}" for k, v in accs.items()), flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["demo n bits method seed acc"]
    for r in rows:
        lines.append(f"{r['demo']} {r['n']} {r['bits']} {r['method']} {r['seed']} "
                     f"{r['acc']:.6f}")
    (data_dir / cfg.get("dat_name", "downstream.dat")).write_text("\n".join(lines) + "\n")

    # per (demo, method) mean +/- std
    print("\n--- mean +/- std test accuracy per (demo, method) ---")
    demos = sorted({(r["demo"], r["n"], r["bits"]) for r in rows})
    for demo, n, bits in demos:
        methods = sorted({r["method"] for r in rows if (r["demo"], r["n"], r["bits"])
                          == (demo, n, bits)})
        for method in methods:
            accs = [r["acc"] for r in rows if (r["demo"], r["n"], r["bits"], r["method"])
                    == (demo, n, bits, method)]
            print(f"{demo} n={n} bits={bits} {method:8} {np.mean(accs):.4f} "
                  f"+/- {np.std(accs):.4f}")
    print(f"results: {outdir}\nDONE")


if __name__ == "__main__":
    main()
