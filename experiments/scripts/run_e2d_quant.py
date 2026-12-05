#!/usr/bin/env python3
"""E2d (M3) -- spectrum recovery under ORGANIC additive noise: low-precision quantization.

Unlike E1/E2 (GUE noise we inject) and unlike E2c (Wishart minibatch noise), here the noise
arises from a real, ubiquitous operation: quantizing a matrix to b bits. Signal S is a real,
variance-normalized ML Gram matrix; observation C = stochastic_quantize(S, bits). The round-off
N = C - S is additive by construction, symmetric, zero-mean, with a KNOWN noise floor
var_mu = n * Delta^2/6 (the "known quantization noise floor" additive setting). We recover
spec(S) from spec(C) with HiveDeconv (assuming that known floor), free deconv, and naive,
sweeping bit-width to trace where the finite-n correction pays.

Usage: python3 experiments/scripts/run_e2d_quant.py --config experiments/configs/e2d.yaml
"""
import argparse
import json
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

from src.ml_matrices import kernel_gram_matrix, weight_gram_matrix          # noqa: E402
from src.quantize import stochastic_quantize, quantization_var_mu           # noqa: E402
from src.free_deconv import free_additive_deconv                           # noqa: E402
from src.deconv import hive_deconv                                          # noqa: E402
from src.metrics import wasserstein1_sorted, topk_eig_rmse                  # noqa: E402
from src.runenv import env_text                              # noqa: E402


def signal_matrix(kind, n, seed, cfg, dataset):
    if kind.startswith("kernel_"):
        return kernel_gram_matrix(n, kind=kind.split("_", 1)[1], seed=seed, dataset=dataset)
    if kind == "weight_gram":
        return weight_gram_matrix(hidden=cfg["weight_hidden"],
                                  epochs=cfg["weight_epochs"], seed=seed, dataset=dataset)
    raise ValueError(kind)


def centered_spectrum(M):
    ev = np.sort(np.linalg.eigvalsh(M))[::-1].copy()
    return ev - ev.mean()


def eval_cell(kind, n, bits, seeds, hcfg, device, cfg, dataset):
    w = {"hive": [], "free": [], "naive": []}
    tk = {"hive": [], "free": [], "naive": []}
    var_mus, oracle_vars = [], []
    for seed in seeds:
        S = signal_matrix(kind, n, seed, cfg, dataset)
        nn = S.shape[0]
        lam_true = centered_spectrum(S)
        rng = np.random.default_rng(9001 + seed)
        C, delta = stochastic_quantize(S, bits=bits, rng=rng)
        var_mu = quantization_var_mu(delta, nn)                  # KNOWN floor (no oracle)
        off = ~np.eye(nn, dtype=bool)
        oracle_vars.append(float(nn * (C - S)[off].var()))       # sanity only, not used
        var_mus.append(var_mu)
        nu = centered_spectrum(C)
        lam_free = free_additive_deconv(nu, var_mu)
        lam_hive, _ = hive_deconv(nu, var_mu, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"],
                                  n_samples=hcfg["n_samples"], device=device, seed=8000 + seed)
        k = max(1, nn // 8)
        for name, est in (("hive", lam_hive), ("free", lam_free), ("naive", nu)):
            w[name].append(wasserstein1_sorted(est, lam_true))
            tk[name].append(topk_eig_rmse(est, lam_true, k))
    row = {"signal": kind, "dataset": dataset, "n": n, "bits": bits,
           "var_mu": float(np.mean(var_mus)), "var_mu_oracle": float(np.mean(oracle_vars))}
    for name in w:
        row[f"{name}_w1_mean"] = float(np.mean(w[name]))
        row[f"{name}_w1_std"] = float(np.std(w[name]))
        row[f"{name}_tk_mean"] = float(np.mean(tk[name]))
    row["w1_ratio_hive_free"] = row["hive_w1_mean"] / row["free_w1_mean"]
    row["tk_ratio_hive_free"] = row["hive_tk_mean"] / row["free_tk_mean"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    hcfg, seeds = cfg["hive"], cfg["seeds"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(seeds) + "\n")

    datasets = cfg.get("datasets", ["mnist"])
    cells = [(ds, f"kernel_{k}", n)
             for ds in datasets for k in cfg["kernels"] for n in cfg["kernel_ns"]]
    cells += [(ds, "weight_gram", cfg["weight_hidden"]) for ds in datasets]

    rows, t0 = [], time.time()
    for ds, kind, n in cells:
        for bits in cfg["bits"]:
            r = eval_cell(kind, n, bits, seeds, hcfg, device, cfg, dataset=ds)
            rows.append(r)
            print(f"[{time.time()-t0:6.1f}s] {ds:7} {kind:14} n={r['n']:4} bits={bits} "
                  f"var_mu={r['var_mu']:.3f} (oracle {r['var_mu_oracle']:.3f}) "
                  f"hive={r['hive_w1_mean']:.4f} free={r['free_w1_mean']:.4f} "
                  f"naive={r['naive_w1_mean']:.4f} ratio={r['w1_ratio_hive_free']:.3f}",
                  flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}, indent=2))

    # figure data: W1 vs bits per signal (largest available n)
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for ds, kind in sorted(set((d, k) for d, k, _ in cells)):
        sub = [r for r in rows if r["dataset"] == ds and r["signal"] == kind]
        nmax = max(r["n"] for r in sub)
        sub = [r for r in sub if r["n"] == nmax]
        lines = ["bits var_mu hive_w1 hive_w1_std free_w1 free_w1_std naive_w1 ratio"]
        for r in sorted(sub, key=lambda r: r["bits"]):
            lines.append(f"{r['bits']} {r['var_mu']:.6f} {r['hive_w1_mean']:.6f} "
                         f"{r['hive_w1_std']:.6f} {r['free_w1_mean']:.6f} {r['free_w1_std']:.6f} "
                         f"{r['naive_w1_mean']:.6f} {r['w1_ratio_hive_free']:.6f}")
        fname = f"e2d_{kind}.dat" if ds == "mnist" else f"e2d_{ds}_{kind}.dat"
        (data_dir / fname).write_text("\n".join(lines) + "\n")

    wins = sum(1 for r in rows if r["w1_ratio_hive_free"] < 1.0)
    print(f"\nE2d (M3, organic quantization noise): HiveDeconv W1 < free in {wins}/{len(rows)} cells.")
    print(f"results: {outdir}")


if __name__ == "__main__":
    main()
