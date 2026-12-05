#!/usr/bin/env python3
"""B-b ablation -- sigma^2 (var_mu) x n_iters interaction for HiveDeconv.

Measures the early-stopping U-curve at several noise levels to test whether the elbow is
noise-dependent and whether the n_iters=8 default stays near-optimal as sigma^2 grows.
Same fixed signal/n/alpha/m and seeding scheme as run_ablation.py, so the var_mu=0.5 column
reproduces the signed-off single-noise U-curve as a consistency check.

Usage: python experiments/scripts/run_abl_sigma_iters.py --config experiments/configs/abl_sigma_iters.yaml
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

from src.signals import planted_spectrum                       # noqa: E402
from src.horn_sampling import sample_observed                  # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402


def mean_w1(signal, n, var_mu, seeds, n_iters, alpha, n_samples, device):
    """Mean +/- std W1 of HiveDeconv vs the planted spectrum (same seeding as run_ablation.py)."""
    errs = []
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 7)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
        lam, _ = hive_deconv(nu, var_mu, n_iters=n_iters, alpha=alpha,
                             n_samples=n_samples, device=device, seed=8000 + seed)
        errs.append(wasserstein1_sorted(lam, lam_true))
    return float(np.mean(errs)), float(np.std(errs))


def compute_grid(signal, n, var_grid, n_iters_grid, alpha, n_samples, seeds, device):
    """Return {var_mu: [{n_iters, w1_mean, w1_std}, ...]} over the full 2D sweep."""
    grid = {}
    for var in var_grid:
        rows = []
        for ni in n_iters_grid:
            m, s = mean_w1(signal, n, var, seeds, ni, alpha, n_samples, device)
            rows.append({"n_iters": ni, "w1_mean": m, "w1_std": s})
        grid[var] = rows
    return grid


def per_sigma_optima(grid, default_iters):
    """Per sigma^2: argmin-n_iters, its W1, and ratio of the default operating point to it."""
    out = {}
    for var, rows in grid.items():
        best = min(rows, key=lambda r: r["w1_mean"])
        default = next(r for r in rows if r["n_iters"] == default_iters)
        out[var] = {"best_n_iters": best["n_iters"], "best_w1": best["w1_mean"],
                    "default_w1": default["w1_mean"],
                    "default_ratio": default["w1_mean"] / best["w1_mean"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    sig, n, alpha = cfg["signal"], cfg["n"], cfg["alpha"]
    n_samples, seeds = cfg["n_samples"], cfg["seeds"]
    var_grid, n_iters_grid = cfg["var_grid"], cfg["n_iters_grid"]
    default_iters = cfg["default_n_iters"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    t0 = time.time()
    print(f"sigma^2 x n_iters sweep: {len(var_grid)} x {len(n_iters_grid)} x {len(seeds)} seeds "
          f"(signal={sig}, n={n}, alpha={alpha}, m={n_samples})", flush=True)
    grid = {}
    for var in var_grid:
        rows = []
        for ni in n_iters_grid:
            m, s = mean_w1(sig, n, var, seeds, ni, alpha, n_samples, device)
            rows.append({"n_iters": ni, "w1_mean": m, "w1_std": s})
            print(f"[{time.time()-t0:6.1f}s] var={var:5} n_iters={ni:3} W1={m:.4f}", flush=True)
        grid[var] = rows

    optima = per_sigma_optima(grid, default_iters)
    print("\n--- per-sigma^2 elbow & default robustness ---")
    for var in var_grid:
        o = optima[var]
        print(f"var={var:5}: best n_iters={o['best_n_iters']:3} (W1={o['best_w1']:.4f}); "
              f"default(8) W1={o['default_w1']:.4f}  ratio={o['default_ratio']:.3f}", flush=True)

    # JSON keys must be strings; store the grid keyed by var as a string.
    grid_json = {str(v): rows for v, rows in grid.items()}
    optima_json = {str(v): o for v, o in optima.items()}
    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "grid": grid_json, "optima": optima_json,
         "default_n_iters": default_iters}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["var n_iters w1 w1_std"]
    for var in var_grid:
        for r in grid[var]:
            lines.append(f"{var} {r['n_iters']} {r['w1_mean']:.6f} {r['w1_std']:.6f}")
    (data_dir / "abl_sigma_iters.dat").write_text("\n".join(lines) + "\n")

    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
