#!/usr/bin/env python3
"""Q8 — HiveDeconv sensitivity to noise-variance mis-estimation, crossed with n_iters.

The observation nu is generated at the TRUE variance; the deconvolution is given an
ASSUMED variance = ratio * true. Sweeps (ratio x n_iters) to test whether
under-estimating sigma^2 stays the safe side across step counts, or whether more damped
steps amplify variance-misspecification.

Usage: python experiments/scripts/run_q8_sigma.py --config experiments/configs/q8.yaml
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

from src.signals import planted_spectrum          # noqa: E402
from src.horn_sampling import sample_observed      # noqa: E402
from src.deconv import hive_deconv                 # noqa: E402
from src.metrics import wasserstein1_sorted        # noqa: E402
from src.runenv import env_text                              # noqa: E402


def mean_w1_mismatch(signal, n, true_var, ratio, seeds, n_iters, alpha,
                     n_samples, device):
    """Mean/std W1 when the observation uses true_var but deconv assumes ratio*true_var."""
    assumed = ratio * true_var
    errs = []
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 7)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, true_var, device=device, seed=5000 + seed)
        lam, _ = hive_deconv(nu, assumed, n_iters=n_iters, alpha=alpha,
                             n_samples=n_samples, device=device, seed=8000 + seed)
        errs.append(wasserstein1_sorted(lam, lam_true))
    return float(np.mean(errs)), float(np.std(errs))


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # pragma: no cover
        return "<unknown>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    sig, n, true_var, seeds = cfg["signal"], cfg["n"], cfg["true_var"], cfg["seeds"]
    alpha, n_samples = cfg["alpha"], cfg["n_samples"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    t0 = time.time()
    grid = []  # one row per (ratio, n_iters)
    for ratio in cfg["ratio_grid"]:
        for ni in cfg["n_iters_grid"]:
            m, s = mean_w1_mismatch(sig, n, true_var, ratio, seeds, ni, alpha,
                                    n_samples, device)
            grid.append({"ratio": ratio, "n_iters": ni, "w1_mean": m, "w1_std": s})
            print(f"[{time.time()-t0:6.1f}s] ratio={ratio:4} n_iters={ni:3} "
                  f"W1={m:.4f} +/- {s:.4f}", flush=True)

    # best n_iters per ratio (does the optimal step count shift with misspecification?)
    best = {}
    for ratio in cfg["ratio_grid"]:
        rows = [r for r in grid if r["ratio"] == ratio]
        b = min(rows, key=lambda r: r["w1_mean"])
        best[ratio] = {"n_iters": b["n_iters"], "w1_mean": b["w1_mean"]}

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "git_commit": git_commit(), "grid": grid, "best_per_ratio": best},
        indent=2))

    # long-format .dat for a pgfplots matrix/heatmap (ratio n_iters w1 w1_std)
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["ratio n_iters w1 w1_std"]
    for r in grid:
        lines.append(f"{r['ratio']:.4f} {r['n_iters']} {r['w1_mean']:.6f} {r['w1_std']:.6f}")
    (data_dir / "q8_sigma_niters.dat").write_text("\n".join(lines) + "\n")

    blines = ["ratio best_n_iters best_w1"]
    for ratio in cfg["ratio_grid"]:
        blines.append(f"{ratio:.4f} {best[ratio]['n_iters']} {best[ratio]['w1_mean']:.6f}")
    (data_dir / "q8_best_niters.dat").write_text("\n".join(blines) + "\n")

    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
