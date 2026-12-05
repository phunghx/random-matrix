#!/usr/bin/env python3
"""Variance-estimation error propagation (Pattern Recognition major revision, R#1).

Setup. The deconvolvers assume the noise variance sigma^2. In deployment sigma^2 comes
from a known noise floor (the organic-quantization section) or a calibration sample; if
that estimate is off, how much does deconvolution degrade? This experiment answers it
with a controlled mismatch sweep.

Why a sweep, not a spectrum-only estimator. sigma^2 is NOT identifiable from the
observed spectrum alone: free additive convolution with a semicircle of variance sigma^2
adds sigma^2 to the second free cumulant (equivalently sigma^2*w to the R-transform) and
nothing to any other free cumulant, so a single spectrum fixes only var(S) + sigma^2, and
no statistic of the free-convolution law separates the two. (The early "width rule"
(span(nu) - span(lam_free))/4 that a draft of this experiment used is additionally wrong:
the support of the free sum is not the Minkowski sum of the two supports.) The sweep
therefore parameterizes the estimation error directly: observe once at the true sigma^2,
deconvolve the SAME observation at sigma_tilde^2 = ratio * sigma^2 -- exactly the
deployment situation.

Grid: ratio in {0.5, 0.75, 1.0, 1.25, 1.5} x method {free, phi_inf_8, findeconv_8} x
signal x n x seeds. The observed spectrum is drawn once per seed and shared across all
ratios and methods (fair comparison).

Usage: python experiments/scripts/run_var_est.py --config experiments/configs/var_est.yaml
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
from src.horn_sampling import observed_matrix, sample_observed  # noqa: E402
from src.noise_var import noise_var_from_replicates            # noqa: E402
from src.free_deconv import free_additive_deconv               # noqa: E402
from src.phi_inf_iteration import phi_inf_deconv               # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402

METHODS = ("free", "phi_inf_8", "findeconv_8")


def deconvolve(nu, var, method, n_iters, alpha, n_samples, device, seed):
    """One deconvolution of `nu` assuming noise variance `var`, by `method`."""
    if method == "free":
        return free_additive_deconv(nu, var)
    if method == "phi_inf_8":
        lam, _ = phi_inf_deconv(nu, var, n_iters=n_iters, alpha=alpha)
        return lam
    if method == "findeconv_8":
        lam, _ = hive_deconv(nu, var, n_iters=n_iters, alpha=alpha, n_samples=n_samples,
                             device=device, seed=seed)
        return lam
    raise ValueError(f"unknown method: {method}")


def sweep_cell(signal, n, var_true, ratio_grid, seeds, n_iters, alpha, n_samples,
               device):
    """One (signal, n, var_true) cell: mean +/- std W1 per (method, ratio).

    The observed spectrum is drawn once per seed (fixed signal rng + noise seed) and
    shared across all ratios and methods. Returns {method: {ratio: {"w1_mean","w1_std"}}}.
    """
    errs = {m: {r: [] for r in ratio_grid} for m in METHODS}
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 11)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, var_true, device=device, seed=6000 + seed)
        for r in ratio_grid:
            var_tilde = r * var_true
            for m in METHODS:
                lam = deconvolve(nu, var_tilde, m, n_iters, alpha, n_samples, device,
                                 seed=9000 + seed)
                errs[m][r].append(wasserstein1_sorted(lam, lam_true))
    return {m: {r: {"w1_mean": float(np.mean(v)), "w1_std": float(np.std(v))}
                for r, v in ratios.items()} for m, ratios in errs.items()}


def replicate_cell(signal, n, var_true, seeds, n_iters, alpha, n_samples, device):
    """sigma^2 estimated from a second independent noisy copy of the same signal
    (src.noise_var); each method then deconvolves the sweep's own observation (same seeds,
    so the same nu as sweep_cell) with that estimate."""
    errs, ratios = {m: [] for m in METHODS}, []
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 11)
        lam_true = planted_spectrum(n, signal, rng)
        c1 = observed_matrix(lam_true, var_true, device=device, seed=6000 + seed)
        c2 = observed_matrix(lam_true, var_true, device=device, seed=16000 + seed)
        var_hat = noise_var_from_replicates(c1, c2)
        ratios.append(var_hat / var_true)
        nu = np.sort(np.linalg.eigvalsh(c1))[::-1]
        for m in METHODS:
            lam = deconvolve(nu, var_hat, m, n_iters, alpha, n_samples, device,
                             seed=9000 + seed)
            errs[m].append(wasserstein1_sorted(lam, lam_true))
    return {"ratio_mean": float(np.mean(ratios)), "ratio_std": float(np.std(ratios)),
            "methods": {m: {"w1_mean": float(np.mean(v)), "w1_std": float(np.std(v))}
                        for m, v in errs.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    signals, ns = cfg["signals"], cfg["ns"]
    var_true, ratios = cfg["var"], cfg["ratios"]
    seeds = cfg["seeds"]
    n_iters, alpha, n_samples = cfg["n_iters"], cfg["alpha"], cfg["n_samples"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    t0 = time.time()
    print(f"variance-mismatch sweep: {len(signals)} signals x {len(ns)} n x "
          f"{len(ratios)} ratios x {len(METHODS)} methods x {len(seeds)} seeds "
          f"(sigma^2={var_true}, iters={n_iters}, m={n_samples})", flush=True)
    grid = {}
    for sig in signals:
        for n in ns:
            cell = sweep_cell(sig, n, var_true, ratios, seeds, n_iters, alpha,
                              n_samples, device)
            grid[f"{sig},{n}"] = cell
            for m in METHODS:
                row = " ".join(f"{r}:{cell[m][r]['w1_mean']:.4f}" for r in ratios)
                print(f"[{time.time()-t0:7.1f}s] {sig} n={n:4} {m:14} {row}", flush=True)

    replicate = {}
    if cfg.get("replicate", False):
        for sig in signals:
            for n in ns:
                rc = replicate_cell(sig, n, var_true, seeds, n_iters, alpha, n_samples,
                                    device)
                replicate[f"{sig},{n}"] = rc
                row = " ".join(f"{m}:{v['w1_mean']:.4f}" for m, v in rc["methods"].items())
                print(f"[{time.time()-t0:7.1f}s] {sig} n={n:4} replicate "
                      f"ratio={rc['ratio_mean']:.4f}+-{rc['ratio_std']:.4f} {row}", flush=True)

    grid_json = {k: {m: {str(r): v for r, v in ratios.items()} for m, ratios in cell.items()}
                 for k, cell in grid.items()}
    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "grid": grid_json, "replicate": replicate}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["signal n method ratio w1 w1_std"]
    for key, cell in grid.items():
        sig, n = key.split(",")
        for m in METHODS:
            for r in ratios:
                v = cell[m][r]
                lines.append(f"{sig} {n} {m} {r} {v['w1_mean']:.6f} {v['w1_std']:.6f}")
    (data_dir / "var_est.dat").write_text("\n".join(lines) + "\n")
    if replicate:
        rl = ["signal n method ratio_mean ratio_std w1 w1_std"]
        for key, rc in replicate.items():
            sig, n = key.split(",")
            for m, v in rc["methods"].items():
                rl.append(f"{sig} {n} {m} {rc['ratio_mean']:.6f} {rc['ratio_std']:.6f} "
                          f"{v['w1_mean']:.6f} {v['w1_std']:.6f}")
        (data_dir / "var_est_replicate.dat").write_text("\n".join(rl) + "\n")

    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
