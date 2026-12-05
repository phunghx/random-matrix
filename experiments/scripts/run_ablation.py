#!/usr/bin/env python3
"""Ablation — HiveDeconv estimator-hyperparameter sensitivity (n_iters, alpha, n_samples).

Confirms the bias-correction regime: few damped steps win; iterating to convergence
overfits the single noisy observation. Signal = low-rank (structured), var_mu = 0.5.

Usage: python experiments/scripts/run_ablation.py --config experiments/configs/abl.yaml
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
from src.free_deconv import free_additive_deconv               # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402


def mean_w1(signal, n, var_mu, seeds, n_iters, alpha, n_samples, device,
            warm_start=True):
    errs = []
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 7)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
        lam, _ = hive_deconv(nu, var_mu, n_iters=n_iters, alpha=alpha,
                             n_samples=n_samples, device=device, seed=8000 + seed,
                             warm_start=warm_start)
        errs.append(wasserstein1_sorted(lam, lam_true))
    return float(np.mean(errs)), float(np.std(errs))


def mean_free_w1(signal, n, var_mu, seeds, eta):
    """Mean free-deconvolution W1 at regularizer eta (None = default span/n). For m1."""
    errs = []
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 7)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, var_mu, device="cpu", seed=5000 + seed)
        lam = free_additive_deconv(nu, var_mu, eta=eta)
        errs.append(wasserstein1_sorted(lam, lam_true))
    return float(np.mean(errs)), float(np.std(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    sig, n, var_mu, seeds = cfg["signal"], cfg["n"], cfg["var_mu"], cfg["seeds"]
    fx = cfg["fixed"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    # free-deconv reference (n_iters=0 returns the warm start)
    free_w1, _ = mean_w1(sig, n, var_mu, seeds, 0, fx["alpha"], fx["n_samples"], device)

    t0 = time.time()
    out = {"free_w1": free_w1, "n_iters": [], "alpha": [], "n_samples": []}

    print(f"free (warm start) W1 = {free_w1:.4f}\n--- sweep n_iters (alpha={fx['alpha']}, "
          f"n_samples={fx['n_samples']}) ---")
    for ni in cfg["n_iters_grid"]:
        m, s = mean_w1(sig, n, var_mu, seeds, ni, fx["alpha"], fx["n_samples"], device)
        out["n_iters"].append({"n_iters": ni, "w1_mean": m, "w1_std": s})
        print(f"[{time.time()-t0:6.1f}s] n_iters={ni:3} W1={m:.4f} (ratio vs free {m/free_w1:.3f})", flush=True)

    print(f"--- sweep alpha (n_iters={fx['n_iters']}, n_samples={fx['n_samples']}) ---")
    for a in cfg["alpha_grid"]:
        m, s = mean_w1(sig, n, var_mu, seeds, fx["n_iters"], a, fx["n_samples"], device)
        out["alpha"].append({"alpha": a, "w1_mean": m, "w1_std": s})
        print(f"[{time.time()-t0:6.1f}s] alpha={a} W1={m:.4f}", flush=True)

    print(f"--- sweep n_samples (n_iters={fx['n_iters']}, alpha={fx['alpha']}) ---")
    for ns in cfg["n_samples_grid"]:
        m, s = mean_w1(sig, n, var_mu, seeds, fx["n_iters"], fx["alpha"], ns, device)
        out["n_samples"].append({"n_samples": ns, "w1_mean": m, "w1_std": s})
        print(f"[{time.time()-t0:6.1f}s] n_samples={ns:5} W1={m:.4f}", flush=True)

    # warm (lambda=lambda_free) vs cold (lambda=nu) initialization at the default [R3.15]
    print(f"--- warm vs cold start (n_iters={fx['n_iters']}, alpha={fx['alpha']}, "
          f"n_samples={fx['n_samples']}) ---")
    out["warm_start"] = []
    for warm in (True, False):
        m, s = mean_w1(sig, n, var_mu, seeds, fx["n_iters"], fx["alpha"],
                       fx["n_samples"], device, warm_start=warm)
        label = "warm" if warm else "cold"
        out["warm_start"].append({"warm_start": warm, "label": label,
                                  "w1_mean": m, "w1_std": s})
        print(f"[{time.time()-t0:6.1f}s] {label:4} start W1={m:.4f}", flush=True)

    # free-deconvolution regularizer eta sensitivity [m1]
    if "eta_grid" in cfg:
        print("--- sweep free-deconv eta (m1; None = default span/n) ---")
        out["eta"] = []
        for eta in cfg["eta_grid"]:
            m, s = mean_free_w1(sig, n, var_mu, seeds, eta)
            label = "auto" if eta is None else f"{eta:g}"
            out["eta"].append({"eta": eta, "label": label, "w1_mean": m, "w1_std": s})
            print(f"[{time.time()-t0:6.1f}s] eta={label:6} free_W1={m:.4f}", flush=True)

    (outdir / "metrics.json").write_text(json.dumps({"config": cfg, **out}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["n_iters w1 w1_std free_ref"]
    for r in out["n_iters"]:
        lines.append(f"{r['n_iters']} {r['w1_mean']:.6f} {r['w1_std']:.6f} {free_w1:.6f}")
    (data_dir / "abl_niters.dat").write_text("\n".join(lines) + "\n")

    wlines = ["label warm_start w1 w1_std free_ref"]
    for r in out["warm_start"]:
        wlines.append(f"{r['label']} {int(r['warm_start'])} {r['w1_mean']:.6f} "
                      f"{r['w1_std']:.6f} {free_w1:.6f}")
    (data_dir / "abl_warmstart.dat").write_text("\n".join(wlines) + "\n")

    if out.get("eta"):
        elines = ["label eta free_w1 free_w1_std"]
        for r in out["eta"]:
            eta_v = -1.0 if r["eta"] is None else float(r["eta"])
            elines.append(f"{r['label']} {eta_v:.6f} {r['w1_mean']:.6f} {r['w1_std']:.6f}")
        (data_dir / "abl_eta.dat").write_text("\n".join(elines) + "\n")
    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
