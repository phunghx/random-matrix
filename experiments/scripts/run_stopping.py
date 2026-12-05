#!/usr/bin/env python3
"""Discrepancy-principle stopping rule (Pattern Recognition major revision, R#4).

Question: can the number of damped steps be chosen from the data, without the per-signal
tuning that the fixed default (8 steps) implies? Rule (Morozov's discrepancy principle):
stop at the first step t with ||nu - F_n(lambda_t)||_2 <= tau * delta_t, where delta_t^2 is
the summed per-eigenvalue variance over the forward map's own Monte-Carlo draws -- at the true
spectrum E||nu - F_n(lambda)||_2^2 equals that sum, so the rule needs no extra input.

Design. The iterates do not depend on the stopping rule (step t always uses seed + t + 1), so
one run of t_max steps per (signal, n, seed) gives the whole W1 curve: the fixed-8 default,
the best fixed step count (argmin of the seed-mean curve; an oracle, since it uses the truth),
and the discrepancy stop for every tau. Seeding follows E1 (signal rng 1000*seed+7,
observation 5000+seed, iteration 8000+seed).

Success criterion (stated before the run): the tau=1 rule's mean W1 is within the seed std of
the best fixed step count in every cell.

Usage: python experiments/scripts/run_stopping.py --config experiments/configs/stopping.yaml
"""
import argparse
import json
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
from src.runenv import env_text                                # noqa: E402

FIXED_DEFAULT = 8


def first_below(ratios, tau):
    """First step whose discrepancy ratio is <= tau; len(ratios) (the last iterate) if none."""
    return next((t for t, r in enumerate(ratios) if r <= tau), len(ratios))


def stopping_cell(signal, n, var, seeds, t_max, alpha, n_samples, taus, device):
    """W1 curve over steps 0..t_max and the discrepancy stop for each tau, over seeds."""
    curves, ratios = [], []
    for seed in seeds:
        lam_true = planted_spectrum(n, signal, np.random.RandomState(1000 * seed + 7))
        nu = sample_observed(lam_true, var, device=device, seed=5000 + seed)
        _, info = hive_deconv(nu, var, n_iters=t_max, alpha=alpha, n_samples=n_samples,
                              device=device, seed=8000 + seed, keep_path=True)
        curves.append([wasserstein1_sorted(lam, lam_true) for lam in info["path"]])
        ratios.append(info["disc_ratio"])
    curves = np.asarray(curves)                     # (seeds, t_max + 1)
    mean, std = curves.mean(axis=0), curves.std(axis=0)
    t_best = int(np.argmin(mean))
    fix = min(FIXED_DEFAULT, t_max)
    disc = {}
    for tau in taus:
        ts = [first_below(r, tau) for r in ratios]
        w = [curves[i, t] for i, t in enumerate(ts)]
        disc[str(float(tau))] = {"t": ts, "w1_mean": float(np.mean(w)),
                                 "w1_std": float(np.std(w))}
    return {"curve_mean": mean.tolist(), "curve_std": std.tolist(),
            "w1_free": float(mean[0]), "w1_free_std": float(std[0]),
            "w1_fix8": float(mean[fix]), "w1_fix8_std": float(std[fix]),
            "t_best": t_best, "w1_best": float(mean[t_best]),
            "w1_best_std": float(std[t_best]), "disc": disc,
            "disc_ratio": [list(map(float, r)) for r in ratios]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cpu")
    taus = [float(t) for t in cfg["taus"]]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(cfg["seeds"]) + "\n")

    t0 = time.time()
    grid = {}
    for sig in cfg["signals"]:
        for n in cfg["ns"]:
            cell = stopping_cell(sig, n, cfg["var"], cfg["seeds"], cfg["t_max"],
                                 cfg["alpha"], cfg["n_samples"], taus, device)
            grid[f"{sig},{n}"] = cell
            d = cell["disc"][str(taus[0])]
            print(f"[{time.time()-t0:8.1f}s] {sig:8} n={n:4} free={cell['w1_free']:.4f} "
                  f"fix8={cell['w1_fix8']:.4f} best(t={cell['t_best']})={cell['w1_best']:.4f}"
                  f"+-{cell['w1_best_std']:.4f} disc={d['w1_mean']:.4f} "
                  f"t_disc={np.mean(d['t']):.1f}", flush=True)

    (outdir / "metrics.json").write_text(json.dumps({"config": cfg, "grid": grid}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = ["signal n tau w1_free w1_fix8 w1_fix8_std t_best w1_best w1_best_std "
            "w1_disc w1_disc_std t_disc t_disc_std"]
    curve = ["signal n t w1 w1_std"]
    for key, c in grid.items():
        sig, n = key.split(",")
        for tau, d in c["disc"].items():
            rows.append(f"{sig} {n} {tau} {c['w1_free']:.6f} {c['w1_fix8']:.6f} "
                        f"{c['w1_fix8_std']:.6f} {c['t_best']} {c['w1_best']:.6f} "
                        f"{c['w1_best_std']:.6f} {d['w1_mean']:.6f} {d['w1_std']:.6f} "
                        f"{np.mean(d['t']):.3f} {np.std(d['t']):.3f}")
        for t, (m, s) in enumerate(zip(c["curve_mean"], c["curve_std"])):
            curve.append(f"{sig} {n} {t} {m:.6f} {s:.6f}")
    (data_dir / "stopping.dat").write_text("\n".join(rows) + "\n")
    (data_dir / "stopping_curve.dat").write_text("\n".join(curve) + "\n")
    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
