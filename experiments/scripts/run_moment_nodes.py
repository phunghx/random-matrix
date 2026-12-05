#!/usr/bin/env python3
"""Moment-method n_nodes sweep [reviewer R2.8].

On the same E1 observations, sweep the moment/cumulant free-deconvolution baseline over
n_nodes in {6, 12, 20} and compare its spectrum-W1 against free deconvolution and
HiveDeconv (n_iters=8). Purpose: show the moment method has a ceiling -- more quadrature
nodes do not close the gap, because high-order empirical moments are ill-conditioned.

Usage: python experiments/scripts/run_moment_nodes.py --config experiments/configs/moment_nodes.yaml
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

ROOT = Path(__file__).resolve().parents[1]          # .../experiments
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.signals import planted_spectrum                       # noqa: E402
from src.horn_sampling import sample_observed                  # noqa: E402
from src.free_deconv import free_additive_deconv               # noqa: E402
from src.baselines import free_deconv_moments                  # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    var_mu = float(cfg["var_mu"])
    device = cfg.get("device", "cuda:0")
    hcfg = cfg["hive"]
    nodes_grid = cfg["n_nodes_grid"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(cfg["seeds"]) + "\n")

    rows = []  # one row per (signal, n): mean/std over seeds for each method
    t0 = time.time()
    for kind in cfg["signals"]:
        for n in cfg["ns"]:
            per = {"free": [], "hive": []}
            for nn in nodes_grid:
                per[f"moment{nn}"] = []
            for seed in cfg["seeds"]:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, kind, rng)
                nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
                lam_free = free_additive_deconv(nu, var_mu)
                lam_hive, _ = hive_deconv(nu, var_mu, n_iters=hcfg["n_iters"],
                                          alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                          device=device, seed=8000 + seed)
                per["free"].append(wasserstein1_sorted(lam_free, lam_true))
                per["hive"].append(wasserstein1_sorted(lam_hive, lam_true))
                for nn in nodes_grid:
                    lam_m = free_deconv_moments(nu, var_mu, n_nodes=nn)
                    per[f"moment{nn}"].append(wasserstein1_sorted(lam_m, lam_true))
            row = {"signal": kind, "n": n}
            for name, errs in per.items():
                row[f"{name}_w1_mean"] = float(np.mean(errs))
                row[f"{name}_w1_std"] = float(np.std(errs))
            rows.append(row)
            mtxt = " ".join(f"m{nn}={row[f'moment{nn}_w1_mean']:.4f}" for nn in nodes_grid)
            print(f"[{time.time()-t0:6.1f}s] {kind:8} n={n:4} "
                  f"hive={row['hive_w1_mean']:.4f} free={row['free_w1_mean']:.4f} "
                  f"{mtxt}", flush=True)

    metrics = {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Export per-signal figure data for pgfplots.
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    mcols = " ".join(f"moment{nn} moment{nn}_std" for nn in nodes_grid)
    header = f"n hive hive_std free free_std {mcols}"
    for kind in cfg["signals"]:
        sub = [r for r in rows if r["signal"] == kind]
        lines = [header]
        for r in sorted(sub, key=lambda r: r["n"]):
            vals = [f"{r['n']}",
                    f"{r['hive_w1_mean']:.6f}", f"{r['hive_w1_std']:.6f}",
                    f"{r['free_w1_mean']:.6f}", f"{r['free_w1_std']:.6f}"]
            for nn in nodes_grid:
                vals.append(f"{r[f'moment{nn}_w1_mean']:.6f}")
                vals.append(f"{r[f'moment{nn}_w1_std']:.6f}")
            lines.append(" ".join(vals))
        (data_dir / f"moment_nodes_{kind}.dat").write_text("\n".join(lines) + "\n")

    # Did the moment method ever beat hive?
    beats = sum(1 for r in rows for nn in nodes_grid
                if r[f"moment{nn}_w1_mean"] < r["hive_w1_mean"])
    total = len(rows) * len(nodes_grid)
    print(f"\nmoment < hive in {beats}/{total} (signal,n,n_nodes) cells.")
    print(f"results: {outdir}\nfigure data: {data_dir}/moment_nodes_*.dat")


if __name__ == "__main__":
    main()
