#!/usr/bin/env python3
"""E1 — synthetic additive spectral deconvolution; pre-registered GO/NO-GO gate.

Usage: python experiments/scripts/run_e1_synthetic.py --config experiments/configs/e1.yaml

Writes a timestamped run dir under experiments/results/e1_synthetic/ with config copy,
metrics.json, env.txt, seed log, stdout; and exports analysis/data/e1_*.csv for TikZ.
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
from src.deconv import hive_deconv                              # noqa: E402
from src.metrics import wasserstein1_sorted, topk_eig_rmse     # noqa: E402
from src.runenv import env_text                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    var_mu = float(cfg["var_mu"])
    device = cfg.get("device", "cuda:0")
    suffix = cfg.get("data_suffix", "")   # e.g. "_scale" so a large-n run does not overwrite
    hcfg = cfg["hive"]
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
            per = {"hive": {"w1": [], "tk": []},
                   "free": {"w1": [], "tk": []},
                   "naive": {"w1": [], "tk": []}}
            k = max(1, n // 8)
            for seed in cfg["seeds"]:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, kind, rng)
                nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
                lam_free = free_additive_deconv(nu, var_mu)
                lam_hive, _ = hive_deconv(nu, var_mu, n_iters=hcfg["n_iters"],
                                          alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                          device=device, seed=8000 + seed)
                for name, est in (("hive", lam_hive), ("free", lam_free), ("naive", nu)):
                    per[name]["w1"].append(wasserstein1_sorted(est, lam_true))
                    per[name]["tk"].append(topk_eig_rmse(est, lam_true, k))
            row = {"signal": kind, "n": n, "k": k}
            for name in per:
                row[f"{name}_w1_mean"] = float(np.mean(per[name]["w1"]))
                row[f"{name}_w1_std"] = float(np.std(per[name]["w1"]))
                row[f"{name}_w1_seeds"] = [float(v) for v in per[name]["w1"]]
                row[f"{name}_tk_mean"] = float(np.mean(per[name]["tk"]))
                row[f"{name}_tk_std"] = float(np.std(per[name]["tk"]))
            row["w1_ratio_hive_free"] = row["hive_w1_mean"] / row["free_w1_mean"]
            row["tk_ratio_hive_free"] = row["hive_tk_mean"] / row["free_tk_mean"]
            rows.append(row)
            print(f"[{time.time()-t0:6.1f}s] {kind:8} n={n:4} "
                  f"W1 hive={row['hive_w1_mean']:.4f} free={row['free_w1_mean']:.4f} "
                  f"naive={row['naive_w1_mean']:.4f} | ratio={row['w1_ratio_hive_free']:.3f} "
                  f"| tk_ratio={row['tk_ratio_hive_free']:.3f}", flush=True)

    metrics = {"config": cfg, "rows": rows,
               "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Export figure data (W1 vs n, per signal, per method) for pgfplots.
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for kind in cfg["signals"]:
        sub = [r for r in rows if r["signal"] == kind]
        lines = ["n hive_w1 hive_w1_std free_w1 free_w1_std naive_w1 "
                 "hive_tk hive_tk_std free_tk free_tk_std"]
        for r in sorted(sub, key=lambda r: r["n"]):
            lines.append(f"{r['n']} {r['hive_w1_mean']:.6f} {r['hive_w1_std']:.6f} "
                         f"{r['free_w1_mean']:.6f} {r['free_w1_std']:.6f} {r['naive_w1_mean']:.6f} "
                         f"{r['hive_tk_mean']:.6f} {r['hive_tk_std']:.6f} "
                         f"{r['free_tk_mean']:.6f} {r['free_tk_std']:.6f}")
        (data_dir / f"e1_{kind}{suffix}.dat").write_text("\n".join(lines) + "\n")

    # GO/NO-GO summary
    wins = sum(1 for r in rows if r["w1_ratio_hive_free"] < 1.0)
    print(f"\nGO/NO-GO: HiveDeconv W1 < free in {wins}/{len(rows)} cells.")
    print(f"results: {outdir}")
    print(f"figure data: {data_dir}/e1_*.dat")


if __name__ == "__main__":
    main()
