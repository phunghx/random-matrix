#!/usr/bin/env python3
"""E1 noise-variance sweep (reviewer M4): HiveDeconv/free W1 ratio across noise variances,
to show the finite-n gain is not specific to sigma^2 = 0.5.

Usage: python experiments/scripts/run_e1_variance.py --config experiments/configs/e1_var.yaml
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

    rows, t0 = [], time.time()
    for sig in cfg["signals"]:
        for n in cfg["ns"]:
            for var_mu in cfg["var_mus"]:
                hw, fw = [], []
                for seed in seeds:
                    rng = np.random.RandomState(1000 * seed + 7)
                    lam_true = planted_spectrum(n, sig, rng)
                    nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
                    lam_free = free_additive_deconv(nu, var_mu)
                    lam_hive, _ = hive_deconv(nu, var_mu, n_iters=hcfg["n_iters"],
                                              alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                              device=device, seed=8000 + seed)
                    hw.append(wasserstein1_sorted(lam_hive, lam_true))
                    fw.append(wasserstein1_sorted(lam_free, lam_true))
                row = {"signal": sig, "n": n, "var_mu": var_mu,
                       "hive_w1_mean": float(np.mean(hw)), "hive_w1_std": float(np.std(hw)),
                       "free_w1_mean": float(np.mean(fw)), "free_w1_std": float(np.std(fw))}
                row["w1_ratio_hive_free"] = row["hive_w1_mean"] / row["free_w1_mean"]
                rows.append(row)
                print(f"[{time.time()-t0:6.1f}s] {sig:8} n={n:4} var={var_mu:4} "
                      f"hive={row['hive_w1_mean']:.4f} free={row['free_w1_mean']:.4f} "
                      f"ratio={row['w1_ratio_hive_free']:.3f}", flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["signal n var_mu hive_w1 hive_w1_std free_w1 free_w1_std ratio"]
    for r in sorted(rows, key=lambda r: (r["signal"], r["n"], r["var_mu"])):
        lines.append(f"{r['signal']} {r['n']} {r['var_mu']} {r['hive_w1_mean']:.6f} "
                     f"{r['hive_w1_std']:.6f} {r['free_w1_mean']:.6f} {r['free_w1_std']:.6f} "
                     f"{r['w1_ratio_hive_free']:.6f}")
    (data_dir / "e1_variance.dat").write_text("\n".join(lines) + "\n")

    wins = sum(1 for r in rows if r["w1_ratio_hive_free"] < 1.0)
    print(f"\nE1-variance: HiveDeconv W1 < free in {wins}/{len(rows)} cells.")
    print(f"results: {outdir}\nDONE")


if __name__ == "__main__":
    main()
