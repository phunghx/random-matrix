#!/usr/bin/env python3
"""E3 — robustness of HiveDeconv to noise-model misspecification.

HiveDeconv ALWAYS assumes GUE noise with an assumed variance. We vary (A) the assumed
variance away from the truth, and (B) the true noise family (GOE / Bernoulli-Wigner /
non-semicircle unitarily-invariant), and check whether HiveDeconv still beats free
deconvolution. Integrity gate before finalizing the headline claim.

Usage: python experiments/scripts/run_e3_robustness.py --config experiments/configs/e3.yaml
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

from src.signals import planted_spectrum                                  # noqa: E402
from src.horn_sampling import sample_observed_family                      # noqa: E402
from src.free_deconv import free_additive_deconv                          # noqa: E402
from src.deconv import hive_deconv                                        # noqa: E402
from src.metrics import wasserstein1_sorted                              # noqa: E402
from src.runenv import env_text                              # noqa: E402


def eval_cell(signal, n, seeds, true_var, true_family, assumed_var, hcfg, device):
    """Mean W1 (hive, free, naive) over seeds for one configuration."""
    w = {"hive": [], "free": [], "naive": []}
    for seed in seeds:
        rng = np.random.RandomState(1000 * seed + 7)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed_family(lam_true, true_var, true_family,
                                    device=device, seed=5000 + seed)
        lam_free = free_additive_deconv(nu, assumed_var)
        lam_hive, _ = hive_deconv(nu, assumed_var, n_iters=hcfg["n_iters"],
                                  alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                  device=device, seed=8000 + seed)
        for name, est in (("hive", lam_hive), ("free", lam_free), ("naive", nu)):
            w[name].append(wasserstein1_sorted(est, lam_true))
    out = {}
    for k, v in w.items():
        out[f"{k}_w1_mean"] = float(np.mean(v))
        out[f"{k}_w1_std"] = float(np.std(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    hcfg = cfg["hive"]
    seeds = cfg["seeds"]
    true_var = float(cfg["true_var"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(seeds) + "\n")

    t0 = time.time()
    var_rows, fam_rows = [], []

    print("=== (A) variance mismatch (true family=gue, true_var=%.2f) ===" % true_var)
    for signal in cfg["signals"]:
        for n in cfg["ns"]:
            for av in cfg["assumed_vars"]:
                r = {"signal": signal, "n": n, "assumed_var": av,
                     **eval_cell(signal, n, seeds, true_var, "gue", av, hcfg, device)}
                r["w1_ratio_hive_free"] = r["hive_w1_mean"] / r["free_w1_mean"]
                var_rows.append(r)
                print(f"[{time.time()-t0:6.1f}s] {signal:8} n={n:4} assumed_var={av:.2f} "
                      f"hive={r['hive_w1_mean']:.4f} free={r['free_w1_mean']:.4f} "
                      f"ratio={r['w1_ratio_hive_free']:.3f}", flush=True)

    print("\n=== (B) family mismatch (methods assume gue + true_var) ===")
    for signal in cfg["signals"]:
        for n in cfg["ns"]:
            for fam in cfg["true_families"]:
                r = {"signal": signal, "n": n, "true_family": fam,
                     **eval_cell(signal, n, seeds, true_var, fam, true_var, hcfg, device)}
                r["w1_ratio_hive_free"] = r["hive_w1_mean"] / r["free_w1_mean"]
                fam_rows.append(r)
                print(f"[{time.time()-t0:6.1f}s] {signal:8} n={n:4} true_family={fam:13} "
                      f"hive={r['hive_w1_mean']:.4f} free={r['free_w1_mean']:.4f} "
                      f"ratio={r['w1_ratio_hive_free']:.3f}", flush=True)

    metrics = {"config": cfg, "variance_mismatch": var_rows,
               "family_mismatch": fam_rows, "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # figure data
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for signal in cfg["signals"]:
        sub = [r for r in var_rows if r["signal"] == signal and r["n"] == cfg["ns"][-1]]
        lines = ["assumed_var hive_w1 free_w1 ratio"]
        for r in sorted(sub, key=lambda r: r["assumed_var"]):
            lines.append(f"{r['assumed_var']} {r['hive_w1_mean']:.6f} "
                         f"{r['free_w1_mean']:.6f} {r['w1_ratio_hive_free']:.6f}")
        (data_dir / f"e3_var_{signal}.dat").write_text("\n".join(lines) + "\n")

    wins_v = sum(1 for r in var_rows if r["w1_ratio_hive_free"] < 1.0)
    wins_f = sum(1 for r in fam_rows if r["w1_ratio_hive_free"] < 1.0)
    print(f"\nROBUSTNESS: variance-mismatch wins {wins_v}/{len(var_rows)}; "
          f"family-mismatch wins {wins_f}/{len(fam_rows)}.")
    print(f"results: {outdir}")


if __name__ == "__main__":
    main()
