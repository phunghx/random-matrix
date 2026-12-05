#!/usr/bin/env python3
"""MC-budget check (Pattern Recognition major revision, R#2: "MC budget statement").

HiveDeconv's finite-n forward map is a Monte-Carlo average over m noise realizations.
This measures hive W1 against m (at the n-scales used by the 10-seed re-runs) to
establish the flat region that justifies the m budget used in each table. Same
seeding contract as E1 (signal rng 1000*seed+7, observation 5000+seed, hive
8000+seed). The free-deconvolution reference (no MC) is computed once per
(signal, n, seed).

Usage: python experiments/scripts/run_m_budget.py --config experiments/configs/m_budget.yaml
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
    var = float(cfg["var_mu"])
    hcfg = cfg["hive"]
    seeds = cfg["seeds"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(seeds) + "\n")

    t0 = time.time()
    rows = []
    for sig in cfg["signals"]:
        for n in cfg["ns"]:
            obs = {}
            for seed in seeds:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, sig, rng)
                nu = sample_observed(lam_true, var, device=device, seed=5000 + seed)
                obs[seed] = (lam_true, nu)
            free_w1 = [wasserstein1_sorted(free_additive_deconv(obs[s][1], var),
                                           obs[s][0]) for s in seeds]
            for m in cfg["ms"]:
                w1s = []
                for seed in seeds:
                    lam_true, nu = obs[seed]
                    lam_h, _ = hive_deconv(nu, var, n_iters=hcfg["n_iters"],
                                           alpha=hcfg["alpha"], n_samples=m,
                                           device=device, seed=8000 + seed)
                    w1s.append(wasserstein1_sorted(lam_h, lam_true))
                rows.append({"signal": sig, "n": n, "m": m,
                             "w1_mean": float(np.mean(w1s)),
                             "w1_std": float(np.std(w1s)),
                             "free_w1": float(np.mean(free_w1))})
                print(f"[{time.time()-t0:6.1f}s] {sig:8} n={n:4} m={m:4} "
                      f"W1={np.mean(w1s):.4f} +/- {np.std(w1s):.4f} "
                      f"(free={np.mean(free_w1):.4f})", flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["signal n m w1 w1_std free_w1"]
    for r in rows:
        lines.append(f"{r['signal']} {r['n']} {r['m']} {r['w1_mean']:.6f} "
                     f"{r['w1_std']:.6f} {r['free_w1']:.6f}")
    (data_dir / cfg.get("dat_name", "m_budget.dat")).write_text("\n".join(lines) + "\n")
    print(f"results: {outdir}\nDONE")


if __name__ == "__main__":
    main()
