#!/usr/bin/env python3
"""Reviewer B-a: is the leading-order (fixed-eta, factor-2) additive RIE under-powered for
SPECTRUM recovery, or does a better-conditioned RIE close the gap to HiveDeconv?

We add the adaptive-eta (self-consistent, local-spacing) RIE and compare it head-to-head with the
factor-2 RIE, free deconvolution, and HiveDeconv on the SAME observations (same seeds) as the main
SOTA comparison (Arena A). HiveDeconv W1 is read from the latest sota_compare run (identical
observations); free and factor-2 rie are recomputed here and MUST reproduce the stored sota values
(a reproducibility check). Spectrum-only, CPU, fast.

Usage: python3 experiments/scripts/run_rie_adaptive.py [--config experiments/configs/sota_compare.yaml]
Writes results/rie_adaptive/<stamp>/metrics.json and analysis/data/rie_adaptive_<signal>.dat.
"""
import argparse
import glob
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

from src.signals import planted_spectrum                                    # noqa: E402
from src.horn_sampling import sample_observed                              # noqa: E402
from src.free_deconv import free_additive_deconv                          # noqa: E402
from src.metrics import wasserstein1_sorted                               # noqa: E402
from src.baselines import (rie_clean_eigenvalues,                         # noqa: E402
                           rie_clean_eigenvalues_adaptive)
from src.runenv import env_text                                            # noqa: E402

METHODS = ["free", "rie", "rie_adapt", "hive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sota_compare.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    var_mu = float(cfg["var_mu"])
    samp_device = cfg.get("device", "cpu")   # MUST match the stored sota run: the noise draw is
                                             # device-specific (torch.Generator), so cpu != cuda

    sota_path = sorted(glob.glob(str(ROOT / "results/sota_compare/*/metrics.json")))[-1]
    sota = json.load(open(sota_path))
    hive = {(r["signal"], r["n"]): r["hive_w1_mean"] for r in sota["spectrum_rows"]}
    stored_rie = {(r["signal"], r["n"]): r["rie_w1_mean"] for r in sota["spectrum_rows"]}
    stored_free = {(r["signal"], r["n"]): r["free_w1_mean"] for r in sota["spectrum_rows"]}

    rows = []
    t0 = time.time()
    max_drift = 0.0
    for kind in cfg["signals"]:
        for n in cfg["ns"]:
            per = {m: [] for m in ["free", "rie", "rie_adapt"]}
            for seed in cfg["seeds"]:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, kind, rng)
                nu = sample_observed(lam_true, var_mu, device=samp_device, seed=5000 + seed)
                per["free"].append(wasserstein1_sorted(free_additive_deconv(nu, var_mu), lam_true))
                per["rie"].append(wasserstein1_sorted(rie_clean_eigenvalues(nu, var_mu), lam_true))
                per["rie_adapt"].append(
                    wasserstein1_sorted(rie_clean_eigenvalues_adaptive(nu, var_mu), lam_true))
            row = {"signal": kind, "n": n, "hive_w1_mean": hive[(kind, n)]}
            for m in ["free", "rie", "rie_adapt"]:
                row[f"{m}_w1_mean"] = float(np.mean(per[m]))
                row[f"{m}_w1_std"] = float(np.std(per[m]))
            row["rie_drift"] = abs(row["rie_w1_mean"] - stored_rie[(kind, n)])
            row["free_drift"] = abs(row["free_w1_mean"] - stored_free[(kind, n)])
            max_drift = max(max_drift, row["rie_drift"], row["free_drift"])
            rows.append(row)
            best = min(METHODS, key=lambda m: row[f"{m}_w1_mean"])
            print(f"[{time.time()-t0:5.1f}s] {kind:8} n={n:4} | "
                  f"free={row['free_w1_mean']:.3f} rie={row['rie_w1_mean']:.3f} "
                  f"rie_adapt={row['rie_adapt_w1_mean']:.3f} hive={row['hive_w1_mean']:.3f} "
                  f"| best={best}", flush=True)

    adapt_beats_rie = sum(1 for r in rows if r["rie_adapt_w1_mean"] < r["rie_w1_mean"] - 1e-9)
    adapt_beats_hive = sum(1 for r in rows if r["rie_adapt_w1_mean"] < r["hive_w1_mean"] - 1e-9)
    hive_best = sum(1 for r in rows if min(METHODS, key=lambda m: r[f"{m}_w1_mean"]) == "hive")
    summary = {"adapt_beats_rie": adapt_beats_rie, "adapt_beats_hive": adapt_beats_hive,
               "hive_best": hive_best, "n_cells": len(rows), "max_drift": max_drift,
               "sota_source": sota_path}
    print(f"\nadaptive RIE beats factor-2 RIE in {adapt_beats_rie}/{len(rows)} cells")
    print(f"adaptive RIE beats HiveDeconv  in {adapt_beats_hive}/{len(rows)} cells")
    print(f"HiveDeconv still best          in {hive_best}/{len(rows)} cells")
    print(f"max reproducibility drift vs stored sota (rie/free): {max_drift:.2e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / "rie_adaptive" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "seed.txt").write_text("seeds: " + str(cfg["seeds"]) + "\n")
    (outdir / "env.txt").write_text(env_text())
    (outdir / "metrics.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    recomp = ["free", "rie", "rie_adapt"]            # recomputed here (with seed std)
    for kind in cfg["signals"]:
        sub = sorted([r for r in rows if r["signal"] == kind], key=lambda r: r["n"])
        head = "n " + " ".join(f"{m} {m}_std" for m in recomp) + " hive"
        lines = [head]
        for r in sub:
            lines.append(f"{r['n']} " + " ".join(
                f"{r[f'{m}_w1_mean']:.6f} {r[f'{m}_w1_std']:.6f}" for m in recomp)
                + f" {r['hive_w1_mean']:.6f}")
        (data_dir / f"rie_adaptive_{kind}.dat").write_text("\n".join(lines) + "\n")

    print(f"\nresults: {outdir}")


if __name__ == "__main__":
    main()
