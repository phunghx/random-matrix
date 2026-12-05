#!/usr/bin/env python3
"""Robustness to noise-family misspecification, major-revision extension (R#1).

The deconvolvers ALWAYS assume GUE noise of the assumed variance. This extends E3 with
the new families added for the revision, on the same "observe once, all methods share
the observation" contract:

  t3       Student-t (df=3) Wigner entries: heavy-tailed, finite variance, same
           semicircle limit (universality).
  outlier  GUE plus a few post-scale spikes: floor(frac*n) random off-diagonal pairs
           set to +-amp (k=10 at n=512 with frac=0.02): outlier contamination.
  sparse   GUE with keep of entries retained, rescaled by 1/sqrt(keep): the same
           semicircle law with a sparser realization.
  gue      reference (correctly specified).

Methods: naive, free (pointwise subordination), phiinf8 (damped iteration against the
n->infinity map), hive8 (FinDeconv: the same iteration against the Monte-Carlo
finite-n map). All assume GUE of the true variance.

Usage: python experiments/scripts/run_robust_ext.py --config experiments/configs/robust_ext.yaml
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
from src.horn_sampling import sample_observed_family           # noqa: E402
from src.free_deconv import free_additive_deconv               # noqa: E402
from src.phi_inf_iteration import phi_inf_deconv               # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402

METHODS = ("naive", "free", "phiinf8", "hive8")


def eval_cell(signal, n, seed, var, family, fam_params, hcfg, device):
    """Mean W1 per method over one seed; the observed spectrum is drawn once and
    shared by every method (fair comparison)."""
    rng = np.random.RandomState(1000 * seed + 17)
    lam_true = planted_spectrum(n, signal, rng)
    nu = sample_observed_family(lam_true, var, family, device=device, seed=5000 + seed,
                                family_params=fam_params)
    out = {"naive": wasserstein1_sorted(nu, lam_true),
           "free": wasserstein1_sorted(free_additive_deconv(nu, var), lam_true)}
    lam8, _ = phi_inf_deconv(nu, var, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"])
    out["phiinf8"] = wasserstein1_sorted(lam8, lam_true)
    lamh, _ = hive_deconv(nu, var, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"],
                          n_samples=hcfg["n_samples"], device=device, seed=8000 + seed)
    out["hive8"] = wasserstein1_sorted(lamh, lam_true)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    hcfg = cfg["hive"]
    signals, ns = cfg["signals"], cfg["ns"]
    var, seeds = float(cfg["true_var"]), cfg["seeds"]
    families = cfg["families"]          # {name: params-dict}

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(seeds) + "\n")

    t0 = time.time()
    print(f"robust_ext: {len(signals)} signals x {len(ns)} n x {len(families)} families "
          f"x {len(METHODS)} methods x {len(seeds)} seeds", flush=True)
    rows = []
    for fam, fam_params in families.items():
        for sig in signals:
            for n in ns:
                acc = {m: [] for m in METHODS}
                for seed in seeds:
                    cell = eval_cell(sig, n, seed, var, fam, fam_params, hcfg, device)
                    for m in METHODS:
                        acc[m].append(cell[m])
                for m in METHODS:
                    rows.append({"family": fam, "signal": sig, "n": n, "method": m,
                                 "w1_mean": float(np.mean(acc[m])),
                                 "w1_std": float(np.std(acc[m]))})
                msg = " ".join(f"{m}={np.mean(acc[m]):.4f}" for m in METHODS)
                print(f"[{time.time()-t0:7.1f}s] {fam:8} {sig:8} n={n:4}  {msg}",
                      flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "wall_time_s": time.time() - t0}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["family signal n method w1 w1_std"]
    for r in rows:
        lines.append(f"{r['family']} {r['signal']} {r['n']} {r['method']} "
                     f"{r['w1_mean']:.6f} {r['w1_std']:.6f}")
    (data_dir / cfg.get("dat_name", "robust_ext.dat")).write_text("\n".join(lines) + "\n")

    # hive8 vs free win count, per family (the robustness claim).
    by_fam = {}
    for r in rows:
        by_fam.setdefault(r["family"], {"wins": 0, "cells": 0})
    for r in rows:
        if r["method"] != "hive8":
            continue
        free_row = next(x for x in rows if x["family"] == r["family"]
                        and x["signal"] == r["signal"] and x["n"] == r["n"]
                        and x["method"] == "free")
        by_fam[r["family"]]["cells"] += 1
        by_fam[r["family"]]["wins"] += int(r["w1_mean"] < free_row["w1_mean"])
    print("\n--- hive8 vs free wins per family ---")
    for fam, s in by_fam.items():
        print(f"{fam:8} {s['wins']}/{s['cells']}")
    print(f"results: {outdir}\nDONE")


if __name__ == "__main__":
    main()
