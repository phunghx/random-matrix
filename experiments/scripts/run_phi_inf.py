#!/usr/bin/env python3
"""The n->infinity-map control (Pattern Recognition major revision, R#4 core question).

Reviewer question: compare FinDeconv against the SAME iteration using the n->infinity
map. This runs, per seed, the full attribution chain on the SAME observed spectrum:

  naive       nu itself (no deconvolution)
  free        pointwise subordination-at-atoms map (the paper's baseline / warm start;
              0 iterations)
  phiinf8     damped fixed-point iteration against the analytic n->infinity map
              Phi_inf, like-for-like 8 steps (same alpha, same warm start)
  phiinf_conv (optional, config `converged: true`) the same iteration driven to its
              residual tolerance: the exact measure-level free deconvolution of the
              observed spectrum (the n->infinity answer)
  hive8       FinDeconv: the same 8 damped steps against the Monte-Carlo finite-n map F_n

The gain of FinDeconv over free decomposes as
  [phiinf8 - free]  iteration gain over the warm start (corrects the pointwise
                    approximation error + the finite-n bias)
+ [hive8 - phiinf8] the finite-n (F_n vs Phi_inf) correction itself.

Usage: python experiments/scripts/run_phi_inf.py --config experiments/configs/phi_inf_conv10.yaml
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
from src.phi_inf_iteration import phi_inf_deconv               # noqa: E402
from src.deconv import hive_deconv                             # noqa: E402
from src.metrics import wasserstein1_sorted                    # noqa: E402
from src.runenv import env_text                              # noqa: E402


def attribution_cell(signal, n, var, seed, n_iters, alpha, n_samples, device,
                     converged, max_iters, conv_tol):
    """One (signal, n, var, seed) cell: W1 of each method in the chain vs the truth.
    The observed spectrum is drawn once and shared by every method (fair comparison)."""
    rng = np.random.RandomState(1000 * seed + 13)
    lam_true = planted_spectrum(n, signal, rng)
    nu = sample_observed(lam_true, var, device=device, seed=7000 + seed)
    out = {
        "naive": wasserstein1_sorted(nu, lam_true),
        "free": wasserstein1_sorted(free_additive_deconv(nu, var), lam_true),
    }
    lam8, info8 = phi_inf_deconv(nu, var, n_iters=n_iters, alpha=alpha)
    out["phiinf8"] = wasserstein1_sorted(lam8, lam_true)
    if converged:
        lamc, infoc = phi_inf_deconv(nu, var, max_iters=max_iters, alpha=alpha,
                                     tol=conv_tol)
        out["phiinf_conv"] = wasserstein1_sorted(lamc, lam_true)
        out["phiinf_conv_nsteps"] = len(infoc["residual_inf"])
    lamh, _ = hive_deconv(nu, var, n_iters=n_iters, alpha=alpha, n_samples=n_samples,
                          device=device, seed=9000 + seed)
    out["hive8"] = wasserstein1_sorted(lamh, lam_true)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    signals, ns, var = cfg["signals"], cfg["ns"], cfg["var"]
    seeds = cfg["seeds"]
    n_iters, alpha, n_samples = cfg["n_iters"], cfg["alpha"], cfg["n_samples"]
    converged = bool(cfg.get("converged", False))
    # YAML 1.1 reads "1e-9" as a string: force numeric types.
    max_iters = int(cfg.get("max_iters", 150))
    conv_tol = float(cfg.get("conv_tol", 1e-8))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    t0 = time.time()
    print(f"Phi_inf control: {len(signals)} signals x {len(ns)} n x {len(seeds)} seeds "
          f"(sigma^2={var}, iters={n_iters}, m={n_samples}, converged={converged})",
          flush=True)
    rows = []
    for sig in signals:
        for n in ns:
            for seed in seeds:
                cell = attribution_cell(sig, n, var, seed, n_iters, alpha, n_samples,
                                        device, converged, max_iters, conv_tol)
                for m in ("naive", "free", "phiinf8", "phiinf_conv", "hive8"):
                    if m in cell:
                        rows.append({"signal": sig, "n": n, "method": m, "seed": seed,
                                     "w1": cell[m]})
                ms = (("naive", "free", "phiinf8")
                      + (("phiinf_conv",) if converged else ())
                      + ("hive8",))
                msg = " ".join(f"{m}={cell[m]:.4f}" for m in ms if m in cell)
                print(f"[{time.time()-t0:7.1f}s] {sig} n={n:4} seed={seed}  {msg}",
                      flush=True)

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["signal n method seed w1"]
    for r in rows:
        lines.append(f"{r['signal']} {r['n']} {r['method']} {r['seed']} {r['w1']:.6f}")
    (data_dir / cfg.get("dat_name", "phi_inf_control.dat")).write_text("\n".join(lines) + "\n")

    # Per (signal, n, method) mean +/- std across seeds, printed for the record.
    print("\n--- mean +/- std W1 per (signal, n, method) ---")
    for sig in signals:
        for n in ns:
            for m in ("naive", "free", "phiinf8", "phiinf_conv", "hive8"):
                ws = [r["w1"] for r in rows if r["signal"] == sig and r["n"] == n
                      and r["method"] == m]
                if ws:
                    print(f"{sig} n={n:4} {m:12} {np.mean(ws):.4f} +/- {np.std(ws):.4f}")

    print(f"\nresults: {outdir}\nDONE")


if __name__ == "__main__":
    main()
