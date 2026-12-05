#!/usr/bin/env python3
"""M2 theory verification (reviewer M2: convergence analysis + statistical risk bound).

Numerically validates the two new theorems before they go into the manuscript:

  Theorem A (convergence). J(lambda)=dF_n/dlambda is doubly stochastic with non-negative
  entries; Perron eigenvalue 1 (all-ones / trace mode), spectral gap < 1. The damped iteration
  linearizes to e <- (I - alpha J) e near a fixed point, so its local rate is max_i|1-alpha mu_i|
  and the trace mode contracts at exactly 1-alpha. We build an EXACT fixed point (target =
  realized forward map at the planted signal, same seed), measure the realized Jacobian's
  spectrum, and check the predicted rate against the observed error decay of the iteration. We
  also check the pure trace-mode (constant-shift) perturbation decays at exactly 1-alpha.

  Theorem B (risk). Each sorted eigenvalue nu_k is 1-Lipschitz in N (Weyl) and sqrt(var/n)-
  Lipschitz in the underlying Gaussian, so Gaussian-Poincare gives Var(nu_k) <= var/n. We
  measure n*Var(nu_k)/var over many noise draws (should be <= 1, ~0.5 in the bulk, ->0 at the
  edge) and the estimator variance n*Var(lambda_hat_k)/var (should be O(1)).

Usage: python experiments/scripts/run_m2_theory.py --config experiments/configs/m2_theory.yaml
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

from src.signals import planted_spectrum                  # noqa: E402
from src.horn_sampling import forward_map, sample_observed  # noqa: E402
from src.jacobian import forward_jacobian, iteration_spectrum  # noqa: E402
from src.deconv import hive_deconv                         # noqa: E402
from src.runenv import env_text                              # noqa: E402


def _sort_desc(x):
    return np.sort(x)[::-1].copy()


def converge_observed(lam_star, target, var, alpha, m, seed, steps, lam0):
    """Iterate lambda <- sort(lambda + alpha(target - F_n(lambda))) from lam0 toward the exact
    fixed point lam_star (target = F_n(lam_star; seed)). Returns inf-norm error history."""
    lam_it = lam0.copy()
    errs = []
    for _ in range(steps):
        f = forward_map(lam_it, var, n_samples=m, device=DEVICE, seed=seed)
        lam_it = _sort_desc(lam_it + alpha * (target - f))
        errs.append(float(np.max(np.abs(lam_it - lam_star))))
    return np.array(errs)


def geom_rate(errs):
    """Geometric-mean successive ratio over the clean linear regime (drop first 2, last 2)."""
    e = errs[(errs > 0)]
    if e.size < 6:
        return float("nan")
    seg = e[2:-2]
    ratios = seg[1:] / seg[:-1]
    ratios = ratios[(ratios > 0) & np.isfinite(ratios)]
    return float(np.exp(np.mean(np.log(ratios)))) if ratios.size else float("nan")


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    DEVICE = cfg.get("device", "cpu")
    var = float(cfg["var_mu"])
    alpha = float(cfg["alpha"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- Theorem A: Jacobian + convergence ----------------
    jac_rows = []
    m = int(cfg["m_jac"])
    for sig in cfg["jac_signals"]:
        for n in cfg["jac_ns"]:
            lam = planted_spectrum(n, sig, np.random.RandomState(0))
            preds, obss, gaps, rowdev, coldev, perrons, traceobs = [], [], [], [], [], [], []
            for S in cfg["realize_seeds"]:
                target = forward_map(lam, var, n_samples=m, device=DEVICE, seed=S)  # exact FP
                J, info = forward_jacobian(lam, var, n_samples=m, device=DEVICE, seed=S)
                spec = iteration_spectrum(J, alpha)
                rng = np.random.RandomState(S)
                lam0 = _sort_desc(lam + cfg["perturb_eps"] * rng.randn(n))
                errs = converge_observed(lam, target, var, alpha, m, S, cfg["conv_steps"], lam0)
                # pure trace-mode perturbation: constant shift -> must decay at exactly 1-alpha
                lam0c = lam + cfg["perturb_eps"]      # constant shift keeps the order
                errc = converge_observed(lam, target, var, alpha, m, S, 8, lam0c)
                preds.append(spec["predicted_rate_full"])
                obss.append(geom_rate(errs))
                gaps.append(spec["spectral_gap"])
                rowdev.append(info["max_rowsum_dev"]); coldev.append(info["max_colsum_dev"])
                perrons.append(spec["perron_eig"])
                traceobs.append(geom_rate(errc))
            row = {"signal": sig, "n": n,
                   "perron_eig": float(np.mean(perrons)),
                   "max_rowsum_dev": float(np.max(rowdev)),
                   "max_colsum_dev": float(np.max(coldev)),
                   "spectral_gap": float(np.mean(gaps)),
                   "predicted_rate": float(np.mean(preds)),
                   "observed_rate": float(np.nanmean(obss)),
                   "trace_rate_predicted": alpha and float(abs(1 - alpha)),
                   "trace_rate_observed": float(np.nanmean(traceobs))}
            jac_rows.append(row)
            print(f"[{time.time()-t0:6.1f}s] A {sig:8} n={n:4} perron={row['perron_eig']:.6f} "
                  f"rowdev={row['max_rowsum_dev']:.1e} coldev={row['max_colsum_dev']:.1e} "
                  f"gap={row['spectral_gap']:.3f} pred={row['predicted_rate']:.3f} "
                  f"obs={row['observed_rate']:.3f} | trace pred=0.300 "
                  f"obs={row['trace_rate_observed']:.3f}", flush=True)

    # ---------------- Theorem B: variance scaling ----------------
    var_rows = []
    sig = cfg["var_signal"]
    base = int(cfg["var_base_seed"])
    for n in cfg["var_ns"]:
        lam = planted_spectrum(n, sig, np.random.RandomState(0))
        # eigenvalue (order-statistic) variance
        nus = np.stack([sample_observed(lam, var, device=DEVICE, seed=base + s)
                        for s in range(int(cfg["n_noise_draws"]))])     # (D, n) sorted desc
        v_eig = nus.var(axis=0, ddof=1)
        nvar_eig = n * v_eig / var
        # estimator variance
        ests = np.stack([hive_deconv(sample_observed(lam, var, device=DEVICE, seed=base + s),
                                     var, n_iters=int(cfg["hive_n_iters"]),
                                     n_samples=int(cfg["hive_m"]), alpha=alpha,
                                     device=DEVICE, seed=10_000 + s)[0]
                         for s in range(int(cfg["n_est_draws"]))])
        v_est = ests.var(axis=0, ddof=1)
        nvar_est = n * v_est / var
        e = max(1, n // 10)
        row = {"n": n,
               "nvar_eig_max": float(nvar_eig.max()),
               "nvar_eig_bulk": float(nvar_eig[e:-e].mean()),
               "nvar_eig_edge": float((nvar_eig[:e].mean() + nvar_eig[-e:].mean()) / 2),
               "nvar_est_max": float(nvar_est.max()),
               "nvar_est_bulk": float(nvar_est[e:-e].mean())}
        var_rows.append(row)
        print(f"[{time.time()-t0:6.1f}s] B n={n:4} n*Var(nu)/var: max={row['nvar_eig_max']:.3f} "
              f"bulk={row['nvar_eig_bulk']:.3f} edge={row['nvar_eig_edge']:.3f} | "
              f"n*Var(est)/var: max={row['nvar_est_max']:.3f} bulk={row['nvar_est_bulk']:.3f}",
              flush=True)

    metrics = {"config": cfg, "thmA_jacobian": jac_rows, "thmB_variance": var_rows,
               "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # data exports for figures
    lines = ["signal n perron rowdev coldev gap predicted observed"]
    for r in jac_rows:
        lines.append(f"{r['signal']} {r['n']} {r['perron_eig']:.6f} {r['max_rowsum_dev']:.2e} "
                     f"{r['max_colsum_dev']:.2e} {r['spectral_gap']:.4f} "
                     f"{r['predicted_rate']:.4f} {r['observed_rate']:.4f}")
    (data_dir / "m2_convergence.dat").write_text("\n".join(lines) + "\n")
    vlines = ["n nvar_eig_max nvar_eig_bulk nvar_eig_edge nvar_est_max nvar_est_bulk"]
    for r in var_rows:
        vlines.append(f"{r['n']} {r['nvar_eig_max']:.4f} {r['nvar_eig_bulk']:.4f} "
                      f"{r['nvar_eig_edge']:.4f} {r['nvar_est_max']:.4f} {r['nvar_est_bulk']:.4f}")
    (data_dir / "m2_variance.dat").write_text("\n".join(vlines) + "\n")

    print(f"\nresults: {outdir}")
    print(f"figure data: {data_dir}/m2_convergence.dat, m2_variance.dat")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
