#!/usr/bin/env python3
"""E2c — feature-Gram (GGN/Fisher) spectrum recovery under GENUINE minibatch noise.

Signal: full-batch feature second-moment G = (1/N) Phi^T Phi (n=hidden) of a trained MNIST
MLP. Observation: minibatch estimate Ghat = (1/B) Phi_B^T Phi_B. The noise Ghat - G is
Wishart-type -- NOT additive GUE and NOT unitarily invariant -- so this is a real-world
stress test of the additive-GUE HiveDeconv (continues E3's misspecification study).

The assumed noise variance var_mu is estimated from the minibatch ALONE (no access to G):
for real-symmetric additive noise of semicircle variance v, off-diagonal entries have
variance v/n; and Var(Ghat_ij) ~ s_ij / B with s_ij the batch sample variance of phi_i*phi_j.
Hence var_mu_hat = n * mean_{i!=j} Var(Ghat_ij).

Usage: python experiments/scripts/run_e2c_ggn.py --config experiments/configs/e2c.yaml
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

from src.ml_matrices import penultimate_features                        # noqa: E402
from src.free_deconv import free_additive_deconv                        # noqa: E402
from src.deconv import hive_deconv                                      # noqa: E402
from src.metrics import wasserstein1_sorted, topk_eig_rmse              # noqa: E402
from src.runenv import env_text                              # noqa: E402


def minibatch_gram_and_varhat(phi, B, rng):
    """Ghat = (1/B) sum phi phi^T over a random batch, and the batch-only var_mu estimate."""
    n_full, n = phi.shape
    idx = rng.choice(n_full, size=B, replace=False)
    pb = phi[idx]                                  # B x n
    ghat = (pb.T @ pb) / B
    # per-entry product phi_i*phi_j across batch -> outer products, sample variance / B
    # mean over off-diagonal of Var(Ghat_ij)
    # Var(Ghat_ij) = (1/B) * Var_b(phi_i phi_j); estimate Var_b via second/first moments.
    m1 = ghat                                      # mean of phi_i phi_j  = E[pp]
    pb2 = pb * pb                                  # B x n  (phi_i^2)
    # E[(phi_i phi_j)^2] = (1/B) sum (phi_i phi_j)^2 = (1/B) (pb2)^T (pb2)? no:
    # (phi_i phi_j)^2 = phi_i^2 phi_j^2  -> mean over b = (1/B) sum phi_i^2 phi_j^2
    m2 = (pb2.T @ pb2) / B
    var_pp = np.clip(m2 - m1 * m1, 0.0, None)      # Var_b(phi_i phi_j)
    var_ghat = var_pp / B
    off = ~np.eye(n, dtype=bool)
    var_mu_hat = float(n * var_ghat[off].mean())
    return ghat, var_mu_hat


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
    for seed in seeds:
        phi = penultimate_features(hidden=cfg["hidden"], epochs=cfg["epochs"],
                                   n_full=cfg["n_full"], seed=seed)
        n = phi.shape[1]
        # normalize so the full-batch signal spectrum has variance 1 (scale-free comparison)
        G = (phi.T @ phi) / phi.shape[0]
        ev_full = np.linalg.eigvalsh(G)
        scale = ev_full.std()
        phi = phi / np.sqrt(scale)                       # scales G (and noise) by 1/scale
        G = (phi.T @ phi) / phi.shape[0]
        lam_true = np.sort(np.linalg.eigvalsh(G))[::-1].copy()
        lam_true = lam_true - lam_true.mean()
        rng = np.random.RandomState(7919 + seed)
        for B in cfg["batch_sizes"]:
            ghat, var_mu_hat = minibatch_gram_and_varhat(phi, B, rng)
            nu = np.sort(np.linalg.eigvalsh(ghat))[::-1].copy()
            nu = nu - nu.mean()
            lam_free = free_additive_deconv(nu, var_mu_hat)
            lam_hive, _ = hive_deconv(nu, var_mu_hat, n_iters=hcfg["n_iters"],
                                      alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                      device=device, seed=8000 + seed)
            k = max(1, n // 8)
            row = {"seed": seed, "n": n, "batch": B, "var_mu_hat": var_mu_hat}
            for name, est in (("hive", lam_hive), ("free", lam_free), ("naive", nu)):
                row[f"{name}_w1"] = wasserstein1_sorted(est, lam_true)
                row[f"{name}_tk"] = topk_eig_rmse(est, lam_true, k)
            rows.append(row)
            print(f"[{time.time()-t0:6.1f}s] seed={seed} n={n} B={B:4} varhat={var_mu_hat:.3f} "
                  f"hive={row['hive_w1']:.4f} free={row['free_w1']:.4f} naive={row['naive_w1']:.4f} "
                  f"ratio={row['hive_w1']/row['free_w1']:.3f}", flush=True)

    # aggregate per batch size
    agg = {}
    for B in cfg["batch_sizes"]:
        sub = [r for r in rows if r["batch"] == B]
        agg[B] = {m: float(np.mean([r[m] for r in sub]))
                  for m in ("hive_w1", "free_w1", "naive_w1", "hive_tk", "free_tk", "var_mu_hat")}
        agg[B]["w1_ratio_hive_free"] = agg[B]["hive_w1"] / agg[B]["free_w1"]

    (outdir / "metrics.json").write_text(json.dumps(
        {"config": cfg, "rows": rows, "aggregate": agg, "wall_time_s": time.time() - t0}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["batch var_mu_hat hive_w1 free_w1 naive_w1 ratio"]
    for B in sorted(agg):
        a = agg[B]
        lines.append(f"{B} {a['var_mu_hat']:.6f} {a['hive_w1']:.6f} {a['free_w1']:.6f} "
                     f"{a['naive_w1']:.6f} {a['w1_ratio_hive_free']:.6f}")
    (data_dir / "e2c_ggn.dat").write_text("\n".join(lines) + "\n")

    wins = sum(1 for r in rows if r["hive_w1"] < r["free_w1"])
    print(f"\nE2c: HiveDeconv W1 < free in {wins}/{len(rows)} runs (genuine minibatch noise).")
    print(f"results: {outdir}")


if __name__ == "__main__":
    main()
