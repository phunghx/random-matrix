#!/usr/bin/env python3
"""SOTA comparison for additive spectral deconvolution.

Two arenas, run head-to-head on the SAME sampled observations, so the comparison is fair:

  A. SPECTRUM recovery (Wasserstein-1 to the true spectrum). Methods: naive (observed),
     Ledoit-Wolf variance-matched shrinkage, RIE eigenvalues (factor-2), moment/cumulant
     free deconvolution (Rao-Edelman), subordination free deconvolution, HiveDeconv.

  B. MATRIX reconstruction (Frobenius ||Xi - S||_F). RIE is the optimal estimator HERE, not
     for the spectrum -- we show it wins this arena (close to the oracle) while losing arena A,
     and HiveDeconv wins A while losing B. Distinct estimands, complementary methods.

Usage: python3 experiments/scripts/run_sota_compare.py --config experiments/configs/e1.yaml

Writes results/sota_compare/<stamp>/metrics.json and exports analysis/data/sota_*.dat.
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

from src.signals import planted_spectrum                                   # noqa: E402
from src.horn_sampling import sample_observed                              # noqa: E402
from src.free_deconv import free_additive_deconv                          # noqa: E402
from src.deconv import hive_deconv                                        # noqa: E402
from src.metrics import wasserstein1_sorted, topk_eig_rmse                # noqa: E402
from src.baselines import (free_deconv_moments, rie_clean_eigenvalues,    # noqa: E402
                           rie_clean_matrix, rie_oracle_clean, lw_linear_shrinkage)
from src.runenv import env_text                              # noqa: E402

SPEC_METHODS = ["naive", "lw", "rie", "moment", "free", "hive"]


def spectrum_arena(cfg, var_mu, device, hcfg, t0):
    """Arena A: W1-to-true-spectrum for every method, per (signal, n)."""
    rows = []
    for kind in cfg["signals"]:
        for n in cfg["ns"]:
            per = {m: [] for m in SPEC_METHODS}
            for seed in cfg["seeds"]:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, kind, rng)
                nu = sample_observed(lam_true, var_mu, device=device, seed=5000 + seed)
                ests = {
                    "naive": np.sort(nu)[::-1].copy(),
                    "lw": lw_linear_shrinkage(nu, var_mu),
                    "rie": rie_clean_eigenvalues(nu, var_mu),
                    "moment": free_deconv_moments(nu, var_mu),
                    "free": free_additive_deconv(nu, var_mu),
                    "hive": hive_deconv(nu, var_mu, n_iters=hcfg["n_iters"],
                                        alpha=hcfg["alpha"], n_samples=hcfg["n_samples"],
                                        device=device, seed=8000 + seed)[0],
                }
                for m in SPEC_METHODS:
                    per[m].append(wasserstein1_sorted(ests[m], lam_true))
            row = {"signal": kind, "n": n}
            for m in SPEC_METHODS:
                row[f"{m}_w1_mean"] = float(np.mean(per[m]))
                row[f"{m}_w1_std"] = float(np.std(per[m]))
            rows.append(row)
            best = min(SPEC_METHODS, key=lambda m: row[f"{m}_w1_mean"])
            print(f"[{time.time()-t0:6.1f}s] A {kind:8} n={n:4} | "
                  + " ".join(f"{m}={row[f'{m}_w1_mean']:.3f}" for m in SPEC_METHODS)
                  + f" | best={best}", flush=True)
    return rows


def frobenius_arena(cfg, var_mu, t0):
    """Arena B: matrix reconstruction error ||Xi - S||_F (relative to ||S||_F).
    All estimators reuse the observed eigenvectors; spectrum methods are mapped to matrices
    via U diag(.) U^H, so they compete on the same footing as RIE and the oracle."""
    ns = [n for n in cfg["ns"] if n <= 64]             # per-matrix hive sampling is O(n^>2);
                                                       # the Frobenius ordering is already stable
                                                       # by n=64, and n>=128 costs hours/point.
    rows = []
    for kind in cfg["signals"]:
        for n in ns:
            per = {m: [] for m in ["naive", "free", "rie", "hive", "oracle"]}
            for seed in cfg["seeds"]:
                rng = np.random.RandomState(1000 * seed + 7)
                lam_true = planted_spectrum(n, kind, rng)
                S = np.diag(lam_true).astype(complex)
                g = np.random.RandomState(5000 + seed).standard_normal((n, n)) \
                    + 1j * np.random.RandomState(9000 + seed).standard_normal((n, n))
                M = 0.5 * (g + g.conj().T)
                N = np.sqrt(var_mu / n) * M
                C = S + N
                nu_eig, U = np.linalg.eigh(C)              # ascending; C = U diag(nu) U^H
                nu = np.sort(nu_eig)[::-1].copy()
                # spectrum estimates -> matrices (descending spectrum placed on descending eigvecs)
                order = np.argsort(nu_eig)[::-1]
                Ud = U[:, order]                          # eigvecs for descending eigenvalues
                def as_matrix(spec_desc):
                    return (Ud * spec_desc) @ Ud.conj().T
                Xi = {
                    "naive": C,
                    "free": as_matrix(free_additive_deconv(nu, var_mu)),
                    "rie": rie_clean_matrix(nu_eig, U, var_mu),
                    "hive": as_matrix(hive_deconv(nu, var_mu,
                                       n_iters=cfg["hive"]["n_iters"], alpha=cfg["hive"]["alpha"],
                                       n_samples=cfg["hive"]["n_samples"], device="cpu",
                                       seed=8000 + seed)[0]),
                    "oracle": rie_oracle_clean(S, U),
                }
                denom = np.linalg.norm(S, "fro")
                for m in Xi:
                    per[m].append(np.linalg.norm(Xi[m] - S, "fro") / denom)
            row = {"signal": kind, "n": n}
            for m in per:
                row[f"{m}_fro_mean"] = float(np.mean(per[m]))
                row[f"{m}_fro_std"] = float(np.std(per[m]))
            rows.append(row)
            best = min(per, key=lambda m: row[f"{m}_fro_mean"])
            print(f"[{time.time()-t0:6.1f}s] B {kind:8} n={n:4} | "
                  + " ".join(f"{m}={row[f'{m}_fro_mean']:.3f}" for m in per)
                  + f" | best={best}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    var_mu = float(cfg["var_mu"])
    device = cfg.get("device", "cuda:0")
    hcfg = cfg["hive"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / "sota_compare" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text("seeds: " + str(cfg["seeds"]) + "\n")

    t0 = time.time()
    spec_rows = spectrum_arena(cfg, var_mu, device, hcfg, t0)
    frob_rows = frobenius_arena(cfg, var_mu, t0)

    metrics = {"config": cfg, "spectrum_rows": spec_rows, "frobenius_rows": frob_rows,
               "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Arena A: one .dat per signal (W1 vs n, all methods)
    for kind in cfg["signals"]:
        sub = sorted([r for r in spec_rows if r["signal"] == kind], key=lambda r: r["n"])
        head = "n " + " ".join(f"{m}_w1 {m}_w1_std" for m in SPEC_METHODS)
        lines = [head]
        for r in sub:
            lines.append(f"{r['n']} " + " ".join(
                f"{r[f'{m}_w1_mean']:.6f} {r[f'{m}_w1_std']:.6f}" for m in SPEC_METHODS))
        (data_dir / f"sota_spec_{kind}.dat").write_text("\n".join(lines) + "\n")
    # Arena B: one .dat per signal (Frobenius vs n)
    fmeth = ["naive", "free", "rie", "hive", "oracle"]
    for kind in cfg["signals"]:
        sub = sorted([r for r in frob_rows if r["signal"] == kind], key=lambda r: r["n"])
        if not sub:
            continue
        head = "n " + " ".join(f"{m}_fro {m}_fro_std" for m in fmeth)
        lines = [head]
        for r in sub:
            lines.append(f"{r['n']} " + " ".join(
                f"{r[f'{m}_fro_mean']:.6f} {r[f'{m}_fro_std']:.6f}" for m in fmeth))
        (data_dir / f"sota_frob_{kind}.dat").write_text("\n".join(lines) + "\n")

    # Summary tallies
    print("\n=== Arena A (spectrum W1): per-method win counts ===")
    counts = {m: 0 for m in SPEC_METHODS}
    for r in spec_rows:
        counts[min(SPEC_METHODS, key=lambda m: r[f"{m}_w1_mean"])] += 1
    print("  " + "  ".join(f"{m}:{counts[m]}" for m in SPEC_METHODS) + f"  (of {len(spec_rows)})")
    print("=== Arena B (Frobenius): per-method win counts ===")
    fcounts = {m: 0 for m in fmeth}
    for r in frob_rows:
        fcounts[min(fmeth, key=lambda m: r[f"{m}_fro_mean"])] += 1
    print("  " + "  ".join(f"{m}:{fcounts[m]}" for m in fmeth) + f"  (of {len(frob_rows)})")
    print(f"\nresults: {outdir}")


if __name__ == "__main__":
    main()
