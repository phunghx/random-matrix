#!/usr/bin/env python3
"""Runtime / computational-cost experiment (Pattern Recognition major revision,
R#1 complexity + R#4 run times).

Times every spectrum estimator of the paper per call, for n and m (Monte-Carlo samples):

  free     O(n^2)          Stieltjes matrix at the n observed atoms
  lw, rie, rie_adapt, moment   the comparison baselines of the SOTA section
  phiinf8  O(n^2)          8 damped steps against the exact n->infinity map
                           (src.free_forward: O(n^2) work per bisection step)
  hive8    O(m*n^3)        8 damped steps against the MC finite-n map (m batched
                           n x n eigendecompositions per step)

Each cell is timed over `reps` wall-clock repetitions on a fixed observed
spectrum (drawn once per (n, seed)); the mean and std are reported and
log-log slopes (of the mean time) are fitted to verify the stated scaling. The process's
peak resident memory (ru_maxrss, a running high-water mark; cells run in increasing n)
is recorded after each cell as the memory footprint. Run it alone: concurrent jobs
distort wall-clock times.

Usage: python experiments/scripts/run_runtime.py --config experiments/configs/runtime.yaml
"""
import argparse
import json
import resource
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
from src.baselines import (free_deconv_moments, lw_linear_shrinkage,  # noqa: E402
                           rie_clean_eigenvalues, rie_clean_eigenvalues_adaptive)
from src.runenv import env_text                              # noqa: E402


METHODS = ("free", "lw", "rie", "rie_adapt", "moment", "phiinf8", "hive8")


def time_method(method, nu, var, n_iters, alpha, n_samples, device, seed, reps):
    """Wall-clock times (s) of `reps` full deconvolution calls on the SAME nu."""
    times = []
    for r in range(reps):
        t0 = time.perf_counter()
        if method == "free":
            free_additive_deconv(nu, var)
        elif method == "lw":
            lw_linear_shrinkage(nu, var)
        elif method == "rie":
            rie_clean_eigenvalues(nu, var)
        elif method == "rie_adapt":
            rie_clean_eigenvalues_adaptive(nu, var)
        elif method == "moment":
            free_deconv_moments(nu, var)
        elif method == "phiinf8":
            phi_inf_deconv(nu, var, n_iters=n_iters, alpha=alpha)
        elif method == "hive8":
            hive_deconv(nu, var, n_iters=n_iters, alpha=alpha, n_samples=n_samples,
                        device=device, seed=seed + r)
        else:
            raise ValueError(method)
        times.append(time.perf_counter() - t0)
    return times


def fit_loglog(xs, ys):
    """Least-squares slope of log y = a + b log x; returns (b, a, r2)."""
    lx, ly = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    b, a = np.polyfit(lx, ly, 1)
    pred = a + b * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(b), float(a), r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda:0")
    ns = cfg["ns"]
    ms = cfg["ms"]
    reps = int(cfg.get("reps", 3))
    var = float(cfg["var"])
    signal = cfg.get("signal", "twobump")
    seed = int(cfg.get("seed", 0))
    n_iters = int(cfg.get("n_iters", 8))
    alpha = float(cfg.get("alpha", 0.7))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())

    t_all = time.time()
    rows = []          # (method, n, m, time_mean, time_std)
    per_call = {}      # (method, n, m) -> list of per-rep times
    for n in ns:
        rng = np.random.RandomState(1000 * seed + 29)
        lam_true = planted_spectrum(n, signal, rng)
        nu = sample_observed(lam_true, var, device=device, seed=7000 + seed)
        for method in METHODS:
            m_list = ms if method == "hive8" else (0,)   # only hive8 uses m
            for m_try in m_list:
                times = time_method(method, nu, var, n_iters, alpha,
                                    m_try, device, seed, reps)
                key = (method, n, m_try)
                per_call[key] = times
                peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                rows.append({"method": method, "n": n, "m": m_try,
                             "time_mean": float(np.mean(times)),
                             "time_std": float(np.std(times)),
                             "peak_rss_mb": float(peak_mb)})
                print(f"[{time.time()-t_all:7.1f}s] n={n:5} m={m_try:4} "
                      f"{method:8} {np.mean(times):8.3f} +/- {np.std(times):7.3f} s",
                      flush=True)

    # log-log slopes
    fits = {}
    hive_ns = sorted({n for (me, n, m) in per_call if me == "hive8"})
    hive_ms = sorted({m for (me, n, m) in per_call if me == "hive8"})
    for m in hive_ms:
        xs = [n for (me, n, mm) in per_call if me == "hive8" and mm == m]
        ys = [np.mean(per_call[("hive8", n, m)]) for n in xs]
        if len(xs) >= 3:
            fits[f"hive8_vs_n_m{m}"] = {"slope": fit_loglog(xs, ys)[0]}
    for n in hive_ns:
        xs = [m for (me, nn, m) in per_call if me == "hive8" and nn == n]
        ys = [np.mean(per_call[("hive8", n, m)]) for m in xs]
        if len(xs) >= 2:
            fits[f"hive8_vs_m_n{n}"] = {"slope": fit_loglog(xs, ys)[0]}
    for method in [me for me in METHODS if me != "hive8"]:
        xs = [n for (me, n, m) in per_call if me == method]
        ys = [np.mean(per_call[(method, n, 0)]) for n in xs]
        if len(xs) >= 3:
            fits[f"{method}_vs_n"] = {"slope": fit_loglog(xs, ys)[0]}

    metrics = {"config": cfg, "rows": rows,
               "per_call_s": {f"{k[0]}_n{k[1]}_m{k[2]}": v for k, v in per_call.items()},
               "fits": fits, "wall_time_s": time.time() - t_all}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["method n m time time_std peak_rss_mb"]
    for r in rows:
        lines.append(f"{r['method']} {r['n']} {r['m']} "
                     f"{r['time_mean']:.6f} {r['time_std']:.6f} {r['peak_rss_mb']:.1f}")
    (data_dir / cfg.get("dat_name", "runtime_cost.dat")).write_text(
        "\n".join(lines) + "\n")

    print("\n--- fitted log-log slopes (expected: free ~2, phiinf8 ~2, "
          "hive8 ~3 in n, ~1 in m) ---")
    for k, v in fits.items():
        print(f"{k:16} {v['slope']:.3f}")
    print(f"results: {outdir}\nDONE")


if __name__ == "__main__":
    main()
