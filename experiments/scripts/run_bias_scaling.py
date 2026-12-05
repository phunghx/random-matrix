#!/usr/bin/env python3
"""Bias characterization (reviewer M2/M3): how large is the finite-n bias |Phi_inf - F_n|,
how fast does it decay in n, and which eigenvalues carry it?

Phi_inf (the n->infinity forward limit) is estimated by the Monte-Carlo forward map at a
large reference size n_ref; the signal MEASURE is held fixed across n (only the quantization
changes), so W1(F_n, Phi_inf) isolates the finite-n bias. We fit its log-log decay slope and
record the per-eigenvalue bias profile (bulk vs edge). The analytic free-convolution map is
reported once as an independent cross-check.

Usage: python experiments/scripts/run_bias_scaling.py --config experiments/configs/bias_scaling.yaml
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

ROOT = Path(__file__).resolve().parents[1]          # .../experiments
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.signals import planted_spectrum                          # noqa: E402
from src.horn_sampling import forward_map                         # noqa: E402
from src.free_forward import (free_additive_convolution_spectrum,  # noqa: E402
                              _quantize_empirical)
from src.metrics import wasserstein1_sorted                       # noqa: E402
from src.runenv import env_text                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    var = float(cfg["var_mu"])
    device = cfg.get("device", "cuda:0")
    ns = cfg["ns"]
    n_ref = int(cfg["n_ref"])
    m, m_large, m_ref = int(cfg["m"]), int(cfg["m_large_n"]), int(cfg["m_ref"])
    profile_n = int(cfg["profile_n"])
    mseed = int(cfg["measure_seed"])
    seeds = cfg["seeds"]
    fit_ns = cfg["slope_fit_ns"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "results" / cfg["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "seed.txt").write_text(f"measure_seed: {mseed}\nnoise_seeds: {seeds}\n")

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rows, profiles, slopes, crosschecks = [], {}, {}, {}
    t0 = time.time()
    for sig in cfg["signals"]:
        # Fixed signal MEASURE: one draw at n_ref, reused (quantized) at every n.
        mu = planted_spectrum(n_ref, sig, np.random.RandomState(mseed))
        # Phi_inf reference: high-n MC forward map (seed 0, large m). Cross-check vs analytic.
        phi_ref = forward_map(mu, var, n_samples=m_ref, device=device, seed=1)
        phi_analytic = free_additive_convolution_spectrum(mu, var, n_ref)
        crosschecks[sig] = float(wasserstein1_sorted(phi_ref, phi_analytic))
        print(f"[{time.time()-t0:6.1f}s] {sig}: ref ready; "
              f"W1(F_nref, Phi_analytic)={crosschecks[sig]:.5f}", flush=True)

        for n in ns:
            lam_n = _quantize_empirical(mu, n)            # fixed measure, n-quantized
            mm = m_large if n >= 1024 else m
            biases = []
            fn_for_profile = []
            for s in seeds:
                fn = forward_map(lam_n, var, n_samples=mm, device=device, seed=1000 + s)
                phi_n = _quantize_empirical(phi_ref, n)   # Phi_inf at this resolution
                biases.append(wasserstein1_sorted(fn, phi_n))
                if n == profile_n:
                    fn_for_profile.append(np.sort(fn)[::-1])
            row = {"signal": sig, "n": n, "m": mm,
                   "bias_mean": float(np.mean(biases)),
                   "bias_std": float(np.std(biases)),
                   "bias_seeds": [float(b) for b in biases]}
            rows.append(row)
            print(f"[{time.time()-t0:6.1f}s] {sig:8} n={n:5} m={mm:4} "
                  f"bias={row['bias_mean']:.5f} +/- {row['bias_std']:.5f}", flush=True)

            if n == profile_n:
                phi_p = np.sort(_quantize_empirical(phi_ref, profile_n))[::-1]
                prof = np.mean([np.abs(f - phi_p) for f in fn_for_profile], axis=0)
                profiles[sig] = prof
                # edge-vs-bulk split: |bias| in the outer 10% indices vs the central 80%
                e = max(1, profile_n // 10)
                edge = float(prof[:e].mean() + prof[-e:].mean()) / 2.0
                bulk = float(prof[e:-e].mean())
                row["profile_edge_mean"] = edge
                row["profile_bulk_mean"] = bulk
                row["edge_over_bulk"] = edge / bulk if bulk > 0 else float("nan")
                print(f"           profile@n={profile_n}: edge={edge:.5f} bulk={bulk:.5f} "
                      f"edge/bulk={row['edge_over_bulk']:.2f}", flush=True)

        # log-log decay slope on fit_ns (well below n_ref)
        fit = [(r["n"], r["bias_mean"]) for r in rows
               if r["signal"] == sig and r["n"] in fit_ns and r["bias_mean"] > 0]
        if len(fit) >= 2:
            x = np.log(np.array([f[0] for f in fit], float))
            y = np.log(np.array([f[1] for f in fit], float))
            slope = float(np.polyfit(x, y, 1)[0])
            slopes[sig] = slope
            print(f"           decay slope (log W1 vs log n) = {slope:.2f}", flush=True)

    metrics = {"config": cfg, "rows": rows,
               "decay_slopes": slopes, "crosscheck_W1_mc_vs_analytic": crosschecks,
               "wall_time_s": time.time() - t0}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Export: per-signal decay curve (n bias_mean bias_std) and bias profile (idx_frac value).
    for sig in cfg["signals"]:
        sub = sorted([r for r in rows if r["signal"] == sig], key=lambda r: r["n"])
        lines = ["n bias_mean bias_std"]
        for r in sub:
            lines.append(f"{r['n']} {r['bias_mean']:.6f} {r['bias_std']:.6f}")
        (data_dir / f"bias_scaling_{sig}.dat").write_text("\n".join(lines) + "\n")
        prof = profiles[sig]
        plines = ["idx_frac bias"]
        for k, v in enumerate(prof):
            plines.append(f"{(k + 0.5) / len(prof):.5f} {v:.6f}")
        (data_dir / f"bias_profile_{sig}.dat").write_text("\n".join(plines) + "\n")

    print(f"\ndecay slopes: {slopes}")
    print(f"MC-vs-analytic cross-check W1: {crosschecks}")
    print(f"results: {outdir}")
    print(f"figure data: {data_dir}/bias_scaling_*.dat, bias_profile_*.dat")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
