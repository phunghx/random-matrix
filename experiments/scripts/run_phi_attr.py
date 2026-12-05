#!/usr/bin/env python3
"""n->infinity-map attribution for the main results (Pattern Recognition major revision,
Reviewer #4 and the editor: "compare against the same iteration using the n->infinity map").

For a finished FinDeconv run (E1 synthetic, E2 MNIST/CIFAR kernels and weights, E2d
quantization, E2c minibatch noise), this script regenerates every observation exactly as
the original script drew it -- importing that script's own signal/observation functions --
and runs the SAME damped schedule (n_iters, alpha from the config) against the analytic
n->infinity map Phi_inf (src.phi_inf_iteration) instead of the Monte-Carlo finite-n map.
FinDeconv itself is not re-run: its numbers come from the reference run.

Identity check: free deconvolution is recomputed on the regenerated observations and must
reproduce the reference run's free W1 in every cell (exact for synthetic signals; the
weight-Gram signals retrain a small MLP, so they are compared to a tolerance). A cell that
fails the check is reported and the run exits non-zero.

Usage: python experiments/scripts/run_phi_attr.py --exp e1|e2|e2d|e2c \
           --config experiments/configs/<original>_r10.yaml --ref <reference metrics.json>
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.free_deconv import free_additive_deconv                # noqa: E402
from src.phi_inf_iteration import phi_inf_deconv                # noqa: E402
from src.metrics import wasserstein1_sorted                     # noqa: E402
from src.runenv import env_text                                 # noqa: E402

EXACT_TOL = 1e-10      # synthetic and kernel signals: identical observations
TRAINED_TOL = 1e-6     # weight-Gram signals retrain an MLP (thread-order float noise)


def observations(exp, cfg, device):
    """Yield (cell_key, seed, lam_true, nu, var_mu) in the original script's order."""
    seeds = cfg["seeds"]
    if exp == "e1":
        from src.signals import planted_spectrum
        from src.horn_sampling import sample_observed
        var_mu = float(cfg["var_mu"])
        for kind in cfg["signals"]:
            for n in cfg["ns"]:
                for seed in seeds:
                    lam = planted_spectrum(n, kind, np.random.RandomState(1000 * seed + 7))
                    nu = sample_observed(lam, var_mu, device=device, seed=5000 + seed)
                    yield (kind, n), seed, lam, nu, var_mu
    elif exp == "e2":
        from run_e2_ml import signal_spectrum
        from src.horn_sampling import sample_observed
        cells = [(ds, f"kernel_{k}", n) for ds in cfg.get("datasets", ["mnist"])
                 for k in cfg["kernels"] for n in cfg["kernel_ns"]]
        cells += [(ds, "weight_gram", cfg["weight_hidden"])
                  for ds in cfg.get("datasets", ["mnist"])]
        for ds, kind, n in cells:
            for var_mu in cfg["var_mus"]:
                for seed in seeds:
                    lam = signal_spectrum(kind, n, seed, cfg, dataset=ds)
                    nu = sample_observed(lam, var_mu, device=device, seed=5000 + seed)
                    yield (ds, kind, n, float(var_mu)), seed, lam, nu, float(var_mu)
    elif exp == "e2d":
        from run_e2d_quant import centered_spectrum, signal_matrix
        from src.quantize import stochastic_quantize, quantization_var_mu
        cells = [(ds, f"kernel_{k}", n) for ds in cfg.get("datasets", ["mnist"])
                 for k in cfg["kernels"] for n in cfg["kernel_ns"]]
        cells += [(ds, "weight_gram", cfg["weight_hidden"])
                  for ds in cfg.get("datasets", ["mnist"])]
        for ds, kind, n in cells:
            for bits in cfg["bits"]:
                for seed in seeds:
                    S = signal_matrix(kind, n, seed, cfg, ds)
                    lam = centered_spectrum(S)
                    C, delta = stochastic_quantize(S, bits=bits,
                                                   rng=np.random.default_rng(9001 + seed))
                    var_mu = quantization_var_mu(delta, S.shape[0])
                    yield (ds, kind, n, int(bits)), seed, lam, centered_spectrum(C), var_mu
    elif exp == "e2c":
        from run_e2c_ggn import minibatch_gram_and_varhat
        from src.ml_matrices import penultimate_features
        for seed in seeds:
            phi = penultimate_features(hidden=cfg["hidden"], epochs=cfg["epochs"],
                                       n_full=cfg["n_full"], seed=seed)
            G = (phi.T @ phi) / phi.shape[0]
            phi = phi / np.sqrt(np.linalg.eigvalsh(G).std())
            G = (phi.T @ phi) / phi.shape[0]
            lam = np.sort(np.linalg.eigvalsh(G))[::-1].copy()
            lam = lam - lam.mean()
            rng = np.random.RandomState(7919 + seed)
            for B in cfg["batch_sizes"]:                 # same rng order as run_e2c_ggn
                ghat, var_mu_hat = minibatch_gram_and_varhat(phi, B, rng)
                nu = np.sort(np.linalg.eigvalsh(ghat))[::-1].copy()
                yield (int(B),), seed, lam, nu - nu.mean(), var_mu_hat
    else:
        raise ValueError(f"unknown experiment: {exp}")


def ref_free(exp, ref):
    """Reference free W1 keyed like observations(): per seed where the run stored it,
    otherwise the per-cell mean (key, None)."""
    out = {}
    if exp == "e1":
        for r in ref["rows"]:
            for seed, v in zip(ref["config"]["seeds"], r["free_w1_seeds"]):
                out[((r["signal"], r["n"]), seed)] = v
    elif exp == "e2":
        for r in ref["rows"]:
            out[((r["dataset"], r["signal"], r["n"], float(r["var_mu"])), None)] = r["free_w1_mean"]
    elif exp == "e2d":
        for r in ref["rows"]:
            out[((r["dataset"], r["signal"], r["n"], int(r["bits"])), None)] = r["free_w1_mean"]
    elif exp == "e2c":
        for r in ref["rows"]:
            out[((int(r["batch"]),), r["seed"])] = r["free_w1"]
    return out


def ref_hive(exp, ref):
    """Reference FinDeconv W1 per cell (mean, std)."""
    out = {}
    for r in ref["rows"]:
        if exp == "e1":
            out[(r["signal"], r["n"])] = (r["hive_w1_mean"], r["hive_w1_std"])
        elif exp == "e2":
            out[(r["dataset"], r["signal"], r["n"], float(r["var_mu"]))] = (r["hive_w1_mean"], r["hive_w1_std"])
        elif exp == "e2d":
            out[(r["dataset"], r["signal"], r["n"], int(r["bits"]))] = (r["hive_w1_mean"], r["hive_w1_std"])
        elif exp == "e2c":
            out.setdefault((int(r["batch"]),), []).append(r["hive_w1"])
    if exp == "e2c":
        out = {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}
    return out


def attribute(exp, cfg, ref, device, log=print):
    """Per cell: phi8 and free W1 over seeds, plus the identity check against `ref`."""
    hcfg = cfg["hive"]
    tol = TRAINED_TOL if exp in ("e2c",) else EXACT_TOL
    rfree, cells, checks = ref_free(exp, ref), {}, []
    per_seed_ref = exp in ("e1", "e2c")
    t0 = time.time()
    for key, seed, lam, nu, var_mu in observations(exp, cfg, device):
        free = wasserstein1_sorted(free_additive_deconv(nu, var_mu), lam)
        lam8, _ = phi_inf_deconv(nu, var_mu, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"])
        c = cells.setdefault(key, {"phi": [], "free": [], "naive": []})
        c["phi"].append(wasserstein1_sorted(lam8, lam))
        c["free"].append(free)
        c["naive"].append(wasserstein1_sorted(nu, lam))
        if per_seed_ref:
            r = rfree.get((key, seed))
            checks.append({"cell": list(key), "seed": seed, "free": free, "ref": r,
                           "ok": r is not None and abs(free - r) <= tol})
        log(f"[{time.time()-t0:8.1f}s] {key} seed={seed} free={free:.6f} phi8={c['phi'][-1]:.6f}")
    if not per_seed_ref:
        for key, c in cells.items():
            r = rfree.get((key, None))
            m = float(np.mean(c["free"]))
            kind = key[1] if len(key) > 1 else ""
            t = TRAINED_TOL if kind == "weight_gram" else tol
            checks.append({"cell": list(key), "seed": None, "free": m, "ref": r,
                           "ok": r is not None and abs(m - r) <= t})
    hive = ref_hive(exp, ref)
    rows = []
    for key, c in cells.items():
        h = hive.get(key, (float("nan"), float("nan")))
        rows.append({"cell": list(key),
                     "phi_w1_mean": float(np.mean(c["phi"])), "phi_w1_std": float(np.std(c["phi"])),
                     "free_w1_mean": float(np.mean(c["free"])), "free_w1_std": float(np.std(c["free"])),
                     "naive_w1_mean": float(np.mean(c["naive"])),
                     "hive_w1_mean": h[0], "hive_w1_std": h[1],
                     "phi_seeds": [float(v) for v in c["phi"]]})
    return rows, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["e1", "e2", "e2d", "e2c"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ref", required=True, help="metrics.json of the FinDeconv run")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    ref = json.loads(Path(args.ref).read_text())
    device = cfg.get("device", "cpu")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = Path(args.config).stem             # e2_r10 vs e2_cifar_r10 share a run name
    outdir = ROOT / "results" / f"phi_attr_{tag}" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(Path(args.config).read_text())
    (outdir / "env.txt").write_text(env_text())
    (outdir / "ref.txt").write_text(str(Path(args.ref).resolve()) + "\n")

    rows, checks = attribute(args.exp, cfg, ref, device,
                             log=lambda s: print(s, flush=True))
    bad = [c for c in checks if not c["ok"]]
    (outdir / "metrics.json").write_text(json.dumps(
        {"exp": args.exp, "config": cfg, "ref": str(Path(args.ref).resolve()),
         "rows": rows, "identity_checks": checks, "identity_failures": len(bad)}, indent=2))

    data_dir = REPO / "analysis" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = ["cell hive_w1 hive_w1_std phi_w1 phi_w1_std free_w1 free_w1_std naive_w1"]
    for r in rows:
        lines.append(f"{'/'.join(map(str, r['cell']))} {r['hive_w1_mean']:.6f} "
                     f"{r['hive_w1_std']:.6f} {r['phi_w1_mean']:.6f} {r['phi_w1_std']:.6f} "
                     f"{r['free_w1_mean']:.6f} {r['free_w1_std']:.6f} {r['naive_w1_mean']:.6f}")
    (data_dir / f"phi_attr_{tag}.dat").write_text("\n".join(lines) + "\n")

    print(f"\nidentity check: {len(checks) - len(bad)}/{len(checks)} pass")
    for c in bad[:10]:
        print(f"  FAIL {c}")
    print(f"results: {outdir}\nDONE")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
