"""Export E1 W1 ratio (hive/free) vs n for each signal, with bootstrap 95% CIs (R2.7).

Reads the latest E1 metrics.json (which stores per-seed W1 via *_w1_seeds); writes
analysis/data/e1_ratio.dat with, per signal, the point ratio and the +/- bootstrap error
(1000 paired resamples over the 5 seed-level W1 values, fixed RNG for reproducibility).
Traceable: passport/E1_synthetic.md."""
import json, glob, os
import numpy as np

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# content-aware: select the main n<=512 e1 run (contains n=16), not the large-n scale run
# which shares the e1_synthetic results-dir name.
_cands = sorted(glob.glob(os.path.join(root, "experiments/results/e1_synthetic_r10/*/metrics.json")))
mfile = [c for c in _cands if 16 in {r["n"] for r in json.load(open(c))["rows"]}][-1]
rows = json.load(open(mfile))["rows"]

signals = ["uniform", "twobump", "lowrank", "mp"]
ns = sorted({r["n"] for r in rows})
by = {(r["signal"], r["n"]): r for r in rows}

N_BOOT = 1000
rng = np.random.RandomState(20260617)


def ratio_ci(r):
    """Point ratio mean(hive)/mean(free) and paired bootstrap 2.5/97.5 percentiles."""
    h = np.asarray(r["hive_w1_seeds"], dtype=float)
    f = np.asarray(r["free_w1_seeds"], dtype=float)
    point = h.mean() / f.mean()
    s = len(h)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.randint(0, s, s)            # paired resample over seeds
        boots[b] = h[idx].mean() / f[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, point - lo, hi - point      # ratio, err_minus, err_plus


out = os.path.join(root, "analysis/data/e1_ratio.dat")
header = "n " + " ".join(f"{s} {s}_em {s}_ep" for s in signals)
with open(out, "w") as fh:
    fh.write(header + "\n")
    for n in ns:
        cells = [str(n)]
        for s in signals:
            ratio, em, ep = ratio_ci(by[(s, n)])
            cells += [f"{ratio:.4f}", f"{em:.4f}", f"{ep:.4f}"]
        fh.write(" ".join(cells) + "\n")
print("wrote", out)
