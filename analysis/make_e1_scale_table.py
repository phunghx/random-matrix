"""E1 scaling table (reviewer M4): FinDeconv vs free vs naive W1 at large n in {1024, 2048},
demonstrating the finite-n gain persists at ML scale. Reads the e1_synthetic run whose rows
include n>=1024 (the scale run), NOT merely the latest. Traceable: passport/E1_synthetic.md."""
import glob
import json
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pm(mean, std, bold=False):
    """mean with the seed std (population std over seeds) in small type."""
    m = f"\\textbf{{{mean:.3f}}}" if bold else f"{mean:.3f}"
    return m + f"{{\\scriptsize$\\pm${std:.3f}}}"
cands = glob.glob(os.path.join(root, "experiments/results/e1_synthetic_r10/*/metrics.json"))
mfile = None
for c in sorted(cands):
    rows = json.load(open(c))["rows"]
    if rows and max(r["n"] for r in rows) >= 1024:
        mfile = c
rows = json.load(open(mfile))["rows"]

label = {"uniform": "uniform", "twobump": "two-bump", "lowrank": "low-rank",
         "mp": "Marchenko--Pastur"}
ns = sorted({r["n"] for r in rows})
by = {(r["signal"], r["n"]): r for r in rows}

lines = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"signal & $n$ & FinDeconv & free & naive & ratio \\", r"\midrule"]
for s in ["uniform", "twobump", "lowrank", "mp"]:
    for n in ns:
        r = by[(s, n)]
        ratio = r["w1_ratio_hive_free"]
        rcell = f"\\textbf{{{ratio:.3f}}}" if ratio < 1.0 else f"{ratio:.3f}"
        hv = pm(r["hive_w1_mean"], r["hive_w1_std"], bold=ratio < 1.0)
        lines.append(f"{label[s] if n==ns[0] else ''} & {n} & {hv} & "
                     f"{pm(r['free_w1_mean'], r['free_w1_std'])} & "
                     f"{pm(r['naive_w1_mean'], r['naive_w1_std'])} & {rcell} \\\\")
    lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]

out = os.path.join(root, "analysis/tables/e1_scale_table.tex")
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out, "from", os.path.basename(os.path.dirname(mfile)))
