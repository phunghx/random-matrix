"""E1 noise-variance sweep (reviewer M4): emit (i) a ratio-vs-variance figure data file at
n=512 and (ii) a supplementary table of hive/free W1 ratios over all (signal, n, variance)
cells. Reads the latest e1_variance metrics.json. Traceable: passport/E1_synthetic.md."""
import glob
import json
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mfile = sorted(glob.glob(os.path.join(
    root, "experiments/results/e1_variance_r10/*/metrics.json")))[-1]
rows = json.load(open(mfile))["rows"]

signals = ["uniform", "twobump", "lowrank", "mp"]
label = {"uniform": "uniform", "twobump": "two-bump", "lowrank": "low-rank",
         "mp": "Marchenko--Pastur"}
vars_ = sorted({r["var_mu"] for r in rows})
ns = sorted({r["n"] for r in rows})
by = {(r["signal"], r["n"], r["var_mu"]): r for r in rows}

# (i) figure data: ratio vs variance at n=512
nfig = 512
out = os.path.join(root, "analysis/data/e1_variance_ratio.dat")
with open(out, "w") as fh:
    fh.write("var " + " ".join(signals) + "\n")
    for v in vars_:
        cells = [f"{v:g}"]
        for s in signals:
            cells.append(f"{by[(s, nfig, v)]['w1_ratio_hive_free']:.4f}")
        fh.write(" ".join(cells) + "\n")
print("wrote", out)

# (ii) supplementary table: ratio over all cells
hdr = "signal & $n$ & " + " & ".join(f"$\\sigma^2{{=}}{v:g}$" for v in vars_) + r" \\"
lines = [r"\begin{tabular}{ll" + "c" * len(vars_) + "}", r"\toprule", hdr, r"\midrule"]
for s in signals:
    for n in ns:
        cells = [label[s] if n == ns[0] else "", str(n)]
        for v in vars_:
            r = by[(s, n, v)]["w1_ratio_hive_free"]
            cell = f"\\textbf{{{r:.2f}}}" if r < 1.0 else f"{r:.2f}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
out2 = os.path.join(root, "analysis/tables/e1_variance_table.tex")
open(out2, "w").write("\n".join(lines) + "\n")
print("wrote", out2)
