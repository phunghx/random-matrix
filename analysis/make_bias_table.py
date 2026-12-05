"""Emit the finite-n bias-characterization table (reviewer M2/M3) from the latest
bias_scaling run: per signal, the log-log decay slope of W1(F_n,Phi_inf) in n, the bias at
n=512, the edge/bulk concentration ratio, and the MC-vs-analytic Phi_inf cross-check.
Traceable: passport/bias_scaling.md."""
import glob
import json
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mfile = sorted(glob.glob(os.path.join(
    root, "experiments/results/bias_scaling_r10/*/metrics.json")))[-1]
M = json.load(open(mfile))
rows = M["rows"]
slopes = M["decay_slopes"]
cross = M["crosscheck_W1_mc_vs_analytic"]

label = {"twobump": "two-bump", "lowrank": "low-rank", "mp": "Marchenko--Pastur"}
prof = {r["signal"]: r for r in rows if "edge_over_bulk" in r}      # the profile_n rows
bias512 = {r["signal"]: r["bias_mean"] for r in rows if r["n"] == 512}

lines = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"signal & decay slope & bias at $n{=}512$ & edge/bulk & $\Phi_\infty$ check \\",
         r" & ($\log\mathcal{W}_1$ vs $\log n$) & ($\times10^{-3}$) & ratio & ($\times10^{-3}$) \\",
         r"\midrule"]
for sig in ["twobump", "lowrank", "mp"]:
    lines.append(
        f"{label[sig]} & ${slopes[sig]:.2f}$ & ${1e3*bias512[sig]:.2f}$ & "
        f"${prof[sig]['edge_over_bulk']:.2f}$ & ${1e3*cross[sig]:.2f}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]

out = os.path.join(root, "analysis/tables/bias_scaling_table.tex")
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out)
