"""Emit the free-deconvolution regularizer (eta) sensitivity table (reviewer m1) from
analysis/data/abl_eta.dat. Shows the free baseline's W1 is insensitive to eta over a broad
range, with the default (auto = span/n) near-optimal. Traceable: passport/ablation.md."""
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dat = os.path.join(root, "analysis/data/abl_eta.dat")
rows = [ln.split() for ln in open(dat).read().splitlines()[1:]]

lines = [r"\begin{tabular}{lc}", r"\toprule",
         r"regularizer $\eta$ & free-deconv $\mathcal{W}_1$ \\", r"\midrule"]
for label, eta, w1, std in rows:
    name = r"default ($\mathrm{span}/n$)" if label == "auto" else f"${float(eta):g}$"
    lines.append(f"{name} & ${float(w1):.4f} \\pm {float(std):.4f}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]

out = os.path.join(root, "analysis/tables/abl_eta_table.tex")
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out)
