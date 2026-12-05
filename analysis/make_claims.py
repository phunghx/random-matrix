"""Claims ledger: every number the manuscript prose quotes, computed from the run outputs.

Writes analysis/claims.txt, one line per number: key = value  [source run]. The prose and the
passport cite these keys; scripts/check (integrity gate) compares the prose with this file.
Nothing here is typed by hand. Std over seeds is the population std, as in the run scripts.

Usage: python analysis/make_claims.py
"""
import collections
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
OUT = []


def runs(name):
    return sorted(glob.glob(os.path.join(RES, name, "*", "metrics.json")))


def load(path):
    return json.load(open(path))


def put(key, value, src, fmt="{:.3f}"):
    text = fmt.format(value) if isinstance(value, float) else str(value)
    OUT.append(f"{key} = {text}  [{os.path.relpath(os.path.dirname(src), RES)}]")


def rng(key, vals, src, fmt="{:.2f}"):
    put(key, f"{fmt.format(min(vals))}--{fmt.format(max(vals))}", src)


# --- E1 synthetic, n <= 512 (the run that contains n = 16) and n in {1024, 2048} ---------
e1 = [p for p in runs("e1_synthetic_r10") if 16 in {r["n"] for r in load(p)["rows"]}][-1]
rows = load(e1)["rows"]
put("e1.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", e1)
for s in ["uniform", "twobump", "lowrank", "mp"]:
    rs = [r for r in rows if r["signal"] == s]
    put(f"e1.{s}.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rs)}/{len(rs)}", e1)
    rng(f"e1.{s}.ratio_range", [r["w1_ratio_hive_free"] for r in rs], e1)
    put(f"e1.{s}.ratio_min_n", min(rs, key=lambda r: r["w1_ratio_hive_free"])["n"], e1)
    put(f"e1.{s}.losing_n", [r["n"] for r in rs if r["w1_ratio_hive_free"] >= 1], e1)
for s in ["uniform", "twobump", "lowrank", "mp"]:
    rs = [r for r in rows if r["signal"] == s]
    put(f"e1.{s}.topk_worse_than_free", [r["n"] for r in rs if r["tk_ratio_hive_free"] > 1], e1)
put("e1.max_seed_std", max(max(r["hive_w1_std"], r["free_w1_std"]) for r in rows), e1)
put("e1.lowrank.free_n128_512", "{:.3f}, {:.3f}".format(
    *[r["free_w1_mean"] for r in rows if r["signal"] == "lowrank" and r["n"] in (128, 512)]), e1)

e1s = [p for p in runs("e1_synthetic_r10") if 16 not in {r["n"] for r in load(p)["rows"]}][-1]
rows = load(e1s)["rows"]
put("e1scale.lowrank.free_n2048", [r["free_w1_mean"] for r in rows
                                   if r["signal"] == "lowrank" and r["n"] == 2048][0], e1s)
put("e1scale.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", e1s)
rng("e1scale.structured.ratio_range",
    [r["w1_ratio_hive_free"] for r in rows if r["signal"] != "uniform"], e1s)
for r in rows:
    if r["signal"] == "uniform":
        put(f"e1scale.uniform.ratio_n{r['n']}", r["w1_ratio_hive_free"], e1s, "{:.2f}")

ev = runs("e1_variance_r10")[-1]
rows = load(ev)["rows"]
rng("e1var.structured.ratio_range",
    [r["w1_ratio_hive_free"] for r in rows if r["signal"] != "uniform"], ev)
put("e1var.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", ev)
for r in sorted((r for r in rows if r["signal"] == "uniform"), key=lambda r: (r["n"], r["var_mu"])):
    put(f"e1var.uniform.n{r['n']}.var{r['var_mu']:g}", r["w1_ratio_hive_free"], ev, "{:.2f}")

# --- Bias anatomy (bias_scaling_r10, the exact-map re-run) ---------------------------------
bs = runs("bias_scaling_r10")[-1]
m = load(bs)
for s, v in m["decay_slopes"].items():
    put(f"bias.slope.{s}", v, bs, "{:.2f}")
bias512 = {r["signal"]: r["bias_mean"] for r in m["rows"] if r["n"] == 512}
e1rows = {(r["signal"], r["n"]): r for r in load(e1)["rows"]}
for s, b in bias512.items():
    g = e1rows[(s, 512)]["free_w1_mean"] - e1rows[(s, 512)]["hive_w1_mean"]
    put(f"bias.n512.{s}", b, bs, "{:.1e}")
    put(f"e1.gain_n512.{s}", g, e1, "{:.3f}")
    put(f"gain_over_bias_n512.{s}", g / b, bs, "{:.0f}")
for s, v in m.get("crosscheck_W1_mc_vs_analytic", {}).items():
    put(f"bias.crosscheck.{s}", v, bs, "{:.1e}")

# --- Jacobian and variance checks (m2_theory_r10) -----------------------------------------
m2 = runs("m2_theory_r10")[-1]
m = load(m2)
jac = m["thmA_jacobian"]
put("m2.rowcol_dev_max", max(max(r["max_rowsum_dev"], r["max_colsum_dev"]) for r in jac), m2,
    "{:.1e}")
rng("m2.perron", [r["perron_eig"] for r in jac], m2, "{:.6f}")
rng("m2.rate_predicted", [r["predicted_rate"] for r in jac], m2, "{:.4f}")
rng("m2.rate_observed", [r["observed_rate"] for r in jac], m2, "{:.4f}")
put("m2.trace_rate_maxdev", max(abs(r["trace_rate_observed"] - r["trace_rate_predicted"])
                                for r in jac), m2, "{:.1e}")
var = m["thmB_variance"]
rng("m2.nvar_eig_max", [r["nvar_eig_max"] for r in var], m2)
put("m2.nvar_eig_bulk", "{:.3f} -> {:.3f}".format(var[0]["nvar_eig_bulk"],
                                                   var[-1]["nvar_eig_bulk"]), m2)
put("m2.nvar_est_max", max(r["nvar_est_max"] for r in var), m2, "{:.1f}")
put("m2.n_draws", m["config"]["n_noise_draws"], m2)
put("m2.realize_seeds", len(m["config"]["realize_seeds"]), m2)

# --- Ablations (low-rank, n = 256) ---------------------------------------------------------
ab = runs("ablation_r10")[-1]
m = load(ab)
put("abl.free", m["free_w1"], ab)
for r in m["n_iters"]:
    put(f"abl.niters{r['n_iters']}", f"{r['w1_mean']:.4f} +- {r['w1_std']:.4f}", ab)
best = min(m["n_iters"], key=lambda r: r["w1_mean"])
put("abl.niters.best", best["n_iters"], ab)
for r in m["alpha"]:
    put(f"abl.alpha{r['alpha']:g}", r["w1_mean"], ab)
rng("abl.nsamples.w1_range", [r["w1_mean"] for r in m["n_samples"]], ab, "{:.4f}")
put("abl.nsamples.values", [r["n_samples"] for r in m["n_samples"]], ab)
for r in m["warm_start"]:
    put(f"abl.{r['label']}", r["w1_mean"], ab)

asi = runs("abl_sigma_iters_r10")[-1]
for v, o in load(asi)["optima"].items():
    put(f"ablsig.var{v}", f"best {o['best_n_iters']} ({o['best_w1']:.4f}); default ratio "
                          f"{o['default_ratio']:.3f}", asi)

q8 = runs("q8_sigma_r10")[-1]
m = load(q8)
curve = collections.defaultdict(dict)
for r in m["grid"]:
    curve[r["ratio"]][r["n_iters"]] = r["w1_mean"]
for r, b in m["best_per_ratio"].items():
    c = curve[float(r)]
    put(f"q8.ratio{r}", f"best n_iters {b['n_iters']} ({b['w1_mean']:.4f}); default/best "
                        f"{c[8] / b['w1_mean']:.3f}", q8)
under = [r for r in curve if r <= 1.0]
over = [r for r in curve if r > 1.0]
put("q8.under.default_vs_best_max",
    max(curve[r][8] / min(curve[r].values()) for r in under), q8, "{:.3f}")
rng("q8.over.default_vs_best", [curve[r][8] / min(curve[r].values()) for r in over], q8, "{:.1f}")
put("q8.matched_default", curve[1.0][8], q8, "{:.4f}")

# --- State-of-the-art comparison ----------------------------------------------------------
sc = runs("sota_compare")[-1]
m = load(sc)
summ = load(runs("rie_adaptive")[-1])["summary"]
ra = {(r["signal"], r["n"]): r for r in load(runs("rie_adaptive")[-1])["rows"]}
win = collections.Counter()
for r in m["spectrum_rows"]:
    cand = {k[:-8]: r[k] for k in r if k.endswith("_w1_mean")}
    cand["rie_adapt"] = ra[(r["signal"], r["n"])]["rie_adapt_w1_mean"]
    b = min(cand, key=cand.get)
    win[b] += 1
    OUT.append(f"sota.best.{r['signal']}.n{r['n']} = {b}")
put("sota.hive_best_cells", f"{win['hive']}/{len(m['spectrum_rows'])}", sc)
put("sota.best_counts", dict(win), sc)
fro = m["frobenius_rows"]
feas = ["naive", "free", "hive", "rie"]
put("sota.fro.rie_best_feasible", f"{sum(min(feas, key=lambda k: r[k + '_fro_mean']) == 'rie' for r in fro)}/{len(fro)}", sc)
put("sota.fro.hive_beats_naive", f"{sum(r['hive_fro_mean'] < r['naive_fro_mean'] for r in fro)}/{len(fro)}", sc)
put("sota.rie_adapt_beats_rie", f"{summ['adapt_beats_rie']}/{summ['n_cells']}", sc)

# --- Semi-synthetic MNIST / CIFAR-10 ------------------------------------------------------
for p in runs("e2_ml_r10"):
    rows = load(p)["rows"]
    ds = rows[0]["dataset"]
    put(f"e2.{ds}.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", p)
    rng(f"e2.{ds}.ratio_range", [r["w1_ratio_hive_free"] for r in rows], p)
    put(f"e2.{ds}.topk_wins", f"{sum(r['tk_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", p)
    lo = [r for r in rows if r["snr"] == min(x["snr"] for x in rows)]
    rng(f"e2.{ds}.ratio_range_lowest_snr", [r["w1_ratio_hive_free"] for r in lo], p)

# --- Organic quantization noise -----------------------------------------------------------
qd = runs("e2d_quant_r10")[-1]
rows = load(qd)["rows"]
put("e2d.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in rows)}/{len(rows)}", qd)
rng("e2d.ratio_range", [r["w1_ratio_hive_free"] for r in rows], qd)
put("e2d.floor_vs_realized_maxrel",
    max(abs(r["var_mu"] - r["var_mu_oracle"]) / r["var_mu_oracle"] for r in rows), qd, "{:.3f}")
ex = [r for r in rows if r["signal"] == "kernel_linear" and r["n"] == 256 and r["bits"] == 3]
if ex:
    put("e2d.example_linear256_b3", f"assumed {ex[0]['var_mu']:.2f} vs realized "
                                    f"{ex[0]['var_mu_oracle']:.2f}", qd)

# --- Minibatch (Wishart-type) negative result ---------------------------------------------
gg = runs("e2c_ggn_r10")[-1]
agg = load(gg)["aggregate"]
rng("e2c.ratio_range", [v["w1_ratio_hive_free"] for v in agg.values()], gg)
put("e2c.naive_best_all", all(v["naive_w1"] < min(v["free_w1"], v["hive_w1"])
                              for v in agg.values()), gg)

# --- Noise misspecification (e3) ----------------------------------------------------------
e3 = runs("e3_robustness_r10")[-1]
m = load(e3)
fam = m["family_mismatch"]
put("e3.family.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in fam)}/{len(fam)}", e3)
rng("e3.family.ratio_range", [r["w1_ratio_hive_free"] for r in fam], e3)
vm = m["variance_mismatch"]
put("e3.var.wins", f"{sum(r['w1_ratio_hive_free'] < 1 for r in vm)}/{len(vm)}", e3)
for a in sorted({r["assumed_var"] for r in vm}):
    rs = [r for r in vm if r["assumed_var"] == a]
    put(f"e3.var.assumed{a:g}", f"wins {sum(r['w1_ratio_hive_free'] < 1 for r in rs)}/{len(rs)}"
                                f", max ratio {max(r['w1_ratio_hive_free'] for r in rs):.2f}", e3)

# --- Revision experiments -----------------------------------------------------------------
cells = within = 0
dmax = 0.0
for run in ["phi_attr_e1_r10", "phi_attr_e2_r10", "phi_attr_e2_cifar_r10", "phi_attr_e2d_r10",
            "phi_attr_e2c_r10"]:
    p = runs(run)[-1]
    for r in load(p)["rows"]:
        d = abs(r["phi_w1_mean"] - r["hive_w1_mean"])
        cells += 1
        within += d <= r["hive_w1_std"]
        dmax = max(dmax, d)
put("attr.within_std", f"{within}/{cells}", p)
put("attr.max_diff", dmax, p, "{:.4f}")

pc = runs("phi_inf_conv10")[-1]
d = collections.defaultdict(list)
for r in load(pc)["rows"]:
    d[(r["signal"], r["n"], r["method"])].append(r["w1"])
worse = sum(c > e for k in d if k[2] == "phiinf_conv"
            for c, e in zip(d[k], d[(k[0], k[1], "phiinf8")]))
put("conv150.worse_seed_cells", f"{worse}/{sum(len(v) for k, v in d.items() if k[2] == 'phiinf8')}", pc)
for s, n in [("twobump", 256), ("lowrank", 512)]:
    put(f"conv150.{s}{n}", "150 steps {:.3f} vs 8 steps {:.3f}".format(
        sum(d[(s, n, "phiinf_conv")]) / 10, sum(d[(s, n, "phiinf8")]) / 10), pc)
cs = os.path.join(RES, "_checks", "conv_steps.json")
if os.path.exists(cs):
    c = json.load(open(cs))
    put("conv150.hit_cap", f"{sum(x['nsteps'] == 150 for x in c)}/{len(c)}", cs)
    rng("conv150.final_residual", [x["res_last"] for x in c], cs, "{:.3f}")
    rng("conv150.first_residual", [x["res_first"] for x in c], cs, "{:.3f}")

st = runs("stopping")[-1]
g = load(st)["grid"]
put("stop.within_best_std", f"{sum(abs(v['disc']['1.0']['w1_mean'] - v['w1_best']) <= v['w1_best_std'] for v in g.values())}/{len(g)}", st)
put("stop.worse_than_fix8", [k for k, v in g.items() if v["disc"]["1.0"]["w1_mean"] > v["w1_fix8"]], st)
put("stop.beats_free", f"{sum(v['disc']['1.0']['w1_mean'] < v['w1_free'] for v in g.values())}/{len(g)}", st)

ve = runs("var_est")[-1]
m = load(ve)
for k, rep in m["replicate"].items():
    put(f"varest.ratio.{k.replace(',', '.n')}", f"{rep['ratio_mean']:.3f} +- {rep['ratio_std']:.3f}", ve)
wins = collections.defaultdict(list)
for k, v in m["grid"].items():
    for r in m["config"]["ratios"]:
        wins[r].append(v["findeconv_8"][str(r)]["w1_mean"] < v["free"][str(r)]["w1_mean"])
put("varest.findeconv_beats_free_ratios", [r for r, w in wins.items() if all(w)], ve)
put("varest.findeconv_loses_ratios", [r for r, w in wins.items() if not any(w)], ve)

re_ = runs("robust_ext")[-1]
t = collections.defaultdict(dict)
for r in load(re_)["rows"]:
    t[(r["family"], r["signal"], r["n"])][r["method"]] = (r["w1_mean"], r["w1_std"])
beat = [k for k, v in t.items() if v["free"][0] - v["hive8"][0] > v["hive8"][1]]
put("robext.beats_free", f"{len(beat)}/{len(t)}", re_)
put("robext.not_beating", sorted(k for k in t if k not in beat), re_)
out = [v for k, v in t.items() if k[0] == "outlier"]
gue = {k[1:]: v for k, v in t.items() if k[0] == "gue"}
rng("robext.outlier_vs_gue_hive", [v["hive8"][0] / gue[k[1:]]["hive8"][0]
                                   for k, v in t.items() if k[0] == "outlier"], re_, "{:.1f}")

mb = runs("m_budget")[-1]
t = collections.defaultdict(list)
for r in load(mb)["rows"]:
    t[(r["signal"], r["n"])].append(r)
put("mbudget.max_spread", max(max(x["w1_mean"] for x in v) - min(x["w1_mean"] for x in v)
                              for v in t.values()), mb, "{:.4f}")
put("mbudget.min_std", min(x["w1_std"] for v in t.values() for x in v), mb, "{:.4f}")

ds = runs("downstream")[-1]
d = collections.defaultdict(list)
for r in load(ds)["rows"]:
    d[(r["demo"], r["bits"], r["method"])].append(r["acc"])
for b in [3, 4, 5]:
    put(f"down.mnist.b{b}", ", ".join(f"{me} {sum(d[('mnist_krr', b, me)]) / 10:.3f}"
                                      for me in ["naive", "free", "phi8", "hive8", "oracle"]), ds)
for b in [3, 4, 5, 6, 8]:
    put(f"down.wdbc.b{b}", ", ".join(f"{me} {sum(d[('wdbc_lda', b, me)]) / 10:.3f}"
                                     for me in ["naive", "free", "phi8", "hive8", "oracle"]), ds)
for b in [6, 8]:
    put(f"down.mnist.b{b}", ", ".join(f"{me} {sum(d[('mnist_krr', b, me)]) / 10:.3f}"
                                      for me in ["naive", "free", "phi8", "hive8", "oracle"]), ds)
fail = [s for s in range(10) if d[("mnist_krr", 4, "hive8")][s] < 0.2]
put("down.mnist.b4.failed_seeds", fail, ds)

rt = runs("runtime_cost")[-1]
m = load(rt)
for k, v in m["fits"].items():
    put(f"runtime.slope.{k}", v["slope"], rt, "{:.2f}")
tt = {(r["method"], r["m"], r["n"]): r for r in m["rows"]}
for key in [("hive8", 32, 128), ("hive8", 32, 2048), ("hive8", 512, 2048), ("phiinf8", 0, 128),
            ("phiinf8", 0, 2048), ("free", 0, 2048)]:
    put(f"runtime.{key[0]}.m{key[1]}.n{key[2]}", tt[key]["time_mean"], rt, "{:.3g}")
put("runtime.peak_rss_gb", max(r["peak_rss_mb"] for r in m["rows"]) / 1024, rt, "{:.1f}")

open(os.path.join(ROOT, "analysis", "claims.txt"), "w").write("\n".join(OUT) + "\n")
print("wrote analysis/claims.txt,", len(OUT), "lines")
