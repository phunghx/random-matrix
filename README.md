# FinDeconv: finite-size spectral deconvolution by damped, early-stopped inversion of the forward map

Code, experiment configurations, raw results and analysis scripts for the paper
*Finite-Size Spectral Deconvolution by Damped, Early-Stopped Inversion of the Forward Map*
(H. X. Phung). Archived on Zenodo: [doi:10.5281/zenodo.24852919](https://doi.org/10.5281/zenodo.24852919).

FinDeconv recovers the spectrum of a signal matrix `S` from the spectrum of a noisy observation
`S + N`, where `N` is additive Gaussian (GUE) noise of known variance. It starts from the
free-deconvolution estimate and takes a few damped fixed-point steps against a forward map
evaluated by Monte-Carlo, stopping early. In the code the estimator is `hive_deconv` in
`experiments/src/deconv.py`; "hive" is the method's working name.

## Contents

| Path | What it holds |
|---|---|
| `experiments/src/` | the estimator, the baselines, the forward maps, metrics and data loaders |
| `experiments/scripts/` | one `run_*.py` entry point per experiment |
| `experiments/configs/` | one YAML file per run; the `*_r10.yaml` files and the files without a 5-seed twin are the ten-seed runs reported in the paper |
| `experiments/tests/` | `pytest` tests |
| `experiments/results/` | the raw output of every reported run: `config.yaml`, `metrics.json`, `env.txt` (Python and package versions, code version) |
| `analysis/` | scripts that turn the results into the paper's tables (`analysis/tables/`), data files (`analysis/data/`) and TikZ figures (`analysis/figures/`) |
| `analysis/claims.txt` | every number quoted in the text, with the run it comes from |
| `passport/revision_ledger.md` | each quoted number linked to its run, configuration and code version |

## Set-up

The experiments ran on CPU in double precision, with Python 3.8 or 3.10 and the pinned packages:

```
pip install -r requirements.txt
python -m pytest experiments/tests
```

Tests that need a dataset are skipped when it is missing. The real-data experiments use MNIST,
CIFAR-10 and the UCI Wisconsin breast-cancer (WDBC) data. `experiments/scripts/provision_datasets.py`
downloads them into `~/datasets`, the default location; set `MNIST_ROOT`, `CIFAR_ROOT` or `UCI_ROOT`
to use another one.

## Running an experiment

Every script takes its configuration and writes a new folder
`experiments/results/<name>/<timestamp>/`. Run the scripts from the repository root, for example

```
python experiments/scripts/run_e1_synthetic.py --config experiments/configs/e1_r10.yaml
```

| Experiment in the paper | Script | Configuration | Results folder |
|---|---|---|---|
| Synthetic spectra | `run_e1_synthetic.py` | `e1_r10.yaml` | `e1_synthetic_r10/20261203_134348` |
| Large matrices (n = 1024, 2048) | `run_e1_synthetic.py` | `e1_scale_r10.yaml` | `e1_synthetic_r10/20261203_134353` |
| Noise-variance sweep | `run_e1_variance.py` | `e1_var_r10.yaml` | `e1_variance_r10` |
| Which forward map does the work | `run_phi_attr.py` | `e1_r10.yaml`, `e2_r10.yaml`, `e2_cifar_r10.yaml`, `e2d_r10.yaml`, `e2c_r10.yaml` | `phi_attr_*` |
| 150 steps against 8 | `run_phi_inf.py` | `phi_inf_conv10.yaml` | `phi_inf_conv10` |
| Finite-n bias | `run_bias_scaling.py` | `bias_scaling_r10.yaml` | `bias_scaling_r10/20261204_163524` |
| Jacobian and variance checks | `run_m2_theory.py` | `m2_theory_r10.yaml` | `m2_theory_r10` |
| Stopping rule | `run_stopping.py` | `stopping.yaml` | `stopping` |
| Comparison with other estimators | `run_sota_compare.py`, `run_rie_adaptive.py`, `run_moment_nodes.py` | `sota_compare_r10.yaml`, `moment_nodes_r10.yaml` | `sota_compare`, `rie_adaptive`, `moment_nodes_r10` |
| MNIST and CIFAR-10 spectra | `run_e2_ml.py` | `e2_r10.yaml`, `e2_cifar_r10.yaml` | `e2_ml_r10` |
| Quantization noise | `run_e2d_quant.py` | `e2d_r10.yaml` | `e2d_quant_r10` |
| Noise models and variances | `run_e3_robustness.py`, `run_robust_ext.py`, `run_var_est.py` | `e3_r10.yaml`, `robust_ext.yaml`, `var_est.yaml` | `e3_robustness_r10`, `robust_ext`, `var_est` |
| Monte-Carlo budget and run time | `run_m_budget.py`, `run_runtime.py` | `m_budget.yaml`, `runtime.yaml` | `m_budget`, `runtime_cost` |
| Ablations | `run_ablation.py`, `run_abl_sigma_iters.py`, `run_q8_sigma.py` | `abl_r10.yaml`, `abl_sigma_iters_r10.yaml`, `q8_r10.yaml` | `ablation_r10`, `abl_sigma_iters_r10`, `q8_sigma_r10` |
| Downstream classification | `run_downstream.py` | `downstream.yaml` | `downstream` |
| Minibatch curvature (negative result) | `run_e2c_ggn.py` | `e2c_r10.yaml` | `e2c_ggn_r10` |

`run_phi_attr.py` reruns the same steps with the exact n-to-infinity map on the observations of a
finished run; give it `--exp`, `--config` and `--ref` (the `metrics.json` of that run, listed in
the `ref.txt` of each `phi_attr_*` folder). `experiments/results/_checks/` holds one extra check of
the 150-step runs. The configuration files without the `_r10` suffix and a ten-seed twin are the
five-seed runs of the first version of the paper; `bias_scaling_r10/20261203_134359` is an earlier
run superseded by `20261204_163524`.

## Tables, figures and quoted numbers

The scripts in `analysis/` read `experiments/results/` and need only the Python standard library
and NumPy. To rebuild the tables and data files, and then the list of quoted numbers and the
ledger:

```
for f in analysis/make_*.py; do
  case "$f" in *make_claims.py|*make_passport.py) ;; *) python "$f" ;; esac
done
python analysis/make_claims.py
python analysis/make_passport.py
```

The figures are TikZ/pgfplots sources that read the data files and are compiled with the paper.

## Code versions

The ledger names the commit of the development repository that produced each run. For the runs
of the revision it is recorded in the run's `env.txt`; for the earlier ten-seed runs,
whose `env.txt` has no commit field, it was taken from run logs that are not included here, so
`make_passport.py` run in this repository shows `-` for them. That history is not published; this
repository starts from a snapshot of its final state. The experiment code in it is the code of the
last runs (commit `fa054a1` in the ledger), apart from two default dataset paths,
comments, descriptions and printed messages (the method's published name replaces its working name). Earlier runs, listed under commits `e8fef0f` and `e1b1093`, used an earlier version of
the same code. In the `phi_attr_*` results,
the absolute path of the reference run on the machine that ran it was replaced by its path in
this repository; no number was changed.

## Citation

Please cite the paper and the archived code:
H. X. Phung, *Finite-Size Spectral Deconvolution by Damped, Early-Stopped Inversion of the Forward
Map*, code and data, Zenodo, [doi:10.5281/zenodo.24852919](https://doi.org/10.5281/zenodo.24852919).
