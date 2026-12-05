"""Robustness extension (run_robust_ext): mechanics only -- cell shape, finiteness,
family dispatch (t3/outlier/sparse reach the sampler with their params),
determinism. The robustness ordering is an empirical result, not a unit-test claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_robust_ext import METHODS, eval_cell  # noqa: E402

HCFG = {"n_iters": 1, "alpha": 0.7, "n_samples": 4}


def _cell(family, params, **kw):
    base = dict(signal="lowrank", n=32, seed=0, var=0.5, family=family,
                fam_params=params, hcfg=HCFG, device="cpu")
    base.update(kw)
    return eval_cell(**base)


def test_cell_all_methods_finite():
    for fam, params in (("gue", {}), ("t3", {}), ("outlier", {"frac": 0.05, "amp": 5.0}),
                        ("sparse", {"keep": 0.1})):
        cell = _cell(fam, params)
        assert set(cell.keys()) == set(METHODS), fam
        for m in METHODS:
            assert np.isfinite(cell[m]) and cell[m] >= 0.0, (fam, m)


def test_outlier_params_change_the_observation():
    # frac=0 must reduce to the plain GUE draw (identical cell), frac>0 must not.
    a = _cell("outlier", {"frac": 0.0})
    g = _cell("gue", {})
    for m in METHODS:
        assert abs(a[m] - g[m]) < 1e-12, m
    b = _cell("outlier", {"frac": 0.05, "amp": 5.0})
    assert any(abs(b[m] - g[m]) > 1e-9 for m in METHODS)


def test_cell_deterministic():
    a = _cell("t3", {})
    b = _cell("t3", {})
    for m in METHODS:
        assert a[m] == b[m]
