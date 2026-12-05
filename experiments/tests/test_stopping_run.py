"""Stopping-rule experiment (run_stopping): mechanics only -- curve shape, the stop index
read off the ratios, and agreement with a direct discrepancy-stopped run. Whether the rule
matches the best fixed step count is an empirical result, not a unit-test claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_stopping import first_below, stopping_cell  # noqa: E402


def test_first_below():
    assert first_below([3.0, 2.0, 0.9, 0.5], 1.0) == 2
    assert first_below([3.0, 2.0], 1.0) == 2          # never: the last iterate
    assert first_below([0.5], 1.0) == 0


def test_stopping_cell_shapes_and_consistency():
    res = stopping_cell("lowrank", n=32, var=0.5, seeds=[0, 1], t_max=6, alpha=0.7,
                        n_samples=16, taus=[1.0, 1.5], device="cpu")
    assert len(res["curve_mean"]) == 7 and len(res["curve_std"]) == 7
    assert np.isclose(res["w1_free"], res["curve_mean"][0])
    assert 0 <= res["t_best"] <= 6
    assert np.isclose(res["w1_best"], min(res["curve_mean"]))
    for tau in ("1.0", "1.5"):
        d = res["disc"][tau]
        assert len(d["t"]) == 2 and all(0 <= t <= 6 for t in d["t"])
        assert np.isfinite(d["w1_mean"]) and d["w1_mean"] >= 0
    # a larger tau never stops later
    assert all(a >= b for a, b in zip(res["disc"]["1.0"]["t"], res["disc"]["1.5"]["t"]))


def test_stop_index_matches_a_direct_discrepancy_run():
    from src.deconv import hive_deconv
    from src.horn_sampling import sample_observed
    from src.signals import planted_spectrum
    res = stopping_cell("twobump", n=32, var=0.5, seeds=[3], t_max=8, alpha=0.7,
                        n_samples=16, taus=[1.0], device="cpu")
    lam = planted_spectrum(32, "twobump", np.random.RandomState(1000 * 3 + 7))
    nu = sample_observed(lam, 0.5, device="cpu", seed=5000 + 3)
    _, info = hive_deconv(nu, 0.5, n_samples=16, alpha=0.7, seed=8000 + 3,
                          stop="discrepancy", tau=1.0, max_iters=8)
    assert res["disc"]["1.0"]["t"] == [info["stopped_at"]]
