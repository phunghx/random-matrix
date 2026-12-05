"""B-b ablation: sigma^2 x n_iters interaction grid is well-formed.

Mechanics only -- whether the elbow drifts with noise is the empirical result, not a
unit-test claim. This locks the grid shape, finiteness, and the per-sigma argmin helper.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_abl_sigma_iters import compute_grid, per_sigma_optima  # noqa: E402


def test_grid_shape_and_finite():
    # Tiny grid: 2 sigma^2 x 2 n_iters x 1 seed, small n/m for speed.
    grid = compute_grid("lowrank", n=32, var_grid=[0.25, 1.0],
                        n_iters_grid=[0, 2], alpha=0.7, n_samples=8,
                        seeds=[0], device="cpu")
    assert set(grid.keys()) == {0.25, 1.0}
    for var, rows in grid.items():
        assert [r["n_iters"] for r in rows] == [0, 2]
        for r in rows:
            assert np.isfinite(r["w1_mean"]) and np.isfinite(r["w1_std"])
            assert r["w1_mean"] >= 0.0


def test_per_sigma_optima_picks_argmin():
    grid = {0.5: [{"n_iters": 0, "w1_mean": 0.16, "w1_std": 0.0},
                  {"n_iters": 8, "w1_mean": 0.04, "w1_std": 0.0},
                  {"n_iters": 30, "w1_mean": 0.05, "w1_std": 0.0}]}
    opt = per_sigma_optima(grid, default_iters=8)
    assert opt[0.5]["best_n_iters"] == 8
    assert abs(opt[0.5]["best_w1"] - 0.04) < 1e-12
    # default is the argmin here, so the robustness ratio is exactly 1.
    assert abs(opt[0.5]["default_ratio"] - 1.0) < 1e-12
