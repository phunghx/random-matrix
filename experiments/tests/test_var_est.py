"""Variance-mismatch sweep (run_var_est): mechanics only -- grid shape, finiteness,
method dispatch, and determinism (the same observation is reused across ratios).
The shape of the degradation curve is an empirical result, not a unit-test claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_var_est import METHODS, deconvolve, sweep_cell  # noqa: E402


def test_sweep_cell_shape_and_finite():
    res = sweep_cell("lowrank", n=32, var_true=0.5, ratio_grid=[0.5, 1.0],
                     seeds=[0], n_iters=2, alpha=0.7, n_samples=8,
                     device="cpu")
    assert set(res.keys()) == set(METHODS)
    for m in METHODS:
        assert set(res[m].keys()) == {0.5, 1.0}
        for r in res[m]:
            assert np.isfinite(res[m][r]["w1_mean"])
            assert np.isfinite(res[m][r]["w1_std"])
            assert res[m][r]["w1_mean"] >= 0.0


def test_deconvolve_dispatch_matches_direct_calls():
    from src.horn_sampling import sample_observed
    from src.free_deconv import free_additive_deconv
    from src.phi_inf_iteration import phi_inf_deconv
    from src.deconv import hive_deconv
    nu = sample_observed(np.zeros(32), 0.5, device="cpu", seed=0)
    var = 0.25
    assert np.allclose(deconvolve(nu, var, "free", 2, 0.7, 8, "cpu", 0),
                       free_additive_deconv(nu, var))
    lam, _ = phi_inf_deconv(nu, var, n_iters=2, alpha=0.7)
    assert np.allclose(deconvolve(nu, var, "phi_inf_8", 2, 0.7, 8, "cpu", 0), lam)
    lam2, _ = hive_deconv(nu, var, n_iters=2, alpha=0.7, n_samples=8,
                          device="cpu", seed=0)
    assert np.allclose(deconvolve(nu, var, "findeconv_8", 2, 0.7, 8, "cpu", 0),
                       lam2)


def test_sweep_is_deterministic_shared_observation():
    # Two identical cells must agree bit-for-bit: the same seeded observation is
    # drawn once and reused across all ratios and methods.
    a = sweep_cell("twobump", n=32, var_true=0.5, ratio_grid=[0.5, 1.5], seeds=[1],
                   n_iters=1, alpha=0.7, n_samples=4, device="cpu")
    b = sweep_cell("twobump", n=32, var_true=0.5, ratio_grid=[0.5, 1.5], seeds=[1],
                   n_iters=1, alpha=0.7, n_samples=4, device="cpu")
    for m in METHODS:
        for r in (0.5, 1.5):
            assert a[m][r]["w1_mean"] == b[m][r]["w1_mean"]


def test_replicate_cell_uses_the_sweep_observation_and_a_close_estimate():
    from run_var_est import replicate_cell
    res = replicate_cell("lowrank", n=64, var_true=0.5, seeds=[0, 1], n_iters=1,
                         alpha=0.7, n_samples=4, device="cpu")
    assert abs(res["ratio_mean"] - 1.0) < 0.05          # sigma_hat^2 / sigma^2
    assert set(res["methods"]) == set(METHODS)
    for m in METHODS:
        assert np.isfinite(res["methods"][m]["w1_mean"])


def test_replicate_observation_equals_sweep_observation():
    from src.horn_sampling import observed_matrix, sample_observed
    from src.signals import planted_spectrum
    lam = planted_spectrum(32, "twobump", np.random.RandomState(1000 * 2 + 11))
    c1 = observed_matrix(lam, 0.5, seed=6000 + 2)
    assert np.allclose(np.sort(np.linalg.eigvalsh(c1))[::-1],
                       sample_observed(lam, 0.5, seed=6000 + 2))
