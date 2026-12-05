import numpy as np

from src.deconv import hive_deconv
from src.horn_sampling import sample_observed
from src.metrics import wasserstein1_sorted


def test_zero_noise_recovers_observed():
    nu = np.sort(np.array([5.0, 2.0, 0.0, -2.0, -5.0]))[::-1].copy()
    lam, info = hive_deconv(nu, var_mu=0.0, n_iters=3, n_samples=8, device="cpu", seed=0)
    assert np.allclose(lam, nu, atol=1e-4)


def test_warm_start_equals_free_when_no_iters():
    from src.free_deconv import free_additive_deconv, semicircle_quantiles
    nu = semicircle_quantiles(128, var=2.0)
    lam_free = free_additive_deconv(nu, var_mu=1.0)
    lam, info = hive_deconv(nu, var_mu=1.0, n_iters=0, n_samples=4, device="cpu", seed=0)
    assert np.allclose(lam, lam_free, atol=1e-8)


def test_recovers_planted_spectrum_better_than_naive():
    # Plant a signal, observe signal+GUE, deconvolve. Should beat "do nothing" (naive=nu).
    rng = np.random.RandomState(0)
    n = 64
    lam_true = np.sort(rng.uniform(-3, 3, size=n))[::-1].copy()
    nu = sample_observed(lam_true, var_mu=0.5, device="cpu", seed=5)
    lam_hat, _ = hive_deconv(nu, var_mu=0.5, n_iters=8, n_samples=64, device="cpu", seed=5)
    err_hat = wasserstein1_sorted(lam_hat, lam_true)
    err_naive = wasserstein1_sorted(nu, lam_true)
    assert err_hat < err_naive


def test_cold_start_begins_at_observed():
    # warm_start=False with n_iters=0 must return the observed spectrum (sorted), not the
    # free-deconv warm start. Locks the R3.15 ablation switch.
    nu = np.sort(np.array([5.0, 2.0, 0.0, -2.0, -5.0]))[::-1].copy()
    lam, info = hive_deconv(nu, var_mu=1.0, n_iters=0, n_samples=4,
                            device="cpu", seed=0, warm_start=False)
    assert np.allclose(lam, nu, atol=1e-12)
    assert info["warm_start"] == "observed_nu"


def test_warm_and_cold_start_both_valid_and_distinct():
    # Mechanics only: both modes return a length-n sorted-descending spectrum and, with a
    # nonzero step budget, the two trajectories differ (different initial point). Whether
    # warm-start actually lowers W1 is the empirical R3.15 ablation, not a unit-test claim.
    rng = np.random.RandomState(2)
    n = 64
    lam_true = np.sort(rng.randn(n))[::-1].copy()
    lam_true[: n // 8] += 3.0
    lam_true = np.sort(lam_true)[::-1].copy()
    nu = sample_observed(lam_true, var_mu=0.5, device="cpu", seed=7)
    warm, iw = hive_deconv(nu, var_mu=0.5, n_iters=8, n_samples=64,
                           device="cpu", seed=7, warm_start=True)
    cold, ic = hive_deconv(nu, var_mu=0.5, n_iters=8, n_samples=64,
                           device="cpu", seed=7, warm_start=False)
    for est in (warm, cold):
        assert est.shape == nu.shape
        assert np.all(np.diff(est) <= 1e-6)
    assert iw["warm_start"] == "free_additive_deconv"
    assert ic["warm_start"] == "observed_nu"
    assert not np.allclose(warm, cold)
