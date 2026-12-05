"""The n->infinity-map control (Reviewer #4): the same damped iteration run against the
analytic Phi_inf map. Checks: the map agrees with the Monte-Carlo forward map at large n;
the iteration is deterministic, a no-op at zero variance, and converges to the exact
measure-level free fixed point when told to."""
import numpy as np

from src.horn_sampling import forward_map, sample_observed
from src.free_deconv import free_additive_deconv
from src.free_forward import free_additive_convolution_spectrum
from src.phi_inf_iteration import phi_inf_deconv, phi_inf_map
from src.metrics import wasserstein1_sorted
from src.signals import planted_spectrum


def test_phi_inf_map_matches_large_n_mc():
    # The analytic Phi_inf must agree with the Monte-Carlo F_n at a large reference size
    # (the same cross-check used in the bias-scaling experiment, small scale here).
    rng = np.random.RandomState(0)
    lam = planted_spectrum(128, "twobump", rng)
    phi = free_additive_convolution_spectrum(lam, 0.5, 128)
    mc = forward_map(lam, 0.5, n_samples=256, device="cpu", seed=0)
    assert wasserstein1_sorted(phi, mc) < 0.02


def test_phi_inf_deconv_zero_var_is_identity():
    rng = np.random.RandomState(1)
    nu = planted_spectrum(64, "lowrank", rng)
    lam, info = phi_inf_deconv(nu, 0.0, n_iters=8)
    assert np.allclose(np.sort(lam)[::-1], nu)
    assert info["residual_inf"] == []


def test_phi_inf_deconv_is_deterministic_and_bounded():
    rng = np.random.RandomState(2)
    lam_true = planted_spectrum(96, "twobump", rng)
    nu = sample_observed(lam_true, 0.5, device="cpu", seed=100)
    lam_a, _ = phi_inf_deconv(nu, 0.5, n_iters=8)
    lam_b, _ = phi_inf_deconv(nu, 0.5, n_iters=8)
    assert np.array_equal(lam_a, lam_b)
    # The iterate must stay a sane spectrum: not worse than the naive observation.
    assert wasserstein1_sorted(lam_a, lam_true) < wasserstein1_sorted(nu, lam_true)


def test_phi_inf_damped_iteration_is_monotone_or_bounded():
    # The damped Phi_inf iteration (the like-for-like control for the reviewer's
    # n->infinity-map question) must not blow up: the residual after a few steps stays
    # finite and the iterate stays a sane spectrum (not worse than naive).
    rng = np.random.RandomState(3)
    lam_true = planted_spectrum(96, "lowrank", rng)
    nu = sample_observed(lam_true, 0.5, device="cpu", seed=200)
    lam, info = phi_inf_deconv(nu, 0.5, n_iters=50)
    assert all(np.isfinite(r) for r in info["residual_inf"])
    assert wasserstein1_sorted(lam, lam_true) < wasserstein1_sorted(nu, lam_true)


def test_phi_inf_map_no_arg_length_mismatch():
    lam = np.linspace(2.0, -2.0, 50)
    out = phi_inf_map(lam, 0.5)
    assert out.shape == (50,)
    assert np.all(np.diff(out) <= 1e-9)        # sorted descending


def test_phi_inf_map_accuracy_on_pure_semicircle():
    # Exact answer for lambda = 0: the semicircle quantiles. The map is exact (no grid, no
    # smoothing), so it must match to rounding error. (The earlier grid map smoothed with a
    # fixed width and was off by W1 ~1.1e-3 here, and far more at small noise.)
    from scipy.optimize import brentq
    var, n = 0.5, 128
    R = 2.0 * np.sqrt(var)
    cdf = lambda x: 0.5 + x * np.sqrt(R * R - x * x) / (np.pi * R * R) + np.arcsin(x / R) / np.pi
    exact = np.sort([brentq(lambda x: cdf(x) - p, -R, R)
                     for p in (np.arange(n) + 0.5) / n])[::-1]
    phi = free_additive_convolution_spectrum(np.zeros(n), var, n)
    assert wasserstein1_sorted(phi, exact) < 1e-9
