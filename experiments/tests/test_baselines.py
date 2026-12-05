"""Correctness of the SOTA baselines. These define what each baseline must do before we
run the comparison; they encode the math, not the desired outcome."""
import numpy as np

from src.baselines import (
    free_deconv_moments,
    rie_clean_eigenvalues,
    rie_clean_eigenvalues_adaptive,
    rie_clean_matrix,
    rie_oracle_clean,
    lw_linear_shrinkage,
    _free_cumulants_from_moments,
)
from src.free_deconv import free_additive_deconv
from src.metrics import wasserstein1_sorted


def test_free_cumulants_semicircle():
    # Semicircle of variance v: free cumulants are kappa_1=0, kappa_2=v, rest ~0.
    v = 1.7
    R = 2.0 * np.sqrt(v)
    xs = np.linspace(-R, R, 40001)
    dens = np.sqrt(np.clip(R * R - xs * xs, 0.0, None)) / (2.0 * np.pi * v)
    w = dens / dens.sum()
    m = np.array([np.sum(w * xs ** j) for j in range(1, 7)])
    kappa = _free_cumulants_from_moments(m, 6)
    assert abs(kappa[0]) < 1e-2            # kappa_1
    assert abs(kappa[1] - v) < 5e-2        # kappa_2 = variance
    assert abs(kappa[2]) < 5e-2            # kappa_3 ~ 0
    assert abs(kappa[3]) < 5e-2            # kappa_4 ~ 0 (semicircle is "free-Gaussian")


def test_moment_deconv_zero_noise_identity():
    nu = np.sort(np.random.RandomState(1).randn(64))[::-1].copy()
    lam = free_deconv_moments(nu, var_mu=0.0)
    assert np.allclose(lam, nu, atol=1e-6)


def test_moment_deconv_agrees_with_subordination():
    # The independent moment/cumulant free-deconv route must agree with subordination-at-atoms
    # (same estimand, exact for semicircle noise). The moment output is a COARSE measure
    # (few Gauss nodes, resampled to n equal-weight points), so we compare via quantile
    # Wasserstein-1, not element-wise. Agreement => our free baseline is the genuine optimum.
    rng = np.random.RandomState(3)
    lam_true = np.sort(rng.uniform(-1, 3, size=200))[::-1]
    nu = np.sort(lam_true + 0.3 * rng.randn(200))[::-1]
    a = free_additive_deconv(nu, var_mu=0.5)
    b = free_deconv_moments(nu, var_mu=0.5)
    span = nu.max() - nu.min()
    # variance (second moment) must match closely -- both remove exactly var from the spread
    assert abs(b.var() - a.var()) < 0.15 * a.var()
    # and the full distributions agree to within a small fraction of the spectral span
    assert wasserstein1_sorted(a, b) < 0.1 * span


def test_rie_shrinks_twice_as_much_as_free():
    # On the same observed spectrum, RIE's shift from nu must be ~2x free-deconv's shift.
    rng = np.random.RandomState(5)
    nu = np.sort(rng.uniform(0, 5, size=300))[::-1]
    free = free_additive_deconv(nu, var_mu=0.6)
    rie = rie_clean_eigenvalues(nu, var_mu=0.6)
    nu_s = np.sort(nu)[::-1]
    shift_free = np.abs(nu_s - free)
    shift_rie = np.abs(nu_s - rie)
    # interior atoms only (edges have boundary effects); ratio ~2
    sl = slice(30, 270)
    ratio = np.median(shift_rie[sl] / np.clip(shift_free[sl], 1e-9, None))
    assert 1.6 < ratio < 2.4


def test_rie_matrix_matches_oracle_better_than_free():
    # The factor-2 closed-form RIE should reconstruct S (Frobenius) close to the oracle RIE,
    # and better than the factor-1 free shift applied as a matrix. Verifies the factor-2.
    rng = np.random.RandomState(7)
    n = 120
    var = 0.5
    lam = np.sort(rng.uniform(-1, 3, size=n))[::-1]
    S = np.diag(lam).astype(complex)
    # GUE noise N = sqrt(var/n) * (Hermitian standard)
    g = (rng.randn(n, n) + 1j * rng.randn(n, n))
    M = 0.5 * (g + g.conj().T)
    N = np.sqrt(var / n) * M
    C = S + N
    evals, evecs = np.linalg.eigh(C)
    Xi_rie = rie_clean_matrix(evals, evecs, var)
    Xi_oracle = rie_oracle_clean(S, evecs)
    # factor-1 (free) applied as a matrix, for contrast
    nu = evals
    z = nu + 1j * max((nu.max() - nu.min()) / n, 1e-6)
    gc = np.mean(1.0 / (z[:, None] - nu[None, :]), axis=1)
    xi_free = nu - var * gc.real
    Xi_free = (evecs * xi_free) @ evecs.conj().T
    err = lambda A: np.linalg.norm(A - S, "fro")
    assert err(Xi_rie) < err(Xi_free)          # factor-2 beats factor-1 on Frobenius
    assert err(Xi_rie) < 1.3 * err(Xi_oracle)  # and is close to the oracle optimum


def test_lw_shrinks_variance_to_signal_level():
    rng = np.random.RandomState(9)
    nu = np.sort(rng.uniform(0, 4, size=256))[::-1]
    var = 0.5
    lam = lw_linear_shrinkage(nu, var)
    # variance should drop by ~var (the removed noise variance)
    assert lam.var() < nu.var()
    assert abs(lam.var() - (nu.var() - var)) < 0.1 * nu.var()


def test_moment_deconv_higher_nodes_contract():
    # The moment baseline must accept a larger n_nodes (R2.8: show its ceiling) and still
    # return a length-n, sorted-descending spectrum.
    rng = np.random.RandomState(13)
    nu = np.sort(rng.uniform(0, 4, size=128))[::-1]
    for k in (6, 12, 20):
        est = free_deconv_moments(nu, var_mu=0.5, n_nodes=k)
        assert est.shape == nu.shape
        assert np.all(np.diff(est) <= 1e-6)


def test_all_outputs_sorted_descending():
    rng = np.random.RandomState(11)
    nu = np.sort(rng.uniform(0, 3, size=128))[::-1]
    for est in (free_deconv_moments(nu, 0.4),
                rie_clean_eigenvalues(nu, 0.4),
                rie_clean_eigenvalues_adaptive(nu, 0.4),
                lw_linear_shrinkage(nu, 0.4)):
        assert np.all(np.diff(est) <= 1e-6)


def test_rie_adaptive_matches_fixed_on_uniform_spacing():
    # With exactly uniform eigenvalue spacing the local eta ~ global eta, so the adaptive RIE
    # reduces to the fixed-eta factor-2 RIE: it is a refinement of the same estimator, not a
    # different one.
    nu = np.linspace(0.0, 5.0, 300)
    var = 0.5
    fixed = rie_clean_eigenvalues(nu, var)
    adapt = rie_clean_eigenvalues_adaptive(nu, var)
    span = nu.max() - nu.min()
    assert wasserstein1_sorted(adapt, fixed) < 0.02 * span


def test_rie_adaptive_zero_noise_identity():
    rng = np.random.RandomState(17)
    nu = np.sort(rng.uniform(0, 3, size=128))[::-1]
    assert np.allclose(rie_clean_eigenvalues_adaptive(nu, 0.0), np.sort(nu)[::-1])


def test_rie_adaptive_keeps_factor_two_character():
    # The adaptive RIE is the SAME optimal shrinkage (only the regularizer is local), so its shift
    # from nu is ~2x the free-deconv shift in the interior.
    rng = np.random.RandomState(19)
    nu = np.sort(rng.uniform(0, 5, size=300))[::-1]
    free = free_additive_deconv(nu, var_mu=0.6)
    adapt = rie_clean_eigenvalues_adaptive(nu, var_mu=0.6)
    nu_s = np.sort(nu)[::-1]
    sl = slice(30, 270)
    ratio = np.median(np.abs(nu_s - adapt)[sl] / np.clip(np.abs(nu_s - free)[sl], 1e-9, None))
    assert 1.5 < ratio < 2.5
