"""Tests for the forward-map Jacobian (Hellmann-Feynman + double stochasticity, Theorem A)."""
import numpy as np

from src.jacobian import forward_jacobian, iteration_spectrum
from src.horn_sampling import forward_map


def test_each_draw_doubly_stochastic():
    # A single draw: rows sum to ||u_k||^2 = 1, columns to (sum_k u_k u_k^*)_jj = 1, exactly.
    lam = np.linspace(-2.0, 2.0, 16)
    J, info = forward_jacobian(lam, var_mu=0.5, n_samples=1, seed=0)
    assert np.allclose(J.sum(axis=1), 1.0, atol=1e-10)   # rows
    assert np.allclose(J.sum(axis=0), 1.0, atol=1e-10)   # columns
    assert (J >= -1e-12).all()
    assert info["max_rowsum_dev"] < 1e-10
    assert info["max_colsum_dev"] < 1e-10


def test_mean_doubly_stochastic_and_nonneg():
    lam = np.linspace(-3.0, 3.0, 24)
    J, _ = forward_jacobian(lam, var_mu=0.5, n_samples=64, seed=1)
    assert np.allclose(J.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(J.sum(axis=0), 1.0, atol=1e-9)
    assert (J >= -1e-12).all()


def test_jacobian_matches_finite_difference():
    # Hellmann-Feynman: J[:,j] equals the central difference of F_n w.r.t. lambda_j.
    # Common random numbers (same seed) cancel the MC noise => tight agreement.
    lam = np.array([5.0, 3.0, 1.0, -1.0, -3.0, -5.0])   # well separated, no crossings
    var, m, seed = 0.3, 4000, 7
    J, _ = forward_jacobian(lam, var, n_samples=m, seed=seed)
    delta = 1e-3
    for j in (0, 2, 5):
        lp = lam.copy(); lp[j] += delta
        lm = lam.copy(); lm[j] -= delta
        fd = (forward_map(lp, var, n_samples=m, seed=seed)
              - forward_map(lm, var, n_samples=m, seed=seed)) / (2.0 * delta)
        assert np.max(np.abs(fd - J[:, j])) < 3e-2


def test_perron_eigenvalue_one_and_allones():
    lam = np.linspace(-2.0, 2.0, 20)
    J, _ = forward_jacobian(lam, var_mu=0.5, n_samples=128, seed=3)
    spec = iteration_spectrum(J, alpha=0.7)
    assert abs(spec["perron_eig"] - 1.0) < 1e-6
    assert spec["spectral_gap"] < 1.0                    # second eigenvalue strictly inside
    assert abs(spec["trace_mode_rate"] - 0.3) < 1e-9
    # all-ones is the right eigenvector for eigenvalue 1
    w, V = np.linalg.eig(J)
    k = int(np.argmin(np.abs(w - 1.0)))
    vec = np.abs(V[:, k].real)
    vec /= vec.max()
    assert vec.min() > 0.9                               # ~ constant vector
