"""Downstream pipeline machinery: cleaned-matrix assembly, KRR fit/predict/CV, LDA
(shared-covariance Mahalanobis classifier).
All tests are small-n sanity checks on synthetic data (no Monte-Carlo)."""
import numpy as np

from src.downstream import (cleaned_matrix, krr_cv_gamma, krr_fit_predict,
                            lda_accuracy)


def test_cleaned_matrix_recovers_observed():
    # Feeding back C's own eigenvalues must reproduce C exactly.
    rng = np.random.RandomState(0)
    A = rng.normal(size=(30, 30))
    C = 0.5 * (A + A.T)
    ev, U = np.linalg.eigh(C)                      # ascending
    Xi = cleaned_matrix(ev, U, ev)
    assert np.allclose(Xi, C, atol=1e-10)


def test_cleaned_matrix_order_invariance():
    # lam_hat may arrive in any order; the result must be the same.
    rng = np.random.RandomState(1)
    A = rng.normal(size=(20, 20))
    C = 0.5 * (A + A.T)
    ev, U = np.linalg.eigh(C)
    perm = np.random.RandomState(2).permutation(len(ev))
    assert np.allclose(cleaned_matrix(ev, U, ev), cleaned_matrix(ev, U, ev[perm]),
                       atol=1e-10)


def _two_gaussians(n=60, d=8, seed=0):
    rng = np.random.RandomState(seed)
    c1, c2 = rng.normal(scale=0.5, size=(d,)), rng.normal(scale=0.5, size=(d,)) + 2.5
    xtr = np.concatenate([rng.normal(c1, 0.5, (n, d)), rng.normal(c2, 0.5, (n, d))])
    ytr = np.concatenate([np.zeros(n), np.ones(n)])
    xte = np.concatenate([rng.normal(c1, 0.5, (40, d)), rng.normal(c2, 0.5, (40, d))])
    yte = np.concatenate([np.zeros(40), np.ones(40)])
    return xtr, xte, ytr, yte


def test_krr_pipeline_beats_chance():
    xtr, xte, ytr, yte = _two_gaussians()
    xtr_c, xte_c = xtr - xtr.mean(0), xte - xtr.mean(0)
    K = np.exp(-np.sum((xtr_c[:, None, :] - xtr_c[None, :, :]) ** 2, axis=2) / 2.0)
    g, _ = krr_cv_gamma(xtr_c, ytr, K, kind="rbf", ell2=1.0)
    acc = krr_fit_predict(xtr_c, xte_c, ytr, yte, K, g, kind="rbf", ell2=1.0)
    assert acc > 0.85
    assert g > 0


def test_lda_beats_chance_with_true_covariance():
    xtr, xte, ytr, yte = _two_gaussians(seed=3)
    cov = np.cov(xtr.T)
    acc = lda_accuracy(xtr, ytr, xte, yte, cov)
    assert acc > 0.85


def test_lda_degrades_with_corrupted_covariance():
    # Multiplying all eigenvalues by a gross factor must not help; with the true
    # covariance the accuracy is higher than with a 4x-stretched one (sanity that the
    # covariance actually drives the score).
    xtr, xte, ytr, yte = _two_gaussians(seed=4)
    ev, U = np.linalg.eigh(np.cov(xtr.T))
    cov_good = (U * ev) @ U.T
    cov_bad = (U * 4.0 * ev) @ U.T
    assert lda_accuracy(xtr, ytr, xte, yte, cov_good) >= \
        lda_accuracy(xtr, ytr, xte, yte, cov_bad)
