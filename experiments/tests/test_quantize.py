"""Tests for organic quantization noise (M3)."""
import numpy as np
import pytest

from src.quantize import stochastic_quantize, quantization_var_mu


def _sym(n, seed):
    rng = np.random.RandomState(seed)
    a = rng.randn(n, n)
    return (a + a.T) / 2.0


def test_quantize_is_symmetric():
    M = _sym(64, 0)
    C, _ = stochastic_quantize(M, bits=4, rng=np.random.default_rng(0))
    assert np.allclose(C, C.T)
    assert C.shape == M.shape


def test_quantize_is_on_grid():
    # Off a uniform grid the distinct values are at most levels+1 (per triangle draw).
    M = _sym(64, 1)
    bits = 3
    C, delta = stochastic_quantize(M, bits=bits, rng=np.random.default_rng(1))
    R = float(np.abs(M).max())
    # every entry sits on the grid k*delta - R
    k = (C + R) / delta
    assert np.allclose(k, np.round(k), atol=1e-9)
    assert len(np.unique(np.round(k))) <= 2 ** bits


def test_quantize_is_unbiased():
    # Stochastic rounding: averaging many draws recovers M (up to clipping, none here).
    M = _sym(32, 2)
    rng = np.random.default_rng(2)
    acc = np.zeros_like(M)
    reps = 20000
    for _ in range(reps):
        C, _ = stochastic_quantize(M, bits=4, rng=rng)
        acc += C
    rms = float(np.sqrt(np.mean((acc / reps - M) ** 2)))       # standard error of the mean
    assert rms < 3e-3


@pytest.mark.parametrize("bits", [3, 4, 5])
def test_noise_floor_matches_delta_sq_over_6(bits):
    # The known floor var_mu = n*Delta^2/6 must match the realized per-entry error variance.
    M = _sym(96, 3)
    n = M.shape[0]
    rng = np.random.default_rng(3)
    off = ~np.eye(n, dtype=bool)
    per_entry = []
    for _ in range(200):
        C, delta = stochastic_quantize(M, bits=bits, rng=rng)
        e = (C - M)[off]
        per_entry.append(e.var())
    realized = float(np.mean(per_entry))
    predicted = delta ** 2 / 6.0
    assert abs(realized - predicted) / predicted < 0.15          # within 15%
    # equivalent semicircle variance uses the same relation
    assert abs(quantization_var_mu(delta, n) - n * realized) / (n * realized) < 0.15


def test_matrix_spectrum_matches_spectrum_fn():
    # kernel_gram_matrix must have the same (normalized) spectrum as kernel_gram_spectrum.
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import os
    from src.ml_matrices import (kernel_gram_matrix, kernel_gram_spectrum, MNIST_ROOT)
    if not os.path.isdir(os.path.join(MNIST_ROOT, "MNIST")):
        pytest.skip("offline MNIST not present")
    G = kernel_gram_matrix(128, kind="linear", seed=0)
    ev_mat = np.sort(np.linalg.eigvalsh(G))[::-1]
    ev_spec = kernel_gram_spectrum(128, kind="linear", seed=0)
    assert np.max(np.abs(ev_mat - ev_spec)) < 1e-9
