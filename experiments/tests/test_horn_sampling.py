import numpy as np
import torch

from src.horn_sampling import gue_spectrum, forward_map, sample_observed


def test_gue_spectrum_semicircle_support():
    # Scaled GUE eigenvalues lie (w.h.p.) within ~[-2,2]*sqrt(var) for the chosen
    # normalization N = sqrt(var*n)*G, whose limiting spectrum is semicircle radius 2*sqrt(var).
    n, var = 200, 1.0
    lam = gue_spectrum(n, var=var, device="cpu", seed=0)
    assert lam.shape == (n,)
    # sorted decreasing
    assert np.all(np.diff(lam) <= 1e-9)
    radius = 2.0 * np.sqrt(var)
    assert lam.max() < radius * 1.25
    assert lam.min() > -radius * 1.25


def test_forward_map_zero_noise_is_identity():
    # With zero noise variance the observed spectrum equals the signal spectrum.
    lam = np.sort(np.array([3.0, 1.0, -1.0, -3.0]))[::-1].copy()
    out = forward_map(lam, var_mu=0.0, n_samples=8, device="cpu", seed=1)
    assert np.allclose(out, lam, atol=1e-6)


def test_forward_map_increases_spread():
    # Adding GUE noise should (in expectation) widen the spectrum: larger std.
    lam = np.zeros(64)  # all-zero signal -> observed is pure scaled GUE
    out = forward_map(lam, var_mu=1.0, n_samples=200, device="cpu", seed=2)
    assert out.std() > 0.5  # semicircle radius 2 -> std ~ 1


def test_forward_map_reproducible():
    lam = np.linspace(2, -2, 32)
    a = forward_map(lam, var_mu=0.5, n_samples=50, device="cpu", seed=7)
    b = forward_map(lam, var_mu=0.5, n_samples=50, device="cpu", seed=7)
    assert np.allclose(a, b)


def test_sample_observed_shape():
    lam = np.linspace(2, -2, 16)
    nu = sample_observed(lam, var_mu=0.5, device="cpu", seed=3)
    assert nu.shape == (16,)
    assert np.all(np.diff(nu) <= 1e-9)  # sorted decreasing


def test_auto_chunk_matches_fixed_chunk():
    # Default (n-adaptive) chunking must give identical results to a fixed chunk.
    lam = np.linspace(2, -2, 128)
    a = forward_map(lam, var_mu=0.5, n_samples=40, device="cpu", seed=5)            # auto
    b = forward_map(lam, var_mu=0.5, n_samples=40, device="cpu", seed=5, chunk=64)  # fixed
    assert np.allclose(a, b)


def test_auto_chunk_shrinks_for_large_n():
    from src.horn_sampling import _auto_chunk, _CHUNK
    assert _auto_chunk(128) == _CHUNK
    assert _auto_chunk(1024) >= 1
    assert 1 <= _auto_chunk(2048) < _CHUNK     # shrinks so n=2048 fits 16 GiB
