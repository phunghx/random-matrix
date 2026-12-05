"""New noise families (t3 heavy-tail, outlier contamination, sparse) for the major
revision robustness study. All must keep the semicircle bulk (variance `var`,
radius 2*sqrt(var)) except `outlier`, which deliberately adds post-scale spikes."""
import numpy as np
import pytest

from src.horn_sampling import sample_observed_family

# Semicircle radius for var=0.5 and its 95th percentile of the eigenvalue values
# (~0.81*R; the positive side, since np.quantile is over values, not ranks).
VAR = 0.5
R = 2.0 * np.sqrt(VAR)
Q95 = 0.81 * R


@pytest.mark.parametrize("family,params", [("t3", None), ("sparse", {"keep": 0.1})])
def test_heavytail_and_sparse_keep_semicircle_bulk(family, params):
    # Zero signal => pure noise. Semicircle limit (universality for Wigner laws with
    # finite variance; per-entry variance preserved by the 1/sqrt(keep) rescale):
    # the spectral variance and the bulk (0.95 quantile) must match the semicircle.
    n = 512
    nu = sample_observed_family(np.zeros(n), VAR, family, device="cpu", seed=0,
                                family_params=params)
    assert nu.shape == (n,)
    assert abs(nu.var() - VAR) < 0.08
    assert abs(float(np.quantile(nu, 0.95)) - Q95) < 0.15


def test_t3_extreme_eigenvalue_not_pathological():
    # Finite-variance (df=3) tails: the top eigenvalue may poke above the bulk edge,
    # but nowhere near the Cauchy-scale blow-up (which the old one-draw denominator
    # produced).
    n = 512
    nu = sample_observed_family(np.zeros(n), VAR, "t3", device="cpu", seed=0)
    assert nu.max() < 4.0 * R
    assert np.all(np.isfinite(nu))


def test_outlier_family_creates_outliers():
    # A few post-scale spikes of amplitude 5 must produce extreme eigenvalues far above
    # the semicircle bulk edge (2*sqrt(0.5) ~= 1.41), while the bulk stays put. Each
    # spike displaces one eigenvalue up and one down, so with k=10 spikes the top ~2%
    # of the spectrum sits in spike territory: the bulk check must use a quantile
    # below that (q95 = 25th largest, safely inside the bulk).
    n = 512
    nu = sample_observed_family(np.zeros(n), VAR, family="outlier",
                                family_params={"frac": 0.02, "amp": 5.0},
                                device="cpu", seed=0)
    assert nu.max() > 4.0                      # spike eigenvalue near the amplitude
    assert np.quantile(nu, 0.95) < 1.6         # bulk edge essentially unchanged


def test_outlier_family_matches_gue_when_frac_zero():
    # frac=0 must reduce to the GUE draw itself (same seed => identical matrix).
    n = 256
    nu_out = sample_observed_family(np.zeros(n), VAR, family="outlier",
                                    family_params={"frac": 0.0},
                                    device="cpu", seed=7)
    nu_gue = sample_observed_family(np.zeros(n), VAR, family="gue",
                                    device="cpu", seed=7)
    assert np.allclose(nu_out, nu_gue)


def test_sparse_noise_matrix_is_hermitian_with_symmetric_mask():
    # The sparsity mask must be symmetric: an asymmetric mask gives a non-Hermitian matrix
    # whose spectrum then depends on which triangle the eigensolver happens to read.
    import torch
    from src.horn_sampling import _noise_matrix
    n, keep = 64, 0.3
    gen = torch.Generator(device="cpu").manual_seed(3)
    m = _noise_matrix(n, VAR, "sparse", "cpu", gen, {"keep": keep})
    assert torch.allclose(m, m.conj().transpose(-2, -1))
    off = m[~torch.eye(n, dtype=torch.bool)]
    assert abs(float((off != 0).double().mean()) - keep) < 0.05
