"""Free additive deconvolution baseline (the n->infinity limit of HiveDeconv).

Standard subordination-at-atoms estimator. Under free additive convolution R-transforms
add, R_S = R_C - R_N; for semicircle noise of variance var_mu, R_N(w) = var_mu * w, and the
subordination function is omega(z) = z - var_mu * G_C(z). Evaluating the deconvolution map
at each observed eigenvalue (the leading-order / first-order subordination) gives

    lambda_k = nu_k - var_mu * Re G_C(nu_k + i*eta),     G_C(z) = (1/n) sum_j 1/(z - nu_j).

This is the established free-deconvolution map. It is EXACT at var_mu = 0 (returns nu),
handles spectral outliers naturally (each eigenvalue is shifted individually), and is stable
on heavy-tailed real spectra -- unlike a from-scratch grid density reconstruction, which
mis-handles isolated outliers. We do not invent a variant.
"""
import numpy as np


def semicircle_quantiles(n, var=1.0):
    """n quantiles (sorted descending) of the semicircle law with the given variance.
    Density rho(x) = sqrt(4*var - x^2) / (2*pi*var) on [-2*sqrt(var), 2*sqrt(var)]."""
    R = 2.0 * np.sqrt(var)
    xs = np.linspace(-R, R, 20001)
    dens = np.sqrt(np.clip(R * R - xs * xs, 0.0, None)) / (2.0 * np.pi * var)
    cdf = np.cumsum(dens)
    cdf = cdf / cdf[-1]
    probs = (np.arange(n) + 0.5) / n
    q = np.interp(probs, cdf, xs)
    return np.sort(q)[::-1].copy()


def _stieltjes(z, atoms):
    """G_C(z) = mean_k 1/(z - atom_k) for complex z (vectorized over z)."""
    z = z[:, None]
    return np.mean(1.0 / (z - atoms[None, :]), axis=1)


def free_additive_deconv(nu, var_mu, eta=None):
    """Recover the signal spectrum (sorted descending) from observed spectrum `nu` by
    removing semicircle noise of variance `var_mu`, via the subordination-at-atoms map."""
    nu = np.asarray(nu, dtype=float)
    n = nu.shape[0]
    if var_mu == 0.0 or n <= 1:
        return np.sort(nu)[::-1].copy()
    span = nu.max() - nu.min()
    if eta is None:
        # regularize near-degenerate eigenvalues at ~the mean spacing scale
        eta = max(span / n, 1e-6)
    z = nu + 1j * eta
    g = _stieltjes(z, nu)                       # G_C(nu_k + i*eta)
    lam = nu - var_mu * g.real                  # subordination shift
    return np.sort(lam)[::-1].copy()
