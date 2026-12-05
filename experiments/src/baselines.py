"""SOTA baselines for additive spectral deconvolution, for an honest comparison.

Three families, each solving a *related but distinct* problem -- spelled out so the
comparison is fair rather than a strawman:

1. free_deconv_moments  -- an INDEPENDENT free-deconvolution implementation via the
   moment/free-cumulant route (Rao-Edelman "polynomial method" flavour). For semicircle
   noise the free deconvolution is analytically the subordination shift lambda_k =
   nu_k - var*Re G_C(nu_k); this routine recomputes it through moments -> free cumulants ->
   corrected R-transform -> per-atom map, so agreement with subordination-at-atoms confirms
   our free baseline is the genuine free-deconv optimum, not a weak variant.

2. rie_clean_eigenvalues / rie_oracle_clean -- the optimal Rotational-Invariant Estimator
   (Bun-Bouchaud-Potters). RIE minimizes the MATRIX reconstruction error ||Xi - S||_F, a
   DIFFERENT estimand than the spectrum. For additive noise its eigenvalue correction is
   ~2x the free-deconv shift (it also corrects eigenvector overlap), so it deliberately
   over-shrinks the *spectrum* and is expected to lose on W1-to-spectrum while winning on
   Frobenius. We verify the factor against an oracle RIE rather than asserting it.

3. lw_linear_shrinkage -- Ledoit-Wolf-style linear shrinkage. Built for multiplicative
   (sample-covariance) noise; included as the most-cited spectral estimator, flagged as
   model-mismatched. It shrinks the spectrum's spread by the right amount but cannot fix
   its shape.
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Independent free deconvolution via moments / free cumulants
# ---------------------------------------------------------------------------
def _coeff(powers_cache, M, j, idx):
    """[x^idx] M(x)^j, with M given as a coefficient array (M[0]=m_0=1, M[i]=m_i)."""
    if j not in powers_cache:
        powj = np.array([1.0])
        for _ in range(j):
            powj = np.convolve(powj, M)
        powers_cache[j] = powj
    powj = powers_cache[j]
    return powj[idx] if idx < powj.shape[0] else 0.0


def _free_cumulants_from_moments(m, K):
    """Free cumulants kappa_1..kappa_K from moments m_1..m_K (m[0]=m_1, ...).

    Free moment-cumulant relation: m_n = sum_{j=1}^{n} kappa_j * [x^{n-j}] M(x)^j,
    where M(x) = sum_{i>=0} m_i x^i with m_0 = 1. Solve recursively for kappa_n
    (only j=n contributes the kappa_n term, with coefficient 1).
    """
    M = np.empty(K + 1)
    M[0] = 1.0
    M[1:] = m[:K]
    kappa = np.zeros(K + 1)            # 1-indexed; kappa[0] unused
    for n in range(1, K + 1):
        cache = {}
        acc = sum(kappa[j] * _coeff(cache, M, j, n - j) for j in range(1, n))
        kappa[n] = M[n] - acc
    return kappa[1:]                   # kappa_1..kappa_K


def _moments_from_free_cumulants(kappa, K):
    """Inverse of the above: moments m_1..m_K from free cumulants kappa_1..kappa_K.
    m_n = sum_{j=1}^{n} kappa_j * [x^{n-j}] M(x)^j; M only involves m_0..m_{n-1}, so explicit."""
    M = np.zeros(K + 1)
    M[0] = 1.0
    for n in range(1, K + 1):
        cache = {}
        M[n] = sum(kappa[j - 1] * _coeff(cache, M, j, n - j) for j in range(1, n + 1))
    return M[1:]


def _gauss_quadrature_from_moments(m, p):
    """p Gauss-quadrature nodes AND weights of a measure given its moments m_1..m_{2p-1}
    (m_0=1 implicit). Chebyshev algorithm -> Jacobi (tridiagonal) matrix; the eigenvalues are
    the nodes and the squared first eigenvector components are the weights (Golub-Welsch)."""
    mom = np.empty(2 * p)
    mom[0] = 1.0
    mom[1:] = m[:2 * p - 1]
    # Chebyshev algorithm for recurrence coefficients (alpha, beta)
    sig = np.zeros((p + 1, 2 * p))
    sig[1, :] = mom
    alpha = np.zeros(p)
    beta = np.zeros(p)
    alpha[0] = mom[1] / mom[0]
    for k in range(1, p):
        for l in range(k, 2 * p - k):
            sig[k + 1, l] = (sig[k, l + 1] - alpha[k - 1] * sig[k, l]
                             - beta[k - 1] * sig[k - 1, l])
        alpha[k] = sig[k + 1, k + 1] / sig[k + 1, k] - sig[k, k] / sig[k, k - 1]
        beta[k] = sig[k + 1, k] / sig[k, k - 1]
    off = np.sqrt(np.clip(beta[1:], 0, None))
    J = np.diag(alpha) + np.diag(off, 1) + np.diag(off, -1)
    nodes, vecs = np.linalg.eigh(J)
    weights = vecs[0, :] ** 2                              # Golub-Welsch (mom[0]=1)
    return nodes, weights


def _resample_equal_weight(nodes, weights, n):
    """Represent the weighted atomic measure (nodes, weights) as n equal-weight points by
    inverting its quantile function at the midpoints (k+0.5)/n -- so it is comparable, on the
    same footing, to an n-point empirical spectrum via Wasserstein-1."""
    order = np.argsort(nodes)
    x = nodes[order]
    w = np.clip(weights[order], 0.0, None)
    w = w / w.sum()
    cdf = np.cumsum(w)
    probs = (np.arange(n) + 0.5) / n
    idx = np.searchsorted(cdf, probs, side="left")
    idx = np.clip(idx, 0, x.shape[0] - 1)
    return np.sort(x[idx])[::-1].copy()


def free_deconv_moments(nu, var_mu, n_nodes=6):
    """Independent free deconvolution via the moment/cumulant (Rao-Edelman polynomial) route:
    observed moments -> free cumulants -> remove kappa_2 -= var -> corrected moments ->
    Gauss quadrature of the deconvolved measure, resampled to an n-point equal-weight
    spectrum. This is a deliberately COARSE classical baseline: high-order empirical moments
    are ill-conditioned, so few nodes (n_nodes~6) are used and finer structure is not
    recovered -- a known limitation of moment-based spectral estimation."""
    nu = np.asarray(nu, dtype=float)
    n = nu.shape[0]
    if var_mu == 0.0 or n <= 1:
        return np.sort(nu)[::-1].copy()
    c = float(nu.mean())
    s = float(nu.std()) or 1.0
    x = (nu - c) / s                                       # scale for conditioning
    p = int(min(n_nodes, n))
    K = 2 * p - 1
    m = np.array([np.mean(x ** j) for j in range(1, K + 1)])
    kappa = _free_cumulants_from_moments(m, K)
    kappa[1] -= var_mu / (s * s)                           # remove semicircle (2nd cumulant)
    m_S = _moments_from_free_cumulants(kappa, K)
    nodes, weights = _gauss_quadrature_from_moments(m_S, p)
    return _resample_equal_weight(nodes * s + c, weights, n)


# ---------------------------------------------------------------------------
# 2. Rotational-invariant estimator (Bun-Bouchaud-Potters), additive noise
# ---------------------------------------------------------------------------
def rie_clean_eigenvalues(nu, var_mu, eta=None):
    """RIE-cleaned eigenvalues (sorted descending): xi_k = nu_k - 2*var*Re G_C(nu_k+i eta).

    The factor 2 (vs free deconvolution's 1) is the optimal matrix-reconstruction shrink for
    additive noise. Returned as a SPECTRUM for the W1 comparison (where it over-shrinks)."""
    nu = np.asarray(nu, dtype=float)
    n = nu.shape[0]
    if var_mu == 0.0 or n <= 1:
        return np.sort(nu)[::-1].copy()
    span = nu.max() - nu.min()
    if eta is None:
        eta = max(span / n, 1e-6)
    z = nu + 1j * eta
    g = np.mean(1.0 / (z[:, None] - nu[None, :]), axis=1)
    xi = nu - 2.0 * var_mu * g.real
    return np.sort(xi)[::-1].copy()


def rie_clean_eigenvalues_adaptive(nu, var_mu, c_eta=1.0):
    """Adaptive-eta additive RIE on the SPECTRUM estimand (reviewer B-a). Same optimal factor-2
    shrinkage as rie_clean_eigenvalues -- xi_k = nu_k - 2*var*Re G_C(nu_k + i eta_k) -- but with a
    LOCAL eta_k set to the local eigenvalue spacing (mean adjacent gap) instead of the fixed global
    eta = span/n. This is the standard better-conditioned (self-consistent) Stieltjes inversion: it
    regularizes more where the spectrum is sparse (edges) and less where it is dense (bulk), at the
    SAME average eta as the fixed-eta baseline. Tests whether the leading-order (fixed-eta) RIE was
    under-powered for spectrum recovery. Returns sorted-descending spectrum."""
    nu = np.asarray(nu, dtype=float)
    n = nu.shape[0]
    if var_mu == 0.0 or n <= 1:
        return np.sort(nu)[::-1].copy()
    s = np.sort(nu)                                   # ascending
    span = s[-1] - s[0]
    gaps = np.diff(s)                                 # n-1 consecutive gaps
    local = np.empty(n)
    local[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])        # mean adjacent gap (interior)
    local[0], local[-1] = gaps[0], gaps[-1]           # one-sided at the extreme edges
    eta = np.maximum(c_eta * local, max(span / n, 1e-6) * 1e-3)
    z = s + 1j * eta
    g = np.mean(1.0 / (z[:, None] - s[None, :]), axis=1)
    xi = s - 2.0 * var_mu * g.real
    return np.sort(xi)[::-1].copy()


def rie_clean_matrix(evals_C, evecs_C, var_mu, eta=None):
    """RIE-cleaned MATRIX Xi = sum_k xi_k u_k u_k^H from the observed eigendecomposition.
    `evals_C` ascending (as from eigh), `evecs_C` columns matching. Returns Hermitian Xi."""
    nu = np.asarray(evals_C, dtype=float)
    n = nu.shape[0]
    span = nu.max() - nu.min()
    if eta is None:
        eta = max(span / n, 1e-6)
    z = nu + 1j * eta
    g = np.mean(1.0 / (z[:, None] - nu[None, :]), axis=1)
    xi = nu - 2.0 * var_mu * g.real
    U = np.asarray(evecs_C)
    return (U * xi) @ U.conj().T


def rie_oracle_clean(S, evecs_C):
    """Oracle optimal rotational-invariant cleaning: xi_k = u_k^H S u_k (the best any
    estimator using only C's eigenvectors can do for ||Xi-S||_F). Gold standard for the
    Frobenius comparison -- validates the factor-2 closed form empirically."""
    U = np.asarray(evecs_C)
    xi = np.real(np.einsum("ik,ij,jk->k", U.conj(), S, U))
    return (U * xi) @ U.conj().T


# ---------------------------------------------------------------------------
# 3. Ledoit-Wolf-style linear shrinkage (variance-matched), model-mismatched
# ---------------------------------------------------------------------------
def lw_linear_shrinkage(nu, var_mu):
    """Variance-matched linear (affine) shrinkage toward the mean. For additive noise variances
    add, so the signal spread is Var(observed) - var_mu; scaling deviations by the factor
    sqrt(1 - var_mu/Var(observed)) makes the output variance match exactly. This is the best a
    Ledoit-Wolf-style linear shrinkage can do here: it fixes the spread but not the shape
    (model-mismatched, built for multiplicative noise). Returns sorted-descending spectrum."""
    nu = np.asarray(nu, dtype=float)
    v = float(nu.var())
    if v <= 0.0:
        return np.sort(nu)[::-1].copy()
    rho = min(max(var_mu / v, 0.0), 1.0)
    mu = float(nu.mean())
    lam = mu + np.sqrt(1.0 - rho) * (nu - mu)
    return np.sort(lam)[::-1].copy()
