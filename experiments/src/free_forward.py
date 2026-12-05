"""Forward free additive convolution: the n->infinity expected spectrum Phi_inf.

Phi_inf(lambda) = quantiles of  mu_lambda  (+)  semicircle(t),  where (+) is the free
additive convolution and t the noise variance. This is the deterministic limit that the
Monte-Carlo finite-n forward map F_n (horn_sampling.forward_map) converges to as n->infinity;
it is the *forward* counterpart of the inverse map free_deconv.free_additive_deconv.

Method: exact, with no grid and no smoothing (Biane's description of mu (+) semicircle(t)).
Let x_j be the distinct atoms of mu and w_j their masses. For real u let v(u) >= 0 be the
smallest v with  sum_j w_j / ((u - x_j)^2 + v^2) <= 1/t,  and
    A(u) = sum_j w_j (u - x_j) / ((u - x_j)^2 + v(u)^2),     psi(u) = u + t A(u).
Then u + i v(u) is the subordination point omega(psi(u) + i0) = psi - t G(psi), psi is an
increasing bijection of R, and mu (+) semicircle(t) has density v(u) / (pi t) at psi(u).
Integrating G = G_mu(omega) along z = omega + t G_mu(omega) gives
    int log(z - y) d(mu (+) sc_t)(y) = int log(omega - y) dmu(y) + (t/2) G_mu(omega)^2,
whose imaginary part at z = psi(u) yields the closed-form CDF
    F(psi(u)) = 1 - ( sum_j w_j atan2(v, u - x_j)  -  v A(u) ) / pi.
The n output points are the quantiles at (k + 0.5)/n: bisection in u on this CDF, then psi.
Exact up to floating-point rounding at every noise level (tests/test_free_forward.py).
"""
import numpy as np

_NEWTON_MAX = 200
_BISECT_MAX = 200
# Newton stops at the rounding floor of t - 1/F: h'(s) >= 1 (Cauchy-Schwarz, sum w = 1), so
# once t - 1/F is rounding noise (a few dozen eps * t) so is the step.
_NEWTON_ABS = 64.0 * np.finfo(float).eps


def _quantize_empirical(lam, n):
    """n-point quantile representation (sorted desc) of the empirical measure of `lam`."""
    s = np.sort(np.asarray(lam, dtype=float))           # ascending
    m = s.shape[0]
    src_p = (np.arange(m) + 0.5) / m
    tgt_p = (np.arange(n) + 0.5) / n
    q = np.interp(tgt_p, src_p, s)
    return np.sort(q)[::-1].copy()


def _cdf_and_psi(u, x, w, t):
    """F(psi(u)) and psi(u) of mu (+) semicircle(t) at the points u (1-D array).

    v(u)^2 = s solves h(s) = t with h(s) = 1 / sum_j w_j / (d_j^2 + s), which is increasing
    and concave in s, so Newton started below the root rises monotonically to it."""
    d = u[:, None] - x[None, :]
    d2 = d * d
    with np.errstate(divide="ignore"):
        S = (w / d2).sum(axis=1)                         # inf when u is an atom
    inside = S > 1.0 / t                                 # u maps into the support
    s = np.zeros_like(u)
    if inside.any():
        d2i = d2[inside]
        # Start below the root: s = 0, or half of w_j t when u is the atom x_j
        # (there sum >= w_j / s, so the root is at least w_j t).
        si = 0.5 * t * (w * (d2i == 0.0)).sum(axis=1)
        for _ in range(_NEWTON_MAX):
            r = w / (d2i + si[:, None])
            F = r.sum(axis=1)
            F1 = (r * r / w).sum(axis=1)                 # sum_j w_j / (d_j^2 + s)^2
            step = (t - 1.0 / F) * F * F / F1
            si = si + step
            if np.all(np.abs(step) <= 1e-14 * si + _NEWTON_ABS * t):
                break
        else:
            raise RuntimeError("free convolution: Newton solve for v(u) did not converge")
        s[inside] = si
    v = np.sqrt(s)
    A = (w * d / (d2 + s[:, None])).sum(axis=1)          # d2 + s > 0: atoms lie inside
    cdf = 1.0 - ((w * np.arctan2(v[:, None], d)).sum(axis=1) - v * A) / np.pi
    return cdf, u + t * A


def free_additive_convolution_spectrum(lam, var, n):
    """Phi_inf: the n-point (sorted desc) spectrum of mu_lambda (+) semicircle(var).

    `lam`  : signal eigenvalues (any length); only its measure is used.
    `var`  : semicircle noise variance (radius 2*sqrt(var)).
    `n`    : number of output quantile points (match F_n's length for a W1 comparison).
    """
    lam = np.asarray(lam, dtype=float)
    if var == 0.0:
        return _quantize_empirical(lam, n)
    t = float(var)
    x, counts = np.unique(lam, return_counts=True)
    w = counts / counts.sum()
    p = (np.arange(n) + 0.5) / n
    # psi maps (-inf, x_min - 2 sqrt t] and [x_max + 2 sqrt t, inf) outside the support,
    # where the CDF is 0 and 1.
    lo = np.full(n, x[0] - 2.0 * np.sqrt(t))
    hi = np.full(n, x[-1] + 2.0 * np.sqrt(t))
    for _ in range(_BISECT_MAX):
        mid = 0.5 * (lo + hi)
        if np.all((mid == lo) | (mid == hi)):            # floating-point resolution reached
            break
        below = _cdf_and_psi(mid, x, w, t)[0] < p
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    q = _cdf_and_psi(0.5 * (lo + hi), x, w, t)[1]
    return np.sort(q)[::-1].copy()
