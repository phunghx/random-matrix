"""The n->infinity-map control experiment (Pattern Recognition major revision, Reviewer #4).

Reviewer question: does FinDeconv's gain come from the *finite-n* forward map F_n, or would
the *same* damped fixed-point iteration run against the n->infinity map Phi_inf do just as
well? This module runs that identical iteration with the analytic Phi_inf map
(free_forward.free_additive_convolution_spectrum) in place of the Monte-Carlo F_n:

    lambda <- sort( lambda + alpha * ( nu - Phi_inf(lambda) ) )

warm-started at the same free-deconvolution estimate as hive_deconv. The free warm start
is the subordination function omega(z) = z - sigma^2 G_nu(z) evaluated at the observed
atoms -- a first-order (real-axis projection) approximation to the measure-level
inverse, with O(1) error that does NOT vanish with n (on a pure semicircle observation
of variance 0.5 it leaves a residual bulk with W1 = 0.304, variance 0.129, span ~1.6
to the point mass at 0, n-converged over n = 256..4096: the bulk map x -> x/2 sends
sc(v) to sc(v/4), but the observation's edge eigenvalues pass through almost unshifted).
The Phi_inf iteration
drives the *measure-level* free equation to its exact finite-n solution. The difference
between its error and the pointwise free error is the iteration's gain over the warm
start (pointwise-approximation error plus finite-n bias); the difference between
FinDeconv's error and the Phi_inf-iteration error is the true finite-n (F_n vs Phi_inf)
correction. Summed, they attribute the full gain.

No Monte-Carlo: each Phi_inf evaluation is exact (src.free_forward), O(n^2) work per
bisection step.
"""
import numpy as np

from src.free_deconv import free_additive_deconv
from src.free_forward import free_additive_convolution_spectrum


def phi_inf_map(lam, var_mu):
    """Phi_inf(lam): the n-point (sorted descending) classical-locations spectrum of
    mu_lam (+) semicircle(var_mu), n = len(lam)."""
    return free_additive_convolution_spectrum(lam, var_mu, len(lam))


def phi_inf_deconv(nu, var_mu, n_iters=8, alpha=0.7, max_iters=None, tol=1e-10,
                   warm_start=True):
    """Same damped fixed-point schedule as hive_deconv, against the analytic Phi_inf map.

    Returns (lambda_hat, info). If max_iters is given, iterate until the residual
    ||nu - Phi_inf(lambda)||_inf < tol or max_iters (the "converged exact free" variant);
    otherwise exactly n_iters damped steps (the like-for-like control)."""
    nu = np.sort(np.asarray(nu, dtype=float))[::-1].copy()
    lam = free_additive_deconv(nu, var_mu) if warm_start else nu.copy()
    n_iters_eff = n_iters if max_iters is None else max_iters
    history = []
    for it in range(n_iters_eff):
        if var_mu == 0.0:
            break
        f = phi_inf_map(lam, var_mu)
        residual = nu - f
        history.append(float(np.max(np.abs(residual))))
        lam = np.sort(lam + alpha * residual)[::-1].copy()
        if max_iters is not None and history[-1] < tol:
            break
    info = {"residual_inf": history,
            "warm_start": "free_additive_deconv" if warm_start else "observed_nu"}
    return lam, info
