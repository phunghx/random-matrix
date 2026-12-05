"""HiveDeconv: finite-n additive spectral deconvolution.

Warm-start at the free-deconvolution (subordination-at-atoms) estimate, then apply a few
*damped* fixed-point (Richardson) steps on the exact finite-n forward map F_n
(Monte-Carlo Horn measure) -- not a Newton step; no Jacobian is formed:

    lambda <- lambda + alpha * ( nu_obs - F_n(lambda) )

What the warm start is (and is not). The pointwise map lambda_free = nu - sigma^2 Re G_nu(nu)
evaluates the subordination function omega(z) = z - sigma^2 G_nu(z) at the observed atoms.
The exact measure-level inverse of the n->infinity forward map Phi_inf is the fixed point
of the damped iteration run against Phi_inf (its image of the observed support is the
complex subordination curve, not its real-axis projection); the pointwise map is that
inverse's real-part projection, i.e. a first-order approximation with O(1) error that does
NOT vanish with n (on a pure semicircle observation of variance 0.5 it leaves a residual
bulk with W1 = 0.304, variance 0.129, span ~1.6 to the point mass at 0, n-converged over
n = 256..4096 -- the bulk map x -> x/2 sends sc(v) to sc(v/4), but the observation's edge
eigenvalues pass through almost unshifted). Consequently the first residual is
    nu_obs - F_n(lambda_free) = (Phi_inf - F_n)(lambda_free) + (nu_obs - Phi_inf(lambda_free)),
the deterministic finite-n bias plus the warm start's own approximation error; both contain
no fresh observation noise to first order. A few damped steps subtract both. Iterating to
convergence instead forces F_n(lambda_hat) = nu_obs exactly, which overfits the single
noisy observation and (empirically) loses to free probability at moderate/large n. The
few-step estimator beats free probability across n and signal shapes (E1), strongest on
structured / low-rank spectra. Justified by the source paper's convergence + concentration.
"""
import numpy as np

from src.free_deconv import free_additive_deconv
from src.horn_sampling import forward_map


def hive_deconv(nu, var_mu, n_iters=3, n_samples=256, alpha=0.7,
                device="cpu", seed=0, warm_start=True, stop=None, tau=1.0,
                max_iters=30, keep_path=False):
    """Return (lambda_hat sorted-descending, info dict).

    Defaults (n_iters=3, alpha=0.7) are the bias-correction regime; do NOT iterate to
    convergence (that overfits observation noise -- see module docstring).

    warm_start: if True (default), initialize at the free-deconvolution (pointwise
    subordination) estimate; if False, start the fixed-point iteration from the observed
    spectrum nu (cold start). The warm-vs-cold comparison is the R3.15 ablation.

    stop: None runs exactly n_iters steps. "discrepancy" runs up to max_iters steps and
    stops at the first step t with ||nu - F_n(lambda_t)||_2 <= tau * delta_t, where
    delta_t^2 = sum_k Var_hat(nu_k | lambda_t) is the summed per-eigenvalue variance over
    the forward map's own Monte-Carlo draws (at the true spectrum, E||nu - F_n||_2^2 equals
    that sum). The iterates do not depend on `stop` (step t always uses seed + t + 1).

    keep_path: also return every iterate lambda_0..lambda_T in info["path"] and the
    discrepancy ratios ||r_t|| / delta_t in info["disc_ratio"].
    """
    if stop not in (None, "discrepancy"):
        raise ValueError(f"unknown stop rule: {stop}")
    nu = np.sort(np.asarray(nu, dtype=float))[::-1].copy()
    lam = free_additive_deconv(nu, var_mu) if warm_start else nu.copy()
    n_steps = max_iters if stop == "discrepancy" else n_iters
    need_var = stop == "discrepancy" or keep_path
    history, ratios = [], []
    path = [lam.copy()] if keep_path else None
    stopped_at = n_steps
    for it in range(n_steps):
        if var_mu == 0.0:
            break
        if need_var:
            f, v = forward_map(lam, var_mu, n_samples=n_samples, device=device,
                               seed=seed + it + 1, return_var=True)
        else:
            f = forward_map(lam, var_mu, n_samples=n_samples,
                            device=device, seed=seed + it + 1)
        residual = nu - f
        history.append(float(np.mean(np.abs(residual))))
        if need_var:
            ratios.append(float(np.linalg.norm(residual) / np.sqrt(np.sum(v))))
            if stop == "discrepancy" and ratios[-1] <= tau:
                stopped_at = it
                break
        lam = np.sort(lam + alpha * residual)[::-1].copy()  # update + keep sorted
        if keep_path:
            path.append(lam.copy())
    info = {"residual_l1": history,
            "warm_start": "free_additive_deconv" if warm_start else "observed_nu"}
    if need_var:
        info["disc_ratio"] = ratios
    if stop == "discrepancy":
        info["stopped_at"] = stopped_at
    if keep_path:
        info["path"] = path
    return lam, info
