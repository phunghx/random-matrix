"""Forward-map Jacobian J(lambda) = dF_n/dlambda and the damped-iteration spectrum.

By the Hadamard / Hellmann-Feynman first variation, for distinct eigenvalues the k-th sorted
eigenvalue nu_k of diag(lambda)+N obeys  d nu_k / d lambda_j = |u_k(j)|^2,  where u_k is the
k-th eigenvector. Hence J(lambda)_{kj} = E_N[ |u_k(j)|^2 ]. Each Monte-Carlo draw is *exactly*
doubly stochastic: row k sums to ||u_k||^2 = 1 (eigenvector normalization) and column j sums to
(sum_k u_k u_k^*)_{jj} = I_{jj} = 1 (completeness). The expectation is therefore doubly
stochastic too, with non-negative entries.

The damped residual iteration  lambda <- sort( lambda + alpha (nu - F_n(lambda)) )  linearizes
near a fixed point (distinct eigenvalues => the local re-sort is the identity) to
    e <- (I - alpha J) e,
so its eigenvalues are 1 - alpha * mu_i where mu_i are the eigenvalues of J. By Perron-Frobenius
(J non-negative, strictly positive in expectation for delocalized GUE eigenvectors) the leading
eigenvalue is mu = 1, simple, with the all-ones eigenvector: this is the trace/mean mode, which
contracts at the exact rate 1-alpha. The local linear rate of the full iteration is
max_i |1 - alpha mu_i|.
"""
import numpy as np
import torch

from src.horn_sampling import _auto_chunk, _gue_batch


def forward_jacobian(lam, var_mu, n_samples=256, device="cpu", seed=0, chunk=None):
    """E_N[ (|u_k(j)|^2)_{kj} ] over n_samples draws of N = sqrt(var_mu/n) M.

    Returns (J, info). J is (n, n): row k is the sensitivity of nu_k to each lambda_j. info
    records the per-draw double-stochasticity residuals (max |row sum - 1|, max |col sum - 1|),
    which are at numerical-precision level by construction.
    """
    lam_t = torch.as_tensor(np.asarray(lam, dtype=float), dtype=torch.float64, device=device)
    n = lam_t.shape[0]
    if var_mu == 0.0:
        J = np.eye(n)
        return J, {"max_rowsum_dev": 0.0, "max_colsum_dev": 0.0, "n_samples": n_samples}
    if chunk is None:
        chunk = _auto_chunk(n)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    acc = torch.zeros(n, n, dtype=torch.float64, device=device)
    max_row = max_col = 0.0
    done = 0
    while done < n_samples:
        b = min(chunk, n_samples - done)
        noise = _gue_batch(b, n, var_mu, device, gen)
        noise.diagonal(dim1=-2, dim2=-1).add_(lam_t.to(noise.real.dtype))
        _, v = torch.linalg.eigh(noise)              # ascending; column k of v is u_k
        v = torch.flip(v, dims=[-1])                 # descending, to match F_n sort_desc
        modsq = v.real ** 2 + v.imag ** 2            # (b, j, k) = |u_k(j)|^2
        p = modsq.transpose(-2, -1)                  # (b, k, j)
        # per-draw double-stochasticity residuals
        max_row = max(max_row, float((p.sum(dim=-1) - 1.0).abs().max()))
        max_col = max(max_col, float((p.sum(dim=-2) - 1.0).abs().max()))
        acc += p.sum(dim=0)
        done += b
        del noise, v, modsq, p
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    J = (acc / n_samples).cpu().numpy()
    del acc, lam_t, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return J, {"max_rowsum_dev": max_row, "max_colsum_dev": max_col, "n_samples": n_samples}


def iteration_spectrum(J, alpha):
    """Spectrum of the linearized damped iteration M = I - alpha J around a fixed point.

    Returns the Perron eigenvalue of J (~1), the spectral gap (max |mu_i| over the non-Perron
    modes), the exact trace-mode rate |1-alpha|, and the predicted local linear convergence
    rates max_i |1 - alpha mu_i| (with and without the Perron/trace mode).
    """
    w = np.linalg.eigvals(J)
    perron_i = int(np.argmin(np.abs(w - 1.0)))
    rest = np.delete(w, perron_i)
    iter_eig = 1.0 - alpha * w
    return {
        "perron_eig": float(w[perron_i].real),
        "spectral_gap": float(np.max(np.abs(rest))) if rest.size else 0.0,
        "trace_mode_rate": float(abs(1.0 - alpha)),
        "predicted_rate_nonconst": float(np.max(np.abs(np.delete(iter_eig, perron_i)))) if rest.size else 0.0,
        "predicted_rate_full": float(np.max(np.abs(iter_eig))),
        "max_abs_eig_J": float(np.max(np.abs(w))),
        "min_real_eig_J": float(np.min(w.real)),
    }
