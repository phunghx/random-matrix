"""Spectral-recovery metrics. 1D Wasserstein-1 is computed in closed form
(sorted-quantile), so POT is not a dependency."""
import numpy as np


def wasserstein1_sorted(a, b):
    """Wasserstein-1 between two empirical spectral measures on R.

    Equal sample counts: exact optimal transport = mean |sorted(a)-sorted(b)|.
    Unequal counts: L1 distance of quantile functions on a common grid.
    """
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    if a.shape[0] == b.shape[0]:
        return float(np.mean(np.abs(a - b)))
    m = 2000
    t = (np.arange(m) + 0.5) / m
    qa = np.interp(t, (np.arange(a.shape[0]) + 0.5) / a.shape[0], a)
    qb = np.interp(t, (np.arange(b.shape[0]) + 0.5) / b.shape[0], b)
    return float(np.mean(np.abs(qa - qb)))


def topk_eig_rmse(est, true, k):
    """RMSE over the top-k eigenvalues (largest), each sorted decreasing."""
    est = np.sort(np.asarray(est, dtype=float))[::-1][:k]
    true = np.sort(np.asarray(true, dtype=float))[::-1][:k]
    return float(np.sqrt(np.mean((est - true) ** 2)))
