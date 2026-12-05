"""Noise-variance estimate from two independent noisy copies of the same signal.

sigma^2 is not identifiable from a single observed spectrum (free convolution with a
semicircle changes only the second free cumulant), so the estimate needs side information.
With replicates C1 = S + N1 and C2 = S + N2, C1 - C2 = N1 - N2 and, for N = sqrt(sigma^2/n) G
with unit-variance GUE G, E||N1 - N2||_F^2 = 2 n sigma^2.
"""
import numpy as np


def noise_var_from_replicates(c1, c2):
    """Unbiased estimate of sigma^2 from two n x n observations of the same signal."""
    d = np.asarray(c1) - np.asarray(c2)
    n = d.shape[0]
    return float(np.sum(np.abs(d) ** 2) / (2.0 * n))
