"""Replicate-based noise-variance estimate (major revision, R#1 "sigma^2 must be estimated").

sigma^2 is not identifiable from one spectrum, so the estimate uses a second independent
noisy copy of the same signal: C1 - C2 = N1 - N2, and E||N1 - N2||_F^2 = 2 n sigma^2 under
the paper's scaling N = sqrt(sigma^2/n) G (unit-variance GUE entries).
"""
import numpy as np

from src.horn_sampling import observed_matrix, sample_observed
from src.noise_var import noise_var_from_replicates
from src.signals import planted_spectrum


def test_observed_matrix_reproduces_sample_observed():
    lam = planted_spectrum(64, "twobump", np.random.RandomState(7))
    c = observed_matrix(lam, 0.5, seed=5003)
    ev = np.sort(np.linalg.eigvalsh(c))[::-1]
    assert np.allclose(ev, sample_observed(lam, 0.5, seed=5003))


def test_replicate_estimate_is_accurate():
    n, var = 256, 0.5
    lam = planted_spectrum(n, "lowrank", np.random.RandomState(1))
    ests = [noise_var_from_replicates(observed_matrix(lam, var, seed=s),
                                      observed_matrix(lam, var, seed=10_000 + s))
            for s in range(5)]
    assert abs(np.mean(ests) / var - 1.0) < 0.02
    assert np.std(ests) / var < 0.02
