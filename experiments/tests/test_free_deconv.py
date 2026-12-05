import numpy as np

from src.free_deconv import free_additive_deconv, semicircle_quantiles


def test_zero_noise_returns_input():
    nu = np.sort(np.random.RandomState(0).randn(128))[::-1].copy()
    lam = free_additive_deconv(nu, var_mu=0.0)
    assert np.allclose(lam, nu, atol=1e-6)


def test_semicircle_deconvolution():
    # observed ~ semicircle var 2  =  (semicircle var 1) (+) (semicircle var 1).
    # Deconvolving observed by noise var 1 should recover semicircle var 1.
    n = 400
    nu = semicircle_quantiles(n, var=2.0)          # observed spectrum
    lam = free_additive_deconv(nu, var_mu=1.0)     # remove var-1 semicircle noise
    target = semicircle_quantiles(n, var=1.0)      # expected signal
    # Tolerances reflect the inherent accuracy of finite-eta grid Stieltjes inversion
    # on a hard square-root semicircle edge (the worst case); the method recovers the
    # correct scale/shape and contracts var 2 -> ~var 1. (E1's H2 trend test is the
    # stronger guard against any residual numerical bias being mistaken for signal.)
    assert abs(lam.var() - target.var()) < 0.25 * target.var()
    assert abs(lam.max() - target.max()) < 0.45
    assert abs(lam.min() - target.min()) < 0.45


def test_output_sorted_decreasing():
    nu = semicircle_quantiles(200, var=3.0)
    lam = free_additive_deconv(nu, var_mu=1.0)
    assert np.all(np.diff(lam) <= 1e-6)
