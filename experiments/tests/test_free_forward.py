import numpy as np
import pytest

from src.free_forward import free_additive_convolution_spectrum


def test_zero_noise_returns_sorted_input():
    lam = np.array([3.0, -1.0, 1.0, -3.0, 0.0])
    out = free_additive_convolution_spectrum(lam, var=0.0, n=lam.shape[0])
    assert np.allclose(out, np.sort(lam)[::-1])


def test_output_sorted_descending_and_length():
    rng = np.random.RandomState(0)
    lam = rng.randn(200)
    out = free_additive_convolution_spectrum(lam, var=0.5, n=200)
    assert out.shape == (200,)
    assert np.all(np.diff(out) <= 1e-9)


def test_point_mass_gives_semicircle():
    # mu = delta_0; mu (+) semicircle(var) = semicircle(var), radius 2*sqrt(var), variance var.
    n = 600
    out = free_additive_convolution_spectrum(np.zeros(n), var=1.0, n=n)
    R = 2.0  # 2*sqrt(1)
    assert 0.9 * R < out.max() < 1.05 * R
    assert -1.05 * R < out.min() < -0.9 * R
    assert abs(out.mean()) < 0.03
    assert abs(out.var() - 1.0) < 0.06          # semicircle variance == var


def test_two_semicircles_compose():
    # semicircle(1) (+) semicircle(1) == semicircle(2): convolve a fine semicircle(1) sample
    # with semicircle(1), expect semicircle(2) (variance 2). The input is an 800-atom
    # approximation of semicircle(1), so the bounds allow its quantization error.
    from src.free_deconv import semicircle_quantiles
    n = 800
    lam = semicircle_quantiles(n, var=1.0)
    out = free_additive_convolution_spectrum(lam, var=1.0, n=n)
    assert abs(out.var() - 2.0) < 0.15
    R2 = 2.0 * np.sqrt(2.0)
    assert 0.85 * R2 < out.max() < 1.12 * R2


def _semicircle_quantiles_exact(n, var):
    """Quantiles at (k+0.5)/n of the semicircle law of variance var (closed-form CDF)."""
    from scipy.optimize import brentq
    R = 2.0 * np.sqrt(var)

    def cdf(x):
        return (0.5 + x * np.sqrt(max(R * R - x * x, 0.0)) / (np.pi * R * R)
                + np.arcsin(np.clip(x / R, -1.0, 1.0)) / np.pi)
    q = [brentq(lambda x: cdf(x) - p, -R, R, xtol=1e-14 * R, rtol=1e-14)
         for p in (np.arange(n) + 0.5) / n]
    return np.sort(q)[::-1]


@pytest.mark.parametrize("var", [1e-10, 1e-6, 1e-2, 0.5, 4.0])
def test_point_mass_matches_exact_semicircle_at_every_noise_level(var):
    # mu = delta_0 gives the semicircle exactly; the map must be exact at any noise scale,
    # not only where the noise is large compared with a fixed smoothing width.
    n = 200
    out = free_additive_convolution_spectrum(np.zeros(n), var=var, n=n)
    exact = _semicircle_quantiles_exact(n, var)
    assert np.max(np.abs(out - exact)) < 1e-9 * 2.0 * np.sqrt(var)


def _two_atom_reference(a, t, n, n_grid=400_001):
    """Independent reference for mu = (delta_{-a} + delta_a)/2 (+) semicircle(t).

    On the real axis G solves  t^2 G^3 - 2 t x G^2 + (x^2 - a^2 + t) G - x = 0  (from
    G = G_mu(x - t G), G_mu(w) = w / (w^2 - a^2)); the density is |Im G| / pi at the
    complex root and 0 where all three roots are real. Roots from batched companion
    matrices, CDF by the trapezoid rule on a fine grid, quantiles by interpolation."""
    R = 2.0 * np.sqrt(t)
    x = np.linspace(-a - 1.01 * R, a + 1.01 * R, n_grid)
    comp = np.zeros((n_grid, 3, 3))
    comp[:, 0, 0] = 2.0 * x / t                          # monic: G^3 + c2 G^2 + c1 G + c0
    comp[:, 0, 1] = -(x * x - a * a + t) / (t * t)
    comp[:, 0, 2] = x / (t * t)
    comp[:, 1, 0] = 1.0
    comp[:, 2, 1] = 1.0
    dens = np.abs(np.linalg.eigvals(comp).imag).max(axis=1) / np.pi
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(x))])
    assert abs(cdf[-1] - 1.0) < 1e-6                     # the reference itself is accurate
    q = np.interp((np.arange(n) + 0.5) / n, cdf / cdf[-1], x)
    return np.sort(q)[::-1]


@pytest.mark.parametrize("t", [1e-3, 0.05, 2.0])
def test_two_atoms_match_independent_cubic_reference(t):
    # Separated (t = 1e-3, 0.05) and merged (t = 2) supports, repeated atoms.
    a, n = 1.0, 64
    lam = np.array([a] * (n // 2) + [-a] * (n // 2))
    out = free_additive_convolution_spectrum(lam, var=t, n=n)
    ref = _two_atom_reference(a, t, n)
    assert np.max(np.abs(out - ref)) < 2e-5 * (a + 2.0 * np.sqrt(t))


@pytest.mark.parametrize("var", [1e-8, 1e-6, 1e-4, 1e-2])
def test_quantiles_move_at_most_the_noise_radius(var):
    # Weyl: |lambda_k(A + B) - lambda_k(A)| <= ||B||, and ||B|| -> 2 sqrt(var) for a Wigner B,
    # so every quantile of mu (+) sc(var) lies within 2 sqrt(var) of the matching atom of mu.
    # Kernel-like spectrum: wide range, a decaying head, a block of repeated zeros.
    rng = np.random.RandomState(4)
    lam = np.sort(np.concatenate([10.0 * np.exp(-np.arange(60) / 8.0), np.zeros(40),
                                  -rng.rand(28)]))[::-1]
    out = free_additive_convolution_spectrum(lam, var=var, n=lam.size)
    assert np.max(np.abs(out - lam)) <= 2.0 * np.sqrt(var) * (1.0 + 1e-9)


@pytest.mark.parametrize("kind", ["uniform", "twobump", "lowrank", "mp"])
def test_planted_signals_run_and_stay_within_noise_radius(kind):
    # Regression: points just inside a support edge have v(u)^2 << t, where the Newton
    # solve must stop at the rounding floor (a relative-only criterion never stopped).
    from src.signals import planted_spectrum
    for n, var in [(32, 0.5), (128, 1e-3)]:
        lam = planted_spectrum(n, kind, np.random.RandomState(0))
        out = free_additive_convolution_spectrum(lam, var=var, n=n)
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out - np.sort(lam)[::-1])) <= 2.0 * np.sqrt(var) * (1.0 + 1e-9)


def test_shift_and_scale_equivariance():
    # mu (+) sc(t) is equivariant: Phi(c lam + s, c^2 t) = c Phi(lam, t) + s.
    rng = np.random.RandomState(5)
    lam = np.sort(rng.randn(96))[::-1]
    t = 0.3
    base = free_additive_convolution_spectrum(lam, var=t, n=96)
    scale = np.abs(lam).max() + 2.0 * np.sqrt(t)
    for c, s in [(1e-4, 3.0), (1e3, -7.0)]:
        out = free_additive_convolution_spectrum(c * lam + s, var=c * c * t, n=96)
        assert np.max(np.abs(out - (c * base + s))) < 1e-9 * c * scale + 1e-12 * abs(s)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_analytic_phi_inf_agrees_with_mc_in_ballpark():
    # The analytic free-convolution Phi_inf is a SANITY CROSS-CHECK for the high-n MC forward
    # map (which the bias experiment uses as the reference). At finite n the two differ by
    # the finite-n bias plus Monte-Carlo error, so only ballpark agreement is asserted.
    from src.signals import planted_spectrum
    from src.horn_sampling import forward_map
    from src.metrics import wasserstein1_sorted
    var, dev = 0.5, "cuda:0"
    lam = planted_spectrum(512, "twobump", np.random.RandomState(3))
    w1 = wasserstein1_sorted(
        free_additive_convolution_spectrum(lam, var, 512),
        forward_map(lam, var, n_samples=512, device=dev, seed=1))
    assert w1 < 0.012
