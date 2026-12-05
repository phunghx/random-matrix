"""Organic additive noise: stochastic-rounding quantization of a Hermitian matrix.

Low-precision storage/compute is ubiquitous in ML (int8/int4 inference). Quantizing a
real symmetric matrix S to b bits produces C = quantize(S), and the round-off
    N = C - S
is additive BY CONSTRUCTION (it cannot become multiplicative/Wishart, unlike minibatch
noise), Hermitian (we quantize symmetrically), and -- with *stochastic* rounding --
zero-mean (unbiased) and random. Its noise floor is *known* from the quantization step:
per-entry error variance is Delta^2/6 for stochastic rounding (E[d(1-d)]=1/6 over uniform
fractional parts d), so the equivalent semicircle variance is var_mu = n * Delta^2/6
(Wigner: semicircle variance = n * off-diagonal entry variance). This is exactly the
"known noise floor" additive setting of the introduction -- organic noise, not injected.
"""
import numpy as np


def stochastic_quantize(M, bits, rng, clip=1.0):
    """Symmetric stochastic-rounding quantization of a real symmetric matrix M.

    Uniform grid over [-R, R] with R = clip * max|M| and step Delta = 2R/(2^bits - 1).
    Stochastic rounding (round up with probability equal to the fractional part) is
    unbiased: E[C] = M up to clipping. Returns (C, delta) with C real symmetric.
    """
    R = clip * float(np.abs(M).max())
    levels = 2 ** bits - 1
    delta = 2.0 * R / levels
    iu = np.triu_indices_from(M)                       # upper triangle incl. diagonal
    x = np.clip(M[iu], -R, R)
    q = (x + R) / delta                                # in [0, levels]
    floor = np.floor(q)
    frac = q - floor
    up = (rng.random(frac.shape) < frac).astype(float)
    qr = (floor + up) * delta - R                      # stochastic-rounded values
    C = np.zeros_like(M)
    C[iu] = qr
    C = C + C.T - np.diag(np.diag(C))                  # mirror to a symmetric matrix
    return C, delta


def quantization_var_mu(delta, n):
    """Known quantization noise floor as an equivalent semicircle variance.

    Per-entry stochastic-rounding error variance is Delta^2/6 (mean over uniform
    fractional parts); the Wigner semicircle variance is n times the per-entry variance.
    """
    return n * delta ** 2 / 6.0
