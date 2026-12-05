"""Monte-Carlo forward model for the finite-n Horn measure (signal + scaled GUE).

Normalization (source paper, eq. line 420, rescaled to O(1) bulk): a scaled GUE noise
matrix is ``N = sqrt(var_mu / n) * M`` where M is the unit-variance GUE matrix
(off-diagonal E|M_ij|^2 = 1, diagonal var 1). Then spec(N) -> semicircle of radius
2*sqrt(var_mu). Since the GUE is unitarily invariant, spec(S + N) for any signal S with
spectrum lambda equals (in law) spec(diag(lambda) + N).
"""
import numpy as np
import torch

_CHUNK = 64  # max matrices per batch; bounds VRAM (n<=512 fits comfortably in 16 GiB)
# Auto-chunk budget in complex128 matrix elements per batch: chunk = budget // n^2 (capped at
# _CHUNK). Keeps chunk=64 for n<=1024 and shrinks it for larger n so n=2048 fits in 16 GiB
# (n=2048 -> chunk 16 -> ~1 GiB storage + eigendecomposition workspace).
_BATCH_ELEM_BUDGET = 6_700_000_000 // 100  # 6.7e7 elements


def _auto_chunk(n):
    """Matrices per batch for an n x n forward-map evaluation (>=1, capped at _CHUNK)."""
    if n <= 0:
        return _CHUNK
    return max(1, min(_CHUNK, _BATCH_ELEM_BUDGET // (n * n)))


def _gue_batch(b, n, var, device, gen):
    """Batch of b scaled-GUE matrices N = sqrt(var/n)*M, shape (b,n,n) complex128."""
    x = torch.randn(b, n, n, generator=gen, device=device, dtype=torch.float64)
    y = torch.randn(b, n, n, generator=gen, device=device, dtype=torch.float64)
    a = torch.complex(x, y)
    m = 0.5 * (a + a.conj().transpose(-2, -1))   # unit-variance GUE
    scale = np.sqrt(var / n) if n > 0 else 0.0
    return scale * m


def _eigvals_signal_plus_noise(lam_t, var, b, device, gen):
    """Sorted-descending eigenvalues of diag(lam)+N for b independent noise draws.
    Returns (b, n) float64 tensor."""
    n = lam_t.shape[0]
    if var == 0.0:
        return lam_t.sort(descending=True).values.unsqueeze(0).expand(b, n).clone()
    noise = _gue_batch(b, n, var, device, gen)            # (b,n,n) complex
    noise.diagonal(dim1=-2, dim2=-1).add_(lam_t.to(noise.real.dtype))  # add signal on diag
    ev = torch.linalg.eigvalsh(noise)                     # ascending real, (b,n)
    ev = torch.flip(ev, dims=[-1])                        # descending
    del noise
    return ev


def gue_spectrum(n, var=1.0, device="cpu", seed=0):
    """Eigenvalues (sorted descending) of one scaled-GUE matrix; semicircle radius 2*sqrt(var)."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    lam_t = torch.zeros(n, dtype=torch.float64, device=device)
    ev = _eigvals_signal_plus_noise(lam_t, var, 1, device, gen)[0]
    out = ev.cpu().numpy()
    del ev, lam_t, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def forward_map(lam, var_mu, n_samples=128, device="cpu", seed=0, chunk=None,
                return_var=False):
    """F_n(lambda) = E[ sort_desc(spec(diag(lambda) + N)) ], Monte-Carlo over N.

    Returns mean sorted-descending spectrum as a length-n numpy array; with
    return_var=True, returns (mean, var) where var is the per-eigenvalue unbiased sample
    variance over the same draws (the draws, hence the mean, are unchanged).
    Memory: noise built/freed per chunk so reserved VRAM stays flat. `chunk` defaults to an
    n-adaptive batch size (`_auto_chunk`) so large n (e.g. 2048) fits in 16 GiB; pass an int
    to override.
    """
    lam_t = torch.as_tensor(np.asarray(lam, dtype=float), dtype=torch.float64, device=device)
    n = lam_t.shape[0]
    if var_mu == 0.0:
        mean = np.sort(np.asarray(lam, dtype=float))[::-1].copy()
        return (mean, np.zeros_like(mean)) if return_var else mean
    if chunk is None:
        chunk = _auto_chunk(n)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    acc = torch.zeros(n, dtype=torch.float64, device=device)
    acc2 = torch.zeros(n, dtype=torch.float64, device=device) if return_var else None
    done = 0
    while done < n_samples:
        b = min(chunk, n_samples - done)
        ev = _eigvals_signal_plus_noise(lam_t, var_mu, b, device, gen)
        acc += ev.sum(dim=0)
        if return_var:
            acc2 += ev.pow(2).sum(dim=0)
        done += b
        del ev
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = (acc / n_samples).cpu().numpy()
    if return_var:
        m2 = (acc2 / n_samples).cpu().numpy()
        var = np.maximum(m2 - out ** 2, 0.0) * n_samples / max(n_samples - 1, 1)
    del acc, acc2, lam_t, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (out, var) if return_var else out


def observed_matrix(lam, var_mu, device="cpu", seed=0):
    """The observed matrix diag(lambda) + N, as a complex numpy array, drawn exactly as
    sample_observed draws it (same seed => its spectrum equals sample_observed's)."""
    lam_t = torch.as_tensor(np.asarray(lam, dtype=float), dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    c = _gue_batch(1, lam_t.shape[0], var_mu, device, gen)[0]
    c.diagonal().add_(lam_t.to(c.real.dtype))
    return c.cpu().numpy()


def sample_observed(lam, var_mu, device="cpu", seed=0):
    """One realized observed spectrum nu = sort_desc(spec(diag(lambda)+N)), GUE noise."""
    lam_t = torch.as_tensor(np.asarray(lam, dtype=float), dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    ev = _eigvals_signal_plus_noise(lam_t, var_mu, 1, device, gen)[0]
    out = ev.cpu().numpy()
    del ev, lam_t, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _noise_matrix(n, var, family, device, gen, family_params=None):
    """One n x n Hermitian noise matrix of the given family, scaled so its limiting
    spectrum has the target variance `var`. Used to test robustness to noise
    misspecification (HiveDeconv always *assumes* GUE).

    Families: gue, goe, bernoulli, uniform_spec (as before), plus the major-revision
    additions, all with the same semicircle limit of variance `var` unless noted:
      t3       -- Student-t (df=3) Wigner entries: heavy-tailed, same semicircle limit.
      outlier  -- GUE plus a few large entries (outlier contamination): k = floor(frac*n)
                  randomly chosen off-diagonal pairs (i,j),(j,i) are set to +-amp
                  (post-scale; defaults frac=0.02, amp=5.0, so k=10 at n=512).
      sparse   -- GUE with `keep` (default 0.1) of entries retained, rescaled by
                  1/sqrt(keep) so the per-entry variance (hence the semicircle limit)
                  is unchanged: the same law with a sparser realization.
    """
    p = family_params or {}
    scale = np.sqrt(var / n)
    if family == "gue":
        x = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        y = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        a = torch.complex(x, y)
        m = 0.5 * (a + a.conj().transpose(-2, -1))
        return scale * m
    if family == "goe":  # real symmetric Wigner (beta=1); same semicircle limit
        r = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        m = (r + r.transpose(-2, -1)) / np.sqrt(2.0)
        return scale * m.to(torch.complex128)
    if family == "bernoulli":  # non-Gaussian Wigner: +/-1 entries; same semicircle limit
        r = (torch.randint(0, 2, (n, n), generator=gen, device=device,
                           dtype=torch.float64) * 2.0 - 1.0)
        m = (r + r.transpose(-2, -1)) / np.sqrt(2.0)
        return scale * m.to(torch.complex128)
    if family == "uniform_spec":  # unitarily invariant, NON-semicircle (uniform) spectrum
        a = np.sqrt(3.0 * var)
        d = torch.empty(n, device=device, dtype=torch.float64).uniform_(-a, a, generator=gen)
        gx = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        gy = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        q, _ = torch.linalg.qr(torch.complex(gx, gy))      # ~Haar unitary
        return (q * d.to(torch.complex128)) @ q.conj().transpose(-2, -1)
    if family == "t3":  # heavy-tailed Wigner: Student-t(df=3), scaled to unit entry variance
        z = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        c = torch.randn(3, n, n, generator=gen, device=device, dtype=torch.float64)
        u = c.pow(2).sum(dim=0)                        # chi-square with 3 df
        r = z / torch.sqrt(u / 3.0) / np.sqrt(3.0)     # t_3 has variance 3 -> /sqrt(3)
        m = (r + r.transpose(-2, -1)) / np.sqrt(2.0)
        return scale * m.to(torch.complex128)
    if family == "outlier":  # GUE + sparse large entries (outlier contamination)
        frac = float(p.get("frac", 0.02))
        amp = float(p.get("amp", 5.0))
        x = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        y = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        a = torch.complex(x, y)
        m = scale * (0.5 * (a + a.conj().transpose(-2, -1)))
        k = int(frac * n)
        if k == 0:
            return m
        iu = torch.triu_indices(n, n, 1)               # (2, n_idx) tensor: [rows; cols]
        sel = torch.randperm(iu.shape[1], generator=gen, device=device)[:k]
        sgn = torch.where(torch.rand(k, generator=gen, device=device) < 0.5, -1.0, 1.0)
        spike = (sgn * amp).to(m.dtype)
        m[iu[0][sel], iu[1][sel]] = spike
        m[iu[1][sel], iu[0][sel]] = spike
        return m
    if family == "sparse":  # GUE with a fraction of entries zeroed, rescaled (same limit)
        keep = float(p.get("keep", 0.1))
        x = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        y = torch.randn(n, n, generator=gen, device=device, dtype=torch.float64)
        a = torch.complex(x, y)
        m = 0.5 * (a + a.conj().transpose(-2, -1))
        keep_u = torch.triu(torch.rand(n, n, generator=gen, device=device) < keep)
        mask = (keep_u | keep_u.transpose(-2, -1)).to(torch.complex128)  # symmetric
        m = m * mask * (1.0 / np.sqrt(keep))
        return scale * m
    raise ValueError(f"unknown noise family: {family}")


def sample_observed_family(lam, var, family, device="cpu", seed=0, family_params=None):
    """Observed spectrum with noise drawn from `family`
    (gue/goe/bernoulli/uniform_spec/t3/outlier/sparse)."""
    lam_t = torch.as_tensor(np.asarray(lam, dtype=float), dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    noise = _noise_matrix(lam_t.shape[0], var, family, device, gen, family_params)
    noise.diagonal(dim1=-2, dim2=-1).add_(lam_t.to(noise.real.dtype))
    ev = torch.flip(torch.linalg.eigvalsh(noise), dims=[-1])
    out = ev.cpu().numpy()
    del ev, noise, lam_t, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
