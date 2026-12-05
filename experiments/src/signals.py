"""Planted signal spectra for synthetic deconvolution experiments.
All return sorted-descending length-n numpy arrays."""
import numpy as np


def planted_spectrum(n, kind, rng):
    if kind == "uniform":
        x = rng.uniform(-2.0, 2.0, n)
    elif kind == "twobump":
        x = np.concatenate([rng.normal(-1.5, 0.3, n // 2),
                            rng.normal(1.5, 0.3, n - n // 2)])
    elif kind == "lowrank":
        x = rng.normal(0.0, 0.2, n)
        k = max(1, n // 16)
        x[:k] += 3.0
    elif kind == "mp":
        # Marchenko-Pastur-like: squared singular values of a wide Gaussian.
        g = rng.normal(size=(n, 2 * n)) / np.sqrt(2 * n)
        x = np.linalg.eigvalsh(g @ g.T)
        x = x - x.mean()
    else:
        raise ValueError(f"unknown signal kind: {kind}")
    return np.sort(x)[::-1].copy()


SIGNAL_KINDS = ["uniform", "twobump", "lowrank", "mp"]
