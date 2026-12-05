"""Downstream pipeline demos (downstream.krr_demo / lda_demo): mechanics on
synthetic two-Gaussian features -- all methods see the same quantized object, the
oracle is present and >= naive-ish, accuracies are finite. Real MNIST/WDBC numbers
are empirical results of the heavy run, not unit-test claims."""
import numpy as np

from src.downstream import krr_demo, lda_demo

HCFG = {"n_iters": 2, "alpha": 0.7, "n_samples": 8}


def _two_gaussians(n=80, d=12, seed=0):
    rng = np.random.RandomState(seed)
    c1 = rng.normal(scale=0.5, size=d)
    c2 = rng.normal(scale=0.5, size=d) + 3.0
    xtr = np.concatenate([rng.normal(c1, 0.5, (n, d)), rng.normal(c2, 0.5, (n, d))])
    ytr = np.concatenate([np.zeros(n), np.ones(n)])
    xte = np.concatenate([rng.normal(c1, 0.5, (40, d)), rng.normal(c2, 0.5, (40, d))])
    yte = np.concatenate([np.zeros(40), np.ones(40)])
    return xtr, xte, ytr, yte


def test_krr_demo_methods_and_finite():
    xtr, xte, ytr, yte = _two_gaussians()
    accs = krr_demo(xtr, xte, ytr, yte, bits=5, hcfg=HCFG, device="cpu",
                    seed=0)
    for m in ("naive", "free", "phi8", "hive8", "oracle"):
        assert m in accs
        assert np.isfinite(accs[m])
        assert 0.0 <= accs[m] <= 1.0
    # the oracle (clean Gram) must at least match the noisy-observation baseline
    assert accs["oracle"] >= accs["naive"] - 0.05


def test_lda_demo_methods_and_finite():
    xtr, xte, ytr, yte = _two_gaussians(seed=3)
    accs = lda_demo(xtr, ytr, xte, yte, bits=5, hcfg=HCFG, device="cpu",
                    seed=0)
    for m in ("naive", "free", "phi8", "hive8", "oracle"):
        assert m in accs
        assert np.isfinite(accs[m])
        assert 0.0 <= accs[m] <= 1.0
    # with a well-separated synthetic signal the clean covariance classifies well
    assert accs["oracle"] > 0.8


def test_krr_demo_deterministic():
    xtr, xte, ytr, yte = _two_gaussians(seed=7)
    a = krr_demo(xtr, xte, ytr, yte, bits=5, hcfg=HCFG, device="cpu", seed=1)
    b = krr_demo(xtr, xte, ytr, yte, bits=5, hcfg=HCFG, device="cpu", seed=1)
    for m in a:
        assert a[m] == b[m]


def test_lda_demo_deterministic():
    # Fixed seed => the same quantized covariance and the same accuracy for every method.
    xtr, xte, ytr, yte = _two_gaussians(seed=5)
    a = lda_demo(xtr, ytr, xte, yte, bits=4, hcfg=HCFG, device="cpu", seed=2)
    b = lda_demo(xtr, ytr, xte, yte, bits=4, hcfg=HCFG, device="cpu", seed=2)
    assert a == b
