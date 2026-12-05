import numpy as np

from src.metrics import wasserstein1_sorted, topk_eig_rmse


def test_w1_identical_is_zero():
    x = np.array([3.0, 1.0, 2.0])
    assert wasserstein1_sorted(x, x) == 0.0


def test_w1_shift():
    # Shifting every eigenvalue by c gives W1 = |c|.
    x = np.linspace(0, 1, 50)
    assert abs(wasserstein1_sorted(x, x + 0.7) - 0.7) < 1e-9


def test_w1_closed_form_two_points():
    # W1 between {0,2} and {1,1} (both as empirical measures): sorted L1 / n.
    a = np.array([0.0, 2.0])
    b = np.array([1.0, 1.0])
    assert abs(wasserstein1_sorted(a, b) - 1.0) < 1e-12


def test_w1_unequal_length_uses_quantiles():
    # Same uniform law sampled at different resolutions -> ~0.
    a = np.linspace(0, 1, 100)
    b = np.linspace(0, 1, 250)
    assert wasserstein1_sorted(a, b) < 1e-2


def test_topk_rmse():
    true = np.array([10.0, 5.0, 1.0, 0.0])
    est = np.array([9.0, 5.0, 1.0, 0.0])  # only top eig off by 1
    assert abs(topk_eig_rmse(est, true, k=1) - 1.0) < 1e-12
    assert abs(topk_eig_rmse(est, true, k=4) - 0.5) < 1e-12  # sqrt(1/4)
