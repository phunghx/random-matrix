"""Discrepancy-principle stopping (major revision, R#4 "practical stopping rule").

At the true spectrum the residual nu - F_n(lambda) has E||.||_2^2 = sum_k Var(nu_k), and the
Monte-Carlo forward map's own draws estimate that variance at no extra cost. The rule stops at
the first step t with ||nu - F_n(lambda_t)||_2 <= tau * sqrt(sum_k Var_hat_k(lambda_t)).
"""
import numpy as np

from src.deconv import hive_deconv
from src.horn_sampling import forward_map, sample_observed
from src.signals import planted_spectrum

VAR = 0.5


def _cell(n=64, kind="twobump", seed=0):
    lam = planted_spectrum(n, kind, np.random.RandomState(1000 * seed + 7))
    nu = sample_observed(lam, VAR, device="cpu", seed=5000 + seed)
    return lam, nu


def test_forward_map_variance_does_not_change_the_mean():
    lam, _ = _cell()
    f = forward_map(lam, VAR, n_samples=64, seed=11)
    f2, v = forward_map(lam, VAR, n_samples=64, seed=11, return_var=True)
    assert np.array_equal(f, f2)
    assert v.shape == f.shape and np.all(v >= 0)


def test_forward_map_variance_obeys_poincare_bound():
    # Prop. 3: Var(nu_k) <= sigma^2/n for every k, so the summed variance is <= sigma^2.
    lam, _ = _cell(n=128)
    _, v = forward_map(lam, VAR, n_samples=256, seed=3, return_var=True)
    assert v.max() <= 1.2 * VAR / 128            # MC slack on the per-eigenvalue bound
    assert v.sum() <= VAR


def test_default_schedule_is_unchanged_by_the_new_options():
    _, nu = _cell()
    a, _ = hive_deconv(nu, VAR, n_iters=4, n_samples=32, seed=9)
    b, _ = hive_deconv(nu, VAR, n_iters=4, n_samples=32, seed=9, stop=None)
    assert np.array_equal(a, b)


def test_discrepancy_stop_returns_an_iterate_of_the_fixed_path():
    # The iterates do not depend on the stopping rule (same per-step seeds), so the stopped
    # estimate must be the path iterate at the reported step.
    _, nu = _cell()
    lam_d, info_d = hive_deconv(nu, VAR, n_samples=32, seed=9, stop="discrepancy",
                                tau=1.0, max_iters=12)
    _, info_p = hive_deconv(nu, VAR, n_iters=12, n_samples=32, seed=9, keep_path=True)
    t = info_d["stopped_at"]
    assert 0 <= t <= 12
    assert np.allclose(lam_d, info_p["path"][t])
    ratios = info_p["disc_ratio"]
    assert len(ratios) == 12 and len(info_p["path"]) == 13
    if t < 12:
        assert ratios[t] <= 1.0 and all(r > 1.0 for r in ratios[:t])
    else:
        assert all(r > 1.0 for r in ratios)


def test_discrepancy_stop_beats_the_warm_start_on_a_structured_signal():
    lam, nu = _cell(n=128, kind="lowrank", seed=1)
    lam_free, info0 = hive_deconv(nu, VAR, n_iters=0)
    lam_d, info = hive_deconv(nu, VAR, n_samples=64, seed=4, stop="discrepancy",
                              max_iters=20)
    assert info["stopped_at"] >= 1
    w1 = lambda a: float(np.mean(np.abs(np.sort(a) - np.sort(lam))))
    assert w1(lam_d) < w1(lam_free)
