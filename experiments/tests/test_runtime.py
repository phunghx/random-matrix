"""Runtime experiment (run_runtime): mechanics only -- one small cell returns
positive finite times for every method (deconvolvers and baselines), and the log-log fitter behaves on
synthetic power laws. Actual run times are an empirical result, not a unit claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_runtime import METHODS, fit_loglog, time_method  # noqa: E402


def test_time_method_all_methods_finite_positive():
    rng = np.random.RandomState(0)
    nu = rng.normal(0, 1, 64)
    assert set(METHODS) == {"free", "lw", "rie", "rie_adapt", "moment", "phiinf8", "hive8"}
    for method in METHODS:
        times = time_method(method, nu, 0.5, n_iters=2, alpha=0.7,
                            n_samples=4, device="cpu", seed=0, reps=1)
        assert len(times) == 1
        assert times[0] > 0.0 and np.isfinite(times[0])


def test_fit_loglog_recovers_exponent():
    n = np.array([64.0, 128.0, 256.0, 512.0, 1024.0])
    ys = 1e-3 * n ** 3 + 1e-4 * n ** 2    # dominated by n^3
    slope, _, r2 = fit_loglog(n, ys)
    assert abs(slope - 3.0) < 0.15
    assert r2 > 0.99
