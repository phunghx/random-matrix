"""m-budget check (run_m_budget): mechanics only -- one tiny cell returns a finite
W1 for every m, free reference is m-independent, determinism. The flat region is
an empirical result, not a unit-test claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_m_budget import env_text  # noqa: E402
from src.signals import planted_spectrum       # noqa: E402
from src.horn_sampling import sample_observed  # noqa: E402
from src.free_deconv import free_additive_deconv  # noqa: E402
from src.deconv import hive_deconv           # noqa: E402
from src.metrics import wasserstein1_sorted  # noqa: E402


def _hive_w1(n, sig, m, seed=0):
    rng = np.random.RandomState(1000 * seed + 7)
    lam_true = planted_spectrum(n, sig, rng)
    nu = sample_observed(lam_true, 0.5, device="cpu", seed=5000 + seed)
    lam_h, _ = hive_deconv(nu, 0.5, n_iters=2, alpha=0.7, n_samples=m,
                           device="cpu", seed=8000 + seed)
    return wasserstein1_sorted(lam_h, lam_true)


def test_all_m_finite_and_deterministic():
    for m in (2, 4):
        a = _hive_w1(32, "lowrank", m)
        b = _hive_w1(32, "lowrank", m)
        assert np.isfinite(a) and a >= 0.0
        assert a == b


def test_free_reference_independent_of_m():
    rng = np.random.RandomState(1000 * 0 + 7)
    lam_true = planted_spectrum(32, "lowrank", rng)
    nu = sample_observed(lam_true, 0.5, device="cpu", seed=5000)
    w = wasserstein1_sorted(free_additive_deconv(nu, 0.5), lam_true)
    assert np.isfinite(w) and w >= 0.0


def test_env_text_runs():
    assert "python:" in env_text()
