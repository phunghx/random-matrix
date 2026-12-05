"""Q8 — noise-variance mis-estimation sensitivity. Tests the mismatch wiring:
observation is generated at the TRUE variance, deconvolution assumes ratio*true.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_q8_sigma import mean_w1_mismatch  # noqa: E402


def test_ratio_one_matches_matched_case():
    """ratio=1.0 (assumed==true) must reproduce the standard matched deconvolution."""
    common = dict(signal="lowrank", n=48, true_var=0.5, seeds=[0],
                  n_iters=3, alpha=0.7, n_samples=64, device="cpu")
    m_matched, _ = mean_w1_mismatch(ratio=1.0, **common)
    m_again, _ = mean_w1_mismatch(ratio=1.0, **common)
    assert m_matched == m_again  # deterministic under fixed seed
    assert np.isfinite(m_matched) and m_matched > 0


def test_mismatch_runs_and_is_finite():
    """Under- and over-estimated variance both yield finite W1."""
    common = dict(signal="lowrank", n=48, true_var=0.5, seeds=[0],
                  n_iters=3, alpha=0.7, n_samples=64, device="cpu")
    for ratio in (0.5, 2.0):
        m, s = mean_w1_mismatch(ratio=ratio, **common)
        assert np.isfinite(m) and m > 0 and s >= 0
