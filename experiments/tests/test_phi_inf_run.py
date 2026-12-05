"""Phi_inf control (run_phi_inf): mechanics only -- cell shape, finiteness, method
dispatch against the direct module calls, determinism. The ordering free < phiinf8
< hive8 (if it holds) is an empirical result, not a unit-test claim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_phi_inf import attribution_cell  # noqa: E402


def _small_cell(**kw):
    base = dict(signal="lowrank", n=32, var=0.5, seed=0, n_iters=2, alpha=0.7,
                n_samples=8, device="cpu", converged=False,
                max_iters=20, conv_tol=1e-6)
    base.update(kw)
    return attribution_cell(**base)


def test_cell_has_all_methods_and_finite():
    cell = _small_cell()
    for m in ("naive", "free", "phiinf8", "hive8"):
        assert m in cell
        assert np.isfinite(cell[m])
        assert cell[m] >= 0.0
    assert "phiinf_conv" not in cell


def test_converged_variant_present_and_steps_recorded():
    cell = _small_cell(converged=True, max_iters=60, conv_tol=1e-9)
    assert "phiinf_conv" in cell and np.isfinite(cell["phiinf_conv"])
    assert isinstance(cell["phiinf_conv_nsteps"], int)
    assert cell["phiinf_conv_nsteps"] >= 1


def test_cell_deterministic():
    a = _small_cell()
    b = _small_cell()
    for m in ("naive", "free", "phiinf8", "hive8"):
        assert a[m] == b[m]


def test_free_matches_direct_call():
    # The cell's free entry must equal the direct free_additive_deconv call on the
    # cell's seeded observation (locks the seeding contract).
    from src.signals import planted_spectrum
    from src.horn_sampling import sample_observed
    from src.free_deconv import free_additive_deconv
    from src.metrics import wasserstein1_sorted
    cell = _small_cell()
    rng = np.random.RandomState(1000 * 0 + 13)
    lam_true = planted_spectrum(32, "lowrank", rng)
    nu = sample_observed(lam_true, 0.5, device="cpu", seed=7000 + 0)
    assert abs(cell["free"] - wasserstein1_sorted(free_additive_deconv(nu, 0.5),
                                                  lam_true)) < 1e-12
