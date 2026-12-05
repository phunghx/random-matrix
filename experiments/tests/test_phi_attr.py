"""n->infinity-map attribution (run_phi_attr): the regenerated observations must be the
original run's (identity check on free W1), a corrupted reference must be flagged, and
every cell gets a phi8 entry next to the reference FinDeconv number."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_phi_attr import attribute  # noqa: E402
from src.free_deconv import free_additive_deconv  # noqa: E402
from src.horn_sampling import sample_observed  # noqa: E402
from src.metrics import wasserstein1_sorted  # noqa: E402
from src.signals import planted_spectrum  # noqa: E402

CFG = {"var_mu": 0.5, "signals": ["twobump", "lowrank"], "ns": [24], "seeds": [0, 1],
       "hive": {"n_iters": 2, "alpha": 0.7, "n_samples": 8}}


def _e1_reference(cfg):
    """A reference shaped like run_e1_synthetic's metrics.json, built the original way."""
    rows = []
    for kind in cfg["signals"]:
        for n in cfg["ns"]:
            free = []
            for seed in cfg["seeds"]:
                lam = planted_spectrum(n, kind, np.random.RandomState(1000 * seed + 7))
                nu = sample_observed(lam, cfg["var_mu"], device="cpu", seed=5000 + seed)
                free.append(wasserstein1_sorted(free_additive_deconv(nu, cfg["var_mu"]), lam))
            rows.append({"signal": kind, "n": n, "free_w1_seeds": free,
                         "hive_w1_mean": 0.1, "hive_w1_std": 0.01})
    return {"config": cfg, "rows": rows}


def test_identity_check_passes_on_the_original_observations():
    rows, checks = attribute("e1", CFG, _e1_reference(CFG), "cpu",
                             log=lambda s: None)
    assert len(checks) == 4 and all(c["ok"] for c in checks)
    assert len(rows) == 2
    for r in rows:
        assert np.isfinite(r["phi_w1_mean"]) and len(r["phi_seeds"]) == 2
        assert r["hive_w1_mean"] == 0.1


def test_identity_check_flags_a_different_reference():
    ref = _e1_reference(CFG)
    ref["rows"][0]["free_w1_seeds"][1] += 1e-3
    _, checks = attribute("e1", CFG, ref, "cpu", log=lambda s: None)
    assert sum(not c["ok"] for c in checks) == 1
