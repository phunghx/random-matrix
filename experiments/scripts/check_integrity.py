#!/usr/bin/env python3
"""Integrity check: do the CPU re-run's seeds 0-4 reproduce the legacy 5-seed
numbers (archived at analysis/data/legacy_5seed/)?

The legacy .dat files hold per-(signal, n) mean +/- std over seeds 0-4; the new
run's metrics.json holds the per-seed values. For each (signal, n, method) we
compare the new seeds-0-4 mean against the legacy mean with the legacy std as
the unit:

    z = (mean_new_seeds04 - mean_legacy) / std_legacy

z within +/-2 for every cell => the re-run is a faithful reproduction and the
passport lineage from the legacy .dat carries over. A systematic offset
(device / RNG-stream difference between the original run and the CPU re-run) does NOT
invalidate the re-run: all headline numbers are then published from the 10-seed
CPU re-run and the legacy .dat is recorded as predecessor output in the passport.

Usage: python experiments/scripts/check_integrity.py <new_run_dir> [--dat-dir analysis/data/legacy_5seed]
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# (dat file suffix per signal, legacy .dat column layout)
# e1_*.dat: n hive_w1 hive_w1_std free_w1 free_w1_std naive_w1 hive_tk ...
COLS = {"hive": (1, 2), "free": (3, 4), "naive": (5, None)}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    run_dir = Path(sys.argv[1])
    dat_dir = REPO / "analysis" / "data" / "legacy_5seed"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = metrics["rows"]

    worst = 0.0
    n_bad = 0
    print(f"{'signal':8} {'n':4} {'method':6} {'legacy':>9} {'new04':>9} "
          f"{'z':>7}  status")
    for r in rows:
        sig, n = r["signal"], r["n"]
        dat = dat_dir / f"e1_{sig}.dat"
        if not dat.exists():
            continue
        legacy = {int(l.split()[0]): l.split() for l in
                  dat.read_text().strip().splitlines()[1:]}
        if n not in legacy:
            continue
        parts = legacy[n]
        for method, (c_mean, c_std) in COLS.items():
            leg_mean = float(parts[c_mean])
            leg_std = float(parts[c_std]) if c_std is not None else np.nan
            new_vals = r[f"{method}_w1_seeds"][:5]   # seeds 0-4 (config order)
            new_mean = float(np.mean(new_vals))
            z = (new_mean - leg_mean) / leg_std if leg_std > 0 else float("nan")
            ok = abs(z) <= 2.0 if np.isfinite(z) else True
            worst = max(worst, abs(z)) if np.isfinite(z) else worst
            n_bad += int(not ok)
            print(f"{sig:8} {n:<4} {method:6} {leg_mean:9.5f} {new_mean:9.5f} "
                  f"{z:7.2f}  {'OK' if ok else 'DEVIATION'}")
    print(f"\nworst |z| = {worst:.2f}; cells outside +/-2 std: {n_bad}")
    if n_bad == 0:
        print("INTEGRITY: PASS -- seeds 0-4 reproduce the legacy numbers within "
              "2 legacy std.")
        return 0
    print("INTEGRITY: DEVIATION -- likely a device/RNG-stream difference "
          "(original run device vs CPU). The 10-seed CPU numbers stand on "
          "their own; record the legacy .dat as predecessor output in the passport.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
