"""ucidata.load_wdbc: the UCI canonical column order is ID, class (M/B), then the
30 features -- a past revision of this loader assumed the class was LAST and would
silently read feature values as the label. These tests lock the column order."""
import numpy as np
import pytest

import src.ucidata as ucidata


def _write_fixture(tmp_path, rows, monkeypatch):
    p = tmp_path / "wdbc.data"
    p.write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(ucidata, "UCI_ROOT", str(tmp_path))
    return ucidata.load_wdbc()


def test_load_wdbc_column_order(tmp_path, monkeypatch):
    rng = np.random.RandomState(0)
    rows = []
    for i in range(8):
        cls = "M" if i < 3 else "B"
        feats = rng.normal(0, 1, 30)
        rows.append(f"{100 + i},{cls}," + ",".join(f"{v:.6f}" for v in feats))
    X, y = _write_fixture(tmp_path, rows, monkeypatch)
    assert X.shape == (8, 30)
    assert list(y) == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # first feature column is the real feature value (index 2), not the class
    assert X[0, 0] == pytest.approx(float(rows[0].split(",")[2]))


def test_load_wdbc_drops_missing_values(tmp_path, monkeypatch):
    rng = np.random.RandomState(1)
    rows = []
    for i in range(6):
        feats = rng.normal(0, 1, 30)
        rows.append(f"{200 + i},B," + ",".join(f"{v:.6f}" for v in feats))
    bad = "209,B," + ",".join(["?"] * 30)
    rows.insert(3, bad)
    X, y = _write_fixture(tmp_path, rows, monkeypatch)
    assert X.shape == (6, 30)
    assert list(y) == [0.0] * 6


def test_standardize_uses_train_statistics():
    xtr = np.array([[0.0], [2.0]])
    xte = np.array([[1.0]])
    a, b = ucidata.standardize(xtr, xte)
    assert a.mean(0) == pytest.approx(0.0)
    assert a.std(0) == pytest.approx(1.0)
    assert b[0, 0] == pytest.approx(0.0)
