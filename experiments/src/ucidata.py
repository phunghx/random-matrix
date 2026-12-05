"""UCI Wisconsin breast cancer dataset (non-image tabular data for the downstream
covariance-estimation demonstration).

Loaded from a local copy (UCI_ROOT env var, default ~/datasets/uci):
  wdbc.data  -- UCI canonical file (569 rows), column order: ID, class (M/B),
  then 30 numeric features.
Rows with missing values ('?') are dropped; features are standardized (zero mean,
unit variance) with the training-split statistics for the classification split.
"""
import os

import numpy as np

UCI_ROOT = os.environ.get("UCI_ROOT", os.path.expanduser("~/datasets/uci"))


def load_wdbc():
    """Return (X, y): float64 feature matrix (n x 30), y in {0, 1} (B=0, M=1)."""
    path = os.path.join(UCI_ROOT, "wdbc.data")
    X, y = [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 32:
                continue
            if any(v == "?" for v in parts[1:32]):
                continue
            X.append([float(v) for v in parts[2:32]])
            y.append(1.0 if parts[1] == "M" else 0.0)
    return np.array(X, dtype=float), np.array(y, dtype=float)


def standardize(xtr, xte):
    """Standardize with training statistics."""
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd == 0] = 1.0
    return (xtr - mu) / sd, (xte - mu) / sd
