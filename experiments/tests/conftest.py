"""Make `experiments/src` importable as `src` in tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # .../experiments
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
