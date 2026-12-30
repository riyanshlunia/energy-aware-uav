"""Keep generated tables separate from the archived run."""

import os
from pathlib import Path

# Both the experiment runner and the audit runner set an explicit directory.
# Standalone scripts default to an untracked scratch directory.
ROOT = Path(
    os.environ.get(
        "UAV_RESULTS_DIR", Path(__file__).resolve().parents[2] / "runs" / "scratch"
    )
)
