"""Test helper: small submissions and fast speed settings for end-to-end runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pyquivalent.config import Limits, SpeedSettings
from pyquivalent.submission import Submission, parse_submission

# Few, short rounds: these tests check the plumbing, not the speed estimate.
_QUICK = {"warmups": 1, "min_rounds": 3, "pause_s": 0.0, "target_halfwidth": 1.0}
FAST = SpeedSettings(pairs=1, **_QUICK)
FAST2 = SpeedSettings(pairs=2, **_QUICK)
LIMITS = Limits(side_budget_s=60)

LSTSQ = """
import numpy as np
import pandas as pd

def run(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    beta = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)[0]
    return pd.DataFrame({"term": ["(Intercept)", "x1", "x2"], "estimate": beta})
"""

# LSTSQ, with the table built by extract(): run() returns the bare coefficients.
LSTSQ_EXTRACT = """
import numpy as np
import pandas as pd
def run(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    return np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)
def extract(fit):
    return pd.DataFrame({"term": ["(Intercept)", "x1", "x2"], "estimate": fit[0]})
"""
# LSTSQ whose extract() takes far longer than the call (work moved out of the timing).
LSTSQ_SLOW_EXTRACT = LSTSQ_EXTRACT.replace(
    "def extract(fit):\n", "def extract(fit):\n    import time\n    time.sleep(0.05)\n"
)
# LSTSQ that warns on every call, naming its own file (inside the run's directory).
LSTSQ_WARNS = LSTSQ.replace(
    "def run(data):\n",
    "def run(data):\n    import warnings\n    warnings.warn('fit from ' + __file__)\n",
)
SOLVE = """
import numpy as np
import pandas as pd

def run(data):
    if len(data) > {limit}:
        raise ValueError("too many rows for this method")
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    y = data["y"].to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    return pd.DataFrame({{"term": ["(Intercept)", "x1", "x2"], "estimate": beta}})
"""

SERIES_LSTSQ = """
import numpy as np
import pandas as pd

def run(data):
    names = [c for c in data.columns if c != "y"]
    X = np.column_stack([np.ones(len(data))] + [np.asarray(data[n], dtype=float) for n in names])
    beta = np.linalg.lstsq(X, np.asarray(data["y"], dtype=float), rcond=None)[0]
    return pd.Series(beta, index=["(Intercept)"] + names)
"""


def py_side(code: str, **kw: Any) -> dict:
    return {"language": "python", "code": code, "environment": "current", **kw}


def submission(
    a: dict, b: dict, *, sizes: tuple[int, ...] = (1000,), data: dict | None = None, **top: Any
) -> Submission:
    raw: dict[str, Any] = {
        "title": "test run",
        "a": a,
        "b": b,
        "data": data or {"generator": "cross_section/v1", "seed": 1, "sizes": list(sizes)},
        **top,
    }
    return parse_submission(raw)


def load_record(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
