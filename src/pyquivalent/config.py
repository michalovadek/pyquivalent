"""Project-wide constants and defaults."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

SIZE_LADDER: tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000)

# Digits-of-agreement constants.
TAU = 1e-8
DIGITS_CAP = 16.0
P_VALUE_CLIP = (1e-15, 1.0)


# Thread-count variables set for every side.
THREAD_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS",
    "R_DATATABLE_NUM_THREADS",
)  # fmt: skip

# What a side's process needs from its launch environment. A sandbox that starts it as
# another user passes these (and only these) on: never the runner's other variables, which
# can hold secrets.
SIDE_ENV_VARS = (
    *THREAD_VARS, "PYTHONUTF8", "VIRTUAL_ENV", "PATH", "R_LIBS_USER", "R_LIBS_SITE",
    "R_PROFILE_USER", "R_ENVIRON_USER", "NUMBA_CACHE_DIR", "LANG", "LC_ALL", "TZ",
)  # fmt: skip

# A timed batch holds k fresh copies of the data at once, so k is capped at
# max(1, BATCH_COPY_BYTES // the data's bytes) (``worker.batch_cap``).
BATCH_COPY_BYTES = 512 * 2**20


@dataclass(frozen=True)
class SpeedSettings:
    pairs: int = 3
    warmups: int = 3
    min_rounds: int = 5
    max_rounds: int | None = None  # stop a pair here even before the target (--quick: 3)
    target_halfwidth: float = 0.02  # log scale
    pause_s: float = 0.25
    min_sample_ns: int = 10_000_000
    resolution_factor: int = 100
    # Between-process variation (log scale) assumed when only one pair has rounds: added in
    # quadrature to that interval, which cannot see process-to-process differences itself.
    process_allowance: float = 0.03


@dataclass(frozen=True)
class Limits:
    side_budget_s: float = 300  # per side per size
    side_total_s: float | None = None  # per side across all sizes (None: no limit)
    max_rows: int = 1_000_000
    output_max_bytes: int = 50 * 2**20
    extract_max_rows: int = 1000
    extract_max_bytes: int = 256 * 2**10


def cache_dir() -> Path:
    """Cache directory: ``PYQ_CACHE`` if set, else a per-user default.

    - Windows: ``~/.local/share/pyquivalent/cache``. Not ``%LOCALAPPDATA%``: managed
      machines often have execution policies that refuse to start programs there (and in
      most of the user profile), and the cache holds the Python environments the sides
      run in. ``~/.local`` (the XDG data convention, where uv puts its own ``bin``) is
      commonly allowed. Set ``PYQ_CACHE`` to a directory where programs may run if it
      isn't.
    - macOS: ``~/Library/Caches/pyquivalent``.
    - Elsewhere: ``$XDG_CACHE_HOME/pyquivalent``, or ``~/.cache/pyquivalent``.
    """
    override = os.environ.get("PYQ_CACHE")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path.home() / ".local" / "share" / "pyquivalent" / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "pyquivalent"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "pyquivalent"
