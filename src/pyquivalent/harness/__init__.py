"""Harness scripts that run one side's code in that side's own interpreter.

The scripts are standalone programs launched as files: they never import pyquivalent.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Literal

_SCRIPTS = {"python": "harness.py", "r": "harness.R"}


def harness_path(lang: Literal["r", "python"]) -> Path:
    """The filesystem path of the harness script for ``lang``."""
    if lang not in _SCRIPTS:
        raise ValueError(f"unknown harness language {lang!r}; choose 'r' or 'python'")
    return Path(str(resources.files(__name__).joinpath(_SCRIPTS[lang])))
