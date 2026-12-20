import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def rscript() -> Path:
    try:
        from pyquivalent.envs.r_env import find_rscript

        path = find_rscript()
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"Rscript unavailable: {exc}")
    try:
        ok = (
            subprocess.run([str(path), "--version"], capture_output=True, timeout=60).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        pytest.skip(f"Rscript at {path} does not run")
    return path


@pytest.fixture(autouse=True)
def _fresh_pypi_memo():
    """``asof`` remembers PyPI's answers for the process; each test fakes its own PyPI."""
    from pyquivalent.envs import asof

    asof._pypi_release.cache_clear()


@pytest.fixture
def tmp_cache(monkeypatch, tmp_path) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("PYQ_CACHE", str(cache))
    return cache


@pytest.fixture(scope="session")
def py_run(tmp_path_factory) -> tuple[Path, dict]:
    """One Python-vs-Python run (numpy lstsq against the normal equations), two process
    pairs, size 1000; shared by the run, record and summary tests."""
    from runs import FAST2, LIMITS, LSTSQ, SOLVE, load_record, py_side, submission

    from pyquivalent.run import run_submission

    base = tmp_path_factory.mktemp("py_run")
    out = base / "out dir"
    sub = submission(py_side(LSTSQ), py_side(SOLVE.format(limit=10**9)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PYQ_CACHE", str(base / "cache"))
        path = run_submission(sub, out, limits=LIMITS, speed=FAST2)
    return out, load_record(path)
