"""Side environments: build or locate the interpreter each side runs in.

- **Managed Python:** a uv venv with the side's packages, numpy and the frame library.
- **Managed R:** an isolated library built by pak from Posit Package Manager.
- **Unmanaged** (``environment = "current"`` or a path): an existing interpreter, as is.

Each build returns an :class:`Environment`: a :class:`~pyquivalent.worker.Launch` for the
worker plus a manifest of the language, BLAS, locale and every package version.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from ..sandbox import Sandbox
from ..submission import Side
from . import asof, common, python_env, r_env
from .common import Confinement, Environment, InfraError, InstallError, thread_env

__all__ = [
    "Environment",
    "InfraError",
    "InstallError",
    "asof",
    "build_environment",
    "common",
    "python_env",
    "r_env",
    "thread_env",
]


def build_environment(
    side: Side,
    *,
    cache: Path,
    as_of: date | None,
    threads: int,
    log: Path,
    sandbox: Sandbox | None = None,
    side_name: str = "a",
    run_id: str = "",
) -> Environment:
    """Build (or reuse from ``cache``) the environment for ``side``.

    Installer output is appended to ``log``. Raises :class:`InstallError` for user-caused
    failures, :class:`InfraError` for network or service failures and ``FileNotFoundError``
    when uv or Rscript is not on this machine. When ``sandbox`` isolates the sides,
    everything that runs the side's code (installers, ``describe``, the package listing) runs
    in units of ``side_name`` (:class:`~.common.Confinement`), the build lives in the side's
    own area and nothing is cached across runs; an existing environment (``environment``)
    cannot be used then.
    """
    cache, log = Path(cache), Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if side.language == "python":
        mod = python_env
    elif side.language == "r":
        mod = r_env
    else:
        raise ValueError(f"unknown side language {side.language!r}")
    confine = None
    if sandbox is not None and sandbox.isolated:
        confine = Confinement(sandbox, side_name, run_id)
    if side.environment is not None:
        if confine is not None:
            raise InstallError(
                "an existing environment cannot run in the sandbox; leave out environment"
            )
        return mod.unmanaged(side, threads=threads, log=log)
    return mod.build(side, cache=cache, as_of=as_of, threads=threads, log=log, confine=confine)
