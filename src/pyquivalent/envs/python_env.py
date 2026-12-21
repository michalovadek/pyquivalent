"""Python side environments: uv venvs (managed) or an existing interpreter (unmanaged).

A managed environment is ``uv venv --relocatable`` plus ``uv pip install
--compile-bytecode`` of the side's packages, its inferred packages, numpy and the frame
library. It is built in a temporary directory and renamed into the cache (see
``common``), which a relocatable venv survives. Files are copied from uv's cache, never
hardlinked (``--link-mode=copy``): a hardlinked file is one file shared by every venv
linked to it, so one such venv inside a cloud-synced folder (OneDrive turns its files
into placeholders) makes Windows refuse new links (os error 396), and uv falls back to
copying only when a wheel's first file fails. R libraries are full copies too.

uv runs isolated from the user's configuration: every call passes ``--no-config``, and
``UV_*`` variables are dropped except the cache and Python install locations, the package
indexes (recorded in the manifest and the cache key, credentials redacted) and TLS
settings. Proxy and certificate variables without the ``UV_`` prefix pass through.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ..publish import published_source, redact
from ..submission import Side
from ..submission import _norm as submission_norm
from ..worker import Launch
from . import asof
from .common import (
    KEY_CHARS,
    Confinement,
    Environment,
    InfraError,
    InstallError,
    append_log,
    build_and_describe,
    cache_key,
    describe_env,
    environment,
    install_failure,
    launch_env,
    manifest,
    run_logged,
    today_utc,
)

DEFAULT_INDEX = "https://pypi.org/simple"
VENV_TIMEOUT_S = 900
INSTALL_TIMEOUT_S = 3600
QUERY_TIMEOUT_S = 120
_UV_INDEX_VARS = ("UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_INDEX", "UV_EXTRA_INDEX_URL")
_UV_KEEP = {
    "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", *_UV_INDEX_VARS,
    "UV_NATIVE_TLS", "UV_SYSTEM_CERTS", "UV_INSECURE_HOST",
}  # fmt: skip
# git must fail rather than wait for credentials (a private or missing repository).
_NO_PROMPTS = {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
_SIDE_DROP = ("PYTHONPATH", "PYTHONHOME")  # would leak other packages into a managed side
_FREEZE_EQ = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)$")
_FREEZE_AT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*) @ (\S+)$")
_SHA = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")


def find_uv() -> Path:
    found = shutil.which("uv")
    if not found:
        raise FileNotFoundError(
            "uv not found on PATH; install it (https://docs.astral.sh/uv/) to build Python "
            'environments, or use environment = "current"'
        )
    return Path(found)


def exclude_newer(d: date) -> str:
    """uv's ``--exclude-newer`` is exclusive, so D's own uploads need the next midnight."""
    return f"{(d + timedelta(days=1)).isoformat()}T00:00:00Z"


def _req_name(req: str) -> str:
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
    return _norm(m.group(1)) if m else req


def requirements(side: Side) -> list[str]:
    """The side's packages and inferred packages, plus numpy and the frame library unless
    the side already names them."""
    reqs = {r.strip() for r in (*side.packages, *side.inferred)}
    named = {_req_name(r) for r in reqs}
    reqs |= {p for p in ("numpy", side.frame or "pandas") if p not in named}
    return sorted(reqs)


def venv_python(venv: Path) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _uv_env(confine: Confinement | None = None) -> dict[str, str]:
    """uv's environment; in a sandbox with a fixed place for Pythons, that place."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_") or k in _UV_KEEP}
    env.pop("VIRTUAL_ENV", None)  # every call names its interpreter with --python
    env.update(_NO_PROMPTS)
    pythons = confine.sandbox.pythons() if confine is not None else None
    if pythons is not None:
        env["UV_PYTHON_INSTALL_DIR"] = str(pythons)
    return env


def repos() -> str:
    """The package indexes uv will use: the default index, then any extra ones."""
    env = os.environ
    default = env.get("UV_DEFAULT_INDEX") or env.get("UV_INDEX_URL") or DEFAULT_INDEX
    extras = [u for key in ("UV_INDEX", "UV_EXTRA_INDEX_URL") for u in env.get(key, "").split()]
    return " + ".join(redact(u) for u in (default, *extras))


def _uv(uv: Path, args: list[str], *, what: str, log: Path, cwd: Path, timeout_s: float) -> None:
    """Run uv; ``args`` must include ``--no-config`` (before any ``--``)."""
    try:
        code, out = run_logged([uv, *args], log=log, env=_uv_env(), cwd=cwd, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        raise InfraError(f"{what} timed out after {timeout_s} s") from None
    if code != 0:
        raise install_failure(f"{what} failed (uv exit {code})", out)


def check_runs(exe: Path, cache: Path) -> None:
    """Fail clearly if the machine won't start programs from the cache.

    Some machines block programs under some directories (seen on Windows: anywhere under
    %LOCALAPPDATA% except Temp, which holds the default cache). uv would then fail with a
    bare "Access is denied"; this is the machine's setup, not the submission's fault.
    """
    try:
        subprocess.run(
            [str(exe), "-c", ""], capture_output=True, timeout=QUERY_TIMEOUT_S, check=False
        )
    except PermissionError as exc:
        raise InfraError(
            f"this machine does not allow programs to run from {cache} (starting {exe}: "
            f"{exc}). Set PYQ_CACHE to a directory where they may run, for example one "
            "under your temporary directory or your project."
        ) from exc
    except subprocess.TimeoutExpired:
        raise InfraError(f"{exe} did not start within {QUERY_TIMEOUT_S} s") from None


def _uv_query(uv: Path, args: list[str], confine: Confinement | None = None) -> str:
    try:
        if confine is not None:  # the side's environment runs only in the side's units
            proc = confine.query(
                [uv, *args, "--no-config"], env=_uv_env(confine), timeout_s=QUERY_TIMEOUT_S
            )
        else:
            proc = subprocess.run(
                [str(uv), *args, "--no-config"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_uv_env(),
                timeout=QUERY_TIMEOUT_S,
            )
    except subprocess.TimeoutExpired:
        raise InfraError(f"uv {' '.join(args[:2])} timed out after {QUERY_TIMEOUT_S} s") from None
    if proc.returncode != 0:
        raise InstallError(f"uv {' '.join(args[:2])} failed:\n{proc.stderr}", proc.stderr)
    return proc.stdout


def _norm(name: str) -> str:
    return submission_norm(name, "python")


def _package(name: str, version: Any, source: str, sha: str | None) -> dict:
    """One package entry; a local source (a path or ``file:`` URL, an editable install)
    is ``"local"`` with only its basename (``publish.published_source``)."""
    shown, base = published_source(source)
    entry: dict[str, Any] = {"name": name, "version": version, "source": shown, "sha": sha}
    if base is not None:
        entry["basename"] = base
    return entry


def packages(uv: Path, python: Path, confine: Confinement | None = None) -> list[dict]:
    """Installed distributions: versions from ``uv pip list``, sources from ``uv pip freeze``
    (``"pypi"``, or the URL of a direct install, with its commit as ``sha``). Local and
    editable installs are ``"local"`` with their basename (``_package``). With ``confine``
    both run in the side's units; their output is parsed as untrusted text."""
    listing = json.loads(
        _uv_query(uv, ["pip", "list", "--format", "json", "--python", str(python)], confine)
    )
    sources: dict[str, tuple[str, str | None]] = {}
    for line in _uv_query(uv, ["pip", "freeze", "--python", str(python)], confine).splitlines():
        line = line.strip()
        if m := _FREEZE_EQ.match(line):
            sources[_norm(m.group(1))] = ("pypi", None)
        elif m := _FREEZE_AT.match(line):
            shas = _SHA.findall(m.group(2))
            sources[_norm(m.group(1))] = (m.group(2), shas[-1] if shas else None)
    out = []
    for item in listing:
        name = str(item.get("name"))
        source, sha = sources.get(_norm(name), (None, None))
        if source is None:
            source = item.get("editable_project_location") or "unknown"
        out.append(_package(name, item.get("version"), str(source), sha))
    return sorted(out, key=lambda p: _norm(p["name"]))


def build(
    side: Side,
    *,
    cache: Path,
    as_of: date | None,
    threads: int,
    log: Path,
    confine: Confinement | None = None,
) -> Environment:
    uv = find_uv()
    reqs = requirements(side)
    if any(r.startswith("-") for r in reqs):
        raise InstallError(f"package names can't start with '-': {reqs}")
    python, fallback = (side.python, False) if side.python else asof.python_choice(reqs, as_of)
    index = repos()
    stamp = (as_of or today_utc()).isoformat()
    key = cache_key("python", python, reqs, stamp, index)
    if confine is not None:
        return _build_confined(
            uv, reqs, python=python, fallback=fallback, index=index, as_of=as_of, key=key,
            threads=threads, log=log, confine=confine,
        )  # fmt: skip
    target = cache / "envs" / f"py-{key[:KEY_CHARS]}"
    work = target.parent  # build_cached creates it

    def install(tmp: Path) -> dict:
        _uv(
            uv,
            ["venv", "--no-config", str(tmp), "--python", python, "--relocatable", "--no-project"],
            what=f"creating a Python {python} environment",
            log=log,
            cwd=work,
            timeout_s=VENV_TIMEOUT_S,
        )
        check_runs(venv_python(tmp), cache)
        args = ["pip", "install", "--no-config", "--python", str(tmp), "--compile-bytecode"]
        args.append("--link-mode=copy")  # never share files with uv's cache (see above)
        if as_of is not None:
            args += ["--exclude-newer", exclude_newer(as_of)]
        _uv(
            uv,
            [*args, "--", *reqs],
            what=f"installing {', '.join(reqs)}",
            log=log,
            cwd=work,
            timeout_s=INSTALL_TIMEOUT_S,
        )
        return {"python": python, "requested": reqs, "stamp": stamp}

    exe = venv_python(target)
    path = os.pathsep.join([str(exe.parent), os.environ.get("PATH", "")])

    def make_launch() -> Launch:
        env = launch_env(threads, drop=_SIDE_DROP, VIRTUAL_ENV=str(target), PATH=path)
        return Launch("python", exe, env, log.parent)

    _, launch, desc = build_and_describe(target, install, log=log, make_launch=make_launch)
    m = manifest(
        language="python",
        desc=desc,
        implementation=desc.get("implementation"),
        packages=packages(uv, target),
        requested=reqs,
        resolved_python=python,
        resolved_python_fallback=fallback,
        repos=index,
        as_of=as_of,
        managed=True,
        threads=threads,
        executable=exe,
        env_dir=target,
        key=key,
    )
    return environment("python", launch, m)


def _build_confined(
    uv: Path,
    reqs: list[str],
    *,
    python: str,
    fallback: bool,
    index: str,
    as_of: date | None,
    key: str,
    threads: int,
    log: Path,
    confine: Confinement,
) -> Environment:
    """The environment built in the side's own area, by uv running in the side's units.

    Only the Python itself is installed by the runner (``uv python install``: uv's own
    builds, no code of the side's). Nothing is cached across runs or renamed into a cache.
    """
    env = _uv_env(confine)
    try:
        code, out = run_logged(
            [uv, "python", "install", "--no-config", python],
            log=log, env=env, cwd=log.parent, timeout_s=VENV_TIMEOUT_S,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise InfraError(f"installing Python {python} timed out after {VENV_TIMEOUT_S} s") from None
    if code != 0:
        raise install_failure(f"installing Python {python} failed (uv exit {code})", out)
    target = confine.area / "envs" / f"py-{key[:KEY_CHARS]}"
    if target.exists():
        confine.sandbox.remove(target)
    side_uv = confine.sandbox.uv() or uv

    def in_unit(args: list[str], what: str, timeout_s: float) -> None:
        try:
            code, out = confine.run([side_uv, *args], log=log, timeout_s=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            raise InfraError(f"{what} timed out after {timeout_s} s") from None
        if code != 0:
            raise install_failure(f"{what} failed (uv exit {code})", out)

    in_unit(
        ["venv", "--no-config", str(target), "--python", python, "--relocatable", "--no-project"],
        f"creating a Python {python} environment",
        VENV_TIMEOUT_S,
    )
    args = ["pip", "install", "--no-config", "--python", str(target), "--compile-bytecode"]
    args.append("--link-mode=copy")
    if as_of is not None:
        args += ["--exclude-newer", exclude_newer(as_of)]
    in_unit([*args, "--", *reqs], f"installing {', '.join(reqs)}", INSTALL_TIMEOUT_S)
    exe = venv_python(target)
    path = os.pathsep.join([str(exe.parent), os.environ.get("PATH", "")])
    launch = Launch(
        "python",
        exe,
        launch_env(threads, drop=_SIDE_DROP, VIRTUAL_ENV=str(target), PATH=path),
        log.parent,
    )
    desc = describe_env(launch, confine=confine)
    m = manifest(
        language="python",
        desc=desc,
        implementation=desc.get("implementation"),
        packages=packages(side_uv, target, confine),
        requested=reqs,
        resolved_python=python,
        resolved_python_fallback=fallback,
        repos=index,
        as_of=as_of,
        managed=True,
        threads=threads,
        executable=exe,
        env_dir=target,
        key=key,
    )
    return environment("python", launch, m)


def _python_at(location: str) -> Path:
    p = Path(location)
    if p.is_file():
        return p
    for cand in (p / "Scripts" / "python.exe", p / "bin" / "python", p / "python.exe"):
        if cand.is_file():
            return cand
    raise InstallError(f"no Python interpreter at {location}")


def unmanaged(side: Side, *, threads: int, log: Path) -> Environment:
    """An existing interpreter, used as is: nothing is installed."""
    env_spec = side.environment or "current"
    exe = Path(sys.executable) if env_spec == "current" else _python_at(env_spec)
    launch = Launch("python", exe, launch_env(threads), log.parent)
    desc = describe_env(launch)
    try:
        pkgs = packages(find_uv(), exe)
    except (FileNotFoundError, InstallError, OSError, ValueError, subprocess.SubprocessError) as e:
        append_log(log, f"cannot list the packages of {exe}: {e}")
        pkgs = [{"name": "numpy", "version": desc.get("numpy_version"), "source": "unknown",
                 "sha": None}]  # fmt: skip
    m = manifest(
        language="python",
        desc=desc,
        implementation=desc.get("implementation"),
        packages=pkgs,
        requested=sorted({*side.packages, *side.inferred}),
        managed=False,
        threads=threads,
        executable=exe,
    )
    return environment("python", launch, m)
