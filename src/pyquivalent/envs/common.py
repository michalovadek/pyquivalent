"""Shared parts of the environment builders.

Types and errors, thread settings, failure classification, logged subprocesses, the
manifest hash and the cache publish step.

**The cache.** Each build runs in its own ``<key>.t<8 random hex>`` directory next to
its target (:func:`make_build_dir`), so concurrent builds, from threads or processes,
never share one.
When it has finished, a ``.pyq-complete`` marker (JSON build info) is written into it
and the directory is renamed to ``<key>``. A rename is atomic, and it fails if the
target already exists, so concurrent builds of the same environment can't corrupt it:
the losers discard their copies and use the winner's. Python venvs are created with
``uv venv --relocatable``, which keeps them working after the rename.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from .. import config
from ..errors import InfraError as InfraError  # re-exported: defined there for data.py
from ..safetail import safe_tail
from ..sandbox import Sandbox
from ..worker import (
    Launch,
    WorkerCrashed,
    WorkerTimeout,
    _close_job,
    _kill_tree_pid,
    _make_job,
    _terminate_job,
    describe,
)

THREAD_VARS = config.THREAD_VARS
VOLATILE_KEYS = ("managed", "cache_key", "executable", "env_dir")  # not part of env_hash
KEY_CHARS = 16  # hex digits of the cache key in directory names (Windows path limits)
COMPLETE = ".pyq-complete"
STALE_S = 24 * 3600  # leftover temp builds older than this are removed
TAIL_CHARS = 4000


@dataclass(frozen=True)
class Environment:
    language: Literal["r", "python"]
    launch: Launch  # with prefix ()
    managed: bool
    manifest: dict
    as_of: str | None  # ISO date or None


class InstallError(Exception):
    """User-caused: a package was not found or failed to build. ``log`` holds the output."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


def thread_env(threads: int) -> dict[str, str]:
    """Thread-count variables and ``PYTHONUTF8=1``.

    ``NUMBA_CACHE_DIR`` is left to the caller: a run sets one per side under its own
    ``raw/`` directory and removes it when execution ends (``pyquivalent.run``).
    """
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a whole number of at least 1, got {threads!r}")
    env = dict.fromkeys(THREAD_VARS, str(threads))
    env["PYTHONUTF8"] = "1"
    return env


def launch_env(
    threads: int | None, *, drop: Sequence[str] = (), **overrides: str
) -> dict[str, str]:
    """A full copy of ``os.environ`` with ``drop`` removed, the thread settings (unless
    ``threads`` is None) and ``overrides``."""
    env = dict(os.environ)
    for key in drop:
        env.pop(key, None)
    if threads is not None:
        env.update(thread_env(threads))
    env.update(overrides)
    return env


# ---------------------------------------------------------------- failure classification

_NETWORK = re.compile(
    "|".join(
        [
            r"connection (?:was |has been )?(?:refused|reset|aborted|closed)",
            r"actively refused",
            r"timed out",
            r"timeout was reached",
            r"timeout of \d+ seconds",
            r"could(?: not|n'?t) resolve host",
            r"name or service not known",
            r"temporary failure in name resolution",
            r"nodename nor servname",
            r"no such host is known",
            r"dns error",
            r"failed to lookup address",
            r"getaddrinfo (?:failed|enotfound|eai_again)",
            r"server name or address could not be resolved",
            r"network is unreachable",
            r"server error \(5\d\d",
            r"\b5\d\d (?:internal server error|bad gateway|service unavailable|gateway time-?out)",
            r"(?:http|status)(?: code| error)?:? 5\d\d\b",
            r"curl error",
            r"curl: \(\d+\)",
            r"failed to connect to",
            r"couldn'?t connect to server",
            r"ssl[ _]connect",
            r"recv failure",
            r"send failure",
            r"error sending request",
            r"client error \(connect\)",
            r"tcp connect error",
            r"cannot open url",
            r"unable to access index for repository",
            r"internetopenurl failed",
        ]
    ),
    re.IGNORECASE,
)
# Signs of a user-caused failure. They win over everything below: a missing repository or
# commit, a 4xx answer, an unsolvable request or a failed build is not an outage.
_USER_ERROR = re.compile(
    "|".join(
        [
            r"repository\b.*\bnot found",
            r"not our ref",
            r"couldn'?t find remote ref",
            r"http error 4\d\d",
            r"status.*\b4\d\d\b",
            r"client error \(4\d\d",
            r"returned error: 4\d\d",
            r"\b4\d\d (?:not found|forbidden|unauthorized|gone)\b",
            r"no solution found",
            r"failed to build",
            r"compilation terminated",
            r"error: compilation failed",
        ]
    ),
    re.IGNORECASE,
)
# A failed download or fetch, with no other explanation, is a network problem.
_DOWNLOAD = re.compile(r"failed to (?:fetch|download)", re.IGNORECASE)


def is_network_failure(log: str) -> bool:
    """True if an installer's output shows a network or service failure (and no sign of a
    user-caused one)."""
    if _USER_ERROR.search(log):
        return False
    return bool(_NETWORK.search(log) or _DOWNLOAD.search(log))


def tail(text: str, n: int = TAIL_CHARS) -> str:
    """The end of ``text`` for an error message, never starting inside a line or path
    (``safe_tail``): these messages reach records, where local paths are scrubbed."""
    return safe_tail(text, n)


def install_failure(message: str, log: str) -> InstallError | InfraError:
    """The exception for a failed install: InfraError for network failures, else InstallError."""
    full = f"{message}\n{tail(log)}".rstrip()
    return InfraError(full, log) if is_network_failure(log) else InstallError(full, log)


# ---------------------------------------------------------------- hashing and dates


def env_hash(manifest: Mapping[str, Any]) -> str:
    """``sha256:`` of the canonical manifest JSON, without paths, ``managed`` and the key."""
    stable = {k: v for k, v in manifest.items() if k not in VOLATILE_KEYS}
    blob = json.dumps(
        stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_key(*parts: Any) -> str:
    blob = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def today_utc() -> date:
    return datetime.now(UTC).date()


def manifest(
    *,
    language: str,
    desc: Mapping[str, Any],
    implementation: Any,
    packages: list[dict],
    requested: list[str],
    managed: bool,
    threads: int,
    executable: Path,
    resolved_python: str | None = None,
    repos: str | None = None,
    as_of: date | None = None,
    env_dir: Path | None = None,
    key: str | None = None,
    resolved_python_fallback: bool = False,
    resolved_r: str | None = None,
    resolved_r_fallback: bool = False,
) -> dict:
    return {
        "language": language,
        "language_version": desc.get("lang_version"),
        "implementation": implementation,
        "platform": desc.get("platform"),
        "blas": desc.get("blas"),
        "lapack": desc.get("lapack"),
        "locale": desc.get("locale"),
        "threadpool_info": desc.get("threadpool_info"),  # Python with threadpoolctl
        "packages": packages,
        "requested": requested,
        "resolved_python": resolved_python,
        "resolved_python_fallback": resolved_python_fallback,
        "resolved_r": resolved_r,  # the R version a side wanted (its r, or the as-of release)
        "resolved_r_fallback": resolved_r_fallback,  # wanted, but another R ran
        "repos": repos,
        "as_of": as_of.isoformat() if as_of else None,
        "managed": managed,
        "threads_env": dict.fromkeys(THREAD_VARS, str(threads)),
        "executable": str(executable),
        "env_dir": str(env_dir) if env_dir else None,
        "cache_key": f"sha256:{key}" if key else None,
    }


def environment(language: Literal["r", "python"], launch: Launch, m: dict) -> Environment:
    return Environment(language, launch, bool(m["managed"]), m, m["as_of"])


@dataclass(frozen=True)
class Confinement:
    """How a build runs a side's code when the sandbox isolates the sides: every program
    that installs into, starts or inspects the side's environment runs as a unit of
    ``side`` (``Sandbox.command``), never as the runner. An installing unit keeps the
    network and may write the side's ``envs``, ``uv-cache`` and ``home``; an inspecting
    unit has no network and may write ``home`` and ``uv-cache``."""

    sandbox: Sandbox
    side: str
    run_id: str

    @property
    def area(self) -> Path:
        area = self.sandbox.area(self.side)
        if area is None:
            raise ValueError(f"the {self.sandbox.name} sandbox has no side areas")
        return area

    def unit(self) -> str:
        return self.sandbox.unit_name(self.side, self.run_id)

    def run(
        self, cmd: Sequence[str | Path], *, log: Path, timeout_s: float, env: Mapping[str, str]
    ) -> tuple[int, str]:
        """:func:`run_logged` in an installing unit."""
        unit = self.unit()
        argv, penv, cwd = self.sandbox.command(
            self.side,
            [str(c) for c in cmd],
            env,
            unit=unit,
            cwd=self.area / "home",
            writable=[self.area / "envs", self.area / "uv-cache", self.area / "home"],
            network=True,
        )
        try:
            return run_logged(argv, log=log, timeout_s=timeout_s, env=penv, cwd=cwd)
        finally:
            self.sandbox.stop(unit)

    def query(
        self, cmd: Sequence[str | Path], *, env: Mapping[str, str], timeout_s: float
    ) -> subprocess.CompletedProcess[str]:
        """``subprocess.run`` with its output captured, in an inspecting unit."""
        unit = self.unit()
        argv, penv, cwd = self.sandbox.command(
            self.side,
            [str(c) for c in cmd],
            env,
            unit=unit,
            cwd=self.area / "home",
            writable=[self.area / "home", self.area / "uv-cache"],
            network=False,
        )
        try:
            return subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=penv,
                cwd=None if cwd is None else str(cwd),
                timeout=timeout_s,
                check=False,
            )
        finally:
            self.sandbox.stop(unit)


def describe_env(
    launch: Launch, timeout_s: float = 300, *, confine: Confinement | None = None
) -> dict:
    """Run the harness ``describe`` in the environment (in an inspecting unit of the side
    when ``confine`` is given); a crash is an InstallError."""
    if confine is None:
        with tempfile.TemporaryDirectory(prefix="pyq-describe-") as tmp:
            return _describe(launch, Path(tmp) / "describe.json", timeout_s, {})
    unit = confine.unit()
    out = confine.area / "home" / f"describe-{unit}.json"
    try:
        return _describe(
            launch, out, timeout_s, {"sandbox": confine.sandbox, "side": confine.side, "unit": unit}
        )
    finally:
        confine.sandbox.stop(unit)
        with contextlib.suppress(OSError):
            out.unlink()


def _describe(launch: Launch, out: Path, timeout_s: float, kw: dict[str, Any]) -> dict:
    try:
        return describe(launch, out, timeout_s=timeout_s, **kw)
    except WorkerTimeout as exc:
        raise InfraError(f"describing the environment timed out: {exc}") from exc
    except WorkerCrashed as exc:
        raise InstallError(
            f"the environment at {launch.executable} does not start:\n{exc}", exc.stderr_tail
        ) from exc
    except (OSError, ValueError) as exc:
        raise InstallError(
            f"cannot describe the environment at {launch.executable}: {exc}"
        ) from exc


# ---------------------------------------------------------------- logged subprocesses


def append_log(log: Path, text: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(text.rstrip("\n") + "\n")


def _kill_leftovers(proc: subprocess.Popen[bytes], job: Any) -> None:
    """Kill what a finished process left running (pak keeps a helper R session for a while,
    holding files in the library and script directories)."""
    if job is not None:
        _terminate_job(job)
        _close_job(job)
    elif sys.platform != "win32":
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)


def run_logged(
    cmd: Sequence[str | Path],
    *,
    log: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str]:
    """Run ``cmd``, appending its combined output to ``log``; return (exit code, output).

    On timeout the process tree is killed and ``subprocess.TimeoutExpired`` is raised.
    """
    args = [str(c) for c in cmd]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as fh:
        fh.write(f"\n$ {subprocess.list2cmdline(args)}\n".encode())
        fh.flush()
        start = fh.tell()
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=None if env is None else dict(env),
            cwd=None if cwd is None else str(cwd),
            start_new_session=sys.platform != "win32",  # so killpg reaches the whole tree
        )
        job = _make_job(proc)  # Windows: lets leftovers be killed after the parent exits
        try:
            code = proc.wait(timeout=timeout_s)
        except BaseException as exc:
            _kill_tree_pid(proc.pid)
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=30)
            if isinstance(exc, subprocess.TimeoutExpired):
                fh.write(f"[pyquivalent: killed after {timeout_s} s]\n".encode())
            raise
        finally:
            _kill_leftovers(proc, job)
    with log.open("rb") as fh:
        fh.seek(start)
        out = fh.read().decode("utf-8", "replace")
    return code, out


# ---------------------------------------------------------------- the cache


def read_marker(target: Path) -> dict | None:
    """The build info of a finished environment, or None if ``target`` isn't one."""
    try:
        info = json.loads((target / COMPLETE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def rmtree(path: Path) -> None:
    """Remove a directory tree as far as possible (read-only files included); never raise."""

    def retry(func: Callable[..., Any], p: str, _exc: BaseException) -> None:
        with contextlib.suppress(OSError):
            os.chmod(p, stat.S_IWRITE)
            func(p)

    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, onexc=retry)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def _rename(src: Path, dst: Path, attempts: int = 20) -> None:
    for i in range(attempts):
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            # Windows: a virus scanner or indexer can hold a fresh file for a moment.
            if i == attempts - 1 or dst.exists():
                raise
            time.sleep(0.25)


def _move_aside(target: Path) -> None:
    old = target.with_name(f"{target.name}.old-{os.getpid()}-{time.time_ns()}")
    try:
        _rename(target, old)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise OSError(f"cannot replace {target} (is it in use?): {exc}") from exc
    rmtree(old)


def publish(tmp: Path, target: Path, info: dict, *, replace: bool = False) -> dict:
    """Mark ``tmp`` finished and rename it to ``target``.

    Returns the build info of the environment now at ``target``: ``info``, or the
    existing one when another process published first (``tmp`` is then discarded).
    """
    try:
        (tmp / COMPLETE).write_text(json.dumps(info, sort_keys=True), encoding="utf-8")
        if replace or (target.exists() and not (target / COMPLETE).exists()):
            _move_aside(target)  # a refresh, or an unfinished leftover
        try:
            _rename(tmp, target)
            return info
        except OSError:
            existing = read_marker(target)
            if existing is None:
                raise
            return existing
    finally:
        rmtree(tmp)


def _clean_stale(target: Path) -> None:
    """Remove this target's leftovers: replaced copies, and builds older than STALE_S."""
    now = time.time()
    build = re.compile(rf"{re.escape(target.name)}\.t[0-9a-f]{{8}}")
    for p in target.parent.glob(f"{target.name}.*"):
        with contextlib.suppress(OSError):
            stale_build = build.fullmatch(p.name) and now - p.stat().st_mtime > STALE_S
            if p.name.startswith(f"{target.name}.old-") or stale_build:
                rmtree(p)


def make_build_dir(target: Path) -> Path:
    """Create a new, uniquely named, empty sibling of ``target`` for one build.

    It is made with ``os.mkdir``'s default mode, so it gets the parent's permissions
    (inherited ACL on Windows, umask on POSIX). ``tempfile.mkdtemp`` would make it
    owner-only (mode 0o700; on Windows since Python 3.13 a protected owner-only ACL), and
    the rename into the cache keeps that, which locks out a side running as another user
    (CI's launch prefix).
    """
    while True:  # the name is short: venv paths must stay under Windows' MAX_PATH
        path = target.with_name(f"{target.name}.t{uuid.uuid4().hex[:8]}")
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path


def build_cached(target: Path, build: Callable[[Path], dict], *, refresh: bool, log: Path) -> dict:
    """Return the build info of the finished environment at ``target``, building it first
    if it is missing or ``refresh``: ``build(tmp)`` fills the new, empty directory ``tmp``
    and returns the info."""
    if not refresh:
        info = read_marker(target)
        if info is not None:
            append_log(log, f"cache hit: {target}")
            return info
    target.parent.mkdir(parents=True, exist_ok=True)
    _clean_stale(target)
    tmp = make_build_dir(target)
    try:
        info = build(tmp)
    except BaseException:
        rmtree(tmp)
        raise
    published = publish(tmp, target, info, replace=refresh)
    if published is info:
        append_log(log, f"built: {target}")
    else:
        append_log(log, f"another process built {target} first; using it")
    return published


def build_and_describe(
    target: Path, build: Callable[[Path], dict], *, log: Path, make_launch: Callable[[], Launch]
) -> tuple[dict, Launch, dict]:
    """:func:`build_cached`, then ``describe`` the environment. A cached environment that
    no longer starts (say, its base Python was removed) is rebuilt once."""
    refresh = False
    for attempt in range(2):
        hit = not refresh and read_marker(target) is not None
        info = build_cached(target, build, refresh=refresh, log=log)
        launch = make_launch()
        try:
            return info, launch, describe_env(launch)
        except InstallError as exc:
            if not hit or attempt:
                raise
            append_log(log, f"the cached environment {target} does not start; rebuilding\n{exc}")
            refresh = True
    raise AssertionError("unreachable")
