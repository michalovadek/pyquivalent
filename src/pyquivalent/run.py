"""Run orchestration: ``pyquivalent run submission.toml``.

``run_submission`` runs any of three stages:

1. **install** starts a new run (a fresh ``raw/`` with the run's identity and the
   normalised submission) and builds both sides' environments into ``raw/envs.json``.
   An ``InstallError`` (the side's packages or its named interpreter) makes that side
   ``install_failed``, and the other side still runs. A missing tool (uv, Rscript) is a
   configuration problem of the machine, raised as ``InfraError``; ``InfraError`` (also
   an outage) is never recorded and propagates. Error messages and log tails are
   scrubbed of local paths (``raw.Scrubber``). Two sides that ask for the same
   environment share one build.
2. **execute** runs every size (``execute``).
3. **compare** builds the record from ``raw/`` alone (``comparison``).

Each stage reads only ``raw/`` (see ``raw`` for the layout), so the stages can run in
separate processes or on separate machines.

A run has trigger ``"local"`` (the registry stamps its own). Its idempotency key is
``sha256(content hash + trigger + UTC date + OS)``.

**Integrity** follows from the launch prefix (``derive_integrity``): with each side
running as its own OS user (``sudo_prefix``, for both sides, different users) it is
``isolated-users``, which cannot be claimed otherwise; without a prefix it is ``local``
(the default) or ``shared-user``. An execute stage run separately must be given the
prefixes the install stage recorded the integrity for.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, record
from .comparison import compare_stage
from .config import Limits, SpeedSettings, cache_dir
from .envs import InfraError, InstallError, asof, build_environment, common
from .execute import execute_stage
from .machine import os_name
from .raw import (
    SIDES,
    Scrubber,
    launch_json,
    load_submission,
    read_json,
    side_of,
    tail_of,
    write_json,
)
from .submission import Submission

STAGES = ("install", "execute", "compare")
INTEGRITY = "local"  # record.INTEGRITY_LEVELS lists the others
ISOLATED = "isolated-users"
_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")  # a portable POSIX user name


class StageError(ValueError):
    """A stage cannot go on in this output directory (its ``raw/`` holds no run, another
    submission's run, or one installed for another integrity): a usage error."""


def sudo_prefix(user: str) -> tuple[str, ...]:
    """The launch prefix that runs a side as ``user``: ``sudo -n -u <user> --`` (``-n``:
    fail rather than ask for a password). The worker passes the side's environment
    through it explicitly (``worker.SIDE_ENV_VARS``)."""
    if not _USER.fullmatch(user):
        raise ValueError(f"not a user name: {user!r}")
    return ("sudo", "-n", "-u", user, "--")


def derive_integrity(
    requested: str | None, launch_prefix: Mapping[str, tuple[str, ...]] | None
) -> str:
    """The record's integrity level from the launch prefixes (see the module docstring);
    ValueError for a level the prefixes do not support."""
    if requested is not None and requested not in record.INTEGRITY_LEVELS:
        levels = ", ".join(record.INTEGRITY_LEVELS)
        raise ValueError(f"unknown integrity level {requested!r}; choose from {levels}")
    prefixes = {s: tuple(p) for s, p in (launch_prefix or {}).items() if p}
    if not prefixes:
        if requested == ISOLATED:
            raise ValueError(
                f"integrity {ISOLATED!r} needs each side to run as its own OS user "
                "(a launch prefix for each side: --side-user-a and --side-user-b)"
            )
        return requested or INTEGRITY
    if set(prefixes) != set(SIDES):
        raise ValueError("a launch prefix (side user) is needed for both sides, or neither")
    if prefixes["a"] == prefixes["b"]:
        raise ValueError("the two sides must run as different users")
    if requested not in (None, ISOLATED):
        raise ValueError(
            f"sides running as their own users make the integrity {ISOLATED!r}, not {requested!r}"
        )
    return ISOLATED


def _start_run(sub: Submission, out_dir: Path, integrity: str) -> None:
    """A fresh raw/ with the run's identity and the normalised submission."""
    raw = out_dir / "raw"
    if raw.exists():
        if not (raw / "run.json").is_file() and any(raw.iterdir()):
            raise FileExistsError(f"{raw} exists and was not written by pyquivalent")
        common.rmtree(raw)
    raw.mkdir(parents=True)
    (out_dir / "record.json").unlink(missing_ok=True)
    started = datetime.now(UTC)
    content_hash = sub.content_hash()
    blob = f"{content_hash}local{started.date().isoformat()}{os_name()}"
    run = {
        "id": f"{started:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}",
        "started": started.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "trigger": "local",
        "integrity": integrity,
        "idempotency_key": "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        "pyquivalent_version": __version__,
    }
    write_json(raw / "run.json", run)
    write_json(raw / "submission.json", sub.to_json())


def _install(out_dir: Path) -> None:
    """Build both environments; ``threads = None`` (all cores) becomes the core count."""
    raw = out_dir / "raw"
    sub = load_submission(raw)
    scrub = Scrubber.for_run(out_dir)
    envs: dict[str, dict] = {}
    built: dict[tuple, tuple[str, Any]] = {}  # an environment spec -> (side, Environment)
    for name in SIDES:
        side = side_of(sub, name)
        log = raw / f"install-{name}.log"
        threads = side.threads or os.cpu_count() or 1
        spec = (side.language, side.packages, side.inferred, side.python, side.r,
                side.environment, side.frame, threads)  # fmt: skip
        entry: dict[str, Any] = {
            "status": "ok",
            "error": None,
            "log_tail": None,
            "log": None,
            "threads": threads,
        }
        try:
            if spec in built:
                first, env = built[spec]
                log.write_text(f"the same environment as side {first}\n", encoding="utf-8")
            else:
                as_of = asof.side_as_of(side) if side.environment is None else None
                env = build_environment(
                    side, cache=cache_dir(), as_of=as_of, threads=threads, log=log
                )
                built[spec] = (name, env)
        except InstallError as exc:
            entry.update(
                status="install_failed",
                error=scrub.tail(str(exc)),
                log_tail=scrub.tail(exc.log) if exc.log else tail_of(log, scrub),
            )
        except FileNotFoundError as exc:  # uv or Rscript is not on this machine
            raise InfraError(
                f"side {name} ({side.language}) cannot be set up on this machine: {exc}"
            ) from exc
        else:
            entry.update(
                manifest=env.manifest,
                as_of=env.as_of,
                managed=env.managed,
                launch=launch_json(env.launch),
            )
        if log.is_file():
            entry["log"] = log.relative_to(out_dir).as_posix()
        envs[name] = entry
    write_json(raw / "envs.json", envs)


def run_submission(
    sub: Submission,
    out_dir: Path,
    *,
    limits: Limits = Limits(),  # noqa: B008 - frozen dataclass
    speed: SpeedSettings = SpeedSettings(),  # noqa: B008 - frozen dataclass
    integrity: str | None = None,
    stages: tuple[str, ...] = STAGES,
    launch_prefix: Mapping[str, tuple[str, ...]] | None = None,
) -> Path:
    """Run the given stages of ``sub`` into ``out_dir``.

    ``install`` starts a new run: it replaces ``out_dir/raw`` and builds both
    environments. ``execute`` measures every size. ``compare`` reads ``raw/`` only and
    writes ``out_dir/record.json``. Returns the record's path when ``compare`` ran,
    otherwise ``out_dir/raw``. Raises ``InfraError`` on a network or service outage.
    ``launch_prefix`` maps a side to a command prefix for its processes (CI:
    ``sudo_prefix``); ``integrity`` is the record's integrity level, derived from the
    prefixes when None (``derive_integrity``). A stage that cannot go on in ``out_dir``
    raises ``StageError``.
    """
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; choose from {', '.join(STAGES)}")
    level = derive_integrity(integrity, launch_prefix)
    out_dir = Path(out_dir).resolve()
    raw = out_dir / "raw"
    if "install" in stages:
        _start_run(sub, out_dir, level)
        _install(out_dir)
    else:
        if not (raw / "run.json").is_file():
            raise StageError(f"{raw} holds no run; run the install stage first")
        try:
            installed = load_submission(raw)
            recorded = read_json(raw / "run.json").get("integrity")
        except (OSError, ValueError, AttributeError) as exc:  # SubmissionError too
            raise StageError(
                f"{raw} cannot be read ({type(exc).__name__}); run the install stage again"
            ) from None
        if installed.content_hash() != sub.content_hash():
            raise StageError(
                f"{raw} belongs to a different submission: give every stage the same file "
                "and --sizes"
            )
        if "execute" in stages and (recorded == ISOLATED) != (level == ISOLATED):
            raise StageError(
                f"{raw} was installed for integrity {recorded!r}, but this execute stage "
                f"gives {level!r}: give every stage the same side users"
            )
    if "execute" in stages:
        execute_stage(out_dir, limits=limits, speed=speed, launch_prefix=launch_prefix)
    if "compare" in stages:
        return compare_stage(out_dir)
    return raw
