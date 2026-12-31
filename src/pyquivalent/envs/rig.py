"""R versions through rig (https://github.com/r-lib/rig), the R installation manager.

A managed R side wants a version when it names one (``r = "4.4"``) or, where pyquivalent
may install R versions (``PYQ_RIG_ADD=1``, as on CI), when it is pinned: then it wants the
R release current at its as-of date. The default R runs if it is the wanted version, else
the R of that version that rig has installed; with ``PYQ_RIG_ADD=1`` a missing version is
installed with ``rig add`` first. On macOS rig keeps one R per minor version, so there it is
installed only if that replaces no other.
If neither has it, the default R runs, and the side's manifest records that the wanted
version did not.

``rig add`` leaves the default R, pak and the repository settings alone (the engine
bootstraps its own pak and names its repositories). It does append a block to R's system
profile that puts ``R_LIBS_USER`` on ``.libPaths()``; a side's isolation is unchanged by
it, since the side's ``R_LIBS_USER`` is its own library.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..submission import VERSION, Side
from . import asof
from .common import InfraError, append_log, is_network_failure, run_logged, tail

RIG_URL = "https://github.com/r-lib/rig"
ADD_TIMEOUT_S = 1800  # an R installer, and on Windows Rtools
LIST_TIMEOUT_S = 60
_PRERELEASES = ("devel", "next")
_ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}
# What `apt-get update` says about a source it can't reach (rig shows its tools' output
# after "> "): "W:" warnings, and "Err:"/"Ign:" lines with their indented details. It
# carries on, so these say nothing about why `rig add` failed.
_APT_NOISE = re.compile(
    r"^(?:> ?)?(?:W: |(?:Err|Ign):\d+ ).*\n?(?:^(?:> ?)?[ \t]+.*\n?)*", re.MULTILINE
)


class RigError(RuntimeError):
    """rig failed or printed something we cannot read; ``output`` is what it printed."""

    def __init__(self, message: str, output: str = "", *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.output = output
        self.timed_out = timed_out


@dataclass(frozen=True)
class Installed:
    version: str  # "4.4.2"
    rscript: Path


def matches(wanted: str, version: str) -> bool:
    """``"4.4"`` matches every 4.4.x; ``"4.4.1"`` matches only itself."""
    want = asof._vkey(wanted)
    return asof._vkey(version)[: len(want)] == want


def pick(wanted: str, installed: Sequence[Installed]) -> Installed | None:
    """The newest installed version that matches ``wanted``."""
    hits = [i for i in installed if matches(wanted, i.version)]
    return max(hits, key=lambda i: asof._vkey(i.version), default=None)


def wanted_version(side: Side, as_of: date | None) -> str | None:
    """The R version a managed side wants: its own ``r``; else, where R versions may be
    installed, the R release current at its as-of date; else none (the default R runs)."""
    if side.r is not None:
        return side.r
    if as_of is not None and os.environ.get("PYQ_RIG_ADD") == "1":
        return asof.r_release_on(as_of)
    return None


def native_arch() -> str | None:
    """The machine's architecture (``x86_64`` or ``arm64``), seeing through Rosetta: an
    x86_64 Python on an arm64 Mac reports x86_64, but arm64 builds of R run there natively."""
    arch = _ARCHES.get(platform.machine().lower())
    if sys.platform == "darwin" and arch == "x86_64":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "sysctl.proc_translated"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return arch
        if proc.stdout.strip() == "1":
            return "arm64"
    return arch


def find_rig() -> Path | None:
    found = shutil.which("rig")
    return Path(found) if found else None


def _rig(rig: Path, *args: str, log: Path | None = None) -> str:
    """Run rig and return what it printed on stdout (rig writes progress and warnings to
    stderr); raise :class:`RigError` if it fails. With ``log``, all output is appended there
    (and returned: nothing parses it)."""
    what = " ".join(("rig", *args))
    try:
        if log is not None:
            code, out = run_logged([rig, *args], log=log, timeout_s=ADD_TIMEOUT_S)
            stdout = out
        else:
            proc = subprocess.run(
                [str(rig), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=LIST_TIMEOUT_S,
                check=False,
            )
            code, stdout, out = proc.returncode, proc.stdout, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        raise RigError(f"`{what}` timed out", timed_out=True) from None
    except OSError as exc:
        raise RigError(f"`{what}` could not start: {exc}") from exc
    if code != 0:
        raise RigError(f"`{what}` failed (exit {code}): {tail(out)}", out)
    return stdout


def parse_list(text: str) -> list[Installed]:
    """The released R versions in ``rig list --json`` output, each with the Rscript next to
    its R binary. Pre-releases (devel, next), broken installs and builds for another
    architecture (rig names them ``4.4-x86_64`` on an arm64 Mac, say) are left out."""
    native = native_arch()
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise RigError("`rig list --json` printed something that is not JSON") from exc
    out = []
    for entry in data if isinstance(data, list) else []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or name in _PRERELEASES:
            continue
        suffix = name.rsplit("-", 1)[1] if "-" in name else None
        if suffix in _ARCHES and native is not None and _ARCHES[suffix] != native:
            continue
        version, binary = entry.get("version"), entry.get("binary")
        if not (isinstance(version, str) and VERSION.fullmatch(version)):
            continue
        if not isinstance(binary, str):
            continue
        r = Path(binary)
        out.append(Installed(version, r.with_name("Rscript" + r.suffix)))
    return out


def installed(rig: Path) -> list[Installed]:
    """The R versions rig has installed, and whose Rscript is there."""
    return [i for i in parse_list(_rig(rig, "list", "--json")) if i.rscript.is_file()]


def add(rig: Path, version: str, *, log: Path) -> None:
    """Install R ``version`` with rig (on Windows, with the Rtools it needs). A download
    that fails or times out is an :class:`InfraError` (CI retries the run); any other
    failure is a :class:`RigError`. rig asks for administrator rights itself (sudo), so
    on Linux and macOS this needs sudo without a password."""
    try:
        _rig(rig, "add", version, "--no-default", "--without-pak", "--without-repos", log=log)
    except RigError as exc:
        if exc.timed_out or is_network_failure(_APT_NOISE.sub("", exc.output)):
            raise InfraError(f"rig could not download R {version}: {exc}") from exc
        raise
    if sys.platform == "win32":  # packages from GitHub may need compiling; R runs without
        try:
            _rig(rig, "add", "rtools", log=log)
        except RigError as exc:
            append_log(log, f"{exc}\nWithout Rtools, packages that need compiling can't install.")


def locate(wanted: str, *, log: Path) -> tuple[Path | None, str | None]:
    """Rscript for ``wanted`` and None, or None and why it is not available."""
    adding = os.environ.get("PYQ_RIG_ADD") == "1"
    exe = find_rig()
    if exe is None:
        if adding:
            raise InfraError(f"PYQ_RIG_ADD=1, but rig is not on PATH (see {RIG_URL})")
        return None, f"rig is not installed, so only the default R can run (see {RIG_URL})"
    try:
        hit = pick(wanted, installed(exe))
        if hit is None and adding:
            minor = ".".join(wanted.split(".")[:2])
            other = pick(minor, installed(exe)) if sys.platform == "darwin" else None
            if other is not None:
                return None, (
                    f"R {wanted} is not installed, and rig keeps one R per minor version on "
                    f"macOS, so adding it would replace R {other.version}; install it "
                    f"yourself with `rig add {wanted}`"
                )
            add(exe, wanted, log=log)
            hit = pick(wanted, installed(exe))
    except RigError as exc:
        return None, f"rig could not provide R {wanted}: {exc}"
    if hit is None:
        offer = ", or set PYQ_RIG_ADD=1 to let pyquivalent"
        return None, f"R {wanted} is not installed; install it with `rig add {wanted}`{offer}"
    return hit.rscript, None
