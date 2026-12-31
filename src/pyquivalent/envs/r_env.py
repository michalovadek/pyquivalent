"""R side environments: locating R, isolated pak-built libraries, and unmanaged R.

A managed side gets its own library under ``cache/envs/r-<key>``, installed by pak
running from a separate tools library (``cache/r-tools/<R x.y>``, bootstrapped from
pak's own repository). Packages come from Posit Package Manager: ``PPM@latest``, or a
dated snapshot for an as-of date, resolved by ``pak::repo_resolve``.

The side runs with a full copy of the environment, minus ``R_LIBS`` and ``RHOME``, plus:

- ``R_LIBS_USER`` = the side library;
- ``R_LIBS_SITE`` = R's own system library. R ignores an empty value (it falls back
  to the default site library) and puts every existing directory it names on
  ``.libPaths()``, so this is the one existing path that adds nothing: ``.libPaths()``
  is exactly ``c(side library, .Library)``;
- ``R_PROFILE_USER`` and ``R_ENVIRON_USER`` = empty files, so no user profile runs;
- ``RHOME`` only where an Rscript would otherwise start another R (:func:`rhome_for`).

Which R runs (:func:`_choose_r`): the default R (``find_rscript``), unless the side wants
another version (``r``, or the as-of release on CI; :mod:`.rig`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from ..frame import r_literal
from ..publish import published_source
from ..submission import SHA, Side
from ..worker import Launch
from . import rig
from .common import (
    KEY_CHARS,
    Confinement,
    Environment,
    InfraError,
    InstallError,
    build_and_describe,
    build_cached,
    cache_key,
    describe_env,
    install_failure,
    launch_env,
    manifest,
    rmtree,
    run_logged,
    tail,
    today_utc,
)

_WINDOWS_R_ROOT = Path(r"C:\Program Files\R")
_MACOS_RSCRIPT = Path("/Library/Frameworks/R.framework/Resources/bin/Rscript")
_FRAMEWORK_VERSION = re.compile(r"/R\.framework/Versions/([^/]+)/Resources/bin/Rscript$")
# PPM's dated snapshots trail CRAN by a day or two (jsonlite 1.8.8, published on CRAN on
# 2023-12-04, is first in the 2023-12-06 snapshot), so the snapshot for D is D + 3 days.
PPM_LAG = timedelta(days=3)
BOOT_TIMEOUT_S = 1200
INSTALL_TIMEOUT_S = 3600
PROBE_TIMEOUT_S = 120


def _version_key(path: Path) -> tuple[int, ...]:
    # path is <root>/R-x.y.z/bin/Rscript.exe
    m = re.search(r"R-(\d+(?:\.\d+)*)", path.parent.parent.name)
    return tuple(int(p) for p in m.group(1).split(".")) if m else ()


def find_rscript() -> Path:
    """Find Rscript: PYQ_RSCRIPT, PATH, then standard install locations."""
    override = os.environ.get("PYQ_RSCRIPT")
    if override:
        if not Path(override).is_file():
            raise FileNotFoundError(
                f"PYQ_RSCRIPT is set to {override}, which does not exist. Point it at the "
                "Rscript executable (for example C:\\Program Files\\R\\R-4.4.3\\bin\\"
                "Rscript.exe), or unset it to search PATH and the standard locations."
            )
        return Path(override)
    found = shutil.which("Rscript")
    if found:
        return Path(found)
    if sys.platform == "win32":
        candidates = list(_WINDOWS_R_ROOT.glob("R-*/bin/Rscript.exe"))
        if candidates:
            return max(candidates, key=_version_key)
    elif sys.platform == "darwin" and _MACOS_RSCRIPT.exists():
        return _MACOS_RSCRIPT
    raise FileNotFoundError(
        "Rscript not found. Install R from https://cran.r-project.org/, put Rscript on "
        "PATH, or set the PYQ_RSCRIPT environment variable to its full path."
    )


def rhome_for(rscript: Path) -> str | None:
    """The ``RHOME`` an Rscript needs to start its own R, or None if it starts it anyway.

    On Unix, Rscript runs ``<RHOME>/bin/R``, with ``RHOME`` defaulting to the R home
    compiled into it. For CRAN's macOS framework build that is
    ``R.framework/Resources``, i.e. ``Versions/Current``: the Rscript of any other
    installed version (``Versions/4.5-arm64/...``, as rig installs them) would start the
    current R instead. Linux builds (``/opt/R/<v>``) and Windows find their own R.
    """
    if sys.platform != "darwin":
        return None
    m = _FRAMEWORK_VERSION.search(rscript.as_posix())
    if m is None or m.group(1) == "Current":
        return None
    return str(rscript.parent.parent)


# ---------------------------------------------------------------- repositories


def ppm_snapshot(as_of: date | None, today: date) -> str:
    """The PPM snapshot for an as-of date: ``latest``, or ``YYYY-MM-DD``."""
    if as_of is None:
        return "latest"
    d = as_of + PPM_LAG
    return "latest" if d >= today else d.isoformat()


def _linux_codename() -> str | None:
    try:
        text = Path("/etc/os-release").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^VERSION_CODENAME=\"?([A-Za-z0-9._-]+)\"?\s*$", text, re.MULTILINE)
    return m.group(1) if m else None


def p3m_url(snapshot: str) -> str:
    """The fallback repository URL when pak can't resolve ``PPM@<snapshot>``."""
    codename = _linux_codename() if sys.platform.startswith("linux") else None
    if codename:
        return f"https://p3m.dev/cran/__linux__/{codename}/{snapshot}"
    return f"https://p3m.dev/cran/{snapshot}"


# ---------------------------------------------------------------- isolation


class RTimeout(InfraError):
    """R did not finish in time: a busy machine, not a broken R (retried, not a fallback)."""


@dataclass(frozen=True)
class _R:
    rscript: Path
    version: str  # "4.4"
    full: str  # "4.4.3"
    arch: str  # R.version$arch, e.g. "x86_64"
    platform: str  # R.version$platform, e.g. "x86_64-w64-mingw32"
    library: str  # R's system library, .Library
    profile: Path  # empty R_PROFILE_USER
    environ: Path  # empty R_ENVIRON_USER
    rhome: str | None = None  # RHOME for the Rscript (rhome_for), or None


_PROBE = (
    'v <- R.version\ncat("@@PYQ-PROBE@@", paste(v$major, strsplit(v$minor, ".", fixed = TRUE)'
    '[[1L]][1L], sep = "."), v$arch, v$platform, normalizePath(.Library, "/"), '
    'paste(v$major, v$minor, sep = "."), "\\n", sep = "\\t")\n'
)


def _empty_file(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size:
        path.write_text("", encoding="utf-8")
    return path


def _run_r(
    r: Path, script: str, *, env: dict[str, str], log: Path, timeout_s: float, what: str
) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="pyq-r-", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "script.R"
        path.write_text(script, encoding="utf-8")
        try:
            return run_logged([r, path], log=log, env=env, cwd=Path(tmp), timeout_s=timeout_s)
        except subprocess.TimeoutExpired:
            raise RTimeout(f"{what} timed out after {timeout_s} s") from None


def _isolated_env(r: _R, lib: Path, threads: int | None = None) -> dict[str, str]:
    overrides = {
        "R_LIBS_USER": str(lib),
        "R_LIBS_SITE": r.library,
        "R_PROFILE_USER": str(r.profile),
        "R_ENVIRON_USER": str(r.environ),
    }
    if r.rhome is not None:
        overrides["RHOME"] = r.rhome
    return launch_env(threads, drop=("R_LIBS", "RHOME"), **overrides)


def _probe(rscript: Path, cache: Path, log: Path) -> _R:
    iso = cache / "r-isolation"
    iso.mkdir(parents=True, exist_ok=True)
    profile, environ = _empty_file(iso / "Rprofile"), _empty_file(iso / "Renviron")
    rhome = rhome_for(rscript)
    env = launch_env(
        None, drop=("R_LIBS", "RHOME"), R_PROFILE_USER=str(profile), R_ENVIRON_USER=str(environ),
        **({"RHOME": rhome} if rhome is not None else {}),
    )  # fmt: skip
    code, out = _run_r(
        rscript, _PROBE, env=env, log=log, timeout_s=PROBE_TIMEOUT_S, what="starting R"
    )
    for line in out.splitlines():
        if line.startswith("@@PYQ-PROBE@@\t"):
            parts = line.split("\t")
            if len(parts) >= 6 and code == 0:
                minor, arch, platform, library, full = parts[1:6]
                return _R(rscript, minor, full, arch, platform, library, profile, environ, rhome)
    raise InfraError(f"Rscript at {rscript} does not run (exit {code})\n{tail(out)}".rstrip())


# ---------------------------------------------------------------- pak

_PAK_BOOT = """\
tools <- @TOOLS@
dir.create(tools, recursive = TRUE, showWarnings = FALSE)
options(timeout = max(600, getOption("timeout")))
repo <- sprintf("https://r-lib.github.io/p/pak/stable/%s/%s/%s",
                .Platform$pkgType, R.Version()$os, R.Version()$arch)
utils::install.packages("pak", lib = tools, repos = repo)
ok <- tryCatch({ loadNamespace("pak", lib.loc = tools); TRUE }, error = function(e) FALSE)
if (!ok) {
  message("pak could not be installed into ", tools)
  quit(save = "no", status = 1L)
}
"""

# pak 0.11 does not understand "PPM@..." in options(repos) (it takes "latest" for a host
# name), but pak::repo_resolve() does, and picks the binary URL for this platform.
_PAK_INSTALL = """\
tools <- @TOOLS@
lib <- @LIB@
refs <- @REFS@
spec <- @SPEC@
fallback <- @FALLBACK@
.libPaths(tools)
repo <- tryCatch(unname(pak::repo_resolve(spec))[1L], error = function(e) {
  message("pak::repo_resolve(\\"", spec, "\\") failed: ", conditionMessage(e))
  fallback
})
if (!is.character(repo) || is.na(repo) || !nzchar(repo)) repo <- fallback
cat("@@PYQ-REPO@@ ", repo, "\\n", sep = "")
options(repos = c(CRAN = repo))
pak::pkg_install(refs, lib = lib, ask = FALSE, upgrade = TRUE)
"""

# The same, in a unit of the side: the unit creates its library, and removes pak's lock
# files itself (the runner cannot delete in a directory the side owns).
_PAK_CONFINED = (
    "dir.create(@LIB@, recursive = TRUE, showWarnings = FALSE)\n"
    + _PAK_INSTALL
    + 'unlink(file.path(lib, "_cache"), recursive = TRUE)\n'
)


def _fill(template: str, **values: object) -> str:
    """Replace ``@NAME@`` placeholders with R literals, in one pass (so a value that
    contains a placeholder is never substituted again)."""

    def literal(m: re.Match[str]) -> str:
        name = m.group(1).lower()
        return r_literal(values[name]) if name in values else m.group(0)

    return re.sub(r"@([A-Z]+)@", literal, template)


def _ensure_pak(r: _R, cache: Path, log: Path) -> Path:
    target = cache / "r-tools" / r.version

    def boot(tmp: Path) -> dict:
        code, out = _run_r(
            r.rscript,
            _fill(_PAK_BOOT, tools=str(tmp)),
            env=_isolated_env(r, tmp),
            log=log,
            timeout_s=BOOT_TIMEOUT_S,
            what="installing pak",
        )
        if code != 0:
            raise install_failure(f"could not install pak into {target}", out)
        return {"tool": "pak", "r": r.version}

    build_cached(target, boot, refresh=False, log=log)
    return target


# ---------------------------------------------------------------- environments


def _pak_failure(refs: Sequence[str], log: str) -> InstallError | InfraError:
    """The exception for a failed pak run. It names the package that did not build or could
    not be had, which is often a dependency of those asked for."""
    why = ""
    if broken := re.search(r"Failed to build ([A-Za-z][\w.]*) (\d[\w.-]*)", log):
        why = f": {broken.group(1)} {broken.group(2)} did not build"
    elif unmet := re.search(r"^\* (\S+: (?!Can't install dependency).+)", log, re.MULTILINE):
        why = f": {unmet.group(1).strip()}"
    return install_failure(f"pak could not install {', '.join(refs)}{why}", log)


def _packages(desc: dict) -> list[dict]:
    """The packages ``describe`` found on every library of ``.libPaths()``, each with the
    index of its library (1 is searched first). A managed side sees its own library and
    R's (base and recommended packages); an unmanaged side sees whatever its R has. A
    ``RemoteUrl`` that is a local path (``RemoteType`` local) is ``"local"`` with its
    basename. A GitHub install has no ``RemoteUrl``: it is ``github::<owner>/<repo>``."""

    def text(v: object) -> str | None:
        return v if isinstance(v, str) and v and v != "NA" else None

    out = []
    for p in desc.get("packages") or []:
        library = p.get("library") if isinstance(p.get("library"), int) else 1
        sha = text(p.get("remote_sha"))
        url = text(p.get("remote_url"))
        source = url or text(p.get("repository")) or "unknown"
        if text(p.get("remote_type")) == "local" and url:
            source = "file:" + url if not url.lower().startswith("file:") else url
        owner, repo = text(p.get("remote_username")), text(p.get("remote_repo"))
        if text(p.get("remote_type")) == "github" and owner and repo:
            source = f"github::{owner}/{repo}"
        shown, base = published_source(source)
        entry = {
            "name": text(p.get("name")),
            "version": text(p.get("version")),
            "source": shown,
            "sha": sha if sha and SHA.fullmatch(sha) else None,
            "library": library,
        }
        if base is not None:
            entry["basename"] = base
        out.append(entry)
    return sorted(out, key=lambda p: (str(p["name"]), p["library"]))


def _choose_r(
    side: Side, as_of: date | None, cache: Path, log: Path
) -> tuple[_R, str | None, bool]:
    """The R a managed side runs: its probe, the version it wanted (or None), and whether
    that version could not be had. The default R runs when no version is wanted or it is
    the wanted one; otherwise rig's R for that version, if rig has it and it runs as that
    version; otherwise the default R, with a warning."""
    wanted = rig.wanted_version(side, as_of)
    default: _R | None = None
    missing = ""
    try:
        default = _probe(find_rscript(), cache, log)
    except (FileNotFoundError, InfraError) as exc:
        if wanted is None or isinstance(exc, RTimeout):
            raise
        missing = str(exc)  # no default R, or it doesn't run: rig's R may still do
    if default is not None and (wanted is None or rig.matches(wanted, default.full)):
        return default, wanted, False
    assert wanted is not None
    rscript, why = rig.locate(wanted, log=log)
    if rscript is not None:
        try:
            r = _probe(rscript, cache, log)
        except RTimeout:
            raise
        except InfraError as exc:
            why = f"rig's R {wanted} does not run ({exc})"
        else:
            if rig.matches(wanted, r.full):
                return r, wanted, False
            why = f"rig's R {wanted} at {rscript} reports R {r.full}"
    if default is None:
        raise FileNotFoundError(f"{missing}\nR {wanted} can't be had either: {why}")
    warnings.warn(
        f"R {wanted} was wanted, but R {default.full} runs: {why}", RuntimeWarning, stacklevel=3
    )
    return default, wanted, True


def build(
    side: Side,
    *,
    cache: Path,
    as_of: date | None,
    threads: int,
    log: Path,
    confine: Confinement | None = None,
) -> Environment:
    r, wanted, fallback = _choose_r(side, as_of, cache, log)
    refs = sorted({ref.strip() for ref in (*side.packages, *side.inferred)})
    # The stamp is the as-of date D (or today). While D + PPM_LAG is not yet in the past,
    # ppm_snapshot() builds from "latest"; that environment then stays cached under D.
    stamp = (as_of or today_utc()).isoformat()
    key = cache_key("r", r.version, r.arch, r.platform, refs, stamp)
    if confine is not None:
        return _build_confined(
            r, refs, wanted=wanted, fallback=fallback, as_of=as_of, key=key, cache=cache,
            threads=threads, log=log, confine=confine,
        )  # fmt: skip
    target = cache / "envs" / f"r-{key[:KEY_CHARS]}"

    def install(tmp: Path) -> dict:
        if not refs:
            return {"repos": None}
        tools = _ensure_pak(r, cache, log)
        snapshot = ppm_snapshot(as_of, today_utc())
        script = _fill(
            _PAK_INSTALL,
            tools=str(tools),
            lib=str(tmp),
            refs=refs,
            spec=f"PPM@{snapshot}",
            fallback=p3m_url(snapshot),
        )
        code, out = _run_r(
            r.rscript,
            script,
            env=_isolated_env(r, tmp),
            log=log,
            timeout_s=INSTALL_TIMEOUT_S,
            what=f"installing {', '.join(refs)}",
        )
        if code != 0:
            raise _pak_failure(refs, out)
        m = re.search(r"^@@PYQ-REPO@@ (\S+)", out, re.MULTILINE)
        rmtree(tmp / "_cache")  # pak's lock files
        return {"repos": m.group(1) if m else None}

    def make_launch() -> Launch:
        return Launch("r", r.rscript, _isolated_env(r, target, threads))

    info, launch, desc = build_and_describe(target, install, log=log, make_launch=make_launch)
    m = manifest(
        language="r",
        desc=desc,
        implementation="R",
        packages=_packages(desc),
        requested=refs,
        resolved_r=wanted,
        resolved_r_fallback=fallback,
        repos=info.get("repos"),
        as_of=as_of,
    )
    return Environment(launch, manifest=m, as_of=m["as_of"])


def _build_confined(
    r: _R,
    refs: list[str],
    *,
    wanted: str | None,
    fallback: bool,
    as_of: date | None,
    key: str,
    cache: Path,
    threads: int,
    log: Path,
    confine: Confinement,
) -> Environment:
    """The library built in the side's own area by pak, running in a unit of the side.

    R (and rig's R versions) and pak are the runner's: trusted tools, run before any code of
    the side's. The install script reaches the unit through the sandbox's handoff
    directory, because a unit has a ``/tmp`` of its own. Nothing is cached across runs.
    """
    lib = confine.area / "envs" / f"r-{key[:KEY_CHARS]}"
    confine.sandbox.remove(lib)
    repos = None
    if refs:
        tools = _ensure_pak(r, cache, log)
        snapshot = ppm_snapshot(as_of, today_utc())
        script = _fill(
            _PAK_CONFINED,
            tools=str(tools),
            lib=str(lib),
            refs=refs,
            spec=f"PPM@{snapshot}",
            fallback=p3m_url(snapshot),
        )
        handoff = confine.sandbox.handoff()
        if handoff is None:
            raise ValueError(f"the {confine.sandbox.name} sandbox has no handoff directory")
        path = handoff / f"install-{uuid.uuid4().hex}.R"
        path.write_text(script, encoding="utf-8")
        try:
            code, out = confine.run(
                [r.rscript, path], log=log, timeout_s=INSTALL_TIMEOUT_S, env=_isolated_env(r, lib)
            )
        except subprocess.TimeoutExpired:
            raise RTimeout(
                f"installing {', '.join(refs)} timed out after {INSTALL_TIMEOUT_S} s"
            ) from None
        finally:
            path.unlink(missing_ok=True)
        if code != 0:
            raise _pak_failure(refs, out)
        m = re.search(r"^@@PYQ-REPO@@ (\S+)", out, re.MULTILINE)
        repos = m.group(1) if m else None
    else:
        confine.sandbox.give(confine.side, lib)
    launch = Launch("r", r.rscript, _isolated_env(r, lib, threads))
    desc = describe_env(launch, confine=confine)
    m = manifest(
        language="r",
        desc=desc,
        implementation="R",
        packages=_packages(desc),
        requested=refs,
        resolved_r=wanted,
        resolved_r_fallback=fallback,
        repos=repos,
        as_of=as_of,
    )
    return Environment(launch, manifest=m, as_of=m["as_of"])


def _rscript_at(location: str) -> Path:
    p = Path(location)
    if p.is_file():
        return p
    for cand in (p / "bin" / "Rscript.exe", p / "bin" / "Rscript", p / "Rscript.exe"):
        if cand.is_file():
            return cand
    raise InstallError(f"no Rscript at {location}")


def unmanaged(side: Side, *, threads: int, log: Path) -> Environment:
    """An existing R, used as is (its own libraries and profiles): nothing is installed."""
    env_spec = side.environment or "current"
    rscript = find_rscript() if env_spec == "current" else _rscript_at(env_spec)
    rhome = rhome_for(rscript)
    env = launch_env(threads, **({"RHOME": rhome} if rhome is not None else {}))
    launch = Launch("r", rscript, env)
    desc = describe_env(launch)
    m = manifest(
        language="r",
        desc=desc,
        implementation="R",
        packages=_packages(desc),
        requested=sorted({*side.packages, *side.inferred}),
    )
    return Environment(launch, manifest=m, as_of=None)
