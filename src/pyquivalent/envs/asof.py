"""As-of dates: release dates of pinned refs, and the Python version for a date.

A pinned side's date D is the newest release (or commit) date among the refs it names.
Its unnamed dependencies then resolve as of D, and its Python version is the newest one
for which every ``==`` pin had wheels at D. Where R versions can be installed (rig, on CI),
its R version is the R release current at D (:func:`r_release_on`).

Network failures raise :class:`InfraError`; a package, version or commit that doesn't
exist raises :class:`InstallError`. :func:`python_choice` never fails: it warns and
falls back to a default.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any

from ..submission import CODELOAD, Side, side_is_pinned
from .common import InfraError, InstallError

DEFAULT_PYTHON = "3.13"
# The Python versions uv can install, with their release dates (uv 0.13.6 offers 3.15; add
# a version here once uv provides it).
PYTHON_RELEASES = {
    "3.9": date(2020, 10, 5),
    "3.10": date(2021, 10, 4),
    "3.11": date(2022, 10, 24),
    "3.12": date(2023, 10, 2),
    "3.13": date(2024, 10, 7),
    "3.14": date(2025, 10, 7),
    "3.15": date(2026, 10, 9),
}
PYTHON_VERSIONS = tuple(  # newest first
    sorted(PYTHON_RELEASES, key=lambda v: tuple(map(int, v.split("."))), reverse=True)
)
# Every R release with its date (the service rig itself uses); the harness needs R >= 3.6.
R_VERSIONS_URL = "https://api.r-hub.io/rversions/r-versions"
OLDEST_R = (3, 6, 0)
TIMEOUT_S = 30
# crandb sits behind Cloudflare, which rejects urllib's default "Python-urllib/x.y".
USER_AGENT = "release-date-lookup/1.0"

_PY_EQ = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*([^\s;,]+)")
_PY_GITHUB = re.compile(r"github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?@([0-9a-f]{40})\b")
_SHA = re.compile(r"[0-9a-f]{40}")
_GITHUB_PATH = re.compile(r"^[\w.-]+/[\w.-]+(/.*)?$")  # owner/repo[/subdir]
_GITHUB_URL = re.compile(r"^https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


class _NotFound(Exception):
    """The service answered 404, 410 or 422: no such package, version or commit."""


def _fetch_json(url: str, headers: Mapping[str, str] | None = None) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # noqa: S310
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code in (404, 410, 422):
            raise _NotFound(url) from exc
        raise InfraError(f"HTTP {exc.code} from {url}") from exc
    except (OSError, http.client.HTTPException) as exc:  # URLError and timeouts included
        raise InfraError(f"cannot reach {url}: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise InfraError(f"unreadable reply from {url}") from exc


def _q(part: str) -> str:
    return urllib.parse.quote(part, safe="")


def _utc_date(stamp: str) -> date:
    dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).date()


def _warn(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


# ---------------------------------------------------------------- release dates


@lru_cache(maxsize=256)
def _pypi_release(name: str, version: str) -> Any:
    """PyPI's JSON for ``name==version``, fetched once per process (the as-of date and the
    Python choice both read it)."""
    return _fetch_json(f"https://pypi.org/pypi/{_q(name)}/{_q(version)}/json")


def pypi_release_date(name: str, version: str) -> date:
    """The UTC date of the first file uploaded for ``name==version`` on PyPI."""
    try:
        data = _pypi_release(name, version)
    except _NotFound:
        raise InstallError(f"{name} {version} is not on PyPI") from None
    urls = data.get("urls") if isinstance(data, dict) else None
    stamps = [u.get("upload_time_iso_8601") for u in urls or [] if isinstance(u, dict)]
    dates = [_utc_date(s) for s in stamps if isinstance(s, str)]
    if not dates:
        raise InstallError(f"{name} {version} has no files on PyPI")
    return min(dates)


def _rversion(v: str) -> tuple[Any, ...]:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"[.-]", v.strip()))


def cran_release_date(name: str, version: str) -> date:
    """The UTC date ``name`` ``version`` was published on CRAN (crandb's ``timeline``).

    ``1.8.8`` and ``1.8-8`` name the same version.
    """
    try:
        data = _fetch_json(f"https://crandb.r-pkg.org/{_q(name)}/all")
    except _NotFound:
        raise InstallError(f"{name} is not on CRAN") from None
    timeline = data.get("timeline") if isinstance(data, dict) else None
    if not isinstance(timeline, dict):
        raise InfraError(f"unexpected reply from crandb for {name}")
    stamp = timeline.get(version)
    if stamp is None:
        want = _rversion(version)
        stamp = next((t for v, t in timeline.items() if _rversion(v) == want), None)
    if not isinstance(stamp, str):
        raise InstallError(f"{name} {version} was never released on CRAN")
    return _utc_date(stamp)


def github_commit_date(owner: str, repo: str, sha: str) -> date:
    """The UTC committer date of ``sha`` (any commit-ish) in ``owner/repo``.

    Anonymous by default (GitHub allows 60 requests an hour). A token is sent only when
    set in ``PYQ_GITHUB_TOKEN``: ``GITHUB_TOKEN`` and ``GH_TOKEN`` are deliberately
    ignored, so a personal token is never sent without opting in.
    """
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("PYQ_GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{_q(owner)}/{_q(repo)}/commits/{_q(sha)}"
    try:
        data = _fetch_json(url, headers)
    except _NotFound:
        raise InstallError(f"{owner}/{repo}@{sha} is not on GitHub") from None
    try:
        return _utc_date(data["commit"]["committer"]["date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InfraError(f"unexpected reply from GitHub for {owner}/{repo}@{sha}") from exc


# ---------------------------------------------------------------- pinned sides


def _python_ref_date(ref: str) -> date | None:
    m = _PY_EQ.match(ref)
    if m and "*" not in m.group(2):
        return pypi_release_date(m.group(1), m.group(2))
    m = _PY_GITHUB.search(ref) or CODELOAD.search(ref)
    if m:
        return github_commit_date(m.group(1), m.group(2), m.group(3))
    _warn(f"cannot find a date for {ref!r}; it does not count towards the as-of date")
    return None


def _r_ref_date(ref: str) -> date | None:
    """Dates CRAN versions and GitHub commits (``owner/repo@sha``, ``github::``,
    ``git::https://github.com/...@sha``, codeload tarballs). Other hosts are unknown."""
    ref = re.sub(r"^[A-Za-z0-9.]+=", "", ref.strip())  # pak's "name=ref" form
    m = CODELOAD.search(ref)
    if m:
        return github_commit_date(m.group(1), m.group(2), m.group(3))
    kind, _, rest = ref.rpartition("::")
    body, _, at = rest.rpartition("@")
    kind = kind.lower()
    if body and at:
        if kind in ("", "github") and "://" not in body and _GITHUB_PATH.match(body):
            owner, repo = body.split("/")[:2]
            return github_commit_date(owner, repo, at)
        if kind == "git" and (g := _GITHUB_URL.match(body)):
            return github_commit_date(g.group(1), g.group(2), at)
        if kind in ("", "cran", "standard") and "/" not in body and not _SHA.fullmatch(at):
            return cran_release_date(body, at)
    _warn(f"cannot find a date for {ref!r}; it does not count towards the as-of date")
    return None


def side_as_of(side: Side) -> date | None:
    """None unless the side is pinned; otherwise the newest date among its pinned refs."""
    if not side_is_pinned(side):
        return None
    get = _python_ref_date if side.language == "python" else _r_ref_date
    dates = [d for ref in side.packages if (d := get(ref)) is not None]
    return max(dates, default=None)


# ---------------------------------------------------------------- the Python version


def _vkey(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def _cp_minor(tag: str) -> int | None:
    m = re.fullmatch(r"cp3(\d+)", tag)
    return int(m.group(1)) if m else None


def _qualifies(files: list[str], version: str) -> bool:
    """True if a release (its file names) installs on Python ``version`` without building:
    a ``cpXY`` or older ``abi3`` wheel, a Python-agnostic ``py3`` wheel, or no binary
    wheels at all (pure sdist)."""
    minor = _vkey(version)[1]
    binary = False
    for fn in files:
        if not fn.endswith(".whl"):
            continue
        parts = fn[:-4].split("-")
        if len(parts) < 5:
            continue
        pys, abis = parts[-3].split("."), parts[-2].split(".")
        if abis == ["none"] and any(p.startswith("py") for p in pys):
            return True
        binary = True
        for p in pys:
            m = _cp_minor(p)
            if m == minor and any(a in (p, "none") for a in abis):
                return True
            if m is not None and m <= minor and "abi3" in abis:
                return True
    return not binary


def _release_files(name: str, version: str, d: date | None) -> list[str] | None:
    try:
        data = _pypi_release(name, version)
    except _NotFound:
        _warn(f"{name} {version} is not on PyPI; it is ignored when choosing the Python version")
        return None
    files = []
    for u in (data.get("urls") if isinstance(data, dict) else None) or []:
        fn, stamp = u.get("filename"), u.get("upload_time_iso_8601")
        if not isinstance(fn, str):
            continue
        if d is not None and isinstance(stamp, str) and _utc_date(stamp) > d:
            continue  # uploaded after D: uv --exclude-newer won't see it
        files.append(fn)
    return files or None


def python_choice(requirements: Iterable[str], d: date | None) -> tuple[str, bool]:
    """The newest Python, among those released by ``d``, for which every ``==`` pin has a
    usable wheel (or is pure) in its PyPI files uploaded by ``d``; and whether it fell back
    to the default.

    Without ``==`` pins, or if no version qualifies, or if PyPI can't be reached, the
    default is ``"3.13"`` (the newest version released by ``d`` when ``d`` is older).
    """
    candidates = [v for v in PYTHON_VERSIONS if d is None or PYTHON_RELEASES[v] <= d]
    candidates = candidates or [PYTHON_VERSIONS[-1]]
    default = next((v for v in candidates if _vkey(v) <= _vkey(DEFAULT_PYTHON)), candidates[-1])
    pins = []
    for req in requirements:
        m = _PY_EQ.match(req)
        if m and "*" not in m.group(2):
            pins.append((m.group(1), m.group(2)))
    if not pins:
        return default, False
    releases = []
    try:
        for name, version in pins:
            files = _release_files(name, version, d)
            if files is not None:
                releases.append(files)
    except InfraError as exc:
        _warn(f"cannot check wheels on PyPI ({exc}); using Python {default}")
        return default, True
    for v in candidates:
        if all(_qualifies(files, v) for files in releases):
            return v, False
    pinned = ", ".join(f"{n}=={v}" for n, v in pins)
    _warn(
        f"no Python version in {', '.join(candidates)} has wheels for all of {pinned}; "
        f"using Python {default}"
    )
    return default, True


# ---------------------------------------------------------------- the R version


def r_release_on(d: date) -> str:
    """The R release current on ``d`` (released that day or earlier), as ``x.y.z``; for a
    date before R 3.6.0, the oldest R the harness runs. Raises :class:`InfraError` when the
    list of releases can't be had."""
    try:
        data = _fetch_json(R_VERSIONS_URL)
    except _NotFound as exc:
        raise InfraError(f"no R release list at {R_VERSIONS_URL}") from exc
    releases: list[tuple[tuple[int, ...], str, date]] = []
    for entry in data if isinstance(data, list) else []:
        version = entry.get("semver") if isinstance(entry, dict) else None
        stamp = entry.get("date") if isinstance(entry, dict) else None
        if not (isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+", version)):
            continue
        if not isinstance(stamp, str) or _vkey(version) < OLDEST_R:
            continue
        try:
            releases.append((_vkey(version), version, _utc_date(stamp)))
        except ValueError:
            continue
    if not releases:
        raise InfraError(f"no R releases in the reply from {R_VERSIONS_URL}")
    by_then = [r for r in releases if r[2] <= d]
    return (max(by_then) if by_then else min(releases))[1]
