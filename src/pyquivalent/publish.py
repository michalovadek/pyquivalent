"""What a run publishes, made safe to share.

A record and its environment manifests are published, so they never hold a local path:

- **Package sources.** A package installed from a local directory or file (an editable
  install, a ``file://`` URL from ``uv pip freeze``, an R ``RemoteUrl`` that is a path)
  is recorded as ``"source": "local"`` with only its ``basename``. Credentials in a
  remote URL are replaced by ``***``.
- **Manifests.** ``publish_manifest`` drops the volatile keys (interpreter and cache
  paths), reduces package sources as above, the requested refs as in the submission
  (``public_ref``) and threadpoolctl's library paths to file names, then passes every
  string through the run's ``Scrubber``. The published hash is
  the hash of this published manifest, so equal environments share one file.
- **The submission.** ``public_submission`` keeps only the basename of a local CSV file
  and of an environment path (``"current"`` stays), publishes a requested local package
  ref as ``"<name> (local)"``, and hides URL credentials (``redact``: the user
  information only). The submission's content hash is computed on this public form.
"""

from __future__ import annotations

import copy
import re
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from typing import Any

LOCAL = "local"
UNPARSEABLE = "<unparseable url>"
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_NAMED_URL = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?)\s*@\s*(\S.*?)$")
_R_TYPE = re.compile(r"^([A-Za-z]+)::(.*)$", re.DOTALL)


def redact(url: str) -> str:
    """``url`` with its user information (``user:password@``) replaced by ``***@``. Only
    the network location is touched, never the path, query or fragment. A URL that
    cannot be parsed becomes ``UNPARSEABLE``."""
    try:
        netloc = urllib.parse.urlsplit(url).netloc
    except ValueError:
        return UNPARSEABLE  # never the original: it may hold credentials
    if "@" not in netloc:
        return url
    start = url.find(netloc)
    return url[:start] + "***@" + netloc.rsplit("@", 1)[1] + url[start + len(netloc) :]


def is_local(source: str) -> bool:
    """True if ``source`` names a local file or directory: a path, or a ``file:`` URL
    (also inside a VCS URL, as in ``git+file:///...``)."""
    s = source.strip()
    low = s.lower()
    if low.startswith("file:") or "+file:" in low.split("://", 1)[0] + ":":
        return True
    return bool(_DRIVE.match(s)) or s.startswith(("/", "\\\\", "~", "./", "../", ".\\"))


def basename(location: str) -> str:
    """The last component of a path or URL, without a VCS revision (``@rev``) or
    fragment, URL-decoded."""
    s = location.strip()
    if "://" in s or s.lower().startswith("file:"):
        parsed = urllib.parse.urlsplit(s)
        s = urllib.parse.unquote(parsed.path)
        if "+" in parsed.scheme and "@" in s.rsplit("/", 1)[-1]:
            s = s.rsplit("@", 1)[0]  # git+file:///repo@<rev>
    s = s.split("#", 1)[0].rstrip("/\\")
    return re.split(r"[\\/]", s)[-1] or s


def published_source(source: str) -> tuple[str, str | None]:
    """``(source, basename)``: ``("local", <basename>)`` for a local source, else the
    source with credentials hidden and no basename."""
    if is_local(source):
        return LOCAL, basename(source)
    return redact(source), None


def local_ref(ref: str, language: str) -> tuple[str | None, str] | None:
    """For a requested package ref that points at a local file or directory: the package
    name the ref gives (Python ``name @ file:///...``; None for a bare path or R's
    ``local::path``) and the location's basename. None for any other ref."""
    ref = ref.strip()
    if language == "r":
        m = _R_TYPE.match(ref)
        kind, body = (m.group(1), m.group(2)) if m else (None, ref)
        if kind == "local" or (kind is None and is_local(body)):
            return None, basename(body)
        return None
    m = _NAMED_URL.match(ref)
    if m:
        return (m.group(1), basename(m.group(2))) if is_local(m.group(2)) else None
    return (None, basename(ref)) if is_local(ref) else None


def public_ref(ref: str, language: str) -> str:
    """A requested package ref as published: a local one as ``"<name> (local)"`` (its
    package name, or the basename of its location), any URL in it without credentials."""
    local = local_ref(ref, language)
    if local is not None:
        return f"{local[0] or local[1]} (local)"
    return _URL.sub(lambda m: redact(m.group(0)), ref)


def _package(pkg: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(pkg)
    source = out.get("source")
    if isinstance(source, str) and source != LOCAL:
        out["source"], name = published_source(source)
        if name is not None:
            out["basename"] = name
    return out


def _scrub_all(obj: Any, scrub: Callable[[str], str | None]) -> Any:
    if isinstance(obj, Mapping):
        return {k: _scrub_all(v, scrub) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_all(v, scrub) for v in obj]
    if isinstance(obj, str):
        return scrub(obj)
    return obj


def publish_manifest(
    manifest: Mapping[str, Any],
    scrub: Callable[[str], str | None],
    *,
    drop: Iterable[str] = (),
) -> dict[str, Any]:
    """The manifest as published (see the module docstring); ``manifest`` is unchanged."""
    dropped = set(drop)
    out = {k: copy.deepcopy(v) for k, v in manifest.items() if k not in dropped}
    out["packages"] = [_package(p) for p in out.get("packages") or []]
    if isinstance(out.get("requested"), list):
        lang = str(out.get("language") or "")
        out["requested"] = [public_ref(r, lang) if isinstance(r, str) else r
                            for r in out["requested"]]  # fmt: skip
    pools = out.get("threadpool_info")
    if isinstance(pools, list):
        for pool in pools:
            if isinstance(pool, dict) and isinstance(pool.get("filepath"), str):
                pool["filepath"] = basename(pool["filepath"])
    return _scrub_all(out, scrub)


def public_location(value: str | None) -> str | None:
    """A user-given location as published: a URL without credentials, the basename of a
    local path; ``None`` and ``"current"`` as they are."""
    if value is None or value == "current":
        return value
    if re.match(r"^[a-z][a-z0-9+.-]*://", value, re.IGNORECASE) and not is_local(value):
        return redact(value)
    return basename(value)


def public_submission(sub: Mapping[str, Any]) -> dict[str, Any]:
    """The normalised submission (``Submission.to_json``) as published: local CSV and
    environment paths reduced to their basenames, requested local package refs to
    ``"<name> (local)"`` (``public_ref``), URL credentials hidden."""
    out = copy.deepcopy(dict(sub))
    for side in ("a", "b"):
        x = out.get(side)
        if not isinstance(x, dict):
            continue
        if "environment" in x:
            x["environment"] = public_location(x["environment"])
        if isinstance(x.get("packages"), list):
            lang = str(x.get("language") or "")
            x["packages"] = [public_ref(p, lang) if isinstance(p, str) else p
                             for p in x["packages"]]  # fmt: skip
    data = out.get("data")
    if isinstance(data, dict) and isinstance(data.get("csv"), str):
        data["csv"] = public_location(data["csv"])
    return out
