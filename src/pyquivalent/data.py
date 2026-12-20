"""Data materialisation: generators, bundled certified datasets, CSV files and URLs.

**CSV files and URLs.** The data info records where the data came from without local
paths: the basename of a file (a relative path was resolved against the submission
file's directory when it was loaded), or the URL with any credentials hidden, plus
``file_sha256``, a fingerprint of the bytes read. A URL's info also records
``fetched_at`` (when the bytes were downloaded) and ``cache_hit`` (whether they came from
the download cache).

**Fetching.** Only ``http`` and ``https``, without credentials. Before connecting, the
host is resolved and refused (a ``ValueError``, so ``data_invalid``) if any address is
not public: loopback, private, link-local (including the cloud metadata address
``169.254.169.254``), multicast, reserved or unspecified. Every redirect target is
checked the same way, and without a proxy the address actually connected to is checked
as well, so a DNS answer that changes between the check and the connection cannot slip
through. A network failure (name resolution, a timeout, a dropped connection) or an HTTP
5xx answer is an outage, ``InfraError`` (retried, never published); an HTTP 4xx answer is
a source that could not be fetched.
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import io
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import generators
from .errors import InfraError
from .frame import Column, Frame, fingerprint, value_fingerprint
from .publish import basename, redact

MAX_DOWNLOAD_BYTES = 100 * 2**20
FETCH_TIMEOUT_S = 60.0
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1

# name -> (data CSV, certified CSV), both package data under pyquivalent.datasets
DATASETS: dict[str, tuple[str, str]] = {
    "nist/longley": ("nist_longley.csv", "nist_longley_certified.csv"),
    "nist/filip": ("nist_filip.csv", "nist_filip_certified.csv"),
}


class DataTooLarge(ValueError):
    """The data has more rows than ``max_rows``, or a download is over the size limit."""


@dataclass(frozen=True)
class DataSpec:
    kind: Literal["generator", "dataset", "csv"]
    source: str  # the generator ("cross_section/v1"), dataset ("nist/longley"), path or URL
    params: Mapping = field(default_factory=dict)
    seed: int = 1
    sizes: tuple[int, ...] = (10_000,)


@dataclass(frozen=True)
class Materialized:
    frame: Frame
    certified: Frame | None  # columns term, value (and std_error for NIST datasets)
    info: dict  # kind, id, params, seed, fingerprint, value_fingerprint, nrows, ncols


def _column(name: str, cells: list[str]) -> Column:
    mask = np.fromiter((c in ("", "NA") for c in cells), dtype=bool, count=len(cells))
    present = [c for c, m in zip(cells, mask, strict=True) if not m]
    out_mask = mask if mask.any() else None

    def fill(values: list, dtype: Any) -> np.ndarray:
        out = np.zeros(len(cells), dtype=dtype)
        out[~mask] = values
        return out

    try:
        ints = [int(c) for c in present]
    except ValueError:
        ints = None
    if ints is not None and present:
        if min(ints) < _INT32_MIN or max(ints) > _INT32_MAX:  # floats, parsed from the text
            return Column(name, "float64", fill([float(c) for c in present], np.float64), out_mask)
        return Column(name, "int32", fill(ints, np.int32), out_mask)
    try:
        floats = [float(c) for c in present]
    except ValueError:
        floats = None
    if floats is not None and present:
        return Column(name, "float64", fill(floats, np.float64), out_mask)
    lowered = [c.lower() for c in present]
    if present and all(c in ("true", "false") for c in lowered):
        return Column(name, "bool", fill([c == "true" for c in lowered], np.uint8), out_mask)
    index: dict[str, int] = {}
    codes = np.zeros(len(cells), dtype=np.int32)
    for k, c in enumerate(cells):
        if not mask[k]:
            codes[k] = index.setdefault(c, len(index))
    return Column(name, "string", codes, out_mask, labels=tuple(index))


def load_csv(text: str, name: str = "data") -> Frame:
    """Parse CSV text (header row required) into a Frame with inferred column types."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff"), newline=""))
    numbered = [(reader.line_num, row) for row in reader]
    if not numbered:
        raise ValueError("CSV is empty")
    header, body = numbered[0][1], numbered[1:]
    while body and not body[-1][1]:  # trailing blank lines are not rows
        body.pop()
    rows: list[list[str]] = []
    for line, r in body:
        if not r and len(header) == 1:
            r = [""]  # a one-column row whose only cell is missing
        if len(r) != len(header):
            if not r:
                raise ValueError(f"CSV line {line} is blank")
            raise ValueError(f"CSV line {line} has {len(r)} cells, expected {len(header)}")
        rows.append(r)

    cols = [_column(h, [r[i] for r in rows]) for i, h in enumerate(header)]
    return Frame(name, tuple(cols))


def _read_package_csv(filename: str, name: str) -> Frame:
    text = resources.files("pyquivalent.datasets").joinpath(filename).read_text(encoding="utf-8")
    return load_csv(text, name)


# ---------------------------------------------------------------- fetching URLs

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _refused(ip: IPAddress) -> bool:
    """True for an address a fetch must not reach: anything not public."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _addresses(host: str, port: int) -> list[str]:
    """The addresses ``host`` resolves to, all checked; ValueError if any is not public,
    InfraError if the name cannot be resolved."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise InfraError(f"cannot resolve {host}: {exc}") from exc
    found = list(dict.fromkeys(str(info[4][0]).split("%", 1)[0] for info in infos))
    for text in found:
        if _refused(ipaddress.ip_address(text)):
            raise ValueError(
                f"refusing to fetch from {host}: it resolves to a non-public address ({text})"
            )
    return found


def _check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"only http and https URLs can be fetched: {redact(url)}")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"a data URL cannot carry credentials: {redact(url)}")
    _addresses(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))


def _guarded_connect(address: tuple[str, int], timeout: Any = None, source_address: Any = None,
                     *args: Any, **kwargs: Any) -> socket.socket:  # fmt: skip
    """``socket.create_connection`` that connects only to checked, public addresses."""
    host, port = address
    error: OSError | None = None
    for ip in _addresses(host, port):
        try:
            return socket.create_connection((ip, port), timeout, source_address)
        except OSError as exc:
            error = exc
    raise error or OSError(f"cannot connect to {host}")


class _GuardedHTTP(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_connect


class _GuardedHTTPS(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_connect


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_GuardedHTTP, req)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_GuardedHTTPS, req, context=getattr(self, "_context", None))


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        _check_url(urllib.parse.urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(url: str) -> urllib.request.OpenerDirector:
    """An opener that checks every address it reaches (see the module docstring). Behind
    a proxy only the names can be checked, since the proxy connects."""
    parts = urllib.parse.urlsplit(url)
    proxied = parts.scheme in urllib.request.getproxies() and not urllib.request.proxy_bypass(
        parts.hostname or ""
    )
    if proxied:
        return urllib.request.build_opener(_CheckedRedirect)
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _GuardedHTTPHandler, _GuardedHTTPSHandler,
        _CheckedRedirect,
    )  # fmt: skip


def _download(url: str) -> bytes:
    """The body at ``url``; InfraError for an outage, HTTPError (an OSError) for 4xx."""
    shown = redact(url)
    _check_url(url)
    try:
        with _opener(url).open(url, timeout=FETCH_TIMEOUT_S) as resp:
            return resp.read(MAX_DOWNLOAD_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if exc.code >= 500:
            raise InfraError(f"{shown}: HTTP {exc.code} (a server error)") from exc
        raise
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, ConnectionError, socket.gaierror)):
            what = "timed out" if isinstance(reason, TimeoutError) else str(reason)
            raise InfraError(f"{shown}: {what}") from exc
        raise
    except TimeoutError as exc:
        raise InfraError(f"{shown}: timed out") from exc
    except (ConnectionError, http.client.HTTPException) as exc:
        raise InfraError(f"{shown}: the connection failed: {exc}") from exc


def _stamp(path: Path) -> str:
    when = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return when.isoformat(timespec="seconds").replace("+00:00", "Z")


def _fetch_url(url: str, cache: Path) -> tuple[bytes, dict]:
    """The bytes at ``url``, from the download cache when there, and the fetch facts:
    ``fetched_at`` (when they were downloaded) and ``cache_hit``."""
    cached = cache / "data" / hashlib.sha256(url.encode("utf-8")).hexdigest()
    if cached.is_file():
        return cached.read_bytes(), {"fetched_at": _stamp(cached), "cache_hit": True}
    raw = _download(url)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise DataTooLarge(f"download too large (over {MAX_DOWNLOAD_BYTES} bytes): {redact(url)}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(cached.name + ".part")
    tmp.write_bytes(raw)
    tmp.replace(cached)
    return raw, {"fetched_at": _stamp(cached), "cache_hit": False}


def _check_rows(nrows: int, max_rows: int) -> None:
    if nrows > max_rows:
        raise DataTooLarge(f"{nrows} rows exceeds max_rows={max_rows}")


def materialize(spec: DataSpec, size: int, *, cache: Path, max_rows: int) -> Materialized:
    """Build the Frame for one size. Datasets and CSV input ignore `size`. ``certified`` is
    a dataset's certified values, else None."""
    certified: Frame | None = None
    params: Any = dict(spec.params)
    ident: str | None
    seed: int | None = spec.seed
    source: dict[str, Any] = {}  # CSV and URL facts for the info
    if spec.kind == "generator":
        _check_rows(size, max_rows)
        gen = generators.generate(spec.source, spec.params, size, spec.seed)
        frame, params, ident = gen.frame, gen.params, spec.source
    elif spec.kind == "dataset":
        if spec.source not in DATASETS:
            raise ValueError(f"unknown dataset {spec.source!r}; available: {', '.join(DATASETS)}")
        data_file, cert_file = DATASETS[spec.source]
        frame = _read_package_csv(data_file, "data")
        certified = _read_package_csv(cert_file, "certified")
        ident, seed = spec.source, None
    elif spec.kind == "csv":
        location, seed = spec.source, None
        if location.startswith(("http://", "https://")):
            raw, source = _fetch_url(location, cache)
            ident = redact(location)
        else:
            raw, ident = Path(location).read_bytes(), basename(location)
        source["file_sha256"] = "sha256:" + hashlib.sha256(raw).hexdigest()
        frame = load_csv(raw.decode("utf-8"))
    else:
        raise ValueError(f"unknown data kind {spec.kind!r}")
    _check_rows(frame.nrows, max_rows)
    info = {
        "kind": spec.kind,
        "id": ident,
        "params": params,
        "seed": seed,
        "fingerprint": fingerprint(frame),
        "value_fingerprint": value_fingerprint(frame),
        "nrows": frame.nrows,
        "ncols": len(frame.columns),
        **source,
    }
    return Materialized(frame, certified, info)
