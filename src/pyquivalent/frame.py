"""pyq-frame: a dependency-free, bit-exact columnar interchange format."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

ColumnType = Literal["float64", "int32", "bool", "category", "string", "date", "datetime"]
_TYPES: tuple[str, ...] = get_args(ColumnType)

FORMAT = "pyq-frame"
VERSION = 1

# On-disk dtype per column type (little-endian).
_DTYPES: dict[str, str] = {
    "float64": "<f8",
    "int32": "<i4",
    "bool": "u1",
    "category": "<i4",
    "string": "<i4",
    "date": "<i4",
    "datetime": "<f8",
}
_NAN_BITS = np.array([0x7FF8000000000000], dtype="<u8").view("<f8")[0]
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


class FrameError(ValueError):
    """A pyq-frame directory is malformed or exceeds limits."""


class FrameTooLarge(FrameError):
    """Reading the frame (or tables) would exceed ``max_bytes``."""


@dataclass(frozen=True)
class Column:
    name: str
    type: ColumnType
    values: np.ndarray
    mask: np.ndarray | None = None
    labels: tuple[str, ...] | None = None
    ordered: bool = False


@dataclass(frozen=True)
class Frame:
    name: str
    columns: tuple[Column, ...]

    @property
    def nrows(self) -> int:
        return int(self.columns[0].values.shape[0]) if self.columns else 0

    @property
    def nbytes(self) -> int:
        """The bytes of its column and mask files once written: the size of its data."""
        n = self.nrows
        return sum(
            n * np.dtype(_DTYPES[c.type]).itemsize + (n if c.mask is not None else 0)
            for c in self.columns
        )

    def column(self, name: str) -> Column:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(name)

    @staticmethod
    def from_dict(name: str, data: Mapping[str, Any]) -> Frame:
        cols = [_column_from_data(key, val) for key, val in data.items()]
        return Frame(name, tuple(cols))


def _column_from_data(name: str, data: Any) -> Column:
    arr = data if isinstance(data, np.ndarray) else None
    if arr is None and not any(isinstance(v, str) or v is None for v in data):
        arr = np.asarray(data)
    if arr is not None and arr.dtype.kind in "iufb":
        kind = arr.dtype.kind
        if kind == "b":
            return Column(name, "bool", arr.astype(np.uint8))
        if kind == "f":
            return Column(name, "float64", arr.astype(np.float64))
        if arr.size and (int(arr.min()) < _INT32_MIN or int(arr.max()) > _INT32_MAX):
            return Column(name, "float64", arr.astype(np.float64))
        return Column(name, "int32", arr.astype(np.int32))
    items = list(data)
    if not all(v is None or isinstance(v, str) for v in items):
        raise TypeError(f"column {name!r}: unsupported values")
    index: dict[str, int] = {}
    codes = np.zeros(len(items), dtype=np.int32)
    mask = np.zeros(len(items), dtype=bool)
    for k, v in enumerate(items):
        if v is None:
            mask[k] = True
        else:
            codes[k] = index.setdefault(v, len(index))
    return Column(name, "string", codes, mask if mask.any() else None, labels=tuple(index))


# --------------------------------------------------------------------------
# R literals


_R_RESERVED = {
    "if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE", "FALSE",
    "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_", "in",
}  # fmt: skip
_R_SYNTACTIC = re.compile(r"^(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*$|^\.$")


def _r_escape(s: str, quote: str) -> str:
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == quote:
            out.append("\\" + quote)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20 or o == 0x7F or o > 0x7E:
            out.append(f"\\u{{{o:04x}}}" if o <= 0xFFFF else f"\\U{{{o:08x}}}")
        else:
            out.append(ch)
    return "".join(out)


def _r_name(name: str) -> str:
    if _R_SYNTACTIC.match(name) and name not in _R_RESERVED:
        return name
    return "`" + _r_escape(name, "`") + "`"


def r_literal(obj: Any) -> str:
    """Render a Python value as an R source literal (pure ASCII)."""
    if obj is None:
        return "NULL"
    if isinstance(obj, bool):
        return "TRUE" if obj else "FALSE"
    if isinstance(obj, int):
        return f"{obj}L"
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return repr(obj)
    if isinstance(obj, str):
        return '"' + _r_escape(obj, '"') + '"'
    if isinstance(obj, Mapping):
        parts = [f"{_r_name(str(k))} = {r_literal(v)}" for k, v in obj.items()]
        return "list(" + ", ".join(parts) + ")"
    if isinstance(obj, (list, tuple)):
        if all(isinstance(v, str) for v in obj):
            return "c(" + ", ".join(r_literal(v) for v in obj) + ")" if obj else "character(0)"
        return "list(" + ", ".join(r_literal(v) for v in obj) + ")"
    raise TypeError(f"cannot render {type(obj).__name__} as an R literal")


# --------------------------------------------------------------------------
# Writing


def _manifest(frame: Frame) -> dict[str, Any]:
    cols = []
    for i, col in enumerate(frame.columns):
        cols.append(
            {
                "name": col.name,
                "type": col.type,
                "file": f"c{i}.bin",
                "mask": f"c{i}.na" if col.mask is not None else None,
                "labels": list(col.labels) if col.labels is not None else None,
                "ordered": bool(col.ordered),
            }
        )
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": frame.name,
        "nrows": frame.nrows,
        "columns": cols,
    }


def _value_bytes(col: Column) -> bytes:
    return np.ascontiguousarray(col.values, dtype=_DTYPES[col.type]).tobytes()


def write_frame(frame: Frame, directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = frame.nrows
    for col in frame.columns:
        if col.type not in _TYPES:
            raise FrameError(f"unknown column type {col.type!r}")
        if col.values.shape != (n,) or (col.mask is not None and col.mask.shape != (n,)):
            raise FrameError(f"column {col.name!r} length differs from nrows")
    manifest = _manifest(frame)
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "manifest.R").write_text(r_literal(manifest), encoding="ascii")
    for i, col in enumerate(frame.columns):
        (directory / f"c{i}.bin").write_bytes(_value_bytes(col))
        if col.mask is not None:
            (directory / f"c{i}.na").write_bytes(col.mask.astype(np.uint8).tobytes())


def write_tables(tables: Mapping[str, Frame], directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(tables.values()):
        write_frame(frame, directory / f"t{i}")
    (directory / "outputs.json").write_text(
        json.dumps({"tables": list(tables)}, ensure_ascii=False), encoding="utf-8"
    )


# --------------------------------------------------------------------------
# Reading


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FrameError(f"cannot read {path}: {exc}") from exc


def _safe_file(directory: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name or name != Path(name).name:
        raise FrameError(f"invalid file name in manifest: {name!r}")
    return directory / name


def _read_frame(directory: Path, budget: list[int | None]) -> Frame:
    directory = Path(directory)
    m = _load_json(directory / "manifest.json")
    if not isinstance(m, dict) or m.get("format") != FORMAT or m.get("version") != VERSION:
        raise FrameError("not a pyq-frame version 1 manifest")
    name, nrows, cols = m.get("name"), m.get("nrows"), m.get("columns")
    if (
        not isinstance(name, str)
        or isinstance(nrows, bool)
        or not isinstance(nrows, int)
        or nrows < 0
        or not isinstance(cols, list)
    ):
        raise FrameError("malformed manifest")
    if not cols and nrows != 0:
        raise FrameError("manifest has rows but no columns")

    def take(path: Path, expected: int) -> bytes:
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise FrameError(f"cannot read {path}: {exc}") from exc
        if size != expected:
            raise FrameError(f"{path.name}: expected {expected} bytes, found {size}")
        if budget[0] is not None:
            budget[0] -= size
            if budget[0] < 0:
                raise FrameTooLarge("frame exceeds max_bytes")
        return path.read_bytes()

    out: list[Column] = []
    for c in cols:
        if not isinstance(c, dict):
            raise FrameError("malformed column entry")
        ctype, cname, labels = c.get("type"), c.get("name"), c.get("labels")
        if ctype not in _TYPES or not isinstance(cname, str):
            raise FrameError(f"malformed column entry: {c!r}")
        if ctype in ("category", "string"):
            if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
                raise FrameError(f"column {cname!r}: labels required")
        elif labels is not None:
            raise FrameError(f"column {cname!r}: unexpected labels")
        dtype = np.dtype(_DTYPES[ctype])
        raw = take(_safe_file(directory, c.get("file")), nrows * dtype.itemsize)
        values = np.frombuffer(raw, dtype=dtype).astype(dtype.newbyteorder("="))
        mask = None
        if c.get("mask") is not None:
            raw_m = take(_safe_file(directory, c["mask"]), nrows)
            mask = np.frombuffer(raw_m, dtype=np.uint8).astype(bool)
        if labels is not None:
            live = values if mask is None else values[~mask]
            if live.size and (live.min() < 0 or live.max() >= len(labels)):
                raise FrameError(f"column {cname!r}: code out of range")
        out.append(
            Column(
                cname,
                ctype,
                values,
                mask,
                tuple(labels) if labels is not None else None,
                bool(c.get("ordered", False)),
            )
        )
    return Frame(name, tuple(out))


def read_frame(directory: Path, max_bytes: int | None = None) -> Frame:
    return _read_frame(directory, [max_bytes])


def read_tables(directory: Path, max_bytes: int | None = None) -> dict[str, Frame]:
    directory = Path(directory)
    meta = _load_json(directory / "outputs.json")
    names = meta.get("tables") if isinstance(meta, dict) else None
    if not isinstance(names, list) or not all(isinstance(s, str) for s in names):
        raise FrameError("malformed outputs.json")
    budget: list[int | None] = [max_bytes]
    return {nm: _read_frame(directory / f"t{i}", budget) for i, nm in enumerate(names)}


# --------------------------------------------------------------------------
# Fingerprints


def _effective_mask(col: Column, numeric: bool) -> np.ndarray | None:
    """The column's missing mask; all-False counts as none, and for the value
    fingerprint a NaN in a float64 or datetime column counts as missing."""
    mask = None if col.mask is None else np.asarray(col.mask, dtype=bool)
    if numeric and col.type in ("float64", "datetime"):
        nan = np.isnan(np.asarray(col.values, dtype=np.float64))
        if nan.any():
            mask = nan if mask is None else (mask | nan)
    return mask if mask is not None and mask.any() else None


def _first_appearance(col: Column, mask: np.ndarray | None) -> tuple[np.ndarray, tuple[str, ...]]:
    """Re-encode a string column by its values: labels in first-appearance order of the
    present values, unused labels dropped, identical label strings merged."""
    labels = col.labels or ()
    first: dict[str, int] = {}
    alias = np.array([first.setdefault(s, i) for i, s in enumerate(labels)], dtype=np.int64)
    codes = np.asarray(col.values, dtype=np.int64)
    live = alias[codes if mask is None else codes[~mask]]
    uniq, pos = np.unique(live, return_index=True)
    order = uniq[np.argsort(pos, kind="stable")]
    remap = np.zeros(len(labels), dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    out = np.zeros(codes.shape, dtype="<i4")
    if mask is None:
        out[:] = remap[live]
    else:
        out[~mask] = remap[live]
    return out, tuple(labels[i] for i in order)


def _canonical_bytes(col: Column, as_float: bool, mask: np.ndarray | None) -> bytes:
    if as_float:
        values = col.values.astype("<f8")
    else:
        values = np.ascontiguousarray(col.values, dtype=_DTYPES[col.type]).copy()
    if values.dtype.kind == "f":
        values[np.isnan(values)] = _NAN_BITS
    if mask is not None:
        values[mask] = 0
    return values.tobytes()


def _fingerprint(frame: Frame, numeric: bool) -> str:
    canon_cols = []
    masks: list[np.ndarray | None] = []
    strings: dict[int, np.ndarray] = {}
    for i, col in enumerate(frame.columns):
        ctype = "numeric" if numeric and col.type in ("int32", "float64") else col.type
        mask = _effective_mask(col, numeric)
        labels = col.labels
        if col.type == "string":
            strings[i], labels = _first_appearance(col, mask)
        masks.append(mask)
        canon_cols.append(
            {
                "name": col.name,
                "type": ctype,
                "labels": list(labels) if labels is not None else None,
                "ordered": bool(col.ordered),
                "has_mask": mask is not None,
            }
        )
    canon = {"nrows": frame.nrows, "columns": canon_cols}
    h = hashlib.sha256()
    h.update(json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    for i, col in enumerate(frame.columns):
        mask = masks[i]
        if i in strings:
            h.update(strings[i].tobytes())
        else:
            h.update(_canonical_bytes(col, numeric and col.type == "int32", mask))
        if mask is not None:
            h.update(mask.astype(np.uint8).tobytes())
    return "sha256:" + h.hexdigest()


def fingerprint(frame: Frame) -> str:
    return _fingerprint(frame, numeric=False)


def value_fingerprint(frame: Frame) -> str:
    return _fingerprint(frame, numeric=True)
