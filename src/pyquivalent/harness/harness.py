"""pyquivalent Python harness: runs one side's ``run(data)`` behind a JSON-lines protocol.

The engine launches this file with the side's own interpreter, so it is standalone:
standard library plus numpy, with pandas or polars imported on demand. It keeps
Python 3.9 syntax and never imports pyquivalent.

Usage::

    python harness.py run <job.json>
    python harness.py describe <out.json>

``run`` protocol. Each line the harness writes to the real stdout is ``@@PYQ@@ ``
followed by compact, pure-ASCII JSON. At startup the stdout descriptor is duplicated for
protocol writes, and descriptor 1 (plus ``sys.stdout``) is pointed at stderr, so nothing
the user code prints, even from C, can reach the protocol channel. Descriptor 0 is
likewise duplicated for reading commands and replaced by the null device. numpy is
imported only after that, so a missing numpy is reported as a load error.

The engine (``pyquivalent.worker``) sends one command per line on stdin: JSON here, an R
``list(...)`` literal for ``harness.R``, whose protocol is otherwise the same. The harness
sends ``ready`` once it has loaded, then answers each command with one event.

Commands:

- ``{"cmd": "call", "n": k, "save": dir}``: k timed calls of ``run``, each on a fresh copy
  of the data, then ``extract`` on the last result. The tables are written to ``save``
  unless it is empty or absent. Answered by ``result`` or ``error``.
- ``{"cmd": "exit"}``: answered by ``bye``, then exit status 0. The end of stdin also ends
  the harness, without a ``bye``.

Events:

- ``ready``: ``timer_resolution_ns``, ``data_load_ns``, ``code_load_ns``;
- ``result``: ``wall_ns`` (the k calls together), ``extract_ns`` (null without
  ``extract``), ``same_as_first`` (whether the tables equal the process's first ones),
  ``variant_dir`` (where tables that differ were written, at most ``MAX_VARIANTS`` times,
  else null), ``modified_input`` (checked once per process, else null), ``warnings`` (new
  since the last ``result``) and ``warnings_capped``;
- ``error``: ``phase``, ``kind``, ``message`` and ``traceback`` (or null). Phase ``load``
  ends the harness with status 3; after any other it keeps serving. In the phases ``call``
  and ``extract`` the kind is ``exception``, ``unsupported`` (a return value that cannot
  become tables) or, in ``call`` only, ``harness`` (the harness itself failed). The phases
  ``load`` and ``protocol`` (a command it cannot carry out) have no kind.

Results become tables. A pandas index becomes key columns unless it is unnamed and
integer-typed (positional: a RangeIndex or a filtered one), so the schema never depends
on which rows a filter kept. Table names and column names must be unique.

Loading data into pandas: numpy-backed dtypes and no ``pd.NA``. Missing floats are NaN.
An int32 column with missing values becomes float64 (NaN for missing); a bool column
with missing values becomes object (True/False/None). Categories are ``pd.Categorical``
with the manifest's labels in order; strings are object columns (None for missing);
dates are object columns of ``datetime.date``; datetimes are ``datetime64[ns, UTC]``.

Loading data into polars: missing values are null, never NaN. Categories are ``Enum``
with the manifest's labels (polars has no ordered flag, so the echo reports
``ordered=False``); dates are ``Date``; datetimes are ``Datetime("ns", "UTC")``.

Datetimes travel as float64 UTC seconds and are rounded to the nearest nanosecond in
pandas and polars; whole-second and millisecond values round-trip exactly.
"""

import contextlib
import datetime
import gc
import hashlib
import importlib
import json
import locale
import os
import platform
import random
import sys
import time
import traceback
import types
import warnings
from typing import Any

# numpy is imported by _import_numpy(), which `run` calls only after it has claimed the
# protocol channel, so a missing or broken numpy is reported as a load error.
np: Any = None

PREFIX = "@@PYQ@@ "
FORMAT = "pyq-frame"
VERSION = 1
LOAD_ERROR_EXIT = 3
MAX_VARIANTS = 3
# Warnings a side raised during its calls: the distinct texts, at most MAX_WARNINGS per
# process, each cut to WARNING_CHARS (the same limits as pyquivalent.worker).
MAX_WARNINGS = 20
WARNING_CHARS = 500

# On-disk dtype per column type (little-endian), and the in-memory dtype used here.
_DTYPES = {
    "float64": "<f8",
    "int32": "<i4",
    "bool": "u1",
    "category": "<i4",
    "string": "<i4",
    "date": "<i4",
    "datetime": "<f8",
}
_NATIVE = {k: v.replace("<", "=") for k, v in _DTYPES.items()}
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_TICKS_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_NAT = -(2**63)  # numpy's NaT sentinel for datetime64 as int64
_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
_HINT_EXTRACT = ", or define extract(result) to make one"
_HINT = "return a table (a DataFrame, Series or array, or a dict of these)" + _HINT_EXTRACT
_SUPPORTED = "numbers, booleans, strings, categories, dates or datetimes"


def _import_numpy():
    global np
    if np is None:
        np = importlib.import_module("numpy")
    return np


class UnsupportedReturn(Exception):
    """The function returned something that cannot become a table."""


class LoadError(Exception):
    """The job, the data or the user code cannot be loaded."""


class Col:
    """One pyq-frame column: values in their in-memory dtype, optional bool mask."""

    __slots__ = ("name", "type", "values", "mask", "labels", "ordered")

    def __init__(self, name, ctype, values, mask=None, labels=None, ordered=False):
        self.name = name
        self.type = ctype
        self.values = values
        self.mask = mask
        self.labels = labels
        self.ordered = ordered


class Table:
    """A named list of equal-length columns."""

    def __init__(self, name, columns, nrows=None):
        self.name = name
        self.columns = columns
        if nrows is None:
            nrows = len(columns[0].values) if columns else 0
        self.nrows = nrows


# --------------------------------------------------------------------------
# pyq-frame reading and writing (mirrors pyquivalent/frame.py)


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path, obj, **kwargs):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, **kwargs)


def _read_array(directory, name, dtype, nrows):
    if not isinstance(name, str) or name in ("", ".", "..") or os.path.basename(name) != name:
        raise ValueError("invalid file name in manifest: %r" % (name,))
    path = os.path.join(directory, name)
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) != nrows * dtype.itemsize:
        raise ValueError(
            "%s: expected %d bytes, found %d" % (path, nrows * dtype.itemsize, len(raw))
        )
    return np.frombuffer(raw, dtype=dtype).astype(dtype.newbyteorder("="))


def read_frame(directory):
    m = _read_json(os.path.join(directory, "manifest.json"))
    if not isinstance(m, dict) or m.get("format") != FORMAT or m.get("version") != VERSION:
        raise ValueError("%s is not a pyq-frame version %d" % (directory, VERSION))
    nrows = m["nrows"]
    columns = []
    for c in m["columns"]:
        ctype = c["type"]
        if ctype not in _DTYPES:
            raise ValueError("unknown column type %r" % (ctype,))
        values = _read_array(directory, c["file"], np.dtype(_DTYPES[ctype]), nrows)
        mask = None
        if c.get("mask") is not None:
            mask = _read_array(directory, c["mask"], np.dtype("u1"), nrows).astype(bool)
        labels = c.get("labels")
        columns.append(
            Col(
                c["name"],
                ctype,
                values,
                mask,
                list(labels) if labels is not None else None,
                bool(c.get("ordered", False)),
            )
        )
    return Table(m["name"], columns, nrows)


def write_frame(table, directory):
    """Write column files first and manifest.json last (the engine reads JSON only)."""
    os.makedirs(directory, exist_ok=True)
    entries = []
    for i, col in enumerate(table.columns):
        with open(os.path.join(directory, "c%d.bin" % i), "wb") as fh:
            fh.write(np.ascontiguousarray(col.values, dtype=_DTYPES[col.type]).tobytes())
        mask_file = None
        if col.mask is not None:
            mask_file = "c%d.na" % i
            with open(os.path.join(directory, mask_file), "wb") as fh:
                fh.write(np.asarray(col.mask, dtype=np.uint8).tobytes())
        entries.append(
            {
                "name": col.name,
                "type": col.type,
                "file": "c%d.bin" % i,
                "mask": mask_file,
                "labels": list(col.labels) if col.labels is not None else None,
                "ordered": bool(col.ordered),
            }
        )
    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "name": table.name,
        "nrows": table.nrows,
        "columns": entries,
    }
    _write_json(os.path.join(directory, "manifest.json"), manifest)


def write_tables(tables, directory):
    os.makedirs(directory, exist_ok=True)
    for i, table in enumerate(tables):
        write_frame(table, os.path.join(directory, "t%d" % i))
    _write_json(os.path.join(directory, "outputs.json"), {"tables": [t.name for t in tables]})


# --------------------------------------------------------------------------
# Canonical columns and digests


def _col(name, ctype, values, mask=None, labels=None, ordered=False):
    """A canonical column: a mask only if something is missing, masked values zeroed."""
    values = np.array(values, dtype=_NATIVE[ctype])
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.any():
            values[mask] = 0
        else:
            mask = None
    return Col(name, ctype, values, mask, labels, bool(ordered))


def _column_digest(col):
    """SHA-256 over a column's canonical bytes: metadata, values, mask. Every column comes
    from ``_col``, which zeroes masked values, and floats mask every NaN, so the values'
    bytes are already canonical."""
    h = hashlib.sha256()
    meta = [col.name, col.type, col.labels, bool(col.ordered), col.mask is not None]
    h.update(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
    h.update(np.ascontiguousarray(col.values, dtype=_DTYPES[col.type]).tobytes())
    if col.mask is not None:
        h.update(np.asarray(col.mask, dtype=np.uint8).tobytes())
    return h.digest()


def _columns_digest(columns):
    return [_column_digest(c) for c in columns]


def _tables_digest(tables):
    return [(t.name, t.nrows, _columns_digest(t.columns)) for t in tables]


# --------------------------------------------------------------------------
# Conversion of values to columns (shared by the input echo and results)


def _float_col(name, values, mask=None):
    values = np.asarray(values).astype(np.float64)
    nan = np.isnan(values)
    return _col(name, "float64", values, nan if mask is None else (nan | mask))


def _int_col(name, values, mask=None):
    values = np.asarray(values)
    live = values if mask is None else values[~mask]
    if live.size and (int(live.min()) < _INT32_MIN or int(live.max()) > _INT32_MAX):
        return _float_col(name, values, mask)
    if mask is not None and mask.any():
        values = np.where(mask, 0, values)
    return _col(name, "int32", values, mask)


def _bool_col(name, values, mask=None):
    return _col(name, "bool", np.asarray(values, dtype=bool), mask)


def _date_col(name, days, mask=None):
    days = np.asarray(days, dtype=np.int64)
    if mask is not None and mask.any():
        days = np.where(mask, 0, days)
    if days.size and (int(days.min()) < _INT32_MIN or int(days.max()) > _INT32_MAX):
        raise UnsupportedReturn("column %r holds dates outside the supported range" % (name,))
    return _col(name, "date", days, mask)


def _ticks_to_seconds(ticks, per_second):
    """Integer ticks since the epoch -> float64 seconds, rounding only once at the end."""
    ticks = np.asarray(ticks, dtype=np.int64)
    whole = ticks // per_second
    rest = ticks - whole * per_second
    return whole.astype(np.float64) + rest.astype(np.float64) / per_second


def _seconds_to_ns(seconds):
    """Finite float64 seconds -> int64 nanoseconds (nearest)."""
    whole = np.floor(seconds)
    if whole.size and float(np.abs(whole).max()) > 9.2e9:
        raise ValueError("datetime outside the nanosecond range (years 1678-2261)")
    frac = np.rint((seconds - whole) * 1e9).astype(np.int64)
    return whole.astype(np.int64) * 10**9 + frac


def _datetime_col(name, ticks, per_second, mask=None):
    ticks = np.asarray(ticks, dtype=np.int64)
    if mask is not None and mask.any():
        ticks = np.where(mask, 0, ticks)
    return _col(name, "datetime", _ticks_to_seconds(ticks, per_second), mask)


def _datetime64_col(name, arr):
    unit = np.datetime_data(arr.dtype)[0]
    nat = np.isnat(arr)
    if unit in ("Y", "M", "W", "D"):
        return _date_col(name, arr.astype("datetime64[D]").astype(np.int64), nat)
    if unit not in _TICKS_PER_SECOND:
        unit = "ns" if unit in ("ps", "fs", "as") else "s"
        arr = arr.astype("datetime64[%s]" % unit)
    return _datetime_col(name, arr.astype(np.int64), _TICKS_PER_SECOND[unit], nat)


def _string_col(name, codes, labels, mask=None):
    return _col(name, "string", codes, mask, [str(s) for s in labels])


def _is_missing(v):
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(v != v)
    return type(v).__name__ in ("NAType", "NaTType")


def _value_kind(v):
    if isinstance(v, str):
        return "str"
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, (int, np.integer)):
        return "int"
    if isinstance(v, (float, np.floating)):
        return "float"
    if isinstance(v, datetime.datetime):
        return "datetime"
    if isinstance(v, datetime.date):
        return "date"
    return type(v).__name__


def _py_seconds(v):
    if v.tzinfo is None or v.utcoffset() is None:
        v = v.replace(tzinfo=datetime.timezone.utc)
    delta = v - _EPOCH_UTC
    return (delta.days * 86400 + delta.seconds) + delta.microseconds / 1e6


def _object_col(name, values):
    """A 1-D object array of Python values -> column (pure Python, no pandas needed)."""
    items = list(values)
    n = len(items)
    mask = np.zeros(n, dtype=bool)
    kinds = set()
    for i, v in enumerate(items):
        if _is_missing(v):
            mask[i] = True
        else:
            kinds.add(_value_kind(v))
    if not kinds or kinds == {"str"}:  # all-missing columns become strings
        index = {}
        codes = np.zeros(n, dtype=np.int32)
        for i, v in enumerate(items):
            if not mask[i]:
                codes[i] = index.setdefault(str(v), len(index))
        return _string_col(name, codes, list(index), mask)
    live = [None if mask[i] else v for i, v in enumerate(items)]
    if kinds == {"bool"}:
        return _bool_col(name, [bool(v) for v in live], mask)
    if kinds == {"int"}:
        big = [int(v) for v in live if v is not None]
        if big and (min(big) < _INT32_MIN or max(big) > _INT32_MAX):
            return _float_col(name, [np.nan if v is None else float(v) for v in live], mask)
        return _int_col(name, np.array([0 if v is None else int(v) for v in live]), mask)
    if kinds <= {"int", "float"}:
        return _float_col(name, [np.nan if v is None else float(v) for v in live], mask)
    if kinds == {"date"}:
        days = np.array(live, dtype="datetime64[D]").astype(np.int64)
        return _date_col(name, days, mask)
    if kinds == {"datetime"}:
        secs = np.array([0.0 if v is None else _py_seconds(v) for v in live], dtype=np.float64)
        return _col(name, "datetime", secs, mask)
    raise UnsupportedReturn(
        "column %r holds values of type %s; supported: %s"
        % (name, ", ".join("'%s'" % k for k in sorted(kinds)), _SUPPORTED)
    )


def _numpy_column(name, arr):
    arr = np.asarray(arr)
    kind = arr.dtype.kind
    if kind == "f":
        return _float_col(name, arr)
    if kind in "iu":
        return _int_col(name, arr)
    if kind == "b":
        return _bool_col(name, arr)
    if kind == "M":
        return _datetime64_col(name, arr)
    if kind in "OUS":
        return _object_col(name, arr.astype(object))
    raise UnsupportedReturn(
        "column %r has unsupported dtype '%s'; supported: %s" % (name, arr.dtype, _SUPPORTED)
    )


def _column_name(x):
    if isinstance(x, str):
        return x
    if isinstance(x, tuple):
        return "_".join(str(p) for p in x if str(p) != "")
    return str(x)


def _pandas_column(pd, name, s):
    """A pandas Series or Index -> column."""
    dt = s.dtype
    if isinstance(dt, pd.CategoricalDtype):
        cat = s.array
        codes = np.asarray(cat.codes, dtype=np.int64)
        labels = [c if isinstance(c, str) else str(c) for c in cat.categories]
        return _col(name, "category", codes, codes < 0, labels, cat.ordered)
    if isinstance(dt, np.dtype):
        if dt.kind == "O" and pd.api.types.infer_dtype(s, skipna=True) == "string":
            codes, uniques = pd.factorize(s)  # first-appearance order; NA -> -1
            return _string_col(name, codes, list(uniques), codes < 0)
        return _numpy_column(name, s.to_numpy())
    if isinstance(dt, pd.DatetimeTZDtype):
        naive = pd.Series(s).dt.tz_convert("UTC").dt.tz_localize(None)
        return _numpy_column(name, naive.to_numpy())
    mask = np.asarray(pd.isna(s), dtype=bool)
    if pd.api.types.is_bool_dtype(dt):
        return _bool_col(name, s.to_numpy(dtype=bool, na_value=False), mask)
    if pd.api.types.is_integer_dtype(dt):
        values = s.to_numpy(dtype=np.float64, na_value=np.nan)
        live = values[~mask]
        if live.size and (live.min() < _INT32_MIN or live.max() > _INT32_MAX):
            return _float_col(name, values, mask)
        return _col(name, "int32", np.where(mask, 0.0, values), mask)
    if pd.api.types.is_float_dtype(dt):
        return _float_col(name, s.to_numpy(dtype=np.float64, na_value=np.nan), mask)
    if pd.api.types.is_string_dtype(dt):
        codes, uniques = pd.factorize(s)
        return _string_col(name, codes, list(uniques), codes < 0)
    raise UnsupportedReturn(
        "column %r has unsupported dtype '%s'; supported: %s" % (name, dt, _SUPPORTED)
    )


def _pandas_index_columns(pd, index):
    """Key columns for a pandas index. An unnamed integer index (RangeIndex or any other
    integer Index without a name) is positional and gives none, so the schema does not
    depend on whether pandas happened to keep a RangeIndex."""
    if isinstance(index, pd.MultiIndex):
        out = []
        for i in range(index.nlevels):
            level = index.names[i]
            name = _column_name(level) if level is not None else "index_%d" % i
            out.append(_pandas_column(pd, name, index.get_level_values(i)))
        return out
    if index.name is None:
        if pd.api.types.is_integer_dtype(index.dtype):
            return []
        return [_pandas_column(pd, "index", index)]
    return [_pandas_column(pd, _column_name(index.name), index)]


def _pandas_frame_columns(pd, df):
    out = _pandas_index_columns(pd, df.index)
    for j in range(df.shape[1]):
        out.append(_pandas_column(pd, _column_name(df.columns[j]), df.iloc[:, j]))
    return out


def _polars_column(pl, name, s):
    dt = s.dtype
    null = s.is_null().to_numpy()
    enum = getattr(pl, "Enum", None)
    if dt.is_float():
        values = s.cast(pl.Float64).fill_null(float("nan")).to_numpy()
        return _float_col(name, values, null)
    if dt.is_integer():
        return _int_col(name, s.fill_null(0).to_numpy(), null)
    if dt == pl.Boolean:
        return _bool_col(name, s.fill_null(False).to_numpy(), null)
    if enum is not None and isinstance(dt, enum):
        labels = [str(c) for c in dt.categories.to_list()]
        codes = s.to_physical().fill_null(0).to_numpy()
        return _col(name, "category", codes, null, labels, False)
    if dt == pl.Categorical or dt == pl.Utf8:
        strings = s.cast(pl.Utf8)
        if dt == pl.Categorical:
            labels = sorted(strings.drop_nulls().unique().to_list())
            ctype = "category"
        else:
            labels = strings.drop_nulls().unique(maintain_order=True).to_list()
            ctype = "string"
        if enum is None:
            return _object_col(name, np.array(strings.to_list(), dtype=object))
        codes = strings.cast(enum(labels)).to_physical().fill_null(0).to_numpy()
        return _col(name, ctype, codes, null, labels, False)
    if dt == pl.Date:
        return _date_col(name, s.to_physical().fill_null(0).to_numpy(), null)
    if isinstance(dt, pl.Datetime):
        per_second = _TICKS_PER_SECOND[dt.time_unit or "us"]
        return _datetime_col(name, s.to_physical().fill_null(0).to_numpy(), per_second, null)
    if dt == pl.Null:
        return _col(name, "string", np.zeros(len(s)), np.ones(len(s), dtype=bool), [])
    raise UnsupportedReturn(
        "column %r has unsupported type '%s'; supported: %s" % (name, dt, _SUPPORTED)
    )


def _scalar_array(obj):
    if isinstance(obj, np.generic):
        return np.asarray(obj).reshape(1)
    arr = np.array([obj])
    return arr if arr.dtype.kind in "biuf" else np.array([obj], dtype=object)


def _matrix_columns(arr):
    """2-D array -> long format: row-major, 1-based int32 positions, float64 value."""
    nrow, ncol = arr.shape
    rows = np.repeat(np.arange(1, nrow + 1), ncol)
    cols = np.tile(np.arange(1, ncol + 1), nrow)
    flat = arr.reshape(-1)
    value = _float_col("value", flat) if flat.dtype.kind in "biuf" else _numpy_column("value", flat)
    return [_col("row", "int32", rows), _col("col", "int32", cols), value]


def _describe_unsupported(obj):
    if obj is None:
        return "None"
    if isinstance(obj, dict) and not obj:
        return "an empty dict"
    return "an object of type '%s'" % type(obj).__name__


def _to_columns(obj):
    """One returned item -> list of columns, or None if it is not a table-like value."""
    pd = sys.modules.get("pandas")
    pl = sys.modules.get("polars")
    if pd is not None:
        if isinstance(obj, pd.DataFrame):
            return _pandas_frame_columns(pd, obj)
        if isinstance(obj, pd.Series):
            return _pandas_index_columns(pd, obj.index) + [_pandas_column(pd, "value", obj)]
    if pl is not None:
        if isinstance(obj, pl.DataFrame):
            return [_polars_column(pl, s.name, s) for s in obj.get_columns()]
        if isinstance(obj, pl.Series):
            return [_polars_column(pl, "value", obj)]
    if isinstance(obj, np.ndarray):
        if obj.ndim == 2:
            return _matrix_columns(obj)
        if obj.ndim > 2:
            raise UnsupportedReturn("returned a %d-dimensional array; %s" % (obj.ndim, _HINT))
        return [_numpy_column("value", obj.reshape(-1))]
    if isinstance(obj, (bool, int, float, str, np.generic)):
        return [_numpy_column("value", _scalar_array(obj))]
    return None


def _check_unique_columns(table):
    seen = set()
    for col in table.columns:
        if col.name in seen:
            raise UnsupportedReturn(
                "table %r has more than one column named %r; column names, index levels "
                "included, must be unique" % (table.name, col.name)
            )
        seen.add(col.name)
    return table


def convert_result(result):
    """The function's return value -> list of Tables (a dict gives one table per item)."""
    if isinstance(result, dict) and result:
        tables = []
        for key, item in result.items():
            name = _column_name(key)
            if any(t.name == name for t in tables):
                raise UnsupportedReturn(
                    "returned more than one table named %r; table names must be unique" % name
                )
            cols = _to_columns(item)
            if cols is None:
                raise UnsupportedReturn(
                    "returned a dict whose item %r is %s; %s"
                    % (name, _describe_unsupported(item), _HINT)
                )
            tables.append(_check_unique_columns(Table(name, cols)))
        return tables
    cols = _to_columns(result)
    if cols is None:
        raise UnsupportedReturn("returned %s; %s" % (_describe_unsupported(result), _HINT))
    return [_check_unique_columns(Table("result", cols))]


# --------------------------------------------------------------------------
# Native frames for the user's function


def _label_values(col):
    """Codes + labels -> object array of str, None where missing."""
    labels = col.labels or []
    lut = np.empty(len(labels) + 1, dtype=object)
    for i, s in enumerate(labels):
        lut[i] = s
    lut[len(labels)] = None
    codes = col.values.astype(np.intp)
    if col.mask is not None:
        codes = np.where(col.mask, len(labels), codes)
    return lut[codes]


def _missing(col):
    return col.mask if col.mask is not None and col.mask.any() else None


def _datetime_ns(col, missing):
    seconds = col.values.astype(np.float64)
    bad = ~np.isfinite(seconds)
    if missing is not None:
        bad |= missing
    ns = _seconds_to_ns(np.where(bad, 0.0, seconds))
    ns[bad] = _NAT
    return ns


def _pandas_series(pd, col):
    values, missing, t = col.values, _missing(col), col.type
    if t == "float64" or (t == "int32" and missing is not None):
        out = values.astype(np.float64)
        if missing is not None:
            out[missing] = np.nan
        return pd.Series(out, dtype=np.float64)
    if t == "int32":
        return pd.Series(values.astype(np.int32), dtype=np.int32)
    if t == "bool":
        flags = values.astype(bool)
        if missing is None:
            return pd.Series(flags, dtype=bool)
        obj = flags.astype(object)
        obj[missing] = None
        return pd.Series(obj, dtype=object)
    if t == "category":
        codes = values.astype(np.int64)
        if missing is not None:
            codes[missing] = -1
        cats = pd.Index(list(col.labels or []), dtype=object)
        return pd.Series(pd.Categorical.from_codes(codes, categories=cats, ordered=col.ordered))
    if t == "string":
        return pd.Series(_label_values(col), dtype=object)
    if t == "date":
        dates = values.astype(np.int64).astype("datetime64[D]").astype(object)
        if missing is not None:
            dates[missing] = None
        return pd.Series(dates, dtype=object)
    if t == "datetime":
        ns = _datetime_ns(col, missing)
        return pd.Series(ns.view("datetime64[ns]")).dt.tz_localize("UTC")
    raise ValueError("unknown column type %r" % (t,))


def _polars_series(pl, col):
    values, missing, t, name = col.values, _missing(col), col.type, col.name
    if t == "category":
        strings = pl.Series(name, _label_values(col).tolist(), dtype=pl.Utf8)
        return strings.cast(pl.Enum(list(col.labels or [])))
    if t == "string":
        return pl.Series(name, _label_values(col).tolist(), dtype=pl.Utf8)
    # Nulls are set on the physical series, then dates and datetimes are cast: older
    # polars (1.9) cannot set nulls on a Date or Datetime series.
    null, logical = missing, None
    if t == "float64":
        s = pl.Series(name, values.astype(np.float64), dtype=pl.Float64)
    elif t == "int32":
        s = pl.Series(name, values.astype(np.int32), dtype=pl.Int32)
    elif t == "bool":
        s = pl.Series(name, values.astype(bool), dtype=pl.Boolean)
    elif t == "date":
        s, logical = pl.Series(name, values.astype(np.int32), dtype=pl.Int32), pl.Date
    elif t == "datetime":
        ns = _datetime_ns(col, missing)
        nat = ns == _NAT
        null = nat if nat.any() else None
        ns[nat] = 0
        s, logical = pl.Series(name, ns, dtype=pl.Int64), pl.Datetime("ns", "UTC")
    else:
        raise ValueError("unknown column type %r" % (t,))
    if null is not None:
        s = s.set(pl.Series(null), None)
    return s if logical is None else s.cast(logical)


def to_native(kind, lib, table):
    if kind == "pandas":
        data = {}
        for j, col in enumerate(table.columns):
            data[j] = _pandas_series(lib, col)
        df = lib.DataFrame(data, index=lib.RangeIndex(table.nrows))
        df.columns = [c.name for c in table.columns]
        return df
    return lib.DataFrame([_polars_series(lib, c) for c in table.columns])


def _fresh_copy(kind, frame):
    return frame.copy(deep=True) if kind == "pandas" else frame.clone()


# --------------------------------------------------------------------------
# run: the protocol session


def _timer_resolution_ns():
    """The smallest positive step between consecutive clock reads: at least 1000 reads,
    then on until the clock ticks, for at most 2 s."""
    best = count = 0
    start = prev = time.perf_counter_ns()
    while True:
        cur = time.perf_counter_ns()
        delta = cur - prev
        if delta > 0 and (best == 0 or delta < best):
            best = delta
        prev = cur
        count += 1
        if count >= 1000 and (best > 0 or cur - start > 2 * 10**9):
            return best


def _exception_message(exc):
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def _exec_file(path, module_name):
    """Execute a code file in a fresh module namespace; return the module."""
    with open(path, "rb") as fh:
        source = fh.read()
    code = compile(source, path, "exec")
    module = types.ModuleType(module_name)
    module.__file__ = path
    sys.modules[module_name] = module
    exec(code, module.__dict__)
    return module


class Session:
    def __init__(self, job):
        self.kind = job["frame"]
        self.stochastic = job["stochastic"]
        self.seed = job["seed"]
        echo_dir = os.path.abspath(job["echo_dir"])
        self.variant_root = os.path.dirname(echo_dir)
        self.first_digest = None
        self.variants = 0
        self.input_checked = False

        timer_resolution_ns = _timer_resolution_ns()
        try:
            lib = importlib.import_module(self.kind)
        except ImportError as exc:
            raise LoadError(
                "frame %r needs %s, which is not importable: %s" % (self.kind, self.kind, exc)
            ) from exc
        t0 = time.perf_counter_ns()
        table = read_frame(job["data_dir"])
        self.master = to_native(self.kind, lib, table)
        data_load_ns = time.perf_counter_ns() - t0

        echo = Table(table.name, convert_result(self.master)[0].columns)
        if job.get("write_echo", True):  # only a side's first process writes its echo
            write_frame(echo, echo_dir)
        self.echo_digest = _columns_digest(echo.columns)
        del table, echo

        t0 = time.perf_counter_ns()
        module = _exec_file(job["code_file"], "pyq_user")
        code_load_ns = time.perf_counter_ns() - t0
        run = getattr(module, "run", None)
        if not callable(run):
            raise LoadError("the code must define a function run(data)")
        self.run = run
        # extract(result), if the code defines one (an imported name doesn't count), turns
        # what run returned into tables, after the timed calls and timed on its own.
        extract = getattr(module, "extract", None)
        own = callable(extract) and getattr(extract, "__module__", None) == module.__name__
        if callable(extract) and not own:
            sys.stderr.write(
                "pyquivalent: extract is imported, or made by a function such as "
                "functools.partial, so it is not used; wrap it to use it: "
                "def extract(result): return f(result)\n"
            )
        self.extract = extract if own else None
        # While run or extract runs, every warning Python shows is also noted: what the
        # side's own filters hide is not noted, and warnings raised while loading or by the
        # harness's own conversions stay in the log only.
        self.noting = False
        self.warnings_seen = []
        self.warnings_new = []
        self.warnings_capped = False
        _note_shown_warnings(self)
        self.ready = {
            "event": "ready",
            "timer_resolution_ns": timer_resolution_ns,
            "data_load_ns": data_load_ns,
            "code_load_ns": code_load_ns,
        }

    def note_warning(self, category, message):
        name = getattr(category, "__name__", "Warning")
        text = " ".join(("%s: %s" % (name, message)).split())
        if len(text) > WARNING_CHARS:
            text = text[: WARNING_CHARS - 3] + "..."
        if text in self.warnings_seen:
            return
        if len(self.warnings_seen) >= MAX_WARNINGS:
            self.warnings_capped = True
            return
        self.warnings_seen.append(text)
        self.warnings_new.append(text)

    def take_warnings(self):
        """The warnings noted since the last call event."""
        new, self.warnings_new = self.warnings_new, []
        return new

    def _modified(self, copy):
        try:
            cols = convert_result(copy)[0].columns
        except Exception:  # the function put something unconvertible into its input
            return True
        return _columns_digest(cols) != self.echo_digest

    def call(self, cmd):
        n, save = cmd.get("n"), cmd.get("save", "")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            return _protocol_error("'n' must be a positive integer")
        if not isinstance(save, str):
            return _protocol_error("'save' must be a string")

        copies = [_fresh_copy(self.kind, self.master) for _ in range(n)]
        gc.collect()  # before every sample, on both sides
        run, seed, result = self.run, self.seed, None
        self.noting = True
        try:
            if self.stochastic:
                w0 = time.perf_counter_ns()
                for data in copies:
                    random.seed(seed)
                    np.random.seed(seed)
                    result = run(data)
                w1 = time.perf_counter_ns()
            else:
                w0 = time.perf_counter_ns()
                for data in copies:
                    result = run(data)
                w1 = time.perf_counter_ns()
        except (Exception, SystemExit) as exc:
            return _error_event("call", "exception", exc, traceback.format_exc())
        finally:
            self.noting = False

        modified = None  # checked before extract runs: what extract does is not the call's
        if not self.input_checked:
            self.input_checked = True
            modified = self._modified(copies[0])
        extract_ns, phase, prefix = None, "call", ""
        if self.extract is not None:
            phase, prefix = "extract", "extract(result) "
            self.noting = True
            try:
                e0 = time.perf_counter_ns()
                result = self.extract(result)
                extract_ns = time.perf_counter_ns() - e0
            except (Exception, SystemExit) as exc:
                return _error_event("extract", "exception", exc, traceback.format_exc())
            finally:
                self.noting = False
        try:
            tables = convert_result(result)
        except UnsupportedReturn as exc:
            msg = str(exc).replace(_HINT_EXTRACT, "") if prefix else str(exc)
            return _error_event(phase, "unsupported", prefix + msg, None)
        except Exception as exc:
            msg = "could not convert the returned value: %s" % _exception_message(exc)
            return _error_event(phase, "unsupported", prefix + msg, traceback.format_exc())
        del result

        digest = _tables_digest(tables)
        if self.first_digest is None:
            self.first_digest = digest
        same = digest == self.first_digest
        if save:
            write_tables(tables, save)
        variant_dir = None
        if not same and self.variants < MAX_VARIANTS:
            target = os.path.join(self.variant_root, "variant_%d" % (self.variants + 1))
            write_tables(tables, target)
            self.variants += 1  # counted only once the write has succeeded
            variant_dir = target
        return {
            "event": "result",
            "wall_ns": w1 - w0,
            "extract_ns": extract_ns,
            "same_as_first": same,
            "variant_dir": variant_dir,
            "modified_input": modified,
            "warnings": self.take_warnings(),
            "warnings_capped": self.warnings_capped,
        }


def _note_shown_warnings(session):
    """Note each warning Python shows while ``session.noting``, then show it as before
    (stderr)."""
    shown = warnings.showwarning

    def show(
        message: Any,
        category: Any,
        filename: Any,
        lineno: Any,
        file: Any = None,
        line: Any = None,
    ) -> None:
        if session.noting:
            with contextlib.suppress(Exception):  # noting never changes what the code does
                session.note_warning(category, message)
        shown(message, category, filename, lineno, file, line)

    # replacing showwarning is the documented hook; the stub declares it a plain function
    warnings.showwarning = show  # ty: ignore[invalid-assignment]


def _error_event(phase, kind, exc, tb):
    message = exc if isinstance(exc, str) else _exception_message(exc)
    event = {"event": "error", "phase": phase}
    if kind is not None:
        event["kind"] = kind
    event["message"] = message
    event["traceback"] = tb
    return event


def _protocol_error(message):
    return _error_event("protocol", None, message, None)


def _claim_channels():
    """Keep private duplicates of stdin/stdout for the protocol; divert fds 0 and 1."""
    sys.stdout.flush()
    out_fd = os.dup(1)
    in_fd = os.dup(0)
    if os.name == "nt":
        msvcrt = importlib.import_module("msvcrt")
        msvcrt.setmode(out_fd, os.O_BINARY)
        msvcrt.setmode(in_fd, os.O_BINARY)
    proto_out = os.fdopen(out_fd, "w", encoding="utf-8", errors="backslashreplace", newline="\n")
    proto_in = os.fdopen(in_fd, "r", encoding="utf-8", errors="replace")
    os.dup2(2, 1)  # C-level writes to fd 1 now land on stderr
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)  # user code cannot consume protocol commands
    os.close(null_fd)
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stdout = sys.stderr
    return proto_in, proto_out


def cmd_run(job_path):
    proto_in, proto_out = _claim_channels()

    def emit(event):
        # ensure_ascii: the wire is pure ASCII (non-ASCII text travels as JSON \u escapes)
        line = json.dumps(event, separators=(",", ":"), ensure_ascii=True)
        proto_out.write(PREFIX + line + "\n")
        proto_out.flush()

    try:
        _import_numpy()  # after the channel is claimed, so a failure is a load error
        session = Session(_read_json(job_path))  # written by the engine
    except (Exception, SystemExit) as exc:
        emit(_error_event("load", None, exc, traceback.format_exc()))
        return LOAD_ERROR_EXIT
    emit(session.ready)

    while True:
        line = proto_in.readline()
        if not line:
            return 0  # the engine closed stdin
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except ValueError as exc:
            emit(_protocol_error("command is not JSON: %s" % exc))
            continue
        name = cmd.get("cmd") if isinstance(cmd, dict) else None
        if name == "exit":
            emit({"event": "bye"})
            return 0
        if name == "call":
            try:
                emit(session.call(cmd))
            except Exception as exc:  # a harness failure, e.g. writing outputs
                emit(_error_event("call", "harness", exc, traceback.format_exc()))
            continue
        emit(_protocol_error("unknown command %r" % (name,)))


# --------------------------------------------------------------------------
# describe


def _blas_info():
    try:
        config = np.show_config(mode="dicts")
    except Exception:
        return None
    if not isinstance(config, dict):
        return None
    blas = config.get("Build Dependencies", {}).get("blas")
    return blas if isinstance(blas, dict) else None


def _threadpool_info():
    try:
        threadpoolctl = importlib.import_module("threadpoolctl")
    except ImportError:
        return None
    try:
        return threadpoolctl.threadpool_info()
    except Exception:
        return None


def cmd_describe(out_path):
    _import_numpy()
    try:
        current_locale = locale.setlocale(locale.LC_ALL, None)
    except locale.Error:
        current_locale = ""
    info = {
        "lang_version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "blas": _blas_info(),
        "threadpool_info": _threadpool_info(),
        "locale": current_locale,
    }
    _write_json(out_path, info, indent=2, default=str)
    return 0


def main(argv):
    if len(argv) == 3 and argv[1] == "run":
        return cmd_run(argv[2])
    if len(argv) == 3 and argv[1] == "describe":
        return cmd_describe(argv[2])
    sys.stderr.write(__doc__ or "")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
