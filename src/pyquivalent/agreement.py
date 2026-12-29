"""Agreement: how well two aligned outputs agree, as a degree.

Cells are classed first (missing, infinite, finite; a NaN is missing). Finite pairs get digits,
``-log10(|a-b| / max(|a|, |b|, TAU * scale))`` capped at ``DIGITS_CAP``. Nothing here
decides pass or fail.

**Infinities.** The formula is undefined when a or b is infinite. The same infinity on
both sides agrees exactly. A number against an infinity, or infinities of opposite sign,
count as an infinite difference: ``-inf`` digits, written ``"-inf"`` in JSON
(``digits_json``). A column's percentiles cover its finite pairs only.

**Values that cannot be compared.** No difference can be computed for a value missing on
one side only. The same goes for a column, row or table on one side only and for numbers
against text.
``AgreementReport.not_comparable`` lists them all, one entry per column and kind:
``{kind, table, column, key, count, a, b}``. The kinds are

- ``value``: ``count`` cells of a compared column that the same side is missing; ``key`` is
  the first one's row, ``a`` and ``b`` its two cells (None: missing);
- ``column``, ``table``: on one side only; ``a`` and ``b`` are how many output values
  each side has there (None: absent);
- ``row``: ``count`` rows on one side only, the first being ``key``; ``a`` and ``b`` as above;
- ``type``: a column's two types, which differ in kind;
- ``ambiguous``: a column of a name that two columns of one side map to;
- ``unaligned``: a table whose rows could not be matched at all (its outcomes say why).

Cells missing on both sides are identical and raise nothing.

**Counts.** ``AgreementReport.values`` counts output values, which are all cells but keys
and row labels: how many each side returned (``on_a``, ``on_b``), those ``compared``,
those ``identical`` (equal numbers or text, the same infinity, missing on both sides) and
how many of these were ``missing_on_both`` or ``infinite_on_both``.

**The headline** is the fewest digits over every numeric column except p-values
(``DERIVED_COLUMNS``), whose relative differences say little when they are small. It is
None when no pair of values in these columns has digits.

**Overflow.** A difference too large for float64 (``|a - b|`` = inf for finite a and b)
is computed on the values scaled by the denominator, so digits are always finite: at
least ``-log10(2)``, the value for equal magnitudes of opposite sign. The column scale is
computed the same way when its squares overflow.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np

from .align import DERIVED_COLUMNS, ESTIMATE_COLUMNS, AlignedTable, AlignmentReport, align
from .config import DIGITS_CAP, P_VALUE_FLOOR, TAU
from .frame import Column, Frame
from .submission import CompareSpec

NOT_COMPARABLE = "values_not_comparable"  # the outcome for cells missing on one side only
WORST_ROWS = 5  # finite rows kept per numeric column for the record's extracts
# Outcomes after which a self-comparison means nothing (the outputs are not the same shape).
_BENIGN = frozenset({"aligned_by_position", "ambiguous_terms", "order_differs"})


def _num(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def digits_json(d: float | None) -> float | str | None:
    """Digits for JSON, which has no infinity: ``-inf`` as ``"-inf"``, which ``float``
    and R's ``as.numeric`` read back."""
    return "-inf" if d == -math.inf else _num(d)


def cell_json(v: Any) -> Any:
    """A key or cell value: floats as repr strings, everything else as is."""
    if isinstance(v, np.generic):
        v = v.item()
    return repr(v) if isinstance(v, float) else v


def key_json(key: tuple | None) -> list | None:
    """A row's key; R's whole numbers are floats and read better as integers."""
    if key is None:
        return None
    whole = [isinstance(v, float) and v.is_integer() and abs(v) < 2**53 for v in key]
    return [int(v) if w else cell_json(v) for v, w in zip(key, whole, strict=True)]


@dataclass
class ColumnAgreement:
    column: str
    kind: Literal["numeric", "exact"]
    derived: bool
    n: int
    identical: int
    worst: float | None
    worst_key: tuple | None
    p10: float | None
    p50: float | None
    p90: float | None
    cells: dict[str, int]
    mismatches: int = 0  # exact columns only: values present on both sides that differ
    not_comparable: int = 0  # cells missing on one side only
    # side -> the first row it alone is missing; not part of to_json
    first_missing: dict[str, int] = field(default_factory=dict, repr=False)
    # numeric columns only: (row, digits), fewest digits first: the first row that differs
    # infinitely, then up to WORST_ROWS finite rows below the cap; for the record's
    # extracts, not part of to_json
    worst_rows: tuple[tuple[int, float], ...] = field(default=(), repr=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "kind": self.kind,
            "derived": self.derived,
            "n": self.n,
            "identical": self.identical,
            "worst": digits_json(self.worst),
            "worst_key": key_json(self.worst_key),
            "p10": _num(self.p10),
            "p50": _num(self.p50),
            "p90": _num(self.p90),
            "cells": dict(self.cells),
            "mismatches": self.mismatches,
            "not_comparable": self.not_comparable,
        }


@dataclass
class TableAgreement:
    table: str
    columns: list[ColumnAgreement]
    se_scale_max_z: float | None
    se_scale_worst_key: tuple | None

    def to_json(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "columns": [c.to_json() for c in self.columns],
            "se_scale_max_z": _num(self.se_scale_max_z),
            "se_scale_worst_key": key_json(self.se_scale_worst_key),
        }


@dataclass
class AgreementReport:
    tables: list[TableAgreement]
    headline: dict | None  # {"digits", "table", "column", "key"}
    values: dict[str, int]  # see the module docstring
    not_comparable: list[dict[str, Any]]

    def outcomes(self) -> list[str]:
        return [NOT_COMPARABLE] if any(x["kind"] == "value" for x in self.not_comparable) else []

    def to_json(self) -> dict[str, Any]:
        h = self.headline
        return {
            "tables": [t.to_json() for t in self.tables],
            "headline": None if h is None else {**h, "digits": digits_json(h["digits"])},
            "values": dict(self.values),
            "not_comparable": [dict(x) for x in self.not_comparable],
            "outcomes": self.outcomes(),
        }


class SelfAgreement(NamedTuple):
    """Two outputs of one side: their fewest digits (None when no pair of numbers has any,
    or when ``blocked``), the text cells that differ (``mismatches``) and the cells missing
    in one of them only (``not_comparable``)."""

    digits: float | None
    mismatches: int
    not_comparable: int
    blocked: bool  # the alignment had outcomes after which nothing can be compared


# --------------------------------------------------------------------------
# Cells


def digits(a: np.ndarray, b: np.ndarray, scale: float, tau: float = TAU) -> np.ndarray:
    """Digits of agreement of finite pairs: equal pairs get the cap, others
    ``min(cap, -log10(|a-b| / max(|a|, |b|, tau*scale)))``. A difference that overflows
    float64 is taken on the scaled values, ``|a/denom - b/denom|``, so digits stay finite."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(a.shape, DIGITS_CAP)
    diff = np.flatnonzero(a != b)
    if diff.size:
        x, y = a[diff], b[diff]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            denom = np.maximum(np.maximum(np.abs(x), np.abs(y)), tau * scale)
            ratio = np.abs(x - y) / denom
            over = ~np.isfinite(ratio)
            if over.any():  # |x - y| overflowed; the scaled difference is at most 2
                ratio[over] = np.abs(x[over] / denom[over] - y[over] / denom[over])
            d = -np.log10(ratio)
        out[diff] = np.minimum(d, DIGITS_CAP)
    return out


def _mask(m: np.ndarray | None, n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool) if m is None else np.asarray(m, dtype=bool)


def _missing(ma: np.ndarray, mb: np.ndarray) -> dict[str, np.ndarray]:
    return {"missing_on_both": ma & mb, "missing_on_a": ma & ~mb, "missing_on_b": mb & ~ma}


def _split(
    a: np.ndarray, a_mask: np.ndarray | None, b: np.ndarray, b_mask: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Boolean masks of each cell class. A NaN counts as missing, like a masked cell, whose
    value is never read."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ma = _mask(a_mask, a.shape[0]) | np.isnan(a)
    mb = _mask(b_mask, b.shape[0]) | np.isnan(b)
    infinite = ~ma & ~mb & (np.isinf(a) | np.isinf(b))
    return {
        **_missing(ma, mb),
        "same_infinity": infinite & (a == b),
        "infinite_difference": infinite & (a != b),
        "finite": ~ma & ~mb & ~infinite,
    }


def cell_classes(
    a: np.ndarray, a_mask: np.ndarray | None, b: np.ndarray, b_mask: np.ndarray | None
) -> dict[str, int]:
    parts = _split(a, a_mask, b, b_mask)
    return {k: int(v.sum()) for k, v in parts.items()}


def _first(parts: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Per side, the first row that it alone is missing."""
    found = {s: np.flatnonzero(parts[f"missing_on_{s}"]) for s in ("a", "b")}
    return {s: int(rows[0]) for s, rows in found.items() if rows.size}


# --------------------------------------------------------------------------
# Columns


def _scale(a: np.ndarray, b: np.ndarray) -> float:
    """The RMS of the finite values of both sides, computed on scaled values when the
    squares overflow."""
    pooled = np.concatenate([a, b])
    if not pooled.size:
        return 0.0
    with np.errstate(over="ignore"):
        rms = float(np.sqrt(np.mean(pooled**2)))
    if math.isfinite(rms):
        return rms
    top = float(np.max(np.abs(pooled)))
    return top * float(np.sqrt(np.mean((pooled / top) ** 2)))


def _numeric_column(name: str, ca: Column, cb: Column, keys: list[tuple]) -> ColumnAgreement:
    a = np.asarray(ca.values, dtype=np.float64)
    b = np.asarray(cb.values, dtype=np.float64)
    parts = _split(a, ca.mask, b, cb.mask)
    cells = {k: int(v.sum()) for k, v in parts.items()}
    fin = parts["finite"]
    fa, fb = a[fin], b[fin]
    identical = int((fa == fb).sum()) + cells["same_infinity"] + cells["missing_on_both"]
    derived = name in DERIVED_COLUMNS
    if derived:
        fa, fb = np.maximum(fa, P_VALUE_FLOOR), np.maximum(fb, P_VALUE_FLOOR)
    worst = worst_key = p10 = p50 = p90 = None
    rows: tuple[tuple[int, float], ...] = ()
    if fa.size:
        d = digits(fa, fb, _scale(fa, fb))
        idx = np.flatnonzero(fin)
        order = np.argsort(d, kind="stable")
        worst = float(d[order[0]])
        worst_key = keys[int(idx[order[0]])] if keys else None
        p10, p50, p90 = (float(v) for v in np.percentile(d, [10, 50, 90]))
        rows = tuple((int(idx[j]), float(d[j])) for j in order[:WORST_ROWS] if d[j] < DIGITS_CAP)
    infinite = np.flatnonzero(parts["infinite_difference"])
    if infinite.size:
        i = int(infinite[0])
        worst, worst_key = -math.inf, keys[i] if keys else None
        rows = ((i, -math.inf), *rows)
    return ColumnAgreement(
        name, "numeric", derived, int(a.shape[0]), identical, worst, worst_key, p10, p50, p90,
        cells, not_comparable=cells["missing_on_a"] + cells["missing_on_b"],
        first_missing=_first(parts), worst_rows=rows,
    )  # fmt: skip


def _exact_column(name: str, ca: Column, cb: Column) -> ColumnAgreement:
    """``align`` encodes both sides of an exact column over one label table, so equal
    values have equal codes."""
    n = int(ca.values.shape[0])
    ma, mb = _mask(ca.mask, n), _mask(cb.mask, n)
    equal = (ca.values == cb.values) & ~ma & ~mb
    parts = {**_missing(ma, mb), "equal": equal, "different": ~equal & ~ma & ~mb}
    cells = {k: int(v.sum()) for k, v in parts.items()}
    return ColumnAgreement(
        name, "exact", name in DERIVED_COLUMNS, n, cells["equal"] + cells["missing_on_both"],
        None, None, None, None, None, cells, mismatches=cells["different"],
        not_comparable=cells["missing_on_a"] + cells["missing_on_b"], first_missing=_first(parts),
    )  # fmt: skip


def _se_scale(t: AlignedTable) -> tuple[float | None, tuple | None]:
    """The largest difference between two estimates in units of the larger of their standard
    errors, and its row. None unless it covers every estimate that differs: each needs a
    positive, finite standard error on both sides."""
    est, se = ESTIMATE_COLUMNS
    if any(c not in t.value_columns or t.value_kinds.get(c) != "numeric" for c in (est, se)):
        return None, None
    pairs = _split(t.a[est].values, t.a[est].mask, t.b[est].values, t.b[est].mask)
    errors = _split(t.a[se].values, t.a[se].mask, t.b[se].values, t.b[se].mask)
    xa, xb = (np.asarray(x[est].values, np.float64) for x in (t.a, t.b))
    ya, yb = (np.asarray(x[se].values, np.float64) for x in (t.a, t.b))
    usable = pairs["finite"] & errors["finite"] & (ya > 0) & (yb > 0)
    differs = (pairs["finite"] & (xa != xb)) | pairs["infinite_difference"]
    if not usable.any() or (differs & ~usable).any():
        return None, None
    idx = np.flatnonzero(usable)
    with np.errstate(over="ignore"):
        z = np.abs(xa[idx] - xb[idx]) / np.maximum(ya[idx], yb[idx])
    i = int(np.argmax(z))
    return float(z[i]), (t.key_values[int(idx[i])] if t.key_values else None)


def _table(t: AlignedTable) -> TableAgreement:
    cols: list[ColumnAgreement] = []
    for name in t.value_columns:
        if t.value_kinds.get(name) == "exact":
            cols.append(_exact_column(name, t.a[name], t.b[name]))
        else:
            cols.append(_numeric_column(name, t.a[name], t.b[name], t.key_values))
    z, zkey = _se_scale(t)
    return TableAgreement(t.name, cols, z, zkey)


def _headline(tables: list[TableAgreement]) -> dict | None:
    """The fewest digits over every numeric column but p-values, and where; None when no
    pair of values there has digits."""
    scored = [(c, t.table) for t in tables for c in t.columns if c.worst is not None]
    scored = [x for x in scored if not x[0].derived]
    if not scored:
        return None
    c, table = min(scored, key=lambda x: x[0].worst)
    return {"digits": c.worst, "table": table, "column": c.column, "key": key_json(c.worst_key)}


def _cell(col: Column, i: int) -> str | None:
    """A cell as text: floats as repr strings, None where missing."""
    if col.mask is not None and col.mask[i]:
        return None
    v = col.values[i]
    if col.labels is not None:
        return col.labels[int(v)]
    return None if np.isnan(v) else repr(float(v))


def _entry(kind: str, table: str, a: Any, b: Any, **where: Any) -> dict[str, Any]:
    return {"kind": kind, "table": table, "column": None, "key": None, "count": 1, "a": a, "b": b,
            **where}  # fmt: skip


def _not_comparable(t: AlignedTable, columns: list[ColumnAgreement]) -> list[dict[str, Any]]:
    """What of one table pair could not be compared (see the module docstring)."""

    def on(side: str, n: int) -> dict[str, int | None]:
        """``n`` values on ``side``, none on the other."""
        return {"a": n if side == "a" else None, "b": n if side == "b" else None}

    out = []
    for s, names in (("a", t.only_a_columns), ("b", t.only_b_columns)):
        out += [_entry("column", t.name, **on(s, t.rows[s]), column=n) for n in names]
    for s, names in t.ambiguous.items():
        out += [_entry("ambiguous", t.name, **on(s, t.rows[s]), column=n) for n in names]
    out += [_entry("type", t.name, *kinds, column=n) for n, kinds in t.type_mismatch.items()]
    unmatched = (("a", t.rows_only_a, t.examples_only_a), ("b", t.rows_only_b, t.examples_only_b))
    for s, n, examples in unmatched:
        if n:
            width = t.values[s] // t.rows[s]
            out.append(
                _entry("row", t.name, **on(s, n * width), key=key_json(examples[0]), count=n)
            )
    if not t.key_values and not (t.rows_only_a or t.rows_only_b) and any(t.rows.values()):
        width = t.shared - len(t.type_mismatch)
        a, b = (t.rows[s] * width if t.rows[s] else None for s in ("a", "b"))
        out.append(_entry("unaligned", t.name, a, b))
    for c in columns:
        for s, i in c.first_missing.items():
            a, b = _cell(t.a[c.column], i), _cell(t.b[c.column], i)
            out.append(_entry("value", t.name, a, b, column=c.column,
                              key=key_json(t.key_values[i]),
                              count=c.cells[f"missing_on_{s}"]))  # fmt: skip
    return out


def compare(report: AlignmentReport) -> AgreementReport:
    tables = [_table(t) for t in report.tables]
    lost = [_entry("table", n, k, None) for n, k in report.only_a_tables.items()]
    lost += [_entry("table", n, None, k) for n, k in report.only_b_tables.items()]
    for t, agreement in zip(report.tables, tables, strict=True):
        lost += _not_comparable(t, agreement.columns)
    columns = [c for t in tables for c in t.columns]

    def cells(of: str) -> int:
        return sum(c.cells.get(of, 0) for c in columns)

    values = {
        "compared": sum(c.n - c.not_comparable for c in columns),
        "on_a": sum(t.values["a"] for t in report.tables) + sum(report.only_a_tables.values()),
        "on_b": sum(t.values["b"] for t in report.tables) + sum(report.only_b_tables.values()),
        "identical": sum(c.identical for c in columns),
        "missing_on_both": cells("missing_on_both"),
        "infinite_on_both": cells("same_infinity"),
    }
    return AgreementReport(tables, _headline(tables), values, lost)


def self_agreement(
    first: Mapping[str, Frame], other: Mapping[str, Frame], spec: CompareSpec
) -> SelfAgreement:
    """Two outputs of the same side, p-values included. ``digits`` is None when no pair of
    numbers has digits, or when the alignment had blocking outcomes (``blocked``)."""
    rep = align(first, other, spec=spec, data=None)
    if any(o not in _BENIGN for o in rep.outcomes):
        return SelfAgreement(None, 0, 0, True)
    cols = [c for t in compare(rep).tables for c in t.columns]
    return SelfAgreement(
        min((c.worst for c in cols if c.worst is not None), default=None),
        sum(c.mismatches for c in cols),
        sum(c.not_comparable for c in cols),
        False,
    )
