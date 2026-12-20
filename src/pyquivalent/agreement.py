"""Agreement: how well two aligned outputs agree, as a degree.

Cells are classed first (missing, infinities, NaN, finite); only finite pairs get digits,
``-log10(|a-b| / max(|a|, |b|, TAU * scale))`` capped at ``DIGITS_CAP``. Nothing here
decides pass or fail.

Class rules: a NaN against anything but NaN counts as ``one_missing`` (NaN is a missing
marker, though harnesses normally mask it). ``identical`` counts every pair that agrees
exactly: bitwise-equal finite pairs, equal infinities, NaN pairs and both-missing pairs.

**Cells without digits.** A numeric column's ``not_comparable`` counts the cells whose
values could not be compared: ``one_missing`` plus ``diff_inf``. A column with such cells
is listed in the report's ``not_comparable`` and raises the outcome
``values_not_comparable``. Cells missing on both sides, or the same infinity on both, are
identical, not incomparable: they raise nothing. Digits never stand alone: the headline
counts its pool's ``cells``, those ``with_digits``, those ``not_comparable`` (naming the
columns) and those ``agreeing_without_digits`` (missing, NaN or the same infinity on both
sides). With no finite pair in the pool its digits are None, with a ``reason``: values
that could not be compared, or none finite on either side.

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

from .align import DERIVED_COLUMNS, PRIMARY_COLUMNS, AlignedTable, AlignmentReport, align
from .config import DIGITS_CAP, P_VALUE_CLIP, TAU
from .frame import Column, Frame
from .submission import CompareSpec

_CLASS_KEYS = ("both_missing", "one_missing", "same_inf", "diff_inf", "both_nan", "finite")
NOT_COMPARABLE = "values_not_comparable"  # the outcome for cells without digits
WORST_ROWS = 5  # rows kept per numeric column for the record's extracts
NO_PRIMARY = "no comparable primary values"
NO_VALUES = "no comparable values"
NO_FINITE_PRIMARY = "no finite primary values on either side"
NO_FINITE_VALUES = "no finite values on either side"
_AGREEING = ("both_missing", "same_inf", "both_nan")
# Outcomes after which a self-comparison means nothing (the outputs are not the same shape).
_BENIGN = frozenset({"aligned_by_position", "ambiguous_terms", "order_differs"})


def _num(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _key(key: tuple | None) -> list[str] | None:
    return None if key is None else [str(k) for k in key]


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
    mismatches: int = 0  # exact columns only
    not_comparable: int = 0  # numeric columns only: one_missing + diff_inf
    # numeric columns only: (row, digits) of up to WORST_ROWS rows below the cap, fewest
    # digits first; for the record's extracts, not part of to_json
    worst_rows: tuple[tuple[int, float], ...] = field(default=(), repr=False)

    @property
    def incomparable(self) -> bool:
        """A numeric column with cells that could not be compared."""
        return self.kind == "numeric" and self.not_comparable > 0

    def to_json(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "kind": self.kind,
            "derived": self.derived,
            "n": self.n,
            "identical": self.identical,
            "worst": _num(self.worst),
            "worst_key": _key(self.worst_key),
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
            "se_scale_worst_key": _key(self.se_scale_worst_key),
        }


@dataclass
class AgreementReport:
    tables: list[TableAgreement]
    # {"digits", "table", "column", "key", "exact_mismatches", "basis", "cells",
    #  "with_digits", "not_comparable", "not_comparable_columns",
    #  "agreeing_without_digits", "reason"} or None
    headline: dict | None

    def not_comparable(self) -> list[dict[str, Any]]:
        """The numeric columns with cells that could not be compared."""
        return [
            {"table": t.table, "column": c.column, "cells": c.not_comparable,
             "finite": c.cells.get("finite", 0)}
            for t in self.tables
            for c in t.columns
            if c.incomparable
        ]  # fmt: skip

    def outcomes(self) -> list[str]:
        return [NOT_COMPARABLE] if self.not_comparable() else []

    def to_json(self) -> dict[str, Any]:
        h = self.headline
        return {
            "tables": [t.to_json() for t in self.tables],
            "headline": None if h is None else {**h, "digits": _num(h["digits"])},
            "not_comparable": self.not_comparable(),
            "outcomes": self.outcomes(),
        }


class SelfAgreement(NamedTuple):
    """Two outputs of one side: the fewest digits over their finite pairs (None when there
    is none, or when ``blocked``), and the cells without digits (``not_comparable``)."""

    digits: float | None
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


def _split(
    a: np.ndarray, a_mask: np.ndarray | None, b: np.ndarray, b_mask: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Boolean masks of each cell class. Values under a mask are never read."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ma, mb = _mask(a_mask, a.shape[0]), _mask(b_mask, b.shape[0])
    live = ~ma & ~mb
    with np.errstate(invalid="ignore"):
        a_nan, b_nan = np.isnan(a) & ~ma, np.isnan(b) & ~mb
        a_inf, b_inf = np.isinf(a) & ~ma, np.isinf(b) & ~mb
        same_inf = a_inf & b_inf & (a == b)
        return {
            "both_missing": ma & mb,
            "one_missing": (ma ^ mb) | (live & (a_nan ^ b_nan)),
            "same_inf": same_inf,
            "diff_inf": live & (a_inf | b_inf) & ~same_inf & ~a_nan & ~b_nan,
            "both_nan": live & a_nan & b_nan,
            "finite": live & ~a_nan & ~b_nan & ~a_inf & ~b_inf,
        }


def cell_classes(
    a: np.ndarray, a_mask: np.ndarray | None, b: np.ndarray, b_mask: np.ndarray | None
) -> dict[str, int]:
    parts = _split(a, a_mask, b, b_mask)
    return {k: int(parts[k].sum()) for k in _CLASS_KEYS}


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
    cells = {k: int(parts[k].sum()) for k in _CLASS_KEYS}
    fin = parts["finite"]
    fa, fb = a[fin], b[fin]
    derived = name in DERIVED_COLUMNS
    if derived:
        fa, fb = np.clip(fa, *P_VALUE_CLIP), np.clip(fb, *P_VALUE_CLIP)
    identical = (
        int((a[fin] == b[fin]).sum())
        + cells["same_inf"]
        + cells["both_nan"]
        + cells["both_missing"]
    )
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
    return ColumnAgreement(
        name, "numeric", derived, int(a.shape[0]), identical, worst, worst_key, p10, p50, p90,
        cells, not_comparable=cells["one_missing"] + cells["diff_inf"], worst_rows=rows,
    )  # fmt: skip


def _exact_column(name: str, ca: Column, cb: Column) -> ColumnAgreement:
    """``align`` encodes both sides of an exact column over one label table, so equal
    values have equal codes."""
    n = int(ca.values.shape[0])
    ma, mb = _mask(ca.mask, n), _mask(cb.mask, n)
    both_missing = int((ma & mb).sum())
    one_missing = int((ma ^ mb).sum())
    equal = int(((ca.values == cb.values) & ~ma & ~mb).sum())
    different = n - both_missing - one_missing - equal
    cells = {
        "both_missing": both_missing,
        "one_missing": one_missing,
        "equal": equal,
        "different": different,
    }
    identical = equal + both_missing
    return ColumnAgreement(
        name, "exact", name in DERIVED_COLUMNS, n, identical, None, None, None, None, None, cells,
        mismatches=n - identical,
    )  # fmt: skip


def _se_scale(t: AlignedTable) -> tuple[float | None, tuple | None]:
    est, se = PRIMARY_COLUMNS
    if any(c not in t.value_columns or t.value_kinds.get(c) != "numeric" for c in (est, se)):
        return None, None
    ea, eb = t.a[est], t.b[est]
    sa, sb = t.a[se], t.b[se]
    xa, xb = np.asarray(ea.values, np.float64), np.asarray(eb.values, np.float64)
    ya, yb = np.asarray(sa.values, np.float64), np.asarray(sb.values, np.float64)
    ok = ~(_mask(ea.mask, len(xa)) | _mask(eb.mask, len(xa)))
    ok &= ~(_mask(sa.mask, len(xa)) | _mask(sb.mask, len(xa)))
    with np.errstate(invalid="ignore", over="ignore"):
        ok &= np.isfinite(xa) & np.isfinite(xb) & np.isfinite(ya) & np.isfinite(yb)
        ok &= (ya > 0) & (yb > 0)
    if not ok.any():
        return None, None
    idx = np.flatnonzero(ok)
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
    """The worst case over the primary columns (``estimate``, ``std_error``) when any is
    compared, otherwise over every compared non-derived numeric column; never a fallback
    from the first pool to the second. None when the pool is empty. Its counts say how
    many of the pool's cells had digits, how many could not be compared and how many agree
    without digits; with no finite pair at all, ``digits`` is None and ``reason`` says
    why."""
    numeric = [
        (c, t.table) for t in tables for c in t.columns if c.kind == "numeric" and not c.derived
    ]
    primary = [x for x in numeric if x[0].column in PRIMARY_COLUMNS]
    pool, basis = (primary, "primary") if primary else (numeric, "all")
    if not pool:
        return None
    flagged = list(dict.fromkeys(c.column for c, _ in pool if c.incomparable))
    head: dict[str, Any] = {
        "digits": None,
        "table": None,
        "column": None,
        "key": None,
        "exact_mismatches": sum(c2.mismatches for t in tables for c2 in t.columns),
        "basis": basis,
        "cells": sum(c.n for c, _ in pool),
        "with_digits": sum(c.cells.get("finite", 0) for c, _ in pool),
        "not_comparable": sum(c.not_comparable for c, _ in pool),
        "not_comparable_columns": flagged,
        "agreeing_without_digits": sum(c.cells.get(k, 0) for c, _ in pool for k in _AGREEING),
        "reason": None,
    }
    scored = [x for x in pool if x[0].worst is not None]
    if not scored:
        primary_pool = basis == "primary"
        if head["not_comparable"]:
            head["reason"] = NO_PRIMARY if primary_pool else NO_VALUES
        else:
            head["reason"] = NO_FINITE_PRIMARY if primary_pool else NO_FINITE_VALUES
        return head
    c, table = min(scored, key=lambda x: x[0].worst)
    head.update(digits=c.worst, table=table, column=c.column, key=_key(c.worst_key))
    return head


def compare(report: AlignmentReport) -> AgreementReport:
    tables = [_table(t) for t in report.tables]
    return AgreementReport(tables, _headline(tables))


def self_agreement(
    first: Mapping[str, Frame], other: Mapping[str, Frame], spec: CompareSpec
) -> SelfAgreement:
    """Two outputs of the same side, over all compared numeric value columns (derived ones
    included): the fewest digits over their finite pairs, and the cells that could not be
    compared (one output missing a value the other has, or infinities that differ).
    ``digits`` is None when no finite pair was compared, or when the alignment had
    blocking outcomes (``blocked``)."""
    rep = align(first, other, spec=spec, data=None)
    if any(o not in _BENIGN for o in rep.outcomes):
        return SelfAgreement(None, 0, True)
    cols = [c for t in compare(rep).tables for c in t.columns if c.kind == "numeric"]
    worst = [c.worst for c in cols if c.worst is not None]
    return SelfAgreement(min(worst) if worst else None, sum(c.not_comparable for c in cols), False)
