"""Alignment: line up two sides' output tables before comparing them.

Tables are matched by name, column names are normalised and mapped through the preset's
synonyms, key columns are chosen, term labels are normalised, and rows are matched by key.
Nothing is ever compared by guesswork or dropped silently: every rename is recorded as a
`Mapping_`, unmatched tables, columns and rows are reported, and ambiguity is an outcome.

Before names are mapped, the statistics preset reshapes two matrix forms into the long
(row, col, value) form the harnesses give for a matrix: pandas' ``.stack()`` output
(``index_0``, ``index_1``, ``value``) is renamed, and a wide square table (one label column
whose values are exactly the other, numeric, columns' names, such as ``cov_params()``) is
melted. Both are recorded as mappings (kinds ``column`` and ``melt``).

The statistics preset's ``term`` synonyms apply to text columns only: "coefficient" names
the terms when it holds text and is the estimate when it holds numbers. They also pull
data-derived label columns named ``name``, ``variable`` and the like into the term rules. The
rules act on both sides alike, so this is low risk.

A vector's values and names have no column names of their own. They take those of the other
side's only numeric and only label column (``_name_vector``), recorded as mappings.

Rows are aligned by position only when no keys exist and at most one side has label columns
(string, category or bool, not all missing): bare arrays, or a named vector against a bare
vector. Position alignment is always an outcome.

Every column but the keys holds output values. Without keys, so do all but the columns that
name the rows (``row_labels``): row names, an index or a vector's names, as the harnesses
call them, and a matrix's positions. ``value`` is the harnesses' name for a vector's values
and never a key by itself, so a vector of text is compared like any other.

Outcomes, per table, in the order they can arise:

- ``ambiguous_columns``: two columns on one side map to the same name; neither is compared,
  nor is the other side's column of that name. ``ambiguous`` lists all of them.
- ``different_columns``: some columns exist on one side only.
- ``empty_output`` / ``empty_output_a`` / ``empty_output_b``: zero rows.
- ``key_ambiguous``: a key (declared, or a label column on both sides) is among the
  ambiguous columns; nothing is compared.
- ``key_missing``: declared keys are set, and the table has none of them, or one only on
  one side; nothing is compared.
- ``column_types_differ``: a column's types differ in kind (numbers against anything else,
  or dates against datetimes); it is neither a key nor compared.
- ``no_common_keys``: no keys, but both sides have label columns; nothing is compared.
- ``cannot_align``: no keys and different row counts; nothing is compared.
- ``aligned_by_position``: rows were paired by position.
- ``ambiguous_terms``: a term rule was skipped because it was not one-to-one on a side.
- ``key_types_differ``: a key column is text on one side and a number (say) on the other;
  no row can match.
- ``keys_not_unique``: keys repeat on a side (or match several rows within the float
  tolerance); nothing is compared.
- ``different_rows``: some rows exist on one side only.
- ``no_rows_matched``: keyed alignment matched no row; nothing is compared.
- ``order_differs``: ``order_matters`` is set and matched rows come in a different order.

Report-wide:

- ``table_missing``: a table exists on one side only.
- ``declared_key_unused``: a declared key is in no table on either side.

`AlignmentReport.outcomes` also repeats every table outcome once, so it is a complete summary.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from typing import Any, Literal

import numpy as np

from .frame import Column, Frame
from .names import (
    NUMBER_TYPES,
    TEXT_TYPES,
    TermContext,
    column_names,
    mapped_label,
    normalize_name,
    term_labels,
)
from .submission import CompareSpec

ESTIMATE_COLUMNS = ("estimate", "std_error")
DERIVED_COLUMNS = ("p_value",)

KEY_RTOL = 1e-9  # declared float keys match within this relative tolerance
MAX_EXAMPLES = 5

_NUMERIC, _TEXT = NUMBER_TYPES, TEXT_TYPES
_AUTO_KEY = frozenset({"string", "category", "bool"})
_ROW_NAME = re.compile(r"term|row|col|names?|rownames|index(_\d+)?")

SideName = Literal["a", "b"]
MappingKind = Literal["column", "term", "table", "melt"]
_Record = Callable[[SideName, MappingKind, str, str], None]


@dataclass
class Mapping_:  # name avoids clashing with typing.Mapping
    side: SideName
    kind: MappingKind
    from_: str
    to: str
    table: str | None = None  # the (A-side) table it applies to
    # kind "melt": from_ is the label column of a wide square table, to is "row,col,value"


@dataclass
class AlignedTable:
    name: str
    keys: list[str]
    value_columns: list[str]  # compared on both sides
    a: dict[str, Column]  # aligned rows, same order on both sides
    b: dict[str, Column]
    key_values: list[tuple]  # per aligned row; (position,) when aligned by position
    only_a_columns: list[str]
    only_b_columns: list[str]
    ambiguous: dict[str, list[str]]  # side -> original column names
    rows_only_a: int
    rows_only_b: int
    examples_only_a: list[tuple]
    examples_only_b: list[tuple]  # <= 5 each
    aligned_by_position: bool
    outcomes: list[str]
    # numeric columns are float64 in `a`/`b`; exact ones are string columns sharing labels
    value_kinds: dict[str, Literal["numeric", "exact"]] = field(default_factory=dict)
    type_mismatch: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (a, b)
    row_labels: list[str] = field(default_factory=list)  # see the module docstring
    rows: dict[str, int] = field(default_factory=dict)  # side -> its rows
    values: dict[str, int] = field(default_factory=dict)  # side -> its output values
    shared: int = 0  # how many columns of output values both sides have


@dataclass
class AlignmentReport:
    tables: list[AlignedTable]
    only_a_tables: dict[str, int]  # name -> its output values
    only_b_tables: dict[str, int]
    mappings: list[Mapping_]
    outcomes: list[str]


# --------------------------------------------------------------------------
# One side's columns


def _is_label(col: Column) -> bool:
    """A string, category or bool column with at least one value (a candidate key)."""
    if col.type not in _AUTO_KEY:
        return False
    return col.mask is None or col.values.shape[0] == 0 or not bool(np.all(col.mask))


@dataclass
class _Side:
    columns: dict[str, Column]  # final name -> column, unambiguous only
    names: set[str]  # every final name, ambiguous ones included
    ambiguous: dict[str, str]  # colliding columns: original name -> final name
    ambiguous_names: set[str]  # final names those columns collide on
    label_names: set[str]  # final names with a label column (ambiguous ones included)
    nrows: int


_STACK = {"index_0": "row", "index_1": "col"}


def _reshape(frame: Frame, side: SideName, spec: CompareSpec, record: _Record) -> Frame:
    """Statistics preset: turn pandas' stacked matrix and wide square tables into the long
    (row, col, value) form. Anything else is returned unchanged."""
    if spec.preset != "statistics" or not frame.columns:
        return frame
    names = [c.name for c in frame.columns]
    if sorted(names) == ["index_0", "index_1", "value"]:
        for old, new in _STACK.items():
            record(side, "column", old, new)
        cols = tuple(replace(c, name=_STACK.get(c.name, c.name)) for c in frame.columns)
        return Frame(frame.name, cols)
    labels = [c for c in frame.columns if c.type in _TEXT]
    nums = [c for c in frame.columns if c.type in _NUMERIC]
    if len(labels) != 1 or len(nums) != len(frame.columns) - 1 or not nums:
        return frame
    lab = labels[0]
    if lab.mask is not None and np.any(lab.mask):
        return frame
    row_labels = [(lab.labels or ())[i] for i in np.asarray(lab.values, dtype=np.int64)]
    col_labels = [c.name for c in nums]
    if len(set(row_labels)) != len(row_labels) or set(row_labels) != set(col_labels):
        return frame
    n = len(nums)
    values = np.column_stack([np.asarray(c.values, dtype=np.float64) for c in nums])
    mask = np.column_stack(
        [np.zeros(n, bool) if c.mask is None else np.asarray(c.mask, bool) for c in nums]
    )
    codes = np.arange(n, dtype=np.int32)
    record(side, "melt", lab.name, "row,col,value")
    return Frame(
        frame.name,
        (
            Column("row", "string", np.repeat(codes, n), labels=tuple(row_labels)),
            Column("col", "string", np.tile(codes, n), labels=tuple(col_labels)),
            Column(
                "value", "float64", values.reshape(-1), mask.reshape(-1) if mask.any() else None
            ),
        ),
    )


def _prepare(
    fa: Frame | None, fb: Frame | None, spec: CompareSpec, record: _Record
) -> tuple[_Side, _Side]:
    """Both sides of a table with their columns' final names (``names.column_names``). A side
    without the table is an empty one."""
    frames = [
        Frame("", ()) if f is None else _reshape(f, s, spec, record)
        for s, f in (("a", fa), ("b", fb))
    ]
    names = column_names(
        frames[0].columns,
        frames[1].columns,
        maps=(spec.column_map.get("a", {}), spec.column_map.get("b", {})),
        keys=spec.keys or (),
        preset=spec.preset == "statistics",
    )
    sa, sb = (_side(f, n, s, record) for f, n, s in zip(frames, names, ("a", "b"), strict=True))
    return sa, sb


def _side(frame: Frame, names: Sequence[str | None], side: SideName, record: _Record) -> _Side:
    finals: list[tuple[Column, str]] = []
    for col, name in zip(frame.columns, names, strict=True):
        if name != col.name:
            record(side, "column", col.name, name or "(repeats another column)")
        if name is not None:
            finals.append((col, name))
    counts = Counter(n for _, n in finals)
    return _Side(
        columns={n: c for c, n in finals if counts[n] == 1},
        names=set(counts),
        ambiguous={c.name: n for c, n in finals if counts[n] > 1},
        ambiguous_names={n for n, k in counts.items() if k > 1},
        label_names={n for c, n in finals if n != "value" and _is_label(c)},
        nrows=frame.nrows,
    )


# --------------------------------------------------------------------------
# Cell values


def _datetime_text(sec: float) -> str:
    """Seconds since the epoch, as an exact ISO-like string (fraction digits in full)."""
    if not math.isfinite(sec):
        return repr(sec)
    whole = math.floor(sec)
    try:
        text = str(np.datetime64(int(whole), "s"))
    except (OverflowError, ValueError):
        return repr(sec)
    frac = sec - whole  # exact in binary floating point
    return text if frac == 0 else text + "." + format(Decimal(frac), "f").split(".")[1]


def _cells(col: Column, labels: tuple[str, ...] | None = None) -> list[Any]:
    """The column as Python values (str, bool, int or float); None where missing."""
    n = int(col.values.shape[0])
    mask = np.zeros(n, dtype=bool) if col.mask is None else np.asarray(col.mask, dtype=bool)
    out: list[Any]
    if col.type in _TEXT:
        labs = np.array(labels if labels is not None else (col.labels or ()), dtype=object)
        codes = np.asarray(col.values, dtype=np.int64).copy()
        codes[mask] = 0
        out = labs[codes].tolist() if len(labs) else [None] * n
    elif col.type == "bool":
        out = [bool(v) for v in col.values.tolist()]
    elif col.type == "int32":
        out = np.asarray(col.values, dtype=np.int64).tolist()
    elif col.type == "date":
        out = np.asarray(col.values, dtype=np.int64).astype("datetime64[D]").astype(str).tolist()
    else:  # float64, datetime
        vals = np.asarray(col.values, dtype=np.float64)
        mask = mask | np.isnan(vals)
        out = vals.tolist()
        if col.type == "datetime":
            out = [
                None if m else _datetime_text(v) for v, m in zip(out, mask.tolist(), strict=True)
            ]
    for i in np.flatnonzero(mask).tolist():
        out[i] = None
    return out


def _family(ctype: str) -> str:
    if ctype in _TEXT:
        return "text"
    return "number" if ctype in ("int32", "float64") else ctype


# --------------------------------------------------------------------------
# Row matching


def _close(x: float | None, y: float | None) -> bool:
    if x is None or y is None:
        return x is None and y is None
    if x == y:
        return True
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    return abs(x - y) <= KEY_RTOL * max(abs(x), abs(y))


class _Index:
    """Look up rows by key: exact on most components, within KEY_RTOL on `tol` ones."""

    def __init__(self, rows: list[tuple], tol: list[int]):
        self.tol = tol
        self.exact_at = [i for i in range(len(rows[0]) if rows else 0) if i not in tol]
        self.groups: dict[tuple, list[int]] = {}
        for r, key in enumerate(rows):
            self.groups.setdefault(self._group(key), []).append(r)
        self.rows = rows
        self.sorted: dict[tuple, tuple[list[float], list[int]]] = {}
        if tol:
            for g, members in self.groups.items():
                if g[-1] is not None:  # first tolerant component present: sort for bisect
                    order = sorted(members, key=lambda r: rows[r][tol[0]])
                    self.sorted[g] = ([rows[r][tol[0]] for r in order], order)

    def _group(self, key: tuple) -> tuple:
        exact = tuple(key[i] for i in self.exact_at)
        if not self.tol:
            return exact
        return (*exact, None if key[self.tol[0]] is None else True)

    def find(self, key: tuple) -> list[int]:
        g = self._group(key)
        if not self.tol:
            return self.groups.get(g, [])
        if g not in self.sorted:
            cands = self.groups.get(g, [])
        else:
            values, order = self.sorted[g]
            v = key[self.tol[0]]
            w = abs(v) * 2 * KEY_RTOL if math.isfinite(v) else 0.0
            cands = order[bisect_left(values, v - w) : bisect_right(values, v + w)]
        return [r for r in cands if all(_close(key[i], self.rows[r][i]) for i in self.tol)]


def _unique(rows: list[tuple], tol: list[int]) -> bool:
    if not tol:
        return len(set(rows)) == len(rows)
    index = _Index(rows, tol)
    return all(len(index.find(k)) == 1 for k in rows)


def _match(ka: list[tuple], kb: list[tuple], tol: list[int]) -> list[tuple[int, int]] | None:
    """Pairs (row in A, row in B) in A's order; None if a row matches several."""
    index = _Index(kb, tol)
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for i, key in enumerate(ka):
        found = index.find(key)
        if len(found) > 1 or (found and found[0] in used):
            return None
        if found:
            used.add(found[0])
            pairs.append((i, found[0]))
    return pairs


# --------------------------------------------------------------------------
# One table


def _choose_keys(
    sa: _Side,
    sb: _Side,
    common: list[str],
    declared: list[str] | None,
    outcomes: list[str],
) -> list[str] | None:
    """The key columns, or None when nothing may be compared (an outcome says why)."""
    if declared:  # declared keys never fall back to automatic keys or to position
        present = [k for k in declared if k in sa.names or k in sb.names]
        if any(k in sa.ambiguous_names or k in sb.ambiguous_names for k in present):
            outcomes.append("key_ambiguous")
            return None
        if not present or any(k not in sa.columns or k not in sb.columns for k in present):
            outcomes.append("key_missing")
            return None
        return present
    ambiguous = sa.ambiguous_names | sb.ambiguous_names
    if any(n in sa.label_names and n in sb.label_names for n in ambiguous):
        outcomes.append("key_ambiguous")
        return None
    # The long matrix shape (row, col, value) is keyed by row and col whatever their type.
    if sa.names == sb.names == {"row", "col", "value"} and not ambiguous:
        return ["row", "col"]
    return [
        n
        for n in common
        if n in sa.label_names
        and n in sb.label_names
        and _family(sa.columns[n].type) == _family(sb.columns[n].type)
    ]


def _key_cells(
    sa: _Side,
    sb: _Side,
    keys: list[str],
    terms: frozenset[str],
    ctx: TermContext,
    record: _Record,
    outcomes: list[str],
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Each key column's cells on both sides, with the labels of model terms (the keys in
    ``terms``) written one way."""
    out: tuple[list[list[Any]], list[list[Any]]] = ([], [])
    for k in keys:
        cols = (sa.columns[k], sb.columns[k])
        labels: list[tuple[str, ...] | None] = [None, None]
        if k in terms and all(c.type in _TEXT for c in cols):
            used = [_used_labels(c) for c in cols]
            *changes, skipped = term_labels(used[0], used[1], ctx)
            if skipped and "ambiguous_terms" not in outcomes:
                outcomes.append("ambiguous_terms")
            sides: tuple[SideName, SideName] = ("a", "b")
            for i, (side, col) in enumerate(zip(sides, cols, strict=True)):
                for old, new in changes[i].items():
                    record(side, "term", old, new)
                labels[i] = tuple(changes[i].get(lab, lab) for lab in col.labels or ())
        for cells, col, new_labels in zip(out, cols, labels, strict=True):
            cells.append(_cells(col, new_labels))
    return out


def _used_labels(col: Column) -> list[str]:
    live = col.values if col.mask is None else col.values[~np.asarray(col.mask, bool)]
    used = np.unique(np.asarray(live, dtype=np.int64)).tolist()
    return list(dict.fromkeys((col.labels or ())[i] for i in used))


def _no_values(col: Column) -> bool:
    return col.mask is not None and bool(np.all(col.mask))


def _value_kind(ca: Column, cb: Column) -> Literal["numeric", "exact"] | None:
    """How a column is compared, or None when its types differ in kind: numbers against
    anything else, or dates against datetimes. Either of these is compared with text as
    written. A column without any value has no type of its own: it takes the other side's."""
    types = {c.type for c in (ca, cb) if not _no_values(c)}
    numeric = {t in _NUMERIC for t in types}
    if len(numeric) > 1 or types == {"date", "datetime"}:
        return None
    return "exact" if numeric == {False} else "numeric"


def _numeric(name: str, col: Column, idx: np.ndarray) -> Column:
    values = np.asarray(col.values, dtype=np.float64)[idx]
    mask = None if col.mask is None else np.asarray(col.mask, dtype=bool)[idx]
    return Column(name, "float64", values, mask if mask is not None and mask.any() else None)


def _exact(name: str, ca: Column, cb: Column, ia: np.ndarray, ib: np.ndarray):
    """Both sides as string columns over one shared label table."""
    index: dict[str, int] = {}

    def encode(col: Column, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        cells = _cells(col)
        codes = np.zeros(len(idx), dtype=np.int32)
        mask = np.zeros(len(idx), dtype=bool)
        for k, i in enumerate(idx.tolist()):
            v = cells[i]
            if v is None:
                mask[k] = True
            else:
                codes[k] = index.setdefault(str(v), len(index))
        return codes, (mask if mask.any() else None)

    codes_a, mask_a = encode(ca, ia)
    codes_b, mask_b = encode(cb, ib)
    labels = tuple(index)
    return (
        Column(name, "string", codes_a, mask_a, labels),
        Column(name, "string", codes_b, mask_b, labels),
    )


def _row_names(side: _Side, declared: list[str] | None) -> set[str]:
    """The columns that name the rows of a table without keys (see the module docstring)."""
    matrix = set(side.columns) == {"row", "col", "value"}
    return {
        n
        for n in (*side.columns, *side.ambiguous_names)
        if n in (declared or ())
        or (matrix and n != "value")
        or (n in side.label_names and _ROW_NAME.fullmatch(n))
    }


def _rename(side: _Side, old: str, new: str) -> _Side:
    def swap(names: Iterable[str]) -> set[str]:
        return {new if n == old else n for n in names}

    columns = {new if n == old else n: c for n, c in side.columns.items()}
    names, labels = swap(side.names), swap(side.label_names)
    return replace(side, columns=columns, names=names, label_names=labels)


def _name_vector(vector: _Side, other: _Side) -> list[tuple[str, str]]:
    """A vector's columns have no names of their own: the harness calls its values "value",
    and its names become "term". Each takes the name of the only column it can match in
    ``other``: its values the only numeric column, its names the only label column."""
    if vector.ambiguous or other.ambiguous or not set(vector.columns) <= {"term", "value"}:
        return []
    numbers = [n for n, c in other.columns.items() if c.type in _NUMERIC]
    labels = [n for n in other.columns if n in other.label_names]
    out = []
    values = vector.columns.get("value")
    if values is not None and values.type in _NUMERIC and "value" not in other.columns:
        out += [("value", n) for n in numbers if len(numbers) == 1]
    if "term" in vector.label_names and "term" not in other.columns:
        out += [("term", n) for n in labels if len(labels) == 1]
    return out


def _value_count(side: _Side, names: set[str]) -> int:
    """How many output values a side's table holds: its cells outside the columns ``names``."""
    return side.nrows * sum(n not in names for n in (*side.columns, *side.ambiguous.values()))


def _align_table(
    name: str,
    sa: _Side,
    sb: _Side,
    spec: CompareSpec,
    declared: list[str] | None,
    ctx: TermContext,
    record: _Record,
) -> AlignedTable:
    terms = {"term", "row", "col"} if spec.preset == "statistics" else set()
    for old, new in _name_vector(sa, sb):
        record("a", "column", old, new)
        sa = _rename(sa, old, new)
        terms |= {new} if old in terms else set()
    for old, new in _name_vector(sb, sa):
        record("b", "column", old, new)
        sb = _rename(sb, old, new)
        terms |= {new} if old in terms else set()
    t = _match_rows(name, sa, sb, spec, declared, frozenset(terms), ctx, record)
    names = set(t.keys)
    if not names:  # a column that is compared is output, whatever its name
        names = _row_names(sa, declared) | _row_names(sb, declared)
        names -= {*t.value_columns, *t.type_mismatch}
    if not t.keys:
        t.row_labels = [n for n in (*t.only_a_columns, *t.only_b_columns) if n in names]
        t.only_a_columns = [n for n in t.only_a_columns if n not in names]
        t.only_b_columns = [n for n in t.only_b_columns if n not in names]
    if t.only_a_columns or t.only_b_columns:
        t.outcomes.insert(1 if t.ambiguous else 0, "different_columns")
    for s, x, y in (("a", sa, sb), ("b", sb, sa)):  # and the columns those would have matched
        met = [c.name for n, c in x.columns.items() if n in y.ambiguous_names - names]
        if met:
            t.ambiguous[s] = [*t.ambiguous.get(s, []), *met]
    t.rows = {"a": sa.nrows, "b": sb.nrows}
    t.values = {"a": _value_count(sa, names), "b": _value_count(sb, names)}
    t.shared = sum(n in sb.columns and n not in names for n in sa.columns)
    return t


def _match_rows(
    name: str,
    sa: _Side,
    sb: _Side,
    spec: CompareSpec,
    declared: list[str] | None,
    terms: frozenset[str],
    ctx: TermContext,
    record: _Record,
) -> AlignedTable:
    outcomes: list[str] = []
    ambiguous = {s: list(x.ambiguous) for s, x in (("a", sa), ("b", sb)) if x.ambiguous}
    if ambiguous:
        outcomes.append("ambiguous_columns")
    common = [n for n in sa.columns if n in sb.columns]
    t = AlignedTable(
        name=name,
        keys=[],
        value_columns=[],
        a={},
        b={},
        key_values=[],
        only_a_columns=[n for n in sa.columns if n not in sb.names],
        only_b_columns=[n for n in sb.columns if n not in sa.names],
        ambiguous=ambiguous,
        rows_only_a=0,
        rows_only_b=0,
        examples_only_a=[],
        examples_only_b=[],
        aligned_by_position=False,
        outcomes=outcomes,
    )
    if sa.nrows == 0 and sb.nrows == 0:
        outcomes.append("empty_output")
        return t
    if sa.nrows == 0:
        outcomes.append("empty_output_a")
    elif sb.nrows == 0:
        outcomes.append("empty_output_b")

    keys = _choose_keys(sa, sb, common, declared, outcomes)
    if keys is None:
        return t
    t.keys = keys

    values: list[str] = []
    for n in common:
        if n in keys:
            continue
        ca, cb = sa.columns[n], sb.columns[n]
        kind = _value_kind(ca, cb)
        if kind is None:
            t.type_mismatch[n] = (ca.type, cb.type)
        else:
            values.append(n)
            t.value_kinds[n] = kind
    if t.type_mismatch:
        outcomes.append("column_types_differ")

    if not keys:
        if sa.label_names and sb.label_names:
            outcomes.append("no_common_keys")
            t.value_kinds = {}
            return t
        if sa.nrows != sb.nrows:
            outcomes.append("cannot_align")
            t.value_kinds = {}
            return t
        pairs = [(i, i) for i in range(sa.nrows)]
        t.aligned_by_position = True
        outcomes.append("aligned_by_position")
        t.key_values = [(i,) for i in range(sa.nrows)]
    else:
        cells_a, cells_b = _key_cells(sa, sb, keys, terms, ctx, record, outcomes)
        types = [(sa.columns[k].type, sb.columns[k].type) for k in keys]
        fam_differs = any(_family(x) != _family(y) for x, y in types)
        tol = [
            i
            for i, (x, y) in enumerate(types)
            if _family(x) == _family(y) == "number" and "float64" in (x, y)
        ]
        for cells in (cells_a, cells_b):
            for i in tol:
                cells[i] = [None if v is None else float(v) for v in cells[i]]
        ka = list(zip(*cells_a, strict=True)) if cells_a else []
        kb = list(zip(*cells_b, strict=True)) if cells_b else []
        if fam_differs:
            outcomes.append("key_types_differ")
        found = None
        if _unique(ka, tol) and _unique(kb, tol):
            found = [] if fam_differs else _match(ka, kb, tol)
        if found is None:
            outcomes.append("keys_not_unique")
            t.value_kinds = {}
            return t
        pairs = found
        in_a = {i for i, _ in pairs}
        in_b = {j for _, j in pairs}
        miss_a = [k for i, k in enumerate(ka) if i not in in_a]
        miss_b = [k for j, k in enumerate(kb) if j not in in_b]
        t.rows_only_a, t.rows_only_b = len(miss_a), len(miss_b)
        t.examples_only_a, t.examples_only_b = miss_a[:MAX_EXAMPLES], miss_b[:MAX_EXAMPLES]
        t.key_values = [ka[i] for i, _ in pairs]
        if miss_a or miss_b:
            outcomes.append("different_rows")
        if not pairs:
            outcomes.append("no_rows_matched")
            t.value_kinds = {}
            return t
        if spec.order_matters and any(p[1] > q[1] for p, q in pairwise(pairs)):
            outcomes.append("order_differs")

    ia = np.array([i for i, _ in pairs], dtype=np.intp)
    ib = np.array([j for _, j in pairs], dtype=np.intp)
    for n in values:
        ca, cb = sa.columns[n], sb.columns[n]
        if t.value_kinds[n] == "numeric":
            t.a[n], t.b[n] = _numeric(n, ca, ia), _numeric(n, cb, ib)
        else:
            t.a[n], t.b[n] = _exact(n, ca, cb, ia, ib)
    t.value_columns = values
    return t


# --------------------------------------------------------------------------
# Entry point


def align(
    a: Mapping[str, Frame], b: Mapping[str, Frame], *, spec: CompareSpec, data: Frame | None
) -> AlignmentReport:
    """Align side A's tables with side B's. `data` is the input data, used by
    the term rules that depend on it (bare factor levels, fixest's `fit_x`)."""
    names_a, names_b = list(a), list(b)
    mappings: list[Mapping_] = []
    seen: set[tuple] = set()

    def recorder(table: str) -> _Record:
        def record(side: SideName, kind: MappingKind, from_: str, to: str) -> None:
            entry = (side, kind, from_, to, table)
            if entry not in seen:
                seen.add(entry)
                mappings.append(Mapping_(side, kind, from_, to, table))

        return record

    if len(names_a) == 1 and len(names_b) == 1 and names_a[0] != names_b[0]:
        pairs = [(names_a[0], names_b[0])]
        recorder(names_a[0])("b", "table", names_b[0], names_a[0])
    else:
        pairs = [(n, n) for n in names_a if n in b]
    paired = [(na, *_prepare(a[na], b[nb], spec, recorder(na))) for na, nb in pairs]
    met_a, met_b = {na for na, _ in pairs}, {nb for _, nb in pairs}
    alone_a = {n: _alone(f, "a", spec) for n, f in a.items() if n not in met_a}
    alone_b = {n: _alone(f, "b", spec) for n, f in b.items() if n not in met_b}

    all_names = set().union(*(s.names for s in (*alone_a.values(), *alone_b.values())))
    all_names = all_names.union(*(sa.names | sb.names for _, sa, sb in paired))
    declared = _declared(spec, all_names)
    only_a = {n: _value_count(s, _row_names(s, declared)) for n, s in alone_a.items()}
    only_b = {n: _value_count(s, _row_names(s, declared)) for n, s in alone_b.items()}
    ctx = TermContext(data)
    tables = [_align_table(n, sa, sb, spec, declared, ctx, recorder(n)) for n, sa, sb in paired]
    outcomes = ["table_missing"] if only_a or only_b else []
    if declared and any(k not in all_names for k in declared):
        outcomes.append("declared_key_unused")
    for t in tables:
        outcomes += [o for o in t.outcomes if o not in outcomes]
    return AlignmentReport(tables, only_a, only_b, mappings, outcomes)


def _alone(frame: Frame, side: SideName, spec: CompareSpec) -> _Side:
    """A table that only one side returned."""
    a, b = (frame, None) if side == "a" else (None, frame)
    return _prepare(a, b, spec, lambda *_: None)[side == "b"]


def _declared(spec: CompareSpec, names: set[str]) -> list[str] | None:
    """The declared keys as the tables' columns, called ``names``, are called."""
    if not spec.keys:
        return None
    keys = [normalize_name(k) for k in spec.keys]
    if spec.preset == "statistics":
        keys = [k if k in names else mapped_label(k) for k in keys]
    return list(dict.fromkeys(keys))
