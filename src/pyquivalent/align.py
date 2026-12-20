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

The statistics preset's ``term`` synonyms also pull data-derived label columns
named ``name``, ``variable`` and the like into the term rules. The rules act on both sides
alike, so this is low risk.

Rows are aligned by position only when no keys exist and at most one side has label columns
(string, category or bool, not all missing): bare arrays, or a named vector against a bare
vector. Position alignment is always an outcome.

Outcomes, per table, in the order they can arise:

- ``ambiguous_columns``: two columns on one side map to the same name; neither is compared.
- ``primary_column_missing``: ``estimate`` or ``std_error`` exists on one side only.
- ``empty_output`` / ``empty_output_a`` / ``empty_output_b``: zero rows.
- ``key_ambiguous``: a key (declared, or a label column on both sides) is among the
  ambiguous columns; nothing is compared.
- ``key_missing``: declared keys are set, and the table has none of them, or one only on
  one side; nothing is compared.
- ``column_types_differ``: a column's types differ in kind (numeric against non-numeric, or
  label columns of different families); it is neither a key nor compared.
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

Report-wide: ``table_missing`` when a table exists on one side only, and
``declared_key_unused`` when a declared key is in no table on either side.
`AlignmentReport.outcomes` also repeats every table outcome once, so it is a complete summary.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from typing import Any, Literal

import numpy as np

from .frame import Column, Frame
from .submission import CompareSpec

PRIMARY_COLUMNS = ("estimate", "std_error")
DERIVED_COLUMNS = ("p_value",)

# The statistics preset: target name -> source names, as written by the packages.
# Sources are matched after normalisation. "term" also covers the key columns
# the harnesses produce: a named vector's `name`, a Series index, R row names.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "estimate": ("Estimate", "coef"),
    "std_error": ("Std. Error", "se", "std_err"),
    "statistic": ("t value", "z value", "statistic"),
    "p_value": ("Pr(>|t|)", "Pr(>|z|)", "P>|t|", "P>|z|", "pvalue"),
    "conf_low": ("2.5 %", "conf.low", "[0.025"),
    "conf_high": ("97.5 %", "conf.high", "0.975]"),
    "term": ("Coefficient", "variable", "names", "name", "index", "rownames"),
}

KEY_RTOL = 1e-9  # declared float keys match within this relative tolerance
MAX_EXAMPLES = 5

_NUMERIC = frozenset({"float64", "int32", "bool"})
_TEXT = frozenset({"string", "category"})
_AUTO_KEY = frozenset({"string", "category", "bool"})
_TERM_KEYS = frozenset({"term", "row", "col"})  # row/col only when text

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


@dataclass
class AlignmentReport:
    tables: list[AlignedTable]
    only_a_tables: list[str]
    only_b_tables: list[str]
    mappings: list[Mapping_]
    outcomes: list[str]


# --------------------------------------------------------------------------
# Column names


def normalize_name(name: str) -> str:
    """strip -> lower -> "." to "_" -> runs of other characters to "_" -> strip "_".

    Letters outside ASCII are kept rather than collapsed, so "β" and "γ" stay distinct;
    a name that normalises to nothing keeps its stripped original."""
    s = name.strip().lower().replace(".", "_")
    s = re.sub(r"[\W_]+", "_", s).strip("_")
    return s or name.strip()


_SYNONYM_OF = {normalize_name(src): tgt for tgt, srcs in SYNONYMS.items() for src in srcs}


def _key_name(name: str, spec: CompareSpec) -> str:
    norm = normalize_name(name)
    return _SYNONYM_OF.get(norm, norm) if spec.preset == "statistics" else norm


def _is_label(col: Column) -> bool:
    """A string, category or bool column with at least one value (a candidate key)."""
    if col.type not in _AUTO_KEY:
        return False
    return col.mask is None or col.values.shape[0] == 0 or not bool(np.all(col.mask))


@dataclass
class _Side:
    columns: dict[str, Column]  # final name -> column, unambiguous only
    names: set[str]  # every final name, ambiguous ones included
    ambiguous: list[str]  # original names of colliding columns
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


def _prepare(frame: Frame, side: SideName, spec: CompareSpec, record: _Record) -> _Side:
    return _map_columns(_reshape(frame, side, spec, record), side, spec, record)


def _map_columns(frame: Frame, side: SideName, spec: CompareSpec, record: _Record) -> _Side:
    cmap = spec.column_map.get(side, {})
    cmap_norm = {normalize_name(k): v for k, v in cmap.items()}
    finals: list[tuple[Column, str]] = []
    for col in frame.columns:
        norm = normalize_name(col.name)
        if col.name in cmap:
            target = normalize_name(cmap[col.name])
        elif norm in cmap_norm:
            target = normalize_name(cmap_norm[norm])
        elif spec.preset == "statistics":
            target = _SYNONYM_OF.get(norm, norm)
        else:
            target = norm
        if target != col.name:
            record(side, "column", col.name, target)
        finals.append((col, target))
    counts = Counter(t for _, t in finals)
    return _Side(
        columns={t: c for c, t in finals if counts[t] == 1},
        names=set(counts),
        ambiguous=[c.name for c, t in finals if counts[t] > 1],
        ambiguous_names={t for t, k in counts.items() if k > 1},
        label_names={t for c, t in finals if _is_label(c)},
        nrows=frame.nrows,
    )


# --------------------------------------------------------------------------
# Term rules


_INTERCEPTS = frozenset({"(Intercept)", "Intercept", "intercept", "const"})
_FACTOR_FORMS = (
    # R: factor(x)L, as.factor(x)L; L may hold spaces, dots, brackets. Not factor(x, ...):
    # extra arguments (ordered=TRUE, ...) can mean other contrasts.
    re.compile(r"(?:as\.)?factor\((?P<var>[^(),]+)\)(?P<lvl>.+)", re.S),
    # formulaic/patsy: C(x)[T.L], C(x, Treatment(reference=...))[T.L]
    re.compile(r"C\(\s*(?P<var>[^,()]+?)\s*(?:,.*)?\)\[T\.(?P<lvl>.+)\]", re.S),
    # C(x)[L] (full-rank coding, no extra arguments)
    re.compile(r"C\(\s*(?P<var>[^,()]+?)\s*\)\[(?P<lvl>.+)\]", re.S),
    # x[T.L] for a string or category column used directly
    re.compile(r"(?P<var>[A-Za-z_.][A-Za-z0-9_.]*)\[T\.(?P<lvl>.+)\]", re.S),
)
_INTERACTION = re.compile(r"(?<!:):(?!:)")  # a single colon; fixest's x::L is left whole


class _TermContext:
    """What the input data says about names and factor levels (for the data-aware rules)."""

    def __init__(self, data: Frame | None):
        self.names = frozenset(c.name for c in data.columns) if data is not None else frozenset()
        self._text = (
            {c.name: c for c in data.columns if c.type in _TEXT} if data is not None else {}
        )
        self._levels: dict[str, frozenset[str]] = {}

    def levels(self, name: str) -> frozenset[str]:
        if name not in self._levels:
            col = self._text.get(name)
            self._levels[name] = frozenset(col.labels or ()) if col is not None else frozenset()
        return self._levels[name]

    @property
    def factors(self) -> Iterable[str]:
        return self._text


def _factor_one(label: str) -> str | None:
    for rx in _FACTOR_FORMS:
        m = rx.fullmatch(label)
        if m:
            return f"{m['var'].strip()}::{m['lvl']}"
    return None


def _bare_one(label: str, ctx: _TermContext) -> str | None:
    if "::" in label or label in ctx.names:
        return None
    found = [
        f"{x}::{label[len(x) :]}"
        for x in ctx.factors
        if len(label) > len(x) and label.startswith(x) and label[len(x) :] in ctx.levels(x)
    ]
    return found[0] if len(found) == 1 else None


def _per_part(one: Callable[[str], str | None]) -> Callable[[str], str | None]:
    """Apply a rule to each part of an interaction (a:b), or else to the whole label."""

    def rule(label: str) -> str | None:
        parts = _INTERACTION.split(label)
        if len(parts) > 1:
            new = [one(p) or p for p in parts]
            if new != parts:
                return ":".join(new)
        return one(label)

    return rule


def _rules(ctx: _TermContext) -> list[Callable[[str], str | None]]:
    def intercept(s: str) -> str | None:
        return "Intercept" if s in _INTERCEPTS and s not in ctx.names else None

    def fit(s: str) -> str | None:
        if s.startswith("fit_") and s[4:] in ctx.names and s not in ctx.names:
            return s[4:]
        return None

    return [intercept, _per_part(_factor_one), fit, _per_part(lambda s: _bare_one(s, ctx))]


def _apply_term_rules(labels: list[str], ctx: _TermContext) -> tuple[dict[str, str], bool]:
    """Rewrite distinct labels rule by rule. A rule is kept only if it stays one-to-one on
    this side. Returns the changed labels and whether any rule had to be skipped."""
    current = {s: s for s in labels}
    skipped = False
    for rule in _rules(ctx):
        proposal = {o: rule(c) or c for o, c in current.items()}
        if proposal == current:
            continue
        if len(set(proposal.values())) == len(proposal):
            current = proposal
        else:
            skipped = True
    return {o: c for o, c in current.items() if o != c}, skipped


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
    s: _Side,
    side: SideName,
    keys: list[str],
    spec: CompareSpec,
    ctx: _TermContext,
    record: _Record,
    outcomes: list[str],
) -> list[list[Any]]:
    out = []
    for k in keys:
        col = s.columns[k]
        labels = None
        if spec.preset == "statistics" and k in _TERM_KEYS and col.type in _TEXT:
            labels = col.labels or ()
            live = col.values if col.mask is None else col.values[~np.asarray(col.mask, bool)]
            used = np.unique(np.asarray(live, dtype=np.int64)).tolist()
            changes, skipped = _apply_term_rules(list(dict.fromkeys(labels[i] for i in used)), ctx)
            for old, new in changes.items():
                record(side, "term", old, new)
            if skipped and "ambiguous_terms" not in outcomes:
                outcomes.append("ambiguous_terms")
            labels = tuple(changes.get(lab, lab) for lab in labels)
        out.append(_cells(col, labels))
    return out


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


def _align_table(
    name: str,
    fa: Frame,
    fb: Frame,
    spec: CompareSpec,
    declared: list[str] | None,
    ctx: _TermContext,
    record: _Record,
) -> AlignedTable:
    sa = _prepare(fa, "a", spec, record)
    sb = _prepare(fb, "b", spec, record)
    outcomes: list[str] = []
    ambiguous = {s: x.ambiguous for s, x in (("a", sa), ("b", sb)) if x.ambiguous}
    if ambiguous:
        outcomes.append("ambiguous_columns")
    if spec.preset == "statistics" and any(
        (p in sa.names) != (p in sb.names) for p in PRIMARY_COLUMNS
    ):
        outcomes.append("primary_column_missing")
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
        ta, tb = sa.columns[n].type, sb.columns[n].type
        # label families differ only as bool against text, which this already catches
        if (ta in _NUMERIC) == (tb in _NUMERIC):
            values.append(n)
            t.value_kinds[n] = "numeric" if ta in _NUMERIC else "exact"
        else:
            t.type_mismatch[n] = (ta, tb)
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
        cells_a = _key_cells(sa, "a", keys, spec, ctx, record, outcomes)
        cells_b = _key_cells(sb, "b", keys, spec, ctx, record, outcomes)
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
        only_a: list[str] = []
        only_b: list[str] = []
    else:
        pairs = [(n, n) for n in names_a if n in b]
        only_a = [n for n in names_a if n not in b]
        only_b = [n for n in names_b if n not in a]

    declared = list(dict.fromkeys(_key_name(k, spec) for k in spec.keys)) if spec.keys else None
    ctx = _TermContext(data)
    tables = [_align_table(na, a[na], b[nb], spec, declared, ctx, recorder(na)) for na, nb in pairs]
    outcomes = ["table_missing"] if only_a or only_b else []
    if declared:
        seen_names = side_names(a, "a", spec) | side_names(b, "b", spec)
        if any(k not in seen_names for k in declared):
            outcomes.append("declared_key_unused")
    for t in tables:
        outcomes += [o for o in t.outcomes if o not in outcomes]
    return AlignmentReport(tables, only_a, only_b, mappings, outcomes)


def side_names(frames: Mapping[str, Frame], side: SideName, spec: CompareSpec) -> set[str]:
    """The column names a side's tables have after the preset and the side's column map."""
    names: set[str] = set()
    for frame in frames.values():
        names |= _prepare(frame, side, spec, lambda *_: None).names
    return names
