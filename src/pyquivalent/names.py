"""Names: what common packages call the same quantity and the same model term.

**Columns** (``column_names``). The statistics preset maps the names packages give a quantity
onto one. It works on a pair of tables at once and by these rules:

- An exact name wins: nothing is renamed to a name the table already has.
- A name that both sides use is renamed on both or on neither.
- What a column holds matters: "coefficient" names the terms when it is text and is the
  estimate when it is numbers.
- Names too short to mean one thing are checked. ``t`` or ``z`` is the test statistic only if
  it equals the estimate over its standard error, ``p`` the p-value only beside a statistic.

**Term labels** (``term_labels``). R and Python packages write the same model term in different
ways. The rules rewrite both to one form. They use the input data to tell a factor level from
part of a name, and each must stay one-to-one, so that two terms never become one.

A false match is worse than a missed one, which the report shows and ``column_map`` mends.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from .frame import Column, Frame

TEXT_TYPES = frozenset({"string", "category"})
NUMBER_TYPES = frozenset({"float64", "int32", "bool"})

# The common name -> what R and Python packages also call it, compared after normalisation.
# Left out on purpose: names that also mean something else (beta, b, lower, upper),
# exponentiated or standardised coefficients, robust standard errors, adjusted p-values and
# intervals at a level other than 95%.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "estimate": ("coef", "coefficient", "coefficients", "coeff", "est", "params", "point_estimate"),
    "std_error": ("se", "std_err", "stderr", "standard_error", "s.e.", "bse", "se(coef)"),
    "statistic": (
        "t value", "z value", "tvalue", "tvalues", "zvalue", "tval", "zval", "tstat", "t_stat",
        "zstat", "z_stat", "t.ratio", "z.ratio", "test_statistic",
    ),
    "p_value": ("Pr(>|t|)", "Pr(>|z|)", "Pr(>F)", "Pr(>Chisq)", "P>|t|", "P>|z|", "pvalue",
                "pvalues", "pval", "p_val"),
    "conf_low": ("2.5 %", "X2.5..", "CI2.5", "[0.025", "ci_low", "ci_lower", "lower_ci",
                 "lower.CL", "ci.lb"),
    "conf_high": ("97.5 %", "X97.5..", "CI97.5", "0.975]", "ci_high", "ci_upp", "ci_upper",
                  "upper_ci", "upper.CL", "ci.ub"),
    "df": ("dof",),
}  # fmt: skip
# Text columns that name a model's terms.
TERM_SYNONYMS = (
    "rownames", "rowname", "names", "name", "index", "variable", "Coefficient", "coef", "Parameter",
    "covariate",
)  # fmt: skip
# Summary statistics: paired when each side has one of a group that the other side lacks.
PAIRED_NAMES = (
    ("mean", "avg", "average"),
    ("sd", "std", "stddev", "std_dev"),
    ("n", "count"),
    ("median", "p50", "q50", "50%"),
    ("q25", "p25", "25%", "1st Qu."),
    ("q75", "p75", "75%", "3rd Qu."),
)


# --------------------------------------------------------------------------
# Column names


def normalize_name(name: str) -> str:
    """strip -> lower -> "." to "_" -> runs of other characters to "_" -> strip "_".

    Letters outside ASCII are kept rather than collapsed, so "β" and "γ" stay distinct;
    a name that normalises to nothing keeps its stripped original."""
    s = name.strip().lower().replace(".", "_")
    s = re.sub(r"[\W_]+", "_", s).strip("_")
    return s or name.strip()


_VALUE_OF = {normalize_name(src): tgt for tgt, srcs in SYNONYMS.items() for src in srcs}
_LABEL_OF = _VALUE_OF | {normalize_name(src): "term" for src in TERM_SYNONYMS}
_GROUP_OF = {normalize_name(n): i for i, names in enumerate(PAIRED_NAMES) for n in names}


def mapped_label(name: str) -> str:
    """The preset's name for a column of labels called ``name``."""
    norm = normalize_name(name)
    return _LABEL_OF.get(norm, norm)


def _texts(col: Column) -> list[str | None]:
    labels = np.array([*(col.labels or ()), None], dtype=object)
    codes = np.asarray(col.values, dtype=np.int64)
    return labels[codes if col.mask is None else np.where(col.mask, -1, codes)].tolist()


def _repeated_row_names(
    columns: Sequence[Column], names: Sequence[str], other: Iterable[str], fixed: set[int]
) -> set[int]:
    """Row names that only repeat another text column, as R's ``data.frame()`` keeps them.
    They are needed after all when the ``other`` table does not have that column."""
    texts = {i: _texts(c) for i, c in enumerate(columns) if c.type in TEXT_TYPES}
    out: set[int] = set()
    for i in texts:
        if i in fixed or normalize_name(columns[i].name) not in ("rownames", "rowname", "index"):
            continue
        same = (k for k in texts if k != i and k not in out and texts[k] == texts[i])
        if any(names[k] in other for k in same):
            out.add(i)
    return out


def _numbers(col: Column) -> np.ndarray:
    values = np.asarray(col.values, dtype=np.float64)
    return values if col.mask is None else np.where(col.mask, np.nan, values)


def _is_statistic(t: Column, estimate: Column, std_error: Column) -> bool:
    """``t`` equals the estimate over its standard error, to about two decimals. In a single
    row a whole number may do so by chance."""
    with np.errstate(all="ignore"):
        ratio = _numbers(estimate) / _numbers(std_error)
    shown = _numbers(t)
    ok = np.isfinite(ratio) & np.isfinite(shown)
    ratio, shown = ratio[ok], shown[ok]
    if not ok.any() or (len(shown) == 1 and shown[0] == round(shown[0])):
        return False
    return bool((np.abs(shown - ratio) <= 0.01 * (1 + np.abs(shown))).all())


def _is_probability(p: Column) -> bool:
    values = _numbers(p)
    return p.type == "float64" and bool((np.isnan(values) | (values >= 0) & (values <= 1)).all())


def _preset_names(columns: Sequence[Column], names: list[str], fixed: set[int]) -> list[str]:
    """One table's names under the preset. Columns in ``fixed`` keep theirs."""
    out, taken = list(names), set(names)
    for i, col in enumerate(columns):
        target = (_LABEL_OF if col.type in TEXT_TYPES else _VALUE_OF).get(names[i])
        if target is not None and i not in fixed and target not in taken:
            out[i] = target

    def only(name: str) -> int | None:
        """The one numeric column called ``name`` that may be renamed."""
        found = [i for i, n in enumerate(names) if n == name]
        free = len(found) == 1 and found[0] not in fixed
        return found[0] if free and columns[found[0]].type in NUMBER_TYPES else None

    def at(name: str) -> Column | None:
        return columns[out.index(name)] if out.count(name) == 1 else None

    if (i := only("value")) is not None and "std_error" in out and "estimate" not in out:
        out[i] = "estimate"  # survival, MASS and nlme call it Value
    estimate, std_error = at("estimate"), at("std_error")
    for name in ("t", "z"):
        i = only(name)
        if i is None or estimate is None or std_error is None or "statistic" in out:
            continue
        if _is_statistic(columns[i], estimate, std_error):
            out[i] = "statistic"
    if (i := only("p")) is not None and "p_value" not in out and "statistic" in out:
        out[i] = "p_value" if _is_probability(columns[i]) else "p"
    if (i := only("f")) is not None and {"p_value", "sum_sq"} <= set(out):
        out[i] = "f_value"  # an analysis of variance; R's own name for it
    return out


def column_names(
    a: Sequence[Column],
    b: Sequence[Column],
    *,
    maps: tuple[Mapping[str, str], Mapping[str, str]] = ({}, {}),
    keys: Iterable[str] = (),
    preset: bool = True,
) -> tuple[list[str | None], list[str | None]]:
    """The names of two tables' columns after each side's column map and, with ``preset``,
    the statistics preset; None for row names that only repeat another column. Numeric
    columns that ``keys`` declares by a name both sides have keep it."""
    sides, norms, mapped = (a, b), [], []
    for columns, column_map in zip(sides, maps, strict=True):
        chosen = {normalize_name(k): normalize_name(v) for k, v in column_map.items()}
        own = [normalize_name(c.name) for c in columns]
        norms.append([chosen.get(n, n) for n in own])
        mapped.append({i for i, n in enumerate(own) if n in chosen})
    if not preset:
        return list(norms[0]), list(norms[1])
    wanted = {normalize_name(k) for k in keys}
    declared = wanted & set(norms[0]) & set(norms[1])
    out: list[list[str]] = []
    for s, (columns, names) in enumerate(zip(sides, norms, strict=True)):
        numeric = {i for i, c in enumerate(columns) if c.type in NUMBER_TYPES}
        kept = {i for i in numeric if names[i] in declared}
        new = _preset_names(columns, names, mapped[s] | kept)
        times = Counter(new)  # two names for one thing: each keeps its own if B has it too
        out.append([o if times[n] > 1 and o in norms[1 - s] else n
                    for n, o in zip(new, names, strict=True)])  # fmt: skip
    _on_both_or_neither(sides, norms, out)
    _pair_left_over(out)
    final: list[list[str | None]] = []
    for s, columns in enumerate(sides):
        fixed = mapped[s] | {i for i, n in enumerate(norms[s]) if n in wanted}
        repeats = _repeated_row_names(columns, out[s], out[1 - s], fixed)
        final.append([None if i in repeats else n for i, n in enumerate(out[s])])
    return final[0], final[1]


def _on_both_or_neither(
    sides: Sequence[Sequence[Column]], norms: Sequence[list[str]], out: list[list[str]]
) -> None:
    """Give a name that both tables use for the same kind of column back to it, unless both
    rename it alike."""
    where = {
        (n, c.type in TEXT_TYPES): k
        for k, (n, c) in enumerate(zip(norms[1], sides[1], strict=True))
    }
    for i, (n, c) in enumerate(zip(norms[0], sides[0], strict=True)):
        k = where.get((n, c.type in TEXT_TYPES))
        if k is not None and out[0][i] != out[1][k]:
            out[0][i] = out[1][k] = n


def _pair_left_over(out: list[list[str]]) -> None:
    """Call a summary statistic on B as on A when each side has one name of its group left
    over (``PAIRED_NAMES``)."""
    left: dict[int, tuple[list[int], list[int]]] = {}
    for s in (0, 1):
        for i, n in enumerate(out[s]):
            if n in _GROUP_OF and n not in out[1 - s]:
                left.setdefault(_GROUP_OF[n], ([], []))[s].append(i)
    for ia, ib in left.values():
        if len(ia) == len(ib) == 1:
            out[1][ib[0]] = out[0][ia[0]]


# --------------------------------------------------------------------------
# Term labels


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


class TermContext:
    """What the input data says about names and factor levels (for the data-aware rules)."""

    def __init__(self, data: Frame | None):
        self.names = frozenset(c.name for c in data.columns) if data is not None else frozenset()
        self._text = (
            {c.name: c for c in data.columns if c.type in TEXT_TYPES} if data is not None else {}
        )
        self._levels: dict[str, frozenset[str]] = {}
        columns = data.columns if data is not None else ()
        self.flags = frozenset(c.name for c in columns if c.type == "bool")
        self.numbers = frozenset(c.name for c in columns if c.type in ("int32", "float64"))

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


def _bare_one(label: str, ctx: TermContext) -> str | None:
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


_CALLS = "log|log2|log10|log1p|expm1|exp|sqrt"
_CALL = re.compile(rf"(?:I|(?:(?:np|numpy)\.)?(?:{_CALLS}))\([^'\"]*\)", re.S)


_FLAG = re.compile(
    r"(?P<var>[A-Za-z.][\w.]*?)(?:(?P<level>TRUE|FALSE)|::(?P<py>TRUE|FALSE|True|False))"
)


def _call_one(part: str) -> str | None:
    """``I(x ** 2)`` and ``np.log(x)`` as R writes them. Not ``x ^ 2`` with spaces, which is
    Python's exclusive or."""
    if not _CALL.fullmatch(part) or " ^ " in part:
        return None
    text = re.sub(rf"\b(?:np|numpy)\.(?=(?:{_CALLS})\()", "", part)
    return re.sub(r"\s+", "", text).replace("**", "^")


def _level_one(part: str, ctx: TermContext) -> str | None:
    """The levels of numeric and true/false variables written one way: ``yr::2002.0`` as
    ``yr::2002``, and both R's ``dTRUE`` and Python's ``d::True`` as ``d::TRUE``. The true level
    of a true/false column of the data goes by the column's own name, as in packages that use
    it as a number."""
    if part in ctx.names:
        return None
    if m := _FLAG.fullmatch(part):
        level = (m["level"] or m["py"]).upper()
        own = level == "TRUE" and m["var"] in ctx.flags
        return m["var"] if own else f"{m['var']}::{level}"
    var, sep, level = part.partition("::")
    if not sep or var not in ctx.numbers:
        return None
    try:
        number = float(level)
    except ValueError:
        return None
    return f"{var}::{int(number) if number.is_integer() else number!r}"


def _in_order(label: str, ctx: TermContext) -> str | None:
    """An interaction with its parts sorted, since R and Python order them differently. Only
    when every part is known, so that a level such as "a:b" is never taken apart."""
    parts = _INTERACTION.split(label)

    def known(part: str) -> bool:
        var, _, level = part.partition("::")
        return var in ctx.names or level in ("TRUE", "FALSE") or bool(_CALL.fullmatch(part))

    return ":".join(sorted(parts)) if len(parts) > 1 and all(map(known, parts)) else None


def _rules(ctx: TermContext) -> list[Callable[[str], str | None]]:
    def intercept(s: str) -> str | None:
        return "Intercept" if s in _INTERCEPTS and s not in ctx.names else None

    def fit(s: str) -> str | None:
        if s.startswith("fit_") and s[4:] in ctx.names and s not in ctx.names:
            return s[4:]
        return None

    return [
        intercept,
        _per_part(_factor_one),
        fit,
        _per_part(lambda s: _bare_one(s, ctx)),
        _per_part(_call_one),
        _per_part(lambda s: _level_one(s, ctx)),
        lambda s: _in_order(s, ctx),
    ]


def term_labels(
    a: Sequence[str], b: Sequence[str], ctx: TermContext
) -> tuple[dict[str, str], dict[str, str], bool]:
    """Rewrite both sides' distinct labels rule by rule. A rule is applied to both or to
    neither, and only if it stays one-to-one on each: otherwise two terms of one side would
    become the same. Returns the changed labels of each side and whether a rule was skipped."""
    current = [{s: s for s in labels} for labels in (a, b)]
    skipped = False
    for rule in _rules(ctx):
        proposal = [{old: rule(new) or new for old, new in side.items()} for side in current]
        if all(len(set(side.values())) == len(side) for side in proposal):
            current = proposal
        else:
            skipped = True
    changed = [{old: new for old, new in side.items() if old != new} for side in current]
    return changed[0], changed[1], skipped
