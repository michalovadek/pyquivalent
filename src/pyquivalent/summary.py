"""A plain-text summary of a record, for any reader first and for experts below.

It opens with both sides' versions and a table with one row per size: how much the values
differ at most, how long a call takes and how many values were compared. What needs saying
about a size goes in notes under its row. Two short lists over all sizes follow: what could
not be compared, when there is any, and the values that differ most.

The summary reports degrees (percentages, digits, times) and facts (statuses, outcomes),
never a verdict: no "pass", "fail" or "equivalent", and no reading of the times. Statuses
are shown in words ("could not install", not ``install_failed``) for that reason. A ``!``
marks a size where something could not be compared, a side failed or the inputs differed.

Values go by a plain name (``_name_of``), such as "estimate of x2" or "y of cluster c3",
so that no knowledge of the outputs' tables is needed.

``difference``, ``times``, ``compared`` and ``marked`` give one size's cells of the table, for
other pages that show records; ``quartiles`` gives the numbers behind ``times``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .record import clean_ns

STATUS_TEXT = {
    "ok": "ok",
    "load_error": "load error",
    "call_error": "call error",
    "unsupported": "unsupported return value",
    "timeout": "timed out",
    "crashed": "crashed",
    "install_failed": "could not install",
    "not_run": "not run",
}
LANGUAGE_TEXT = {"python": "Python", "r": "R"}
REASON_TEXT = {
    "timed_out_at_smaller_size": "timed out at a smaller size",
    "data_error": "data error",
    "side_time_used": "its time limit was used up",
}
TYPE_TEXT = {
    "float64": "numbers",
    "int32": "numbers",
    "bool": "true/false",
    "string": "text",
    "category": "text",
    "date": "dates",
    "datetime": "datetimes",
}
# Outcomes shown as a note in these words. The others show up elsewhere: in the list of what
# could not be compared, or in a note that says more (statuses, inputs, warnings).
OUTCOME_TEXT = {
    "output_too_large": "an output was too large to compare",
    "output_unreadable": "an output could not be read",
    "declared_key_unused": "a name in keys is in neither output",
    "ambiguous_columns": "one side returned two columns that mean the same",
    "empty_output": "both outputs are empty",
    "empty_output_a": "A's output is empty",
    "empty_output_b": "B's output is empty",
    "key_ambiguous": "one side returned two columns that name its values",
    "key_missing": "a table lacks the names given in keys",
    "no_common_keys": "the two sides name their values in different ways",
    "cannot_align": "nothing names the values, and the sides returned different numbers of them",
    "aligned_by_position": "nothing names the values, so they are paired in order",
    "ambiguous_terms": "a rule for term names was skipped: it would not map them one to one",
    "key_types_differ": "the names of the values are of different types on the two sides",
    "keys_not_unique": "several values have the same name, so they cannot be matched",
    "no_rows_matched": "the two sides have no name in common",
    "order_differs": "the values come in a different order",
    "stochastic_monte_carlo": "random draws",
}
SIDES = ("a", "b")
FLOOR_PERCENT = 1e-6  # differences below 8 digits' worth all read 0.000001%
BAR_CELLS = 16  # one per digit; no pair of values counts more than 16
LINES_MAX = 5  # lines in each of the two lists, unless the caller asks for more
NAME_MAX = 40  # characters of a value's name
MESSAGE_MAX = 80  # characters of an error message or warning


def _mapping(x: Any) -> Mapping[str, Any]:
    return x if isinstance(x, Mapping) else {}


def _count(n: Any) -> str:
    return f"{n:,}" if isinstance(n, int) else str(n)


def _plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _printable(text: Any) -> str:
    return "".join(c if c.isprintable() else " " for c in str(text))


def _name(text: Any) -> str:
    """A value's name, cut in the middle: long names often differ at the end."""
    name = _printable(text)
    half = (NAME_MAX - 3) // 2
    return name if len(name) <= NAME_MAX else f"{name[: NAME_MAX - 3 - half]}...{name[-half:]}"


def _fit(names: Sequence[tuple[str, str]]) -> list[str]:
    """A list's names, each a (name, count) pair, cut unless two would then read the same."""
    cut = [_name(name) for name, _ in names]
    if len(set(cut)) < len({name for name, _ in names}):
        cut = [_printable(name) for name, _ in names]
    return [name + count for name, (_, count) in zip(cut, names, strict=True)]


def _first_line(text: Any) -> str:
    lines = str(text or "").strip().splitlines()
    line = _printable(lines[0]) if lines else ""
    return line if len(line) <= MESSAGE_MAX else line[: MESSAGE_MAX - 3] + "..."


def _side(size: Mapping[str, Any], s: str) -> Mapping[str, Any]:
    return _mapping(_mapping(size.get("sides")).get(s))


# ---------------------------------------------------------------- numbers


def _round_up(x: float) -> float:
    """``x`` > 0 rounded up to two significant digits, so that "at most" holds."""
    x = float(f"{x:.12g}")  # 0.1 rather than 0.1000000000000016
    scale = 10.0 ** (1 - math.floor(math.log10(x)))
    return float(f"{math.ceil(round(x * scale, 9)) / scale:.2g}")


def _percent(digits: Any) -> str:
    """The relative difference 10^-digits as a percentage, rounded up and never below
    ``FLOOR_PERCENT``. ``digits`` as the record has it: a number, or "-inf"."""
    d = float(digits)
    if math.isinf(d):
        return "Inf"
    p = max(_round_up(100 * 10**-d), FLOOR_PERCENT)
    return f"{p:.7f}".rstrip("0").rstrip(".") + "%"


def _bar(d: float) -> str:
    n = min(max(round(d), 0), BAR_CELLS) if math.isfinite(d) else 0
    return "█" * n + "░" * (BAR_CELLS - n)


def _digits(d: float) -> str:
    if math.isinf(d):
        return "-Inf"
    return f"{round(d, 1) + 0.0:.1f}"  # + 0.0: a hair below 0 reads "0.0", not "-0.0"


def _value(x: Any, numeric: bool = True) -> str:
    """A cell of the record: numbers to seven significant digits, a missing one as NA."""
    if x is None:
        return "NA"
    if not numeric:
        return _name(x)
    v = float(x)
    return f"{v:.7g}" if math.isfinite(v) else ("Inf" if v > 0 else "-Inf")


def _unit(ns: float) -> tuple[str, float]:
    """The unit in which ``ns`` rounds to less than 1000 at three significant digits, and
    its length in ns; seconds above that."""
    if round(ns) < 1000:
        return "ns", 1.0
    for unit, scale in (("us", 1e3), ("ms", 1e6)):
        if float(f"{ns / scale:.3g}") < 1000:
            return unit, scale
    return "s", 1e9


def _rounds(speed: Any, s: str) -> list[float]:
    return clean_ns(_mapping(_mapping(speed).get(s)).get("per_call_ns"))


def quartiles(speed: Any, s: str) -> tuple[float, float, float] | None:
    """The quartiles of side ``s``'s times per call over the timed rounds, in ns. They are at
    (n + 1) p, so three rounds give their lowest, middle and highest time."""
    rounds = _rounds(speed, s)
    if not rounds:
        return None
    low, median, high = np.quantile(rounds, (0.25, 0.5, 0.75), method="weibull").tolist()
    return low, median, high


def times(speed: Any) -> tuple[str, str]:
    """Each side's median time per call ± the interquartile range, in the slower side's unit.
    The median is given to three significant digits or, from 1,000 s on, in whole seconds. The
    range has as many decimals as the median. One round has no spread. The two ranges should
    overlap when both sides run the same code. In simulations from timings on GitHub's
    runners they nearly always did; with half the range, one in 50 did not."""
    found = [quartiles(speed, s) for s in SIDES]
    unit, scale = _unit(max((q[1] for q in found if q is not None), default=0.0))
    texts = []
    for s, q in zip(SIDES, found, strict=True):
        if q is None:
            texts.append("not measured")
            continue
        low, median, high = (v / scale for v in q)
        rounded = float(f"{median:.3g}")
        places = max(0, 2 - math.floor(math.log10(rounded))) if rounded > 0 else 0
        spread = f" ± {high - low:,.{places}f}" if len(_rounds(speed, s)) > 1 else ""
        texts.append(f"{median:,.{places}f}{spread} {unit}")
    return texts[0], texts[1]


# ---------------------------------------------------------------- one size's row and notes


def _columns(size: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """The compared columns, as (name, column); see ``_column``."""
    tables = _mapping(size.get("agreement")).get("tables") or []
    return [(_column(size, t["table"], c["column"]), c) for t in tables for c in t["columns"]]


def _column(size: Mapping[str, Any], table: Any, column: Any) -> str:
    """A column's name, as ``table.column`` when the outputs hold several tables. Empty for
    a vector's values, which only the harness calls "value"."""
    if _several(size):
        return f"{table}.{column}"
    found = _aligned(size, table)
    one_side = [*(found.get("only_a_columns") or ()), *(found.get("only_b_columns") or ())]
    columns = {*(found.get("value_columns") or ()), *(found.get("type_mismatch") or ()), *one_side}
    return "" if column == "value" and columns <= {"value"} else str(column)


def _entry(size: Mapping[str, Any], table: Any, key: Any) -> str:
    """What a value belongs to: a model term ("x2"), a matrix cell ("x1, x2"), another key
    with its column ("cluster c3"), or its position, from 1, when nothing names it."""
    values = ["NA" if v is None else str(v) for v in key or []]
    found = _aligned(size, table)
    names = found.get("keys") or []
    if found.get("aligned_by_position"):
        return f"value {int(values[0]) + 1}"
    if set(names) <= {"term", "row", "col"}:
        return ", ".join(values)
    return ", ".join(f"{n} {v}" for n, v in zip(names, values, strict=False))


def _name_of(
    size: Mapping[str, Any], table: Any, column: Any, key: Any, count: int = 1
) -> tuple[str, str]:
    """A value's plain name, and how many more like it a line stands for."""
    entry, name = _entry(size, table, key), _column(size, table, column)
    if name:
        paired = _aligned(size, table).get("aligned_by_position")
        entry = f"{name}, {entry}" if paired else f"{name} of {entry}"
    return entry, _more(count)


def _more(count: int) -> str:
    return f", +{count - 1:,} more" if count > 1 else ""


def _several(size: Mapping[str, Any]) -> bool:
    al = _mapping(size.get("alignment"))
    return sum(len(al.get(k) or ()) for k in ("tables", "only_a_tables", "only_b_tables")) > 1


def _aligned(size: Mapping[str, Any], table: Any) -> Mapping[str, Any]:
    tables = _mapping(size.get("alignment")).get("tables") or []
    return next((t for t in tables if t.get("name") == table), {})


def _failed(size: Mapping[str, Any]) -> list[str]:
    return [s for s in SIDES if _side(size, s).get("status", "ok") != "ok"]


def _status(side: Mapping[str, Any]) -> str:
    status = side.get("status")
    return STATUS_TEXT.get(str(status), str(status))


def difference(size: Mapping[str, Any]) -> str:
    """The largest difference as a percentage; or that everything is equal, or that nothing
    was compared, with the reason if a side or the data is it."""
    agreement = _mapping(size.get("agreement"))
    values = _mapping(agreement.get("values"))
    if _all_equal(size):
        return "0 (identical)"
    if not values.get("compared"):
        why = "no data" if size.get("data_error") else ""
        why = why or ", ".join(f"{s.upper()} {_status(_side(size, s))}" for s in _failed(size))
        return "not compared" + (f" ({why})" if why else "")
    columns = [c for _, c in _columns(size) if c["kind"] == "numeric" and not c["derived"]]
    columns = [c for c in columns if c["n"] > c["not_comparable"]]
    if not columns:
        return "text or p-values only"
    if all(c["identical"] == c["n"] - c["not_comparable"] for c in columns):
        return "0%"
    return _percent(agreement["headline"]["digits"])


def _all_equal(size: Mapping[str, Any]) -> bool:
    """Everything either side returned was compared, and it is equal. Tables may hold
    nothing but keys: then their rows all have a counterpart."""
    agreement = _mapping(size.get("agreement"))
    values = _mapping(agreement.get("values"))
    tables = _mapping(size.get("alignment")).get("tables") or []
    return bool(
        any(t.get("aligned_rows") for t in tables)
        and values.get("identical") == values.get("on_a") == values.get("on_b")
        and not agreement.get("not_comparable")
        and "order_differs" not in (size.get("outcomes") or [])
        and _mapping(size.get("input_check")).get("matched") is not False
    )


def _input_check(check: Mapping[str, Any]) -> str:
    diffs = check.get("differences") or []

    def what(d: dict) -> str:
        return f"{d['side'].upper()} {d['column'] or '(rows)'}: {'/'.join(d['fields'])}"

    shown = ", ".join(what(d) for d in diffs[:3])
    more = f" and {len(diffs) - 3} more" if len(diffs) > 3 else ""
    return "the two sides did not receive the same data" + (f" ({shown}{more})" if shown else "")


def _side_notes(size: Mapping[str, Any], s: str) -> list[str]:
    side, name = _side(size, s), s.upper()
    notes = []
    if s in _failed(size):
        text = f"{name} {_status(side)}"
        if side.get("not_run_reason"):
            text += f" ({REASON_TEXT.get(side['not_run_reason'], side['not_run_reason'])})"
        message = _first_line(_mapping(side.get("error")).get("message"))
        notes.append(text + (f": {message}" if message else ""))
    same = _mapping(side.get("self_agreement"))
    if same.get("varied"):
        how = []
        if same.get("min_digits") not in (None, BAR_CELLS):
            how.append(f"by at most {_percent(same['min_digits'])}")
        if same.get("mismatches"):
            how.append(f"in {_plural(same['mismatches'], 'text value')}")
        if same.get("not_comparable"):
            how.append(f"with {_plural(same['not_comparable'], 'value')} missing in one of them")
        notes.append(f"{name}'s repeated outputs differ" + "".join(f", {x}" for x in how)[1:])
    warnings = [w for w in side.get("warnings") or [] if isinstance(w, str) and w]
    if warnings:
        more = [f"+{len(warnings) - 1} more"] if len(warnings) > 1 else []
        more += ["others not kept"] if side.get("warnings_capped") is True else []
        tail = f" ({', '.join(more)})" if more else ""
        notes.append(f"{name} warned: {_first_line(warnings[0])}{tail}")
    if side.get("extract_outweighs_call") is True:
        notes.append(f"{name}'s extract took longer than its call")
    return notes


def _value_notes(size: Mapping[str, Any]) -> list[str]:
    """What the percentage does not say about the values compared."""
    agreement = _mapping(size.get("agreement"))
    head, values = _mapping(agreement.get("headline")), _mapping(agreement.get("values"))
    fewest = float(head.get("digits", BAR_CELLS))
    notes = []
    for column, c in _columns(size):
        label, compared = _name(column), c["n"] - c["not_comparable"]
        if c["derived"] and c["worst"] is not None and float(c["worst"]) < fewest:
            notes.append(f"{label} differs by at most {_percent(c['worst'])}, not counted above")
        if c["mismatches"]:
            what = label or "the output"
            notes.append(f"{what} differs in {c['mismatches']:,} of {_plural(compared, 'case')}")
    if head.get("column") == "estimate" and -math.inf < fewest < 4:
        tables = agreement["tables"]
        z = [
            t["se_scale_max_z"]
            for t in tables
            if any(c["column"] == "estimate" for c in t["columns"])
        ]
        if None not in z and max(z) > 0:
            notes.append(f"estimates differ by at most {_round_up(max(z)):g} standard errors")
    for key, what in (("missing_on_both", "NA"), ("infinite_on_both", "Inf")):
        if n := values.get(key):
            verb = "is" if n == 1 else "are"
            notes.append(f"{_plural(n, 'value')} {verb} {what} on both sides, counted as equal")
    return notes


def _outcome_notes(size: Mapping[str, Any]) -> list[str]:
    """The outcomes in words; one that is about a table names it when there are several."""
    several = _several(size)
    of_tables: dict[str, list[str]] = {}
    for t in _mapping(size.get("alignment")).get("tables") or []:
        for o in t.get("outcomes") or []:
            tables = of_tables.setdefault(o, [])
            if o != "aligned_by_position" or t.get("value_columns"):  # else nothing was paired
                tables.append(_name(t["name"]))
    notes = []
    for o in size.get("outcomes") or []:
        if o not in OUTCOME_TEXT:
            continue
        if o not in of_tables:
            notes.append(OUTCOME_TEXT[o])
        elif several:
            notes += [f"table {name}: {OUTCOME_TEXT[o]}" for name in of_tables[o]]
        elif of_tables[o]:
            notes.append(OUTCOME_TEXT[o])
    return notes


def _notes(size: Mapping[str, Any]) -> list[str]:
    notes = []
    if err := size.get("data_error"):
        notes.append(f"{err.get('kind')}: {_first_line(err.get('message'))}")
    check = _mapping(size.get("input_check"))
    if check.get("matched") is False:
        notes.append(_input_check(check))
    notes += _value_notes(size)
    notes += _outcome_notes(size)
    return notes + _side_notes(size, "a") + _side_notes(size, "b")


def compared(size: Mapping[str, Any]) -> str:
    """How many values were compared, out of the most that one side returned."""
    v = _mapping(_mapping(size.get("agreement")).get("values"))
    return f"{v['compared']:,} of {max(v['on_a'], v['on_b']):,}" if v else "-"


def marked(size: Mapping[str, Any]) -> bool:
    """Whether the size gets a ``!``: something could not be compared, a side failed or the
    inputs differed."""
    agreement = _mapping(size.get("agreement"))
    return bool(
        agreement.get("not_comparable")
        or not (_mapping(agreement.get("values")).get("compared") or _all_equal(size))
        or _failed(size)
        or _mapping(size.get("input_check")).get("matched") is False
    )


def _aligned_text(rows: Sequence[Sequence[str]]) -> list[str]:
    """``rows`` with their cells padded to common widths, three spaces apart; the first
    cell, a size, to the right."""
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    w[0] = max(w[0], 9)
    return [
        "   ".join([f"{r[0]:>{w[0]}}", *(f"{x:<{n}}" for x, n in zip(r[1:], w[1:], strict=True))])
        for r in rows
    ]


def _table(
    labelled: Sequence[tuple[str, dict]], sides: Mapping[str, Any], *, brief: bool = False
) -> list[str]:
    """One row per size, each after its label. ``brief`` keeps only the notes that explain a
    ``!`` and that its row does not already give."""
    sizes = [size for _, size in labelled]
    langs = [_mapping(sides.get(s)).get("language") for s in SIDES]
    names = ["A", "B"]
    if langs[0] != langs[1]:
        names = [f"{n} ({LANGUAGE_TEXT.get(x, x)})" for n, x in zip(names, langs, strict=True)]
    timed = any(size.get("speed") for size in sizes)
    rows = [["size", "differ by at most", *(names if timed else []), "values compared"]]
    for label, size in labelled:
        cells = times(size.get("speed")) if timed else ()
        rows.append([label, difference(size), *cells, compared(size)])
    header, *body = _aligned_text(rows)
    lines = [f"  {header}"]
    if timed:
        lines.insert(0, " " * (2 + header.index(names[0])) + "median time per call ± IQR")
    for size, text in zip(sizes, body, strict=True):
        lines.append(("! " if marked(size) else "  ") + text)
        notes = _notes(size)
        if brief:
            notes = [x for x in notes if marked(size) and x not in difference(size)]
        lines += [" " * (2 + header.index(rows[0][1])) + note for note in notes]
    return lines


# ---------------------------------------------------------------- the two lists


def _lost(size: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """What could not be compared at one size: each value's name, how many
    more a line stands for and the reason."""
    agreement = _mapping(size.get("agreement"))
    numeric = {
        (t["table"], c["column"])
        for t in agreement.get("tables") or []
        for c in t["columns"]
        if c["kind"] == "numeric"
    }
    out = []
    for x in agreement.get("not_comparable") or []:
        kind, table, column, a, b = x["kind"], x["table"], x["column"], x["a"], x["b"]
        why = f"only returned by {'A' if b is None else 'B'}"
        more = ""
        if column is not None:
            name = _column(size, table, column) or "the values"
        else:
            name = f"table {table}" if _several(size) else "everything"
        if kind == "value":
            name, more = _name_of(size, table, column, x["key"], x["count"])
            gone, held, value = ("A", "B", b) if a is None else ("B", "A", a)
            why = f"NA in {gone}"
            if x["count"] == 1:
                why += f", {_value(value, (table, column) in numeric)} in {held}"
        elif kind == "row":
            entry = _entry(size, table, x["key"]) + (f" in {table}" if _several(size) else "")
            name, more = f"everything for {entry}", _more(x["count"])
        elif kind == "type":
            why = f"{TYPE_TEXT.get(a, a)} in A, {TYPE_TEXT.get(b, b)} in B"
        elif kind == "ambiguous":
            why = "one of several columns that mean the same"
        elif kind == "unaligned":
            why = "could not be matched"
        out.append((name, more, why))
    return out


def _not_comparable(sizes: list[dict], most: int) -> list[str]:
    """What could not be compared; what recurs at every size compared takes one line."""
    lost = [(_count(s.get("size")), _lost(s)) for s in sizes if s.get("agreement")]
    always = [x for x in lost[0][1] if all(x in xs for _, xs in lost)] if len(lost) > 1 else []
    rows = [("all sizes", *x) for x in always]
    rows += [(n, *x) for n, xs in lost for x in xs if x not in always]
    if not rows:
        return []
    shown, more = rows[:most], len(rows) - most
    names = _fit([(name, count) for _, name, count, _ in shown])
    text = _aligned_text([(r[0], name, r[3]) for r, name in zip(shown, names, strict=True)])
    lines = ["", "! Not comparable", *(f"  {x}" for x in text)]
    return lines + ([f"  +{more:,} more in record.json"] if more > 0 else [])


def _most_differing(sizes: list[dict], most: int) -> list[str]:
    """The values that differ most over all sizes, p-values left out. A column's infinite
    differences share one line."""
    found = []
    for size in sizes:
        columns = {
            (t["table"], c["column"]): c
            for t in _mapping(size.get("agreement")).get("tables") or []
            for c in t["columns"]
        }
        for w in _mapping(size.get("extracts")).get("worst_rows") or []:
            table, column = w["table"], columns[w["table"], w["column"]]
            if column["derived"]:
                continue
            for r in w["rows"]:
                d = float(r["digits"])
                n = column["cells"]["infinite_difference"] if math.isinf(d) else 1
                name = _name_of(size, table, w["column"], r["key"], n)
                values = (_value(r["a"]), _value(r["b"]))
                bar = f"{_bar(d)} {_digits(d):>5}"
                found.append((d, _count(size.get("size")), name, [*values, bar]))
    if not found:
        return []
    found.sort(key=lambda x: x[0])
    found = found[:most]
    names = _fit([name for _, _, name, _ in found])
    rows = [["size", "", "A", "B", "digits of agreement (at most 16)"]]
    rows += [[size, name, *rest] for (_, size, _, rest), name in zip(found, names, strict=True)]
    if any(x.startswith("-") for r in rows for x in r[2:4]):  # line the digits up
        for r in rows:
            r[2:4] = [x if x.startswith("-") else f" {x}" for x in r[2:4]]
    return ["", "Most differing values", *(f"  {x}" for x in _aligned_text(rows))]


# ---------------------------------------------------------------- the whole


def package_text(p: Mapping[str, Any]) -> str:
    """A package's name and version, and its commit if it was installed from one."""
    text = f"{p['name']} {p.get('version') or '?'}"
    if not p.get("sha"):
        return text
    host = "GitHub" if "github" in str(p.get("source")).lower() else "commit"
    return f"{text} ({host} {p['sha'][:7]})"


def _versions(side: Mapping[str, Any], *, brief: bool = False) -> str:
    """The language, its version, the threads and the packages; ``brief`` leaves out the
    patch version, the implementation and the threads."""
    lang = LANGUAGE_TEXT.get(side.get("language", ""), str(side.get("language")))
    install = side.get("install") or {}
    if install.get("status") != "ok":
        return f"{lang}: could not install ({_first_line(install.get('error'))})"
    version = str(side.get("language_version") or "?")
    head = f"{lang} {'.'.join(version.split('.')[:2]) if brief else version}"
    impl = side.get("implementation")
    if impl and impl != lang and not brief:
        head += f" ({impl})"
    if side.get("resolved_r_fallback"):
        head += f" (R {side.get('resolved_r')} was wanted, but is not available here)"
    threads = side.get("threads")
    if threads and not brief:
        head += f", {_plural(threads, 'thread')}"
    pkgs = [package_text(p) for p in side.get("resolved") or []]
    if brief and not pkgs:
        return head
    return head + ": " + (", ".join(pkgs) if pkgs else "no packages requested")


def format_summary(record: dict, *, lines_max: int = LINES_MAX) -> str:
    """The record as plain text (see the module docstring), with at most ``lines_max`` lines
    in each of the two lists."""
    run, sides = record.get("run") or {}, record.get("sides") or {}
    sizes = record.get("sizes") or []
    lines = [_printable((record.get("submission") or {}).get("title", ""))]
    lines += [f"{s.upper()}  {_versions(sides.get(s) or {})}" for s in SIDES]
    if sizes:
        lines += ["", *_table([(_count(x.get("size")), x) for x in sizes], sides)]
        lines += [*_not_comparable(sizes, lines_max), *_most_differing(sizes, lines_max)]
    lines += ["", f"run {run.get('id')} ({run.get('trigger')})"]
    return "\n".join(line.rstrip() for line in lines)


def format_systems(records: Mapping[str, Mapping[str, Any]]) -> str:
    """One table for one comparison's runs on several operating systems, by their names. It
    leaves out what ``format_summary`` gives for each run: the title, patch versions, threads,
    the notes that explain no ``!`` and the two lists."""
    lines = []
    for s in SIDES:
        texts: dict[str, list[str]] = {}
        for system, record in records.items():
            side = (record.get("sides") or {}).get(s) or {}
            texts.setdefault(_versions(side, brief=True), []).append(system)
        for i, (text, systems) in enumerate(texts.items()):
            where = f"   [{', '.join(systems)}]" if len(texts) > 1 else ""
            lines.append(f"{' ' if i else s.upper()}  {text}{where}")
    labelled = [
        (f"{'' if i else system:<9}{_count(size.get('size')):>9}", size)
        for system, record in records.items()
        for i, size in enumerate(record.get("sizes") or [])
    ]
    if labelled:
        sides = next(iter(records.values())).get("sides") or {}
        lines += ["", *_table(labelled, sides, brief=True)]
    return "\n".join(line.rstrip() for line in lines)
