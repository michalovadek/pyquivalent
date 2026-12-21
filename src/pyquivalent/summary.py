"""A plain-text summary of a record: one block per size, then the sides' versions.

It reports degrees (digits, z, ratios) and facts (statuses, outcomes), never a verdict:
no "pass", "fail" or "equivalent". Statuses are shown in words ("could not install",
not ``install_failed``) for that reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .align import PRIMARY_COLUMNS
from .record import extract_scale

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
READING_TEXT = {
    "a_faster": "A faster",
    "b_faster": "B faster",
    "indistinguishable": "indistinguishable",
}
LANGUAGE_TEXT = {"python": "Python", "r": "R"}
REASON_TEXT = {
    "timed_out_at_smaller_size": "timed out at a smaller size",
    "data_error": "data error",
    "side_time_used": "its time limit was used up",
}
_WIDTH = 16  # label column
BY_COLUMN_MAX = 8  # columns named on the "by column" line
WARNING_SHOWN = 100  # characters of a side's first warning


def _line(label: str, text: str) -> str:
    return f"  {label:<{_WIDTH}}{text}"


def _first_line(text: Any, limit: int = 120) -> str:
    lines = str(text or "").strip().splitlines()
    first = lines[0] if lines else ""
    return first if len(first) <= limit else first[: limit - 3] + "..."


def _digits(d: Any) -> str:
    # + 0.0 after rounding: a hair below 0 reads "0.0", not "-0.0" (a sign error to a reader)
    return "n/a" if d is None else f"{round(d, 1) + 0.0:.1f}"


def _where(head: dict, *, with_table: bool, alignment: Any) -> str:
    """Where the headline's digits were found: the column, its table when there are
    several, and the row, by its key columns ("estimate, term = x2"), by its position for
    rows paired by position ("position 0", counted from 0), or by the key's values alone
    when the alignment does not name the key columns ("estimate, row x2")."""
    text = str(head.get("column"))
    if with_table:
        text += f" in table {head.get('table')}"
    key = head.get("key")
    if not key:
        return text
    values = [str(v) for v in key]
    tables = _mapping(alignment).get("tables") or []
    table = next((_mapping(t) for t in tables if _mapping(t).get("name") == head.get("table")), {})
    names = [str(n) for n in table.get("keys") or []]
    if table.get("aligned_by_position") is True and len(values) == 1:
        return f"{text}, position {values[0]}"
    if names and len(names) == len(values):
        return text + ", " + ", ".join(f"{n} = {v}" for n, v in zip(names, values, strict=True))
    return text + ", row " + ", ".join(values)


def _headline(agreement: dict | None, *, with_table: bool, alignment: Any = None) -> str:
    """The headline, the fewest digits over the cells it is taken over, and where, with the
    cells that had no digits: "min 16.0 digits on 2 of 4 cells (estimate, term = x1);
    1 not comparable (std_error); 1 missing or infinite on both sides"."""
    head = (agreement or {}).get("headline")
    if not head:
        return "not compared"
    cells, with_digits = head.get("cells"), head.get("with_digits")
    missing = head.get("not_comparable") or 0
    cols = ", ".join(head.get("not_comparable_columns") or [])
    if head.get("digits") is None:
        text = f"n/a, {head.get('reason') or 'no digits'}"
    else:
        text = f"min {_digits(head.get('digits'))} digits"
        if cells is not None and with_digits is not None and with_digits < cells:
            text += f" on {with_digits} of {cells} cells"
        text += f" ({_where(head, with_table=with_table, alignment=alignment)})"
    if missing:
        text += f"; {missing} not comparable ({cols})"
    agreeing = head.get("agreeing_without_digits") or 0
    if agreeing:
        text += f"; {agreeing} missing or infinite on both sides"
    if head.get("exact_mismatches"):
        text += f"; {head['exact_mismatches']} exact mismatches"
    return text


def _by_column(agreement: dict | None) -> str | None:
    """The worst digits of each column the headline was taken over, when there are two or
    more: "estimate 14.6, std_error 2.3" (``table.column`` across several tables). The
    headline alone hides that, for example, estimates agree where standard errors don't."""
    ag = agreement or {}
    tables = [t for t in ag.get("tables") or [] if isinstance(t, dict)]
    cols = [
        (t, c)
        for t in tables
        for c in t.get("columns") or []
        if isinstance(c, dict) and c.get("kind") == "numeric" and not c.get("derived")
    ]
    if (ag.get("headline") or {}).get("basis") == "primary":
        cols = [(t, c) for t, c in cols if c.get("column") in PRIMARY_COLUMNS]
    if len(cols) < 2:
        return None
    many = len(tables) > 1
    items = [
        f"{t.get('table')}.{c.get('column')}" if many else str(c.get("column")) for t, c in cols
    ]
    items = [f"{name} {_digits(c.get('worst'))}" for name, (_, c) in zip(items, cols, strict=True)]
    more = len(items) - BY_COLUMN_MAX
    return ", ".join(items[:BY_COLUMN_MAX]) + (f", +{more} more" if more > 0 else "")


def _warnings(side: dict) -> list[str]:
    return [w for w in side.get("warnings") or [] if isinstance(w, str) and w]


def _warning_lines(sides: dict) -> list[str]:
    """Per side that warned, its first warning (cut), how many more and whether more were
    raised than the record keeps; the first under the label, the next indented."""
    texts = []
    for s in ("a", "b"):
        side = sides.get(s) or {}
        ws = _warnings(side)
        if not ws:
            continue
        extra = [f"+{len(ws) - 1} more"] if len(ws) > 1 else []
        if side.get("warnings_capped") is True:
            extra.append("and others not kept")
        tail = f" ({', '.join(extra)})" if extra else ""
        texts.append(f"{s.upper()} {_first_line(ws[0], WARNING_SHOWN)}{tail}")
    return [
        _line("warnings", text) if i == 0 else " " * (2 + _WIDTH) + text
        for i, text in enumerate(texts)
    ]


def _input_check(check: dict | None) -> str:
    if not check or check.get("matched") is None:
        return "not available"
    if check["matched"]:
        return "matched"
    diffs = check.get("differences") or []

    def what(d: dict) -> str:
        fields = d.get("fields") or [d.get("field")]
        return f"{d['side'].upper()} {d['column'] or '(rows)'}: {'/'.join(map(str, fields))}"

    shown = ", ".join(what(d) for d in diffs[:3])
    more = f" and {len(diffs) - 3} more" if len(diffs) > 3 else ""
    return f"differed ({shown}{more})" if shown else "differed"


def _se_scale(agreement: dict | None) -> str | None:
    """The largest difference between the two sides' estimates in standard errors, over the
    rows of every table with both columns; None when no table has them."""
    zs = [t["se_scale_max_z"] for t in (agreement or {}).get("tables", [])]
    zs = [z for z in zs if z is not None]
    return f"max |A - B| / max(SE_A, SE_B) = {max(zs):.3g}" if zs else None


def _speed(speed: dict | None) -> str:
    if not speed:
        return "not measured"
    if speed.get("ratio") is None:
        return "no rounds fit the budget"
    text = f"B/A {speed['ratio']:.3f}"
    ci = speed.get("ci95")
    if not ci:  # one round: a ratio, but no interval and so no reading
        return text + " [no interval]"
    text += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    reading = speed.get("reading")
    if reading:
        text += " " + READING_TEXT.get(reading, str(reading))
    if (speed.get("protocol") or {}).get("ci_basis") == "rounds":
        text += " [single process]"
    return text


def duration_text(ns: float) -> str:
    """``850 ns``, ``12.3 us``, ``4 ms``, ``2.5 s``, ``1,500 s``: three significant digits,
    in the unit where they round to less than 1000."""
    if round(ns) < 1000:
        return f"{ns:.0f} ns"
    for unit, scale in (("us", 1e3), ("ms", 1e6), ("s", 1e9)):
        text = f"{ns / scale:.3g}"
        if float(text) < 1000:
            return f"{text} {unit}"
    return f"{ns / 1e9:,.0f} s"


def _against_call(r: float) -> str:
    if r < 0.01:
        return "<1% of a call"
    if r < 1:
        return f"{r:.0%} of a call"
    return f"{r:.1f}x a call" if r < 10 else f"{r:,.0f}x a call"


def _mapping(x: Any) -> Mapping[str, Any]:
    return x if isinstance(x, Mapping) else {}


def extract_times(size: Any) -> str | None:
    """Each side's extract(result) time, which the speed ratio leaves out, against a call's:
    ``A 2.5 ms, 25% of a call; B none``. From the warm samples when the size has a speed
    measurement, else each process's first call ("(first call)"); "-" for a side that has
    no time because it did not run. None when neither side has one. ``size`` may come from
    an untrusted record (the site): impossible values count as none."""
    size = _mapping(size)
    sides, speed = _mapping(size.get("sides")), _mapping(size.get("speed"))
    parts, any_time = [], False
    for s in ("a", "b"):
        side = _mapping(sides.get(s))
        sc = extract_scale(side, speed.get(s))
        if sc is None:
            parts.append(f"{s.upper()} " + ("none" if side.get("status", "ok") == "ok" else "-"))
            continue
        any_time = True
        ns, call_ns, warm = sc
        text = f"{s.upper()} {duration_text(ns)}" + ("" if warm else " (first call)")
        if call_ns:
            text += ", " + _against_call(ns / call_ns)
        parts.append(text)
    return "; ".join(parts) if any_time else None


def _self_agreement(sa: dict | None) -> str:
    if not sa:
        return "-"
    n = sa.get("processes", 0)
    procs = f"{n} process" + ("" if n == 1 else "es")
    if not sa.get("varied"):
        return f"no variation ({procs})"
    d = sa.get("min_digits")
    worst = "not comparable" if d is None else f"min {_digits(d)} digits"
    missing = sa.get("not_comparable") or 0
    if missing and d is not None:
        worst += f"; {missing} cells not comparable"
    return f"varied, {worst} ({sa.get('variants', 0)} variants, {procs})"


def _side_status(side: dict) -> str:
    status = side.get("status", "")
    text = STATUS_TEXT.get(status, status)
    reason = side.get("not_run_reason")
    if status == "not_run" and reason:
        text += f" ({REASON_TEXT.get(reason, reason)})"
    err = side.get("error")
    if err and err.get("message"):
        text += ": " + _first_line(err["message"])
    return text


def _size_block(size: dict) -> list[str]:
    data = size.get("data") or {}
    rows = data.get("nrows")
    title = f"size {size.get('size')}"
    if rows is not None and rows != size.get("size"):
        title += f" ({rows} rows)"
    lines = [title]
    err = size.get("data_error")
    if err:
        text = f"{err.get('kind')}: {_first_line(err.get('message'))}"
        lines.append(_line("data", "could not be prepared, " + text))
    agreement = size.get("agreement")
    many = len((agreement or {}).get("tables", [])) > 1
    lines.append(_line("input check", _input_check(size.get("input_check"))))
    alignment = size.get("alignment")
    lines.append(_line("agreement", _headline(agreement, with_table=many, alignment=alignment)))
    by_column = _by_column(agreement)
    if by_column:
        lines.append(_line("min by column", by_column))
    se_scale = _se_scale(agreement)
    if se_scale:
        lines.append(_line("estimates", se_scale))
    cert = size.get("certified")
    if cert:
        parts = [f"{s.upper()} {_headline(cert.get(s), with_table=False)}" for s in ("a", "b")]
        lines.append(_line("certified", "; ".join(parts)))
    lines.append(_line("speed", _speed(size.get("speed"))))
    sides = size.get("sides") or {}
    extract = extract_times(size)
    if extract:
        lines.append(_line("extract", extract + " (not part of the speed ratio)"))
    sa = [f"{s.upper()} {_self_agreement((sides.get(s) or {}).get('self_agreement'))}"
          for s in ("a", "b")]  # fmt: skip
    lines.append(_line("self-agreement", "; ".join(sa)))
    if any((sides.get(s) or {}).get("status") != "ok" for s in ("a", "b")):
        st = [f"{s.upper()} {_side_status(sides.get(s) or {})}" for s in ("a", "b")]
        lines.append(_line("sides", "; ".join(st)))
    lines += _warning_lines(sides)
    lines.append(_line("outcomes", _outcomes(size)))
    return lines


def _outcomes(size: dict) -> str:
    """The outcomes, with the columns of ``values_not_comparable`` and the sides of
    ``modified_input``."""
    shown = []
    for name in size.get("outcomes") or []:
        if name == "values_not_comparable":
            entries = ((size.get("agreement") or {}).get("not_comparable")) or []
            cols = list(dict.fromkeys(str(e.get("column")) for e in entries))
            name += f" ({', '.join(cols)})" if cols else ""
        elif name in ("modified_input", "extract_outweighs_call"):
            sides = size.get("sides") or {}
            which = [s.upper() for s in ("a", "b") if (sides.get(s) or {}).get(name) is True]
            name += f" ({', '.join(which)})" if which else ""
        elif name == "warned":
            sides = size.get("sides") or {}
            which = [s.upper() for s in ("a", "b") if _warnings(sides.get(s) or {})]
            name += f" ({', '.join(which)})" if which else ""
        shown.append(name)
    return ", ".join(shown) or "none"


def _footer(name: str, side: dict) -> str:
    lang = LANGUAGE_TEXT.get(side.get("language", ""), str(side.get("language")))
    install = side.get("install") or {}
    if install.get("status") != "ok":
        return f"{name}  {lang}: could not install ({_first_line(install.get('error'))})"
    head = f"{name}  {lang} {side.get('language_version') or '?'}"
    impl = side.get("implementation")
    if impl and impl != lang:
        head += f" ({impl})"
    if side.get("resolved_r_fallback"):
        head += f" (R {side.get('resolved_r')} was wanted, but is not available here)"
    threads = side.get("threads")
    if threads:
        head += f", {threads} thread" + ("" if threads == 1 else "s")
    pkgs = [f"{p['name']} {p.get('version') or '?'}" for p in side.get("resolved") or []]
    return head + ": " + (", ".join(pkgs) if pkgs else "no packages requested")


def format_summary(record: dict) -> str:
    """The record as plain text: per size the input check, the headline (the fewest digits,
    and where) and the fewest digits of each column it was taken over, the largest estimate
    difference in standard errors, certified digits, speed ratio [CI] and reading,
    self-agreement, the sides' warnings and outcomes; then both sides' language, thread
    count and requested package versions."""
    run = record.get("run") or {}
    sub = record.get("submission") or {}
    lines = [f"pyquivalent: {sub.get('title', '')}", f"run {run.get('id')} ({run.get('trigger')})"]
    for size in record.get("sizes") or []:
        lines += ["", *_size_block(size)]
    sides = record.get("sides") or {}
    lines += ["", *(_footer(s.upper(), sides.get(s) or {}) for s in ("a", "b"))]
    return "\n".join(lines)
