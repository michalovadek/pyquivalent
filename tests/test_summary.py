"""The summary: small made-up comparisons, one per pitfall, put through the real alignment,
agreement and record code and printed.

``summary_pitfalls.txt`` holds what each prints and is meant to be read. After a change that
is meant to alter it, ``uv run python tests/test_summary.py`` rewrites it: read its diff.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyquivalent.agreement import compare
from pyquivalent.align import align
from pyquivalent.frame import Column, Frame
from pyquivalent.record import alignment_json, size_outcomes, to_json_safe, worst_rows
from pyquivalent.submission import CompareSpec
from pyquivalent.summary import (
    OUTCOME_TEXT,
    _digits,
    _percent,
    format_summary,
    format_systems,
    quartiles,
    times,
)

EXPECTED = Path(__file__).with_name("summary_pitfalls.txt")
INF, NA = math.inf, None

# ---------------------------------------------------------------- made-up sizes


def _frame(name: str, data: Mapping[str, list]) -> Frame:
    """A table; None is a missing cell."""
    cols = []
    for k, v in data.items():
        if not v and k == "term":
            cols.append(Column(k, "string", np.zeros(0, np.int32), None, ()))
            continue
        if any(isinstance(x, str) for x in v):
            cols.append(Frame.from_dict(name, {k: v}).columns[0])
            continue
        mask = np.array([x is None for x in v])
        values = np.array([0.0 if x is None else x for x in v], dtype=np.float64)
        cols.append(Column(k, "float64", values, mask if mask.any() else None))
    return Frame(name, tuple(cols))


def _tables(data: dict | None) -> dict[str, Frame] | None:
    """One table (column -> cells), or several (name -> table)."""
    if data is None:
        return None
    several = all(isinstance(v, dict) for v in data.values())
    return {k: _frame(k, v) for k, v in (data if several else {"result": data}).items()}


def _size(
    a: dict | None,
    b: dict | None,
    *,
    n: int = 1000,
    spec: CompareSpec | None = None,
    status: tuple[str, str] = ("ok", "ok"),
    side_a: dict | None = None,
    side_b: dict | None = None,
    ms: tuple[list[float], list[float]] | None = None,
    **outcomes: Any,
) -> dict:
    """One entry of a record's ``sizes``, as the compare stage builds it."""
    ta, tb = _tables(a), _tables(b)
    size: dict[str, Any] = {
        "size": n,
        "sides": {
            "a": {"status": status[0], **(side_a or {})},
            "b": {"status": status[1], **(side_b or {})},
        },
        "alignment": None,
        "agreement": None,
        "extracts": {"worst_rows": []},
        "input_check": {"matched": True},
        "speed": None,
    }
    if ms is not None:
        size["speed"] = {
            s: {"per_call_ns": [x * 1e6 for x in v]} for s, v in zip("ab", ms, strict=True)
        }
    if ta is not None and tb is not None:
        rep = align(ta, tb, spec=spec or CompareSpec(), data=None)
        agreement = compare(rep)
        size["alignment"] = alignment_json(rep)
        size["agreement"] = agreement.to_json()
        size["extracts"] = {"worst_rows": worst_rows(rep, agreement)}
        outcomes = {"alignment": rep.outcomes, "agreement": agreement.outcomes(), **outcomes}
    outcomes = {"input_matched": True, **outcomes}
    size["outcomes"] = size_outcomes(statuses=dict(zip("ab", status, strict=True)), **outcomes)
    return to_json_safe(size)


T = ["(Intercept)", "x1", "x2"]
EST, SE = [0.51, 0.99, -0.49], [0.031, 0.032, 0.033]
GROUPS = {"firm": [f"g{i}" for i in range(500)]}
Y = [math.sin(i) for i in range(500)]


def _by(factor: float, x: list, only: int | None = None) -> list:
    return [v * factor if only is None or i == only else v for i, v in enumerate(x)]


def _fit(est: list = EST, se: list = SE, **more: list) -> dict[str, list]:
    return {"term": T, "estimate": est, "std_error": se, **more}


def _vector(*values: float | None) -> dict[str, list]:
    return {"term": T, "value": list(values)}


FIT = _fit()
WIDE = {f"x{j}": [math.sin(i * j) for i in range(500)] for j in range(1, 41)}
OFF = {"x7": 1.004, "x31": 1 + 1e-9, "x12": 1 + 1e-11}
COVARIANCE = {
    "row": [r for r in T for _ in T],
    "col": T * 3,
    "value": [SE[i] ** 2 if i == j else 1e-4 for i in range(3) for j in range(3)],
}
VAR = [2.04, 0.91, 0.95]
FOUR = ((1000, 0.022, 0.12), (10_000, 0.098, 0.16), (100_000, 0.9, 0.7), (1_000_000, 11.0, 8.0))
RAISED = {"error": {"message": "ValueError: too many rows for this method\nTraceback ..."}}

# title -> the sizes of one comparison
PITFALLS: dict[str, list[dict]] = {
    # nothing wrong
    "every value equal": [_size(FIT, FIT)],
    "rounding error only": [_size(FIT, _fit(_by(1 + 3e-15, EST)))],
    "values that are zero up to rounding": [
        _size(_vector(1.0, 2.0, 1e-17), _vector(1.0, 2.0, -3e-17))
    ],
    "standard errors called 'Std. Error' and 'std_err'": [
        _size(
            {"rownames": T, "Estimate": EST, "Std. Error": SE},
            {"index": T, "coef": EST, "std_err": SE},
        )
    ],
    "missing on both sides": [
        _size(
            _fit([0.51, NA, -0.49], [0.031, NA, 0.033]), _fit([0.51, NA, -0.49], [0.031, NA, 0.033])
        )
    ],
    "a named vector against a bare array": [_size({"name": T, "value": EST}, {"value": EST})],
    # differences
    "same estimates, another formula for the standard errors": [
        _size(FIT, _fit(se=_by(1.005, SE)))
    ],
    "a small estimate with a large standard error": [
        _size(_fit([0.51, 0.0010, -0.49], [0.1] * 3), _fit([0.51, 0.0012, -0.49], [0.1] * 3))
    ],
    "one odd group of 500": [
        _size({**GROUPS, "y": Y}, {**GROUPS, "y": _by(1.004, _by(1 + 1e-15, Y), 211)})
    ],
    "40 columns, 3 of them off": [
        _size(
            {**GROUPS, **WIDE},
            {**GROUPS, **{k: _by(OFF.get(k, 1.0), v, 100) for k, v in WIDE.items()}},
        )
    ],
    "opposite signs": [_size(_vector(*EST), _vector(*_by(-1, EST)))],
    "percent against proportion": [_size(_vector(*EST), _vector(*_by(100, EST)))],
    "variances named std_error": [_size(FIT, _fit(se=[x**2 for x in SE]))],
    "confidence limits differ": [
        _size(_fit(conf_low=[0.45, 0.93, -0.55]), _fit(conf_low=[0.40, 0.90, -0.60]))
    ],
    "p-values from t against normal": [
        _size(_fit(p_value=[0.030, 0.049, 0.2]), _fit(p_value=[0.026, 0.044, 0.19]))
    ],
    "no names, values in another order": [_size({"value": EST}, {"value": EST[::-1]})],
    "a text column differs": [
        _size(
            {**_vector(*EST), "label": ["a", "b", "c"]},
            {**_vector(*EST), "label": ["a", "b", "d"]},
            spec=CompareSpec(keys=("term",)),
        )
    ],
    "a number against infinity": [_size(_vector(1.0, 375.0, 3.0), _vector(1.2, INF, 3.0))],
    "infinities of opposite sign, 38 of them": [
        _size(
            {**GROUPS, "y": [INF] * 38 + Y[38:]},
            {**GROUPS, "y": [-INF] * 38 + _by(1.01, Y[38:], 0)},
        )
    ],
    "the same infinity on both sides": [_size(_vector(1.0, INF, 3.0), _vector(1.0, INF, 3.0))],
    # not comparable
    "one term missing on A": [_size(_fit([0.51, NA, -0.49], [0.031, NA, 0.033]), FIT)],
    "39 of 500 values missing on B": [
        _size(
            {**GROUPS, "y": Y}, {**GROUPS, "y": [NA if i % 13 == 5 else v for i, v in enumerate(Y)]}
        )
    ],
    "every value missing on B": [_size(FIT, _fit([NA] * 3, [NA] * 3))],
    "one term absent from B": [_size(FIT, {k: v[:2] for k, v in FIT.items()})],
    "terms named differently on B": [_size(FIT, {**FIT, "term": ["const", "beta_x1", "beta_x2"]})],
    "standard errors called robust_se on B": [
        _size(FIT, {"term": T, "estimate": EST, "robust_se": SE})
    ],
    "standard errors under two names no rule knows": [
        _size(
            {"term": T, "estimate": EST, "se_cluster": SE},
            {"term": T, "estimate": EST, "cluster_se": _by(2, SE)},
        )
    ],
    "B gives a covariance matrix instead": [
        _size({"result": FIT}, {"result": {"term": T, "estimate": EST}, "vcov": COVARIANCE})
    ],
    "standard errors as text on B": [
        _size(FIT, {"term": T, "estimate": EST, "std_error": [f"({x})" for x in SE]})
    ],
    "a vector against a table with one column": [
        _size(_vector(*EST), {"term": T, "estimate": EST})
    ],
    "tables named differently": [
        _size(
            {"coef": _vector(*EST), "se": _vector(*SE)},
            {"params": _vector(*EST), "bse": _vector(*SE)},
        )
    ],
    "two tables, one with a difference and a gap": [
        _size(
            {
                "coef": _vector(*EST),
                "fit": {"stat": ["r2", "aic", "bic"], "value": [0.41, 812.0, 830.0]},
            },
            {
                "coef": _vector(*EST),
                "fit": {"stat": ["r2", "aic", "bic"], "value": [0.41, 814.0, NA]},
            },
        )
    ],
    "two columns that both mean estimate on A": [
        _size({"term": T, "params": EST, "coef": EST}, {"term": T, "estimate": EST})
    ],
    "repeated names": [_size({**FIT, "term": ["a", "a", "b"]}, {**FIT, "term": ["a", "a", "b"]})],
    "no names, and different numbers of values": [_size({"value": EST}, {"value": EST[:2]})],
    "B returns nothing": [_size(FIT, {k: [] for k in FIT})],
    "a convergence flag on A only, beside a vector": [
        _size({"value": EST, "converged": ["yes", "no", "yes"]}, {"value": EST})
    ],
    "text returned on both sides": [_size({"value": ["x1", "x2"]}, {"value": ["x1", "x9"]})],
    "nothing but labels, the same on both sides": [
        _size({"term": ["x1", "x2"]}, {"term": ["x2", "x1"]})
    ],
    "another variable selected on B, with equal estimates": [
        _size(
            {"coef": _vector(*EST), "selected": {"term": ["x1", "x2"]}},
            {"coef": _vector(*EST), "selected": {"term": ["x1", "x9"]}},
        )
    ],
    "the same rows in another order, when order matters": [
        _size(FIT, {k: v[::-1] for k, v in FIT.items()}, spec=CompareSpec(order_matters=True))
    ],
    "numbers missing on B, p-values apart": [
        _size(_fit(p_value=[0.3, 0.1, 0.2]), _fit([NA] * 3, [NA] * 3, p_value=[0.4, 0.1, 0.2]))
    ],
    "different values missing on each side": [
        _size(
            _vector(NA, 2.0, 3.0, 4.0) | {"term": list("abcd")},
            _vector(1.0, NA, NA, NA) | {"term": list("abcd")},
        )
    ],
    "text cells that look like numbers, missing on B": [
        _size(
            {**_vector(*EST), "zip": ["01234", "1e5", "nan"]},
            {**_vector(*EST), "zip": ["01234", NA, NA]},
            spec=CompareSpec(keys=("term",)),
        )
    ],
    "a differing estimate without a standard error": [
        _size(_fit([1.0, 2.0, 3.0], [0.0, 0.1, 0.1]), _fit([5.0, 2.0, 3.0], [0.0, 0.1, 0.1]))
    ],
    "a matrix against a vector": [
        _size({"row": [1, 2, 3], "col": [1, 1, 1], "value": EST}, {"value": EST})
    ],
    "long names that differ at the end": [
        _size(
            {"average_marginal_effects_by_group": _fit(), "other": _vector(*EST)},
            {
                "average_marginal_effects_by_group": _fit(_by(1.01, EST), _by(1.02, SE)),
                "other": _vector(*EST),
            },
        )
    ],
    "a second table that is empty on both sides": [
        _size(
            {"coef": _vector(*EST), "dropped": {"term": []}},
            {"coef": _vector(*EST), "dropped": {"term": []}},
        )
    ],
    "names that a cut would make the same": [
        _size(
            {
                "term": [
                    f"treatment_group_with_{x}_income:region_north_2019" for x in ("high", "low")
                ],
                "value": [1.0, 2.0],
            },
            {
                "term": [
                    f"treatment_group_with_{x}_income:region_north_2019" for x in ("high", "low")
                ],
                "value": [1.1, 2.1],
            },
        )
    ],
    "numbers and gaps as names, a text value missing and one that differs": [
        _size(
            {"year": [2001.0, 2002.0, 2003.0], "y": [1.0, 2.0, 3.0], "best": ["a", "b", "c"]},
            {"year": [2001.0, 2002.0, NA], "y": [1.0, 2.5, 3.0], "best": ["a", "z", "c"]},
            spec=CompareSpec(keys=("year",)),
        )
    ],
    # the run
    "B raised an error": [_size(FIT, None, status=("ok", "call_error"), side_b=RAISED)],
    "the data could not be read": [
        {
            **_size(
                None,
                None,
                status=("not_run", "not_run"),
                data_error="data_invalid",
                side_a={"not_run_reason": "data_error"},
                side_b={"not_run_reason": "data_error"},
            ),
            "data_error": {"kind": "data_invalid", "message": "ValueError: CSV line 3 has 2 cells"},
        }
    ],
    "the sides received different data": [
        {
            **_size(FIT, FIT, input_matched=False),
            "input_check": {
                "matched": False,
                "differences": [{"side": "b", "column": "x1", "fields": ["type", "missing"]}],
            },
        }
    ],
    "a bootstrap": [_size(FIT, _fit(se=[0.0322, 0.0326, 0.0333]), stochastic=True)],
    "outputs that vary, warnings and a slow extract": [
        _size(
            FIT,
            FIT,
            side_a={
                "warnings": ["glm.fit: algorithm did not converge", "x"],
                "extract_outweighs_call": True,
            },
            side_b={
                "self_agreement": {
                    "varied": True,
                    "min_digits": 14.4,
                    "mismatches": 1,
                    "not_comparable": 2,
                },
                "warnings": ["w" * 300],
                "warnings_capped": True,
            },
        )
    ],
    # times and sizes
    "a call 1,000 times as long on B, timed once": [
        _size(FIT, FIT, ms=([1.9, 2.0, 2.3], [2000.0]))
    ],
    "four sizes": [
        _size(
            _vector(*VAR),
            _vector(*_by(1 - 1 / n, VAR)),
            n=n,
            ms=([a * 0.95, a, a * 1.05], [b * 0.9, b, b * 1.1]),
        )
        for n, a, b in FOUR
    ],
    "four sizes, the last not run on B, a column on A only": [
        *(_size(FIT, {"term": T, "estimate": EST}, n=n, ms=([a], [b])) for n, a, b in FOUR[:3]),
        _size(
            FIT,
            None,
            n=FOUR[3][0],
            status=("ok", "not_run"),
            side_b={"not_run_reason": "side_time_used"},
        ),
    ],
}


def _record(sizes: list[dict]) -> dict:
    side = {"language_version": "1.0", "install": {"status": "ok"}, "resolved": []}
    return {
        "run": {"id": "id", "trigger": "local"},
        "submission": {"title": "t"},
        "sides": {"a": {**side, "language": "r"}, "b": {**side, "language": "python"}},
        "sizes": sizes,
    }


def _systems() -> dict[str, dict]:
    """Runs on three systems: a patch version apart, and one that could not install."""
    four = PITFALLS["four sizes"]
    failed = [_size(FIT, None, n=n, status=("ok", "install_failed")) for n in (1000, 10_000)]
    records = {"linux": _record(four[:2]), "macos": _record(failed), "windows": _record(four[:2])}
    for rec, patch in zip(records.values(), (18, 17, 17), strict=True):
        rec["sides"]["a"] |= {"language_version": "4.6.2", "threads": 4}
        rec["sides"]["b"] |= {"language_version": f"3.13.{patch}", "implementation": "CPython",
                              "resolved": [{"name": "pkg", "version": "1.0"}]}  # fmt: skip
    records["macos"]["sides"]["b"]["install"] = {"status": "install_failed", "error": "no wheel"}
    return records


def _pages() -> str:
    """Every pitfall's summary, without the version and run lines they share."""
    pages = []
    for title, sizes in PITFALLS.items():
        body = format_summary(_record(sizes)).splitlines()[4:-2]
        pages.append("\n".join([f"=== {title}", "", *body]))
    pages.append("\n".join(["=== three systems in one table", "", format_systems(_systems())]))
    return "\n\n\n".join(pages) + "\n"


# ---------------------------------------------------------------- tests


def test_pitfalls_read_as_expected() -> None:
    assert _pages() == EXPECTED.read_text(encoding="utf-8")


def test_identical_means_everything_was_compared_and_equal() -> None:
    shown = {t for t, s in PITFALLS.items() if "0 (identical)" in format_summary(_record(s))}
    assert "every value equal" in shown
    for size in (size for title in shown for size in PITFALLS[title]):
        v = size["agreement"]["values"]
        assert v["identical"] == v["compared"] == v["on_a"] == v["on_b"]
        assert not size["agreement"]["not_comparable"] and size["input_check"]["matched"]


def test_no_verdicts_and_a_width_that_fits() -> None:
    text = _pages()
    verdict = r"\b(pass|passed|fail|failed|equivalent|faster|slower)\b"
    assert not re.search(verdict, text, re.IGNORECASE)
    assert max(map(len, text.splitlines())) <= 130


def test_a_caller_can_ask_for_longer_lists() -> None:
    named = {f"only_{i}": EST for i in range(8)}
    rec = _record([_size(_fit(_by(1.01, EST), _by(1.01, SE), **named), FIT)])
    short, long = format_summary(rec), format_summary(rec, lines_max=50)
    assert "only_4 " in short and "only_5 " not in short and "+3 more in record.json" in short
    assert "only_7 " in long and "more in record.json" not in long
    assert short.count("█") > 0 and long.count("█") > short.count("█")  # six values differ


def test_every_alignment_outcome_shows() -> None:
    # by a note, or as an entry of the list of what could not be compared
    listed = {"different_columns", "different_rows", "table_missing", "column_types_differ"}
    docs = (Path(__file__).parents[1] / "docs" / "records.md").read_text(encoding="utf-8")
    table = docs.split("The alignment outcomes say")[1].split("### ")[0]
    raised = set(re.findall(r"^\| .*?\|", table, re.M))
    raised = {name for cell in raised for name in re.findall(r"`(\w+)`", cell)}
    assert len(raised) > 15
    assert raised <= listed | set(OUTCOME_TEXT)


@pytest.mark.parametrize(
    ("digits", "text"),
    [(16.0, "0.000001%"), (8.0, "0.000001%"), (6.27, "0.000054%"), (3.0, "0.1%"), (2.3, "0.51%"),
     (1.4, "4%"), (0.4585, "35%"), (-math.log10(2), "200%"), ("-inf", "Inf")],
)  # fmt: skip
def test_percentages_are_rounded_up(digits, text) -> None:
    assert _percent(digits) == text
    if text.endswith("%"):
        assert float(text[:-1]) >= 100 * 10**-digits * (1 - 1e-5)


def test_digits_never_read_negative_zero() -> None:
    # a difference just above the larger value gives digits a hair below 0 (seen on NIST Filip)
    assert [_digits(d) for d in (-0.03, -0.2, 14.56, -INF)] == ["0.0", "-0.2", "14.6", "-Inf"]


@pytest.mark.parametrize(
    ("a", "b", "want"),
    [
        # three rounds: the full range
        ([10.2e6, 11.6e6, 13.0e6], [11.4e6, 17.6e6, 17.1e6], ("11.6 ± 2.8 ms", "17.1 ± 6.2 ms")),
        # seven rounds: the quartiles are the 2nd and the 6th; an outlier does not move them
        ([1e9, 2e9, 3e9, 4e9, 5e9, 6e9, 99e9], [2e9] * 7, ("4.00 ± 4.00 s", "2.00 ± 0.00 s")),
        # one round has no spread; two rounds stay within the data
        ([5e6], [4e6, 6e6], ("5.00 ms", "5.00 ± 2.00 ms")),
        # a unit is left where three significant digits round to 1000 of it
        ([999.6], [850], ("1.00 us", "0.850 us")),
        ([1.5e12], [], ("1,500 s", "not measured")),
        # nothing impossible is shown
        ([float("nan"), "x", -1], [0, 0], ("not measured", "0 ± 0 ns")),
    ],
)  # fmt: skip
def test_median_time_per_call(a, b, want) -> None:
    assert times({"a": {"per_call_ns": a}, "b": {"per_call_ns": b}}) == want


def test_quartiles_are_the_numbers_behind_the_times() -> None:
    speed = {"a": {"per_call_ns": [3.0, 1.0, 2.0]}, "b": None}
    assert quartiles(speed, "a") == (1.0, 2.0, 3.0)
    assert quartiles(speed, "b") is None and quartiles(None, "a") is None


def test_version_lines() -> None:
    rec = _record([])
    wanted = {
        "language_version": "4.4.3",
        "threads": 1,
        "resolved_r": "4.3",
        "resolved_r_fallback": True,
    }
    rec["sides"]["a"].update(wanted, resolved=[{"name": "fixest", "version": "0.14.2"}])
    rec["sides"]["b"].update(threads=4, implementation="CPython")
    lines = format_summary(rec).splitlines()
    assert lines[1] == (
        "A  R 4.4.3 (R 4.3 was wanted, but is not available here), 1 thread: fixest 0.14.2"
    )
    assert lines[2] == "B  Python 1.0 (CPython), 4 threads: no packages requested"
    rec["sides"]["b"]["install"] = {"status": "install_failed", "error": "no such package"}
    assert format_summary(rec).splitlines()[2] == "B  Python: could not install (no such package)"


def test_a_package_from_git_shows_its_commit() -> None:
    rec = _record([])
    sha = "0123456789" * 4
    rec["sides"]["a"]["resolved"] = [
        {"name": "one", "version": "1.0", "source": "github::own/one", "sha": sha},
        {"name": "two", "version": "2.0", "source": "https://gitlab.com/own/two.git", "sha": sha},
        {"name": "three", "version": "3.0", "source": "RSPM", "sha": None},
    ]
    rec["sides"]["b"]["resolved"] = [
        {"name": "four", "version": "4.0", "source": f"git+https://github.com/own/four@{sha}",
         "sha": sha},
    ]  # fmt: skip
    lines = format_summary(rec).splitlines()
    assert lines[1].endswith(": one 1.0 (GitHub 0123456), two 2.0 (commit 0123456), three 3.0")
    assert lines[2].endswith(": four 4.0 (GitHub 0123456)")


def test_a_shared_table_keeps_the_notes_that_explain_a_gap() -> None:
    lost = _record([_size(FIT, None, n=1000, status=("ok", "load_error"), side_b=RAISED)])
    text = format_systems({"linux": lost})
    assert "! linux        1,000   not compared (B load error)" in text
    assert "B load error: ValueError: too many rows for this method" in text


def test_one_language_on_both_sides_leaves_it_out_of_the_table() -> None:
    rec = _record(PITFALLS["four sizes"])
    assert "A (R)" in format_summary(rec) and "B (Python)" in format_summary(rec)
    rec["sides"]["b"] = {**rec["sides"]["b"], "language": "r"}
    header = next(x for x in format_summary(rec).splitlines() if "values compared" in x)
    assert header.split()[-4:] == ["A", "B", "values", "compared"]


if __name__ == "__main__":
    EXPECTED.write_text(_pages(), encoding="utf-8", newline="\n")
    print(f"wrote {EXPECTED}")
