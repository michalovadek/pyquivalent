import json
import math

import numpy as np
import pytest

from pyquivalent.agreement import (
    DIGITS_CAP,
    TAU,
    AgreementReport,
    cell_classes,
    compare,
    digits,
    self_agreement,
)
from pyquivalent.align import align
from pyquivalent.frame import Frame
from pyquivalent.submission import CompareSpec

STATS = CompareSpec()


def fr(data: dict, name: str = "result") -> Frame:
    return Frame.from_dict(name, data)


def cmp(a: dict, b: dict, spec: CompareSpec = STATS) -> AgreementReport:
    return compare(align({"result": fr(a)}, {"result": fr(b)}, spec=spec, data=None))


def col(rep: AgreementReport, name: str):
    return next(c for c in rep.tables[0].columns if c.column == name)


def test_digits_basic_identical_and_one_ulp():
    d = digits(np.array([1.0]), np.array([1.0 + 1e-10]), scale=1.0)
    assert d[0] == pytest.approx(10.0, abs=1e-6)
    d = digits(np.array([1.5, 0.0, -2.0]), np.array([1.5, 0.0, -2.0]), scale=1.0)
    assert d.tolist() == [DIGITS_CAP] * 3
    d = digits(np.array([1.0]), np.array([np.nextafter(1.0, 2.0)]), scale=1.0)
    assert 15.5 < d[0] <= 16.0


def test_digits_near_zero_uses_scale_floor():
    a = np.array([1.0, 1e-17])
    b = np.array([1.0, 2e-17])
    scale = float(np.sqrt(np.mean(np.concatenate([a, b]) ** 2)))
    d = digits(a, b, scale=scale)
    # without the floor this cell would score 0.3 digits; the floor is tau * scale
    assert d[1] == pytest.approx(-math.log10(1e-17 / (TAU * scale)))
    assert d[1] > 8


def test_cell_classes():
    nan, inf = np.nan, np.inf
    a = np.array([1.0, 0.0, 0.0, inf, inf, -inf, nan, 2.0, 5.0, 7.0])
    b = np.array([1.0, nan, 3.0, inf, -inf, 1.0, nan, 2.5, 5.0, nan])
    am = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    bm = np.zeros(10, dtype=bool)
    c = cell_classes(a, am, b, bm)
    assert c == {  # a NaN is a missing value, masked or not
        "missing_on_both": 2,
        "missing_on_a": 1,
        "missing_on_b": 1,
        "same_infinity": 1,
        "infinite_difference": 2,
        "finite": 3,
    }


def test_pvalue_clip():
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "p_value": [1e-20, 0.5]},
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "p_value": [0.0, 0.5]},
    )
    p = col(rep, "p_value")
    assert p.derived is True
    assert p.worst == 16.0
    assert p.identical == 1  # only the 0.5 pair is bitwise equal
    assert not col(rep, "estimate").derived
    assert rep.headline is not None and rep.headline["column"] == "estimate"
    # clipped from below only: a value above 1 is a mistake to show, not to hide
    rep = cmp({"term": ["a"], "p_value": [5.0]}, {"term": ["a"], "p_value": [7.0]})
    assert col(rep, "p_value").worst == pytest.approx(-math.log10(2 / 7))


def test_headline_covers_every_numeric_column_but_p_values():
    # confidence limits that differ count, even when estimates and standard errors agree
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "conf_low": [0.5, 1.0], "p_value": [0.1, 0.2]},
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "conf_low": [0.5, 1.1], "p_value": [0.3, 0.2]},
    )
    h = rep.headline
    assert h is not None and h["column"] == "conf_low" and h["table"] == "result"
    assert h["key"] == ["b"] and h["digits"] == pytest.approx(-math.log10(0.1 / 1.1))
    assert col(rep, "p_value").worst < h["digits"]


def test_headline_none_when_nothing_numeric():
    k = CompareSpec(keys=("k",))
    rep = cmp({"k": ["a", "b"], "s": ["x", "y"]}, {"k": ["a", "b"], "s": ["x", "z"]}, k)
    assert rep.headline is None and rep.to_json()["headline"] is None
    assert rep.tables[0].columns[0].mismatches == 1


def test_se_scale():
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]},
        {"term": ["a", "b"], "estimate": [1.0, 2.1], "std_error": [0.1, 0.4]},
    )
    t = rep.tables[0]
    assert t.se_scale_max_z == pytest.approx(0.1 / 0.4)
    assert t.se_scale_worst_key == ("b",)


def test_se_scale_none_without_columns_or_positive_se():
    rep = cmp({"term": ["a"], "estimate": [1.0]}, {"term": ["a"], "estimate": [2.0]})
    assert rep.tables[0].se_scale_max_z is None
    rep = cmp(
        {"term": ["a"], "estimate": [1.0], "std_error": [0.0]},
        {"term": ["a"], "estimate": [2.0], "std_error": [0.0]},
    )
    assert rep.tables[0].se_scale_max_z is None
    assert rep.tables[0].se_scale_worst_key is None
    # one differing estimate without a usable standard error: no maximum over all of them
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "std_error": [0.0, 0.2]},
        {"term": ["a", "b"], "estimate": [5.0, 2.1], "std_error": [0.0, 0.2]},
    )
    assert rep.tables[0].se_scale_max_z is None


def test_exact_columns_mismatch_count():
    rep = cmp(
        {"term": ["a", "b", "c", "d"], "estimate": [1.0] * 4, "tag": ["x", "y", None, None]},
        {"term": ["a", "b", "c", "d"], "estimate": [1.0] * 4, "tag": ["x", "z", "q", None]},
        CompareSpec(keys=("term",)),
    )
    c = col(rep, "tag")
    assert c.kind == "exact"
    assert c.mismatches == 1 and c.not_comparable == 1  # y against z; missing against q
    assert c.identical == 2
    assert c.worst is None and c.p50 is None
    assert rep.values == {"compared": 7, "on_a": 8, "on_b": 8, "identical": 6,
                          "missing_on_both": 1, "infinite_on_both": 0}  # fmt: skip


def test_column_summaries():
    rep = cmp(
        {"term": list("abcde"), "estimate": [1.0, 2.0, 3.0, 4.0, 5.0]},
        {"term": list("abcde"), "estimate": [1.0, 2.0, 3.0, 4.0, 5.0 + 5e-6]},
    )
    c = col(rep, "estimate")
    assert c.kind == "numeric" and c.n == 5 and c.identical == 4
    assert c.worst == pytest.approx(6.0, abs=0.01)
    assert c.worst_key == ("e",)
    assert c.p50 == 16.0
    assert c.p10 is not None and c.p10 <= c.p50 <= (c.p90 or 0)
    assert c.cells["finite"] == 5


def test_to_json_is_strict():
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, np.inf], "std_error": [0.1, 0.1]},
        {"term": ["a", "b"], "estimate": [1.5, -np.inf], "std_error": [0.1, 0.1]},
    )
    text = json.dumps(rep.to_json(), allow_nan=False)
    j = json.loads(text)
    c = next(c for c in j["tables"][0]["columns"] if c["column"] == "estimate")
    assert c["worst_key"] == ["b"] and c["worst"] == "-inf"  # JSON has no infinity
    assert c["kind"] == "numeric" and c["derived"] is False
    assert c["cells"]["infinite_difference"] == 1
    assert j["headline"]["key"] == ["b"] and float(j["headline"]["digits"]) == -math.inf
    assert j["tables"][0]["se_scale_max_z"] is None  # it would leave out the infinite one


def test_self_agreement():
    first = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0], "se": [0.1, 0.2]})}
    other = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0 + 2e-10], "se": [0.1, 0.2]})}
    d = self_agreement(first, other, STATS).digits
    assert d is not None
    assert d == pytest.approx(10.0, abs=0.1)
    assert self_agreement(first, first, STATS) == (16.0, 0, 0, False)
    # text that differs is counted, and says nothing about the digits
    a = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0], "best": ["x", "y"]})}
    b = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0], "best": ["x", None]})}
    c = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0], "best": ["x", "z"]})}
    spec = CompareSpec(keys=("term",))
    assert self_agreement(a, b, spec) == (16.0, 0, 1, False)
    assert self_agreement(a, c, spec) == (16.0, 1, 0, False)


def test_self_agreement_none_cases():
    first = {"result": fr({"term": ["a"], "s": ["x"]})}
    nothing = self_agreement(first, first, CompareSpec(keys=("term",)))
    assert nothing == (None, 0, 0, False)  # nothing numeric
    bad = {"result": fr({"term": ["a", "a"], "estimate": [1.0, 2.0]})}
    assert self_agreement(bad, bad, STATS) == (None, 0, 0, True)  # keys not unique
    ok = {"result": fr({"term": ["a"], "estimate": [1.0]})}
    other = {"result": fr({"term": ["b"], "estimate": [1.0]})}
    assert self_agreement(ok, other, STATS).blocked  # no rows matched


# ---------------------------------------------------------------- missing, infinite, unmatched


def _se_table(se: list, se_mask: list[bool] | None = None, est=(1.0, 2.0, 3.0)) -> Frame:
    from pyquivalent.frame import Column

    terms = Column("term", "string", np.arange(len(est), dtype=np.int32), None,
                   tuple(f"x{i + 1}" for i in range(len(est))))  # fmt: skip
    mask = None if se_mask is None else np.array(se_mask)
    return Frame("result", (
        terms,
        Column("estimate", "float64", np.array(est, dtype=np.float64)),
        Column("std_error", "float64", np.array(se, dtype=np.float64), mask),
    ))  # fmt: skip


def _cmp_frames(a: Frame, b: Frame) -> AgreementReport:
    return compare(align({"result": a}, {"result": b}, spec=STATS, data=None))


A_SE = _se_table([0.1, 0.2, 0.3])


def _lost(rep: AgreementReport) -> list[tuple]:
    return [(x["kind"], x["column"], x["key"], x["count"], x["a"], x["b"])
            for x in rep.not_comparable]  # fmt: skip


def test_values_missing_on_one_side_are_not_comparable():
    rep = _cmp_frames(A_SE, _se_table([0.0, 0.2, 0.0], [True, False, True]))
    se = col(rep, "std_error")
    assert se.cells["missing_on_b"] == 2 and se.not_comparable == 2 and se.worst == 16.0
    assert _lost(rep) == [("value", "std_error", ["x1"], 2, "0.1", None)]
    assert rep.values["compared"] == 4 and rep.values["on_a"] == rep.values["on_b"] == 6
    assert rep.to_json()["outcomes"] == ["values_not_comparable"]
    # missing on either side: an entry for each, so neither is blamed for the other's
    rep = _cmp_frames(_se_table([0.0, 0.2, 0.3], [True, False, False]),
                      _se_table([0.1, 0.0, 0.0], [False, True, True]))  # fmt: skip
    assert _lost(rep) == [("value", "std_error", ["x1"], 1, None, "0.1"),
                          ("value", "std_error", ["x2"], 2, "0.2", None)]  # fmt: skip
    # every value missing on one side: nothing left with digits
    gone = _se_table([0.0] * 3, [True] * 3, est=(np.nan,) * 3)
    rep = _cmp_frames(A_SE, gone)
    assert rep.headline is None and rep.values["compared"] == 0
    assert [x[1:4] for x in _lost(rep)] == [("estimate", ["x1"], 3), ("std_error", ["x1"], 3)]


def test_a_number_against_infinity_differs_infinitely():
    rep = _cmp_frames(A_SE, _se_table([0.1, np.inf, np.inf]))
    se = col(rep, "std_error")
    assert se.worst == -math.inf and se.worst_key == ("x2",)
    assert se.cells["infinite_difference"] == 2 and se.not_comparable == 0
    assert se.p50 == 16.0  # percentiles cover the finite pairs
    assert rep.headline is not None and rep.headline["digits"] == -math.inf
    assert rep.headline["column"] == "std_error"
    assert rep.values["compared"] == rep.values["on_b"] == 6 and rep.not_comparable == []
    assert rep.to_json()["outcomes"] == []
    opposite = _cmp_frames(_se_table([np.inf] * 3), _se_table([-np.inf] * 3))
    assert col(opposite, "std_error").worst == -math.inf


def test_worst_rows_keep_one_infinite_row_beside_the_finite_ones():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b = [np.inf, np.inf, *(x * 1.001 for x in a[2:])]
    rep = cmp({"term": list("abcdefgh"), "value": a}, {"term": list("abcdefgh"), "value": b})
    rows = col(rep, "value").worst_rows
    assert rows[0] == (0, -math.inf) and len(rows) == 6
    assert all(math.isfinite(d) for _, d in rows[1:])


def test_what_has_no_counterpart_is_listed_and_counted():
    full = {"term": ["a", "b", "c"], "estimate": [1.0, 2.0, 3.0], "se_hc": [0.1, 0.2, 0.3]}
    # a column on each side only, as when standard errors go by names no rule maps
    other = {"term": ["a", "b", "c"], "estimate": [1.0, 2.0, 3.0], "hc_se": [0.1, 0.2, 0.3]}
    rep = cmp(full, other)
    assert _lost(rep) == [("column", "se_hc", None, 1, 3, None),
                          ("column", "hc_se", None, 1, None, 3)]  # fmt: skip
    assert (rep.values["compared"], rep.values["on_a"], rep.values["on_b"]) == (3, 6, 6)
    # rows on one side only
    rep = cmp(full, {**full, "term": ["a", "x", "y"]})
    assert _lost(rep) == [("row", None, ["b"], 2, 4, None), ("row", None, ["x"], 2, None, 4)]
    assert (rep.values["compared"], rep.values["on_a"], rep.values["on_b"]) == (2, 6, 6)
    # numbers against text
    rep = cmp(full, {**full, "se_hc": ["(0.1)", "(0.2)", "(0.3)"]}, CompareSpec(keys=("term",)))
    assert _lost(rep) == [("type", "se_hc", None, 1, "float64", "string")]
    # whole tables, and a table whose rows cannot be matched
    a = {"coef": fr(full, "coef"), "vcov": fr({"row": ["a"], "col": ["a"], "value": [1.0]})}
    rep = compare(align(a, {"coef": fr(full, "coef")}, spec=STATS, data=None))
    assert _lost(rep) == [("table", None, None, 1, 1, None)]
    twice = {**full, "term": ["a", "a", "b"]}
    rep = cmp(twice, twice)
    assert _lost(rep) == [("unaligned", None, None, 1, 6, 6)] and rep.values["compared"] == 0
    names = {"term": ["a", "a"]}  # even when the table holds nothing but keys
    assert _lost(cmp(names, names)) == [("unaligned", None, None, 1, 0, 0)]


def test_overflowing_difference_keeps_finite_digits():
    d = digits(np.array([1e308]), np.array([-1e308]), scale=1e308)
    assert np.isfinite(d[0]) and d[0] == pytest.approx(-math.log10(2.0))
    rep = cmp({"term": ["a"], "estimate": [1.7e308]}, {"term": ["a"], "estimate": [-1.7e308]})
    assert col(rep, "estimate").worst == pytest.approx(-math.log10(2.0))
    assert rep.to_json()["headline"]["digits"] == pytest.approx(-math.log10(2.0))


def test_huge_values_do_not_overflow_the_scale():
    rep = cmp({"term": ["a", "b"], "estimate": [1e200, 1.0]},
              {"term": ["a", "b"], "estimate": [2e200, 1.0]})  # fmt: skip
    assert col(rep, "estimate").worst == pytest.approx(math.log10(2.0))


def test_self_agreement_without_finite_pairs():
    # with some finite pairs, test_comparison covers the counts
    first = {"result": A_SE}
    nothing = {"result": _se_table([0.0] * 3, [True] * 3, est=(np.nan,) * 3)}
    sa = self_agreement(first, nothing, STATS)
    assert sa.digits is None and sa.not_comparable == 6 and not sa.blocked


def test_identical_non_finite_columns_are_not_incomparable():
    """Missing (or the same infinity) on both sides is identical, not incomparable."""
    both = _se_table([0.0, 0.0, 0.0], [True, True, True])
    rep = _cmp_frames(both, both)
    se = col(rep, "std_error")
    assert se.cells["missing_on_both"] == 3 and se.not_comparable == 0
    j = rep.to_json()
    assert j["outcomes"] == [] and j["not_comparable"] == []
    assert j["headline"]["digits"] == 16.0 and j["headline"]["column"] == "estimate"
    assert j["values"] == {"compared": 6, "on_a": 6, "on_b": 6, "identical": 6,
                           "missing_on_both": 3, "infinite_on_both": 0}  # fmt: skip
    inf = _se_table([np.inf] * 3)
    j = _cmp_frames(inf, inf).to_json()
    assert j["outcomes"] == [] and j["values"]["infinite_on_both"] == 3
    # nothing finite on either side: everything agrees, and there are no digits
    gone = _se_table([0.0] * 3, [True] * 3, est=(np.nan,) * 3)
    j = _cmp_frames(gone, gone).to_json()
    assert j["headline"] is None and j["values"]["identical"] == j["values"]["on_a"] == 6
