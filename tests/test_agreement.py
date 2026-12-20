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
    a = np.array([1.0, 0.0, 0.0, inf, inf, -inf, nan, 2.0, 5.0])
    b = np.array([1.0, 0.0, 3.0, inf, -inf, 1.0, nan, 2.5, 5.0])
    am = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    bm = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    c = cell_classes(a, am, b, bm)
    assert c == {
        "both_missing": 1,
        "one_missing": 1,
        "same_inf": 1,
        "diff_inf": 2,
        "both_nan": 1,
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


def test_headline_prefers_primary():
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, 2.0], "extra": [1.0, 1.0]},
        {"term": ["a", "b"], "estimate": [1.0, 2.0 + 2e-8], "extra": [1.0, 1.1]},
    )
    h = rep.headline
    assert h is not None
    assert h["column"] == "estimate"
    assert h["table"] == "result"
    assert h["key"] == ["b"]
    assert h["digits"] == pytest.approx(8.0, abs=0.1)
    assert col(rep, "extra").worst < h["digits"]


def test_headline_falls_back_to_non_derived_numeric():
    rep = cmp(
        {"term": ["a", "b"], "x": [1.0, 2.0], "p_value": [0.1, 0.2]},
        {"term": ["a", "b"], "x": [1.0, 2.0], "p_value": [0.3, 0.2]},
    )
    assert rep.headline is not None
    assert rep.headline["column"] == "x"
    assert rep.headline["digits"] == 16.0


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


def test_exact_columns_mismatch_count():
    rep = cmp(
        {"term": ["a", "b", "c", "d"], "estimate": [1.0] * 4, "tag": ["x", "y", None, None]},
        {"term": ["a", "b", "c", "d"], "estimate": [1.0] * 4, "tag": ["x", "z", "q", None]},
        CompareSpec(keys=("term",)),
    )
    c = col(rep, "tag")
    assert c.kind == "exact"
    assert c.mismatches == 2
    assert c.identical == 2
    assert c.worst is None and c.p50 is None
    assert rep.headline is not None
    assert rep.headline["exact_mismatches"] == 2
    assert rep.headline["column"] == "estimate"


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


def test_missing_cells_are_not_digits():
    rep = cmp(
        {"term": ["a", "b"], "estimate": np.array([1.0, np.nan])},
        {"term": ["a", "b"], "estimate": [1.0, 2.0]},
    )
    c = col(rep, "estimate")
    assert c.cells["one_missing"] == 1
    assert c.cells["finite"] == 1
    assert c.worst == 16.0


def test_to_json_is_strict():
    rep = cmp(
        {"term": ["a", "b"], "estimate": [1.0, np.inf], "std_error": [0.1, 0.1]},
        {"term": ["a", "b"], "estimate": [1.5, -np.inf], "std_error": [0.1, 0.1]},
    )
    text = json.dumps(rep.to_json(), allow_nan=False)
    j = json.loads(text)
    c = next(c for c in j["tables"][0]["columns"] if c["column"] == "estimate")
    assert c["worst_key"] == ["a"]
    assert c["kind"] == "numeric" and c["derived"] is False
    assert c["cells"]["diff_inf"] == 1
    assert j["headline"]["key"] == ["a"]
    assert not math.isnan(j["tables"][0]["se_scale_max_z"])


def test_self_agreement():
    first = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0], "se": [0.1, 0.2]})}
    other = {"result": fr({"term": ["a", "b"], "estimate": [1.0, 2.0 + 2e-10], "se": [0.1, 0.2]})}
    d = self_agreement(first, other, STATS).digits
    assert d is not None
    assert d == pytest.approx(10.0, abs=0.1)
    assert self_agreement(first, first, STATS) == (16.0, 0, False)


def test_self_agreement_none_cases():
    first = {"result": fr({"term": ["a"], "s": ["x"]})}
    nothing = self_agreement(first, first, CompareSpec(keys=("term",)))
    assert nothing == (None, 0, False)  # nothing numeric
    bad = {"result": fr({"term": ["a", "a"], "estimate": [1.0, 2.0]})}
    assert self_agreement(bad, bad, STATS) == (None, 0, True)  # keys not unique
    ok = {"result": fr({"term": ["a"], "estimate": [1.0]})}
    other = {"result": fr({"term": ["b"], "estimate": [1.0]})}
    assert self_agreement(ok, other, STATS).blocked  # no rows matched


# ---------------------------------------------------------------- cells without digits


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


def test_all_standard_errors_missing_on_b_are_not_comparable():
    rep = _cmp_frames(A_SE, _se_table([0.0, 0.0, 0.0], [True, True, True]))
    se = col(rep, "std_error")
    assert se.cells["one_missing"] == 3 and se.cells["finite"] == 0
    assert se.not_comparable == 3 and se.worst is None
    j = rep.to_json()
    assert j["outcomes"] == ["values_not_comparable"]
    assert j["not_comparable"] == [
        {"table": "result", "column": "std_error", "cells": 3, "finite": 0}
    ]
    h = j["headline"]
    assert h["digits"] == 16.0 and h["column"] == "estimate" and h["basis"] == "primary"
    assert h["cells"] == 6 and h["with_digits"] == 3 and h["not_comparable"] == 3
    assert h["not_comparable_columns"] == ["std_error"] and h["reason"] is None


def test_infinite_standard_errors_are_not_comparable():
    rep = _cmp_frames(A_SE, _se_table([np.inf, np.inf, np.inf]))
    se = col(rep, "std_error")
    assert se.cells["diff_inf"] == 3 and se.not_comparable == 3
    h = rep.to_json()["headline"]
    assert h["digits"] == 16.0 and h["not_comparable"] == 3
    assert rep.to_json()["outcomes"] == ["values_not_comparable"]


def test_mixed_missing_and_infinite_standard_errors():
    rep = _cmp_frames(A_SE, _se_table([0.1, np.inf, 0.0], [False, False, True]))
    se = col(rep, "std_error")
    assert se.cells["finite"] == 1 and se.cells["diff_inf"] == 1
    assert se.cells["one_missing"] == 1 and se.not_comparable == 2
    h = rep.to_json()["headline"]
    assert h["digits"] == 16.0 and h["with_digits"] == 4 and h["cells"] == 6
    assert h["not_comparable"] == 2 and h["not_comparable_columns"] == ["std_error"]


def test_no_comparable_primary_values_never_falls_back():
    a = Frame("result", (*_se_table([0.1, 0.2, 0.3]).columns,
                         Frame.from_dict("x", {"extra": [1.0, 2.0, 3.0]}).columns[0]))  # fmt: skip
    gone = _se_table([0.0] * 3, [True] * 3, est=(np.nan, np.nan, np.nan))
    b = Frame(
        "result", (*gone.columns, Frame.from_dict("x", {"extra": [1.0, 2.0, 3.5]}).columns[0])
    )
    rep = _cmp_frames(a, b)
    h = rep.to_json()["headline"]
    assert h["digits"] is None and h["reason"] == "no comparable primary values"
    assert h["column"] is None and h["basis"] == "primary"
    assert h["not_comparable"] == 6
    assert h["not_comparable_columns"] == ["estimate", "std_error"]
    assert col(rep, "extra").worst is not None  # never used for the headline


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
    assert se.cells["both_missing"] == 3 and se.not_comparable == 0
    j = rep.to_json()
    assert j["outcomes"] == [] and j["not_comparable"] == []
    h = j["headline"]
    assert h["digits"] == 16.0 and h["column"] == "estimate" and h["not_comparable"] == 0
    assert h["cells"] == 6 and h["with_digits"] == 3 and h["agreeing_without_digits"] == 3
    inf = _se_table([np.inf] * 3)
    assert _cmp_frames(inf, inf).to_json()["outcomes"] == []
    # nothing finite in the pool on either side: no digits, and the reason says why
    gone = _se_table([0.0] * 3, [True] * 3, est=(np.nan,) * 3)
    h = _cmp_frames(gone, gone).to_json()["headline"]
    assert h["digits"] is None and h["reason"] == "no finite primary values on either side"
    assert h["not_comparable"] == 0 and h["not_comparable_columns"] == []
