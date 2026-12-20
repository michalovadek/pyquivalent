import numpy as np
import pytest

from pyquivalent.align import (
    AlignedTable,
    AlignmentReport,
    align,
    normalize_name,
)
from pyquivalent.frame import Column, Frame
from pyquivalent.submission import CompareSpec

STATS = CompareSpec()


def fr(data: dict, name: str = "result") -> Frame:
    return Frame.from_dict(name, data)


def cat(name: str, labels, codes) -> Column:
    return Column(name, "category", np.asarray(codes, dtype=np.int32), labels=tuple(labels))


def i32(name: str, values) -> Column:
    return Column(name, "int32", np.asarray(values, dtype=np.int32))


def one(a: Frame, b: Frame, spec: CompareSpec = STATS, data: Frame | None = None):
    rep = align({"result": a}, {"result": b}, spec=spec, data=data)
    assert isinstance(rep, AlignmentReport)
    assert len(rep.tables) == 1
    t = rep.tables[0]
    assert isinstance(t, AlignedTable)
    return rep, t


def term_maps(rep: AlignmentReport) -> set[tuple[str, str, str]]:
    return {(m.side, m.from_, m.to) for m in rep.mappings if m.kind == "term"}


def column_maps(rep: AlignmentReport) -> set[tuple[str, str, str]]:
    return {(m.side, m.from_, m.to) for m in rep.mappings if m.kind == "column"}


# --------------------------------------------------------------------------
# Constants


def test_normalize_name():
    assert normalize_name("  Std. Error ") == "std_error"
    assert normalize_name("Pr(>|t|)") == "pr_t"
    assert normalize_name("2.5 %") == "2_5"
    assert normalize_name("2.5%") == "2_5"
    assert normalize_name("[0.025") == "0_025"
    assert normalize_name("0.975]") == "0_975"
    # distinct names stay distinct
    assert normalize_name("β") == "β" and normalize_name("γ") == "γ"
    assert normalize_name("%") == "%"


# --------------------------------------------------------------------------
# Brief tests


def test_pyfixest_vs_broom_columns():
    a = fr(
        {
            "term": ["(Intercept)", "x"],
            "estimate": [1.0, 2.0],
            "std.error": [0.1, 0.2],
            "statistic": [10.0, 10.0],
            "p.value": [0.01, 0.02],
        }
    )
    b = fr(
        {
            "Coefficient": ["Intercept", "x"],
            "Estimate": [1.0, 2.0],
            "Std. Error": [0.1, 0.2],
            "t value": [10.0, 10.0],
            "Pr(>|t|)": [0.01, 0.02],
            "2.5%": [0.8, 1.6],
            "97.5%": [1.2, 2.4],
        }
    )
    rep, t = one(a, b)
    assert t.keys == ["term"]
    assert {"estimate", "std_error", "statistic", "p_value"} <= set(t.value_columns)
    assert t.only_b_columns == ["conf_low", "conf_high"]
    assert t.only_a_columns == []
    assert t.key_values == [("Intercept",), ("x",)]
    assert t.rows_only_a == t.rows_only_b == 0
    assert t.value_kinds == dict.fromkeys(t.value_columns, "numeric")
    np.testing.assert_array_equal(t.a["std_error"].values, t.b["std_error"].values)
    assert t.a["estimate"].type == "float64"
    assert t.outcomes == []
    assert rep.outcomes == []
    assert not t.aligned_by_position


def test_term_rules_intercept_and_factor():
    a = fr(
        {
            "term": ["(Intercept)", "factor(g)2", "factor(g)3", "x"],
            "estimate": [1.0, 2.0, 3.0, 4.0],
        }
    )
    b = fr({"term": ["Intercept", "C(g)[T.3]", "C(g)[T.2]", "x"], "estimate": [1.0, 3.0, 2.0, 4.0]})
    rep, t = one(a, b)
    assert t.key_values == [("Intercept",), ("g::2",), ("g::3",), ("x",)]
    np.testing.assert_array_equal(t.b["estimate"].values, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(t.a["estimate"].values, [1.0, 2.0, 3.0, 4.0])
    assert t.rows_only_a == t.rows_only_b == 0
    assert t.outcomes == []
    assert ("a", "factor(g)2", "g::2") in term_maps(rep)
    assert ("b", "C(g)[T.3]", "g::3") in term_maps(rep)


def _bare(data: Frame | None):
    a = fr({"term": ["(Intercept)", "g2", "g3"], "estimate": [1.0, 2.0, 3.0]})
    b = fr({"term": ["Intercept", "g[T.2]", "g[T.3]"], "estimate": [1.0, 2.0, 3.0]})
    return one(a, b, data=data)


def test_bare_factor_level_needs_data():
    g = cat("g", ["1", "2", "3"], [0, 1, 2, 1])
    y = Column("y", "float64", np.zeros(4))
    # With a category g having levels 2 and 3: g2 -> g::2.
    rep, t = _bare(Frame("data", (g, y)))
    assert t.rows_only_a == t.rows_only_b == 0
    assert ("g::2",) in t.key_values and ("g::3",) in t.key_values
    assert ("a", "g2", "g::2") in term_maps(rep)
    # No data: the bare rule never applies.
    rep, t = _bare(None)
    assert t.rows_only_a == 2 and t.rows_only_b == 2
    assert "different_rows" in t.outcomes
    assert ("a", "g2", "g::2") not in term_maps(rep)
    # A data column named g2 blocks the rule for g2 (but not for g3).
    g2 = Column("g2", "float64", np.zeros(4))
    rep, t = _bare(Frame("data", (g, g2, y)))
    assert ("a", "g2", "g::2") not in term_maps(rep)
    assert ("a", "g3", "g::3") in term_maps(rep)
    assert t.rows_only_a == 1
    # Level 3 absent from the data: g3 stays as it is.
    g12 = cat("g", ["1", "2"], [0, 1, 0, 1])
    rep, t = _bare(Frame("data", (g12, y)))
    assert ("a", "g3", "g::3") not in term_maps(rep)
    assert ("a", "g2", "g::2") in term_maps(rep)
    # A numeric data column g gives no levels.
    gnum = Column("g", "float64", np.array([1.0, 2.0, 3.0, 2.0]))
    rep, t = _bare(Frame("data", (gnum, y)))
    assert not any(m[1] in ("g2", "g3") for m in term_maps(rep))


def test_ambiguous_columns():
    a = fr({"term": ["x", "y"], "estimate": [1.0, 2.0], "coef": [1.0, 2.0], "se": [0.1, 0.2]})
    b = fr({"term": ["x", "y"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]})
    rep, t = one(a, b)
    assert "ambiguous_columns" in t.outcomes
    assert "ambiguous_columns" in rep.outcomes
    assert t.ambiguous == {"a": ["estimate", "coef"]}
    assert "estimate" not in t.value_columns
    assert "estimate" not in t.a and "estimate" not in t.b
    assert "estimate" not in t.only_b_columns
    assert t.value_columns == ["std_error"]
    # Not a missing primary column: it exists on both sides.
    assert "primary_column_missing" not in t.outcomes


def test_keys_not_unique():
    a = fr({"term": ["x", "x"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["x", "y"], "estimate": [1.0, 2.0]})
    _, t = one(a, b)
    assert "keys_not_unique" in t.outcomes
    assert t.keys == ["term"]
    assert t.value_columns == [] and t.a == {} and t.b == {}
    assert t.key_values == []


def test_position_alignment():
    a = fr({"value": [1.0, 2.0, 3.0]})
    b = fr({"value": [1.0, 2.0, 3.5]})
    _, t = one(a, b)
    assert t.aligned_by_position
    assert t.keys == []
    assert t.value_columns == ["value"]
    assert t.key_values == [(0,), (1,), (2,)]
    np.testing.assert_array_equal(t.b["value"].values, [1.0, 2.0, 3.5])
    assert t.outcomes == ["aligned_by_position"]  # never invisible


def test_cannot_align():
    _, t = one(fr({"value": [1.0, 2.0, 3.0]}), fr({"value": [1.0, 2.0]}))
    assert t.outcomes == ["cannot_align"]
    assert not t.aligned_by_position
    assert t.value_columns == [] and t.a == {}


def test_primary_column_missing():
    a = fr({"term": ["x"], "estimate": [1.0], "std_error": [0.1]})
    b = fr({"term": ["x"], "estimate": [1.0]})
    _, t = one(a, b)
    assert "primary_column_missing" in t.outcomes
    assert t.only_a_columns == ["std_error"]
    assert t.value_columns == ["estimate"]
    # The "none" preset has no primary columns.
    _, t = one(a, b, spec=CompareSpec(preset="none"))
    assert "primary_column_missing" not in t.outcomes


def test_empty_tables():
    _, t = one(Frame("result", ()), Frame("result", ()))
    assert t.outcomes == ["empty_output"]
    assert t.value_columns == []
    term0 = Column("term", "string", np.zeros(0, np.int32), labels=())
    est0 = Column("estimate", "float64", np.zeros(0))
    empty = Frame("result", (term0, est0))
    _, t = one(empty, empty)
    assert t.outcomes == ["empty_output"]
    full = fr({"term": ["x", "y"], "estimate": [1.0, 2.0]})
    _, t = one(empty, full)
    assert "empty_output_a" in t.outcomes
    assert t.rows_only_b == 2 and t.examples_only_b == [("x",), ("y",)]
    _, t = one(full, Frame("result", ()))
    assert "empty_output_b" in t.outcomes


def test_float_key_tolerance():
    spec = CompareSpec(keys=("x",))
    a = fr({"x": [1.0, 2.0], "y": [10.0, 20.0]})
    b = fr({"x": [2.0, 1.0000000000000002], "y": [20.0, 10.0]})
    _, t = one(a, b, spec=spec)
    assert t.keys == ["x"]
    assert t.rows_only_a == t.rows_only_b == 0
    assert t.key_values == [(1.0,), (2.0,)]
    np.testing.assert_array_equal(t.b["y"].values, [10.0, 20.0])
    # Outside the relative 1e-9 tolerance: no match.
    b2 = fr({"x": [2.0, 1.000001], "y": [20.0, 10.0]})
    _, t = one(a, b2, spec=spec)
    assert t.rows_only_a == 1 and t.rows_only_b == 1
    assert t.examples_only_a == [(1.0,)] and t.examples_only_b == [(1.000001,)]
    # An int32 key matches a float64 key numerically.
    a3 = Frame("result", (i32("x", [1, 2]), Column("y", "float64", np.array([10.0, 20.0]))))
    _, t = one(a3, b, spec=spec)
    assert t.rows_only_a == t.rows_only_b == 0
    # Integer columns are values unless declared.
    _, t = one(a3, b)
    assert t.keys == [] and t.aligned_by_position
    assert t.value_columns == ["x", "y"]


def test_column_map_overrides():
    a = fr({"term": ["x"], "beta": [1.0]})
    b = fr({"term": ["x"], "Estimate": [1.0], "coef": [5.0]})
    # Without a map, B is ambiguous (Estimate and coef both mean estimate).
    _, t = one(a, b)
    assert t.ambiguous == {"b": ["Estimate", "coef"]}
    spec = CompareSpec(column_map={"a": {"beta": "estimate"}, "b": {"coef": "raw_coef"}})
    rep, t = one(a, b, spec=spec)
    assert t.ambiguous == {}
    assert t.value_columns == ["estimate"]
    assert t.only_b_columns == ["raw_coef"]
    assert ("a", "beta", "estimate") in column_maps(rep)
    assert ("b", "coef", "raw_coef") in column_maps(rep)
    assert ("b", "Estimate", "estimate") in column_maps(rep)


def _string(name: str, values) -> Column:
    return Frame.from_dict("x", {name: list(values)}).columns[0]


def _r_matrix(names, m) -> Frame:
    """harness.R matrix_columns(vcov(fit)): row-major, row/col strings from dimnames."""
    n = len(names)
    return Frame(
        "result",
        (
            _string("row", [names[i] for i in range(n) for _ in range(n)]),
            _string("col", [names[j] for _ in range(n) for j in range(n)]),
            Column("value", "float64", np.asarray(m, dtype=float).reshape(-1)),
        ),
    )


def _wide(label: str, names, m) -> Frame:
    """A square DataFrame: pandas cov_params() (unnamed string index -> `index`) or R
    as.data.frame(vcov(fit)) (character row names -> `rownames`), one column per term."""
    m = np.asarray(m, dtype=float)
    cols = [_string(label, names)]
    cols += [Column(nm, "float64", m[:, j].copy()) for j, nm in enumerate(names)]
    return Frame("result", tuple(cols))


def _pandas_stack(names, m) -> Frame:
    """harness.py for cov_params().stack(): a Series with an unnamed two-level MultiIndex."""
    n = len(names)
    return Frame(
        "result",
        (
            _string("index_0", [names[i] for i in range(n) for _ in range(n)]),
            _string("index_1", [names[j] for _ in range(n) for j in range(n)]),
            Column("value", "float64", np.asarray(m, dtype=float).reshape(-1)),
        ),
    )


_VCOV = np.array([[4.0, 0.5, -0.25], [0.5, 2.0, 0.125], [-0.25, 0.125, 1.0]])
_CANON = {"(Intercept)": 0, "Intercept": 0, "x": 1, "factor(g)2": 2, "C(g)[T.2]": 2}
R_TERMS = ["(Intercept)", "x", "factor(g)2"]
PY_TERMS = ["Intercept", "C(g)[T.2]", "x"]  # pyfixest/statsmodels order differs


def _vcov(names):
    idx = [_CANON[s] for s in names]
    return _VCOV[np.ix_(idx, idx)]


def test_matrix_long_tables_align():
    a = _r_matrix(R_TERMS, _vcov(R_TERMS))
    stack = _pandas_stack(PY_TERMS, _vcov(PY_TERMS))
    wide = _wide("index", PY_TERMS, _vcov(PY_TERMS))
    for b, reshaped in (
        (stack, {("b", "column", "index_0", "row"), ("b", "column", "index_1", "col")}),
        (wide, {("b", "melt", "index", "row,col,value")}),
    ):
        rep, t = one(a, b)
        assert t.keys == ["row", "col"]
        assert t.rows_only_a == t.rows_only_b == 0
        assert len(t.key_values) == 9
        first = [("Intercept", "Intercept"), ("Intercept", "x"), ("Intercept", "g::2")]
        assert t.key_values[:3] == first
        assert ("g::2", "x") in t.key_values
        np.testing.assert_array_equal(t.a["value"].values, t.b["value"].values)
        np.testing.assert_array_equal(t.a["value"].values, _vcov(R_TERMS).reshape(-1))
        assert ("a", "factor(g)2", "g::2") in term_maps(rep)
        assert ("b", "C(g)[T.2]", "g::2") in term_maps(rep)
        kinds = ("column", "melt")
        got = {(m.side, m.kind, m.from_, m.to) for m in rep.mappings if m.kind in kinds}
        assert got == reshaped
        assert t.outcomes == []


# --------------------------------------------------------------------------
# Controller tests


def test_r_named_vector_vs_python_series():
    a = fr({"name": ["(Intercept)", "x"], "value": [1.0, 2.0]})  # R named vector
    b = fr({"index": ["x", "Intercept"], "value": [2.0, 1.0]})  # pandas Series
    rep, t = one(a, b)
    assert t.keys == ["term"]
    assert t.value_columns == ["value"]
    assert t.key_values == [("Intercept",), ("x",)]
    np.testing.assert_array_equal(t.b["value"].values, [1.0, 2.0])
    assert ("a", "name", "term") in column_maps(rep)
    assert ("b", "index", "term") in column_maps(rep)
    assert ("a", "(Intercept)", "Intercept") in term_maps(rep)
    assert t.outcomes == []


def test_nist_certified_intercept_lowercase():
    certified = fr({"term": ["intercept", "x"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]})
    broom = fr({"term": ["(Intercept)", "x"], "estimate": [1.0, 2.0], "std.error": [0.1, 0.2]})
    statsmodels = fr({"index": ["const", "x"], "coef": [1.0, 2.0], "std_err": [0.1, 0.2]})
    for other in (broom, statsmodels):
        _, t = one(certified, other)
        assert t.rows_only_a == t.rows_only_b == 0
        assert t.key_values == [("Intercept",), ("x",)]
        assert t.value_columns == ["estimate", "std_error"]


def test_matrix_long_auto_keys():
    # R matrix without dimnames vs a 2-D numpy array: int32 positions, 1-based.
    a = Frame(
        "result",
        (
            i32("row", [1, 2, 1, 2]),
            i32("col", [1, 1, 2, 2]),
            Column("value", "float64", np.array([1.0, 2.0, 3.0, 4.0])),
        ),
    )
    b = Frame(
        "result",
        (
            i32("row", [1, 1, 2, 2]),
            i32("col", [1, 2, 1, 2]),
            Column("value", "float64", np.array([1.0, 3.0, 2.0, 4.0])),
        ),
    )
    _, t = one(a, b)
    assert t.keys == ["row", "col"]
    assert not t.aligned_by_position
    assert t.key_values == [(1, 1), (2, 1), (1, 2), (2, 2)]
    np.testing.assert_array_equal(t.b["value"].values, [1.0, 2.0, 3.0, 4.0])
    assert t.outcomes == []
    # Any other column: int32 row/col are values again (not declared as keys).
    extra = Column("other", "float64", np.zeros(4))
    _, t = one(Frame("result", (*a.columns, extra)), Frame("result", (*b.columns, extra)))
    assert t.keys == [] and t.aligned_by_position
    assert t.outcomes == ["aligned_by_position"]
    # String labels on one side, positions on the other: never matched by guesswork.
    s = Frame(
        "result",
        (
            _string("row", ["x", "y", "x", "y"]),
            _string("col", ["x", "x", "y", "y"]),
            Column("value", "float64", np.array([1.0, 2.0, 3.0, 4.0])),
        ),
    )
    _, t = one(s, b)
    assert t.keys == ["row", "col"]
    assert "key_types_differ" in t.outcomes
    assert t.rows_only_a == 4 and t.rows_only_b == 4
    assert len(t.key_values) == 0
    assert "no_rows_matched" in t.outcomes and t.value_columns == [] and t.a == {}


def test_term_rules_not_applied_to_data_strings():
    # A string key column that is not term/row/col keeps its values verbatim.
    a = fr({"group": ["(Intercept)", "factor(g)2"], "value": [1.0, 2.0]})
    b = fr({"group": ["Intercept", "C(g)[T.2]"], "value": [1.0, 2.0]})
    rep, t = one(a, b)
    assert t.keys == ["group"]
    assert t.rows_only_a == 2 and t.rows_only_b == 2
    assert term_maps(rep) == set()
    # A string value column (declared keys elsewhere) is compared exactly, unnormalised.
    spec = CompareSpec(keys=("id",))
    a = Frame("result", (i32("id", [1, 2]), _string("label", ["(Intercept)", "x"])))
    b = Frame("result", (i32("id", [1, 2]), _string("label", ["Intercept", "x"])))
    rep, t = one(a, b, spec=spec)
    assert term_maps(rep) == set()
    assert t.value_kinds == {"label": "exact"}
    la, lb = t.a["label"], t.b["label"]
    assert la.type == lb.type == "string" and la.labels == lb.labels
    assert la.labels is not None
    assert [la.labels[c] for c in la.values] == ["(Intercept)", "x"]
    assert [lb.labels[c] for c in lb.values] == ["Intercept", "x"]


def test_rules_recorded_in_mappings():
    a = fr({"term": ["(Intercept)", "factor(g)2"], "std.error": [0.1, 0.2]})
    b = fr({"Coefficient": ["const", "C(g)[T.2]"], "Std. Error": [0.1, 0.2]})
    rep, t = one(a, b)
    assert t.rows_only_a == t.rows_only_b == 0
    got = {(m.side, m.kind, m.from_, m.to, m.table) for m in rep.mappings}
    assert got == {
        ("a", "column", "std.error", "std_error", "result"),
        ("b", "column", "Coefficient", "term", "result"),
        ("b", "column", "Std. Error", "std_error", "result"),
        ("a", "term", "(Intercept)", "Intercept", "result"),
        ("a", "term", "factor(g)2", "g::2", "result"),
        ("b", "term", "const", "Intercept", "result"),
        ("b", "term", "C(g)[T.2]", "g::2", "result"),
    }
    assert len(rep.mappings) == len(got)  # each recorded once


# --------------------------------------------------------------------------
# Further behaviour


def test_order_is_ignored_unless_it_matters():
    a = fr({"term": ["a", "b", "c"], "estimate": [1.0, 2.0, 3.0]})
    b = fr({"term": ["c", "b", "a"], "estimate": [3.0, 2.0, 1.0]})
    _, t = one(a, b)
    assert t.outcomes == []
    assert t.key_values == [("a",), ("b",), ("c",)]
    np.testing.assert_array_equal(t.b["estimate"].values, [1.0, 2.0, 3.0])
    _, t = one(a, b, spec=CompareSpec(order_matters=True))
    assert t.outcomes == ["order_differs"]
    np.testing.assert_array_equal(t.b["estimate"].values, [1.0, 2.0, 3.0])  # aligned anyway
    _, t = one(a, a, spec=CompareSpec(order_matters=True))
    assert t.outcomes == []


def test_tables_matched_by_name():
    t1 = fr({"term": ["x"], "estimate": [1.0]})
    rep = align({"coefs": t1, "vcov": t1}, {"coefs": t1, "extra": t1}, spec=STATS, data=None)
    assert [t.name for t in rep.tables] == ["coefs"]
    assert rep.only_a_tables == ["vcov"] and rep.only_b_tables == ["extra"]
    assert "table_missing" in rep.outcomes
    # One table each with different names: matched anyway, and recorded.
    rep = align({"result": t1}, {"coefs": t1}, spec=STATS, data=None)
    assert [t.name for t in rep.tables] == ["result"]
    assert rep.only_a_tables == rep.only_b_tables == []
    assert [(m.side, m.kind, m.from_, m.to) for m in rep.mappings] == [
        ("b", "table", "coefs", "result")
    ]
    assert rep.outcomes == []


def test_different_rows_examples():
    a = fr({"term": list("abcdefg"), "estimate": np.arange(7.0)})
    b = fr({"term": ["a", "z"], "estimate": [0.0, 9.0]})
    rep, t = one(a, b)
    assert t.rows_only_a == 6 and t.rows_only_b == 1
    assert t.examples_only_a == [("b",), ("c",), ("d",), ("e",), ("f",)]
    assert t.examples_only_b == [("z",)]
    assert t.key_values == [("a",)]
    assert "different_rows" in t.outcomes and "different_rows" in rep.outcomes


@pytest.mark.parametrize(
    ("r_term", "py_term", "canonical"),
    [
        ("factor(region)North East", "C(region)[T.North East]", "region::North East"),
        ("factor(x)1.5", "C(x)[T.1.5]", "x::1.5"),
        ("factor(g)b", "C(g, Treatment(reference='a'))[T.b]", "g::b"),
        ("factor(g)b", 'C(g, Treatment(reference="a"))[T.b]', "g::b"),
        ("factor(g)b", "g[T.b]", "g::b"),
        ("g::b", "C(g)[b]", "g::b"),
        ("g::2", "C(g, contr.treatment(base=1))[T.2]", "g::2"),
        ("as.factor(g)b", "g::b", "g::b"),
        ("factor(g)b:x", "C(g)[T.b]:x", "g::b:x"),
        ("factor(g)b:factor(h)c", "C(g)[T.b]:C(h)[T.c]", "g::b:h::c"),
        ("factor(cut)(0, 1]", "C(cut)[T.(0, 1]]", "cut::(0, 1]"),
        ("factor(t)10:30", "C(t)[T.10:30]", "t::10:30"),
    ],
)
def test_term_regex_real_world_forms(r_term, py_term, canonical):
    a = fr({"term": [r_term], "estimate": [1.0]})
    b = fr({"term": [py_term], "estimate": [1.0]})
    _, t = one(a, b)
    assert t.key_values == [(canonical,)]
    assert t.rows_only_a == t.rows_only_b == 0


def test_sum_contrasts_not_rewritten():
    a = fr({"term": ["C(g, Sum)[S.b]"], "estimate": [1.0]})
    rep, t = one(a, a)
    assert t.key_values == [("C(g, Sum)[S.b]",)]
    assert term_maps(rep) == set()


def test_term_rule_skipped_when_not_one_to_one():
    a = fr({"term": ["factor(g)2", "g::2", "(Intercept)"], "estimate": [1.0, 2.0, 0.0]})
    b = fr({"term": ["g::2", "Intercept"], "estimate": [2.0, 0.0]})
    rep, t = one(a, b)
    assert "ambiguous_terms" in t.outcomes
    assert ("a", "factor(g)2", "g::2") not in term_maps(rep)
    # Other rules still apply.
    assert ("a", "(Intercept)", "Intercept") in term_maps(rep)
    assert t.rows_only_a == 1 and t.examples_only_a == [("factor(g)2",)]


def test_fit_rule():
    a = fr({"term": ["(Intercept)", "fit_x"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["Intercept", "x"], "estimate": [1.0, 2.0]})
    data = fr({"x": [1.0, 2.0], "y": [1.0, 2.0]}, name="data")
    rep, t = one(a, b, data=data)
    assert t.rows_only_a == t.rows_only_b == 0
    assert ("a", "fit_x", "x") in term_maps(rep)
    _, t = one(a, b)  # without data, nothing known about x
    assert t.rows_only_a == 1
    both = fr({"x": [1.0], "fit_x": [1.0]}, name="data")
    _, t = one(a, b, data=both)  # fit_x is itself a data column
    assert t.rows_only_a == 1


def test_column_types_differ():
    a = fr({"term": ["x"], "estimate": [1.0], "note": [1.0]})
    b = Frame("result", (_string("term", ["x"]), Column("estimate", "float64", np.ones(1))))
    b = Frame("result", (*b.columns, _string("note", ["1.0"])))
    spec = CompareSpec(keys=("term",))
    _, t = one(a, b, spec=spec)
    assert "column_types_differ" in t.outcomes
    assert t.type_mismatch == {"note": ("float64", "string")}
    assert t.value_columns == ["estimate"]


def test_category_and_string_keys_match_and_bool_values():
    a = Frame(
        "result",
        (
            cat("term", ["y", "x"], [1, 0]),
            Column("flag", "bool", np.array([1, 0], dtype=np.uint8)),
        ),
    )
    b = Frame(
        "result",
        (_string("term", ["x", "y"]), Column("flag", "float64", np.array([1.0, 0.0]))),
    )
    _, t = one(a, b)
    assert t.keys == ["term"]
    assert t.key_values == [("x",), ("y",)]
    assert t.value_kinds == {"flag": "numeric"}
    np.testing.assert_array_equal(t.a["flag"].values, t.b["flag"].values)


def test_missing_values_keep_masks():
    a = Frame(
        "result",
        (
            _string("term", ["x", "y"]),
            Column("estimate", "float64", np.array([1.0, 0.0]), mask=np.array([False, True])),
        ),
    )
    b = fr({"term": ["y", "x"], "estimate": [np.nan, 1.0]})
    _, t = one(a, b)
    assert t.a["estimate"].mask is not None
    assert t.a["estimate"].mask.tolist() == [False, True]
    assert np.isnan(t.b["estimate"].values[1])


def test_date_value_columns_compared_exactly():
    a = Frame("result", (i32("id", [1]), Column("d", "date", np.array([18262], np.int32))))
    b = Frame("result", (i32("id", [1]), _string("d", ["2020-01-01"])))
    _, t = one(a, b, spec=CompareSpec(keys=("id",)))
    assert t.value_kinds == {"d": "exact"}
    assert t.a["d"].labels == ("2020-01-01",)
    assert t.a["d"].values.tolist() == t.b["d"].values.tolist()


def test_aligned_columns_carry_aligned_names():
    a = fr({"term": ["x"], "Std. Error": [0.1]})
    b = fr({"term": ["x"], "std.error": [0.1]})
    _, t = one(a, b)
    assert t.a["std_error"].name == t.b["std_error"].name == "std_error"


def test_factor_with_extra_arguments_not_rewritten():
    a = fr({"term": ["factor(x, ordered = TRUE).L"], "estimate": [1.0]})
    rep, t = one(a, a)
    assert t.key_values == [("factor(x, ordered = TRUE).L",)]
    assert term_maps(rep) == set()


def test_float_keys_ambiguous_within_tolerance():
    spec = CompareSpec(keys=("x",))
    # Each side unique, but A's key is within 1e-9 of two B keys.
    a = fr({"x": [1.0], "y": [1.0]})
    b = fr({"x": [1.0 - 9e-10, 1.0 + 9e-10], "y": [1.0, 2.0]})
    _, t = one(a, b, spec=spec)
    assert "keys_not_unique" in t.outcomes and t.value_columns == []
    # Two keys on one side within tolerance of each other are not unique.
    a = fr({"x": [1.0, 1.0000000000000002], "y": [1.0, 2.0]})
    _, t = one(a, a, spec=spec)
    assert "keys_not_unique" in t.outcomes


def test_datetime_value_columns_exact_and_masked():
    secs = np.array([1577836800.25, 1e300])
    dt = Column("t", "datetime", secs, mask=np.array([False, True]))
    a = Frame("result", (i32("id", [1, 2]), dt))
    _, t = one(a, a, spec=CompareSpec(keys=("id",)))
    col = t.a["t"]
    assert col.labels == ("2020-01-01T00:00:00.25",)
    assert col.mask is not None and col.mask.tolist() == [False, True]


# --------------------------------------------------------------------------
# Fix round 1


def test_synonym_clash_never_aligns_by_position():
    a = fr({"term": ["x", "y"], "name": ["p", "q"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["y", "x"], "name": ["q", "p"], "estimate": [2.0, 1.0]})
    rep, t = one(a, b)
    assert "ambiguous_columns" in t.outcomes and "key_ambiguous" in t.outcomes
    assert not t.aligned_by_position and "aligned_by_position" not in t.outcomes
    assert t.value_columns == [] and t.a == {} and t.b == {}
    assert "key_ambiguous" in rep.outcomes
    # Also when another key remains.
    a2 = fr({"term": ["x", "y"], "name": ["p", "q"], "model": ["m", "m"], "estimate": [1.0, 2.0]})
    b2 = fr({"term": ["y", "x"], "name": ["q", "p"], "model": ["m", "m"], "estimate": [2.0, 1.0]})
    _, t = one(a2, b2)
    assert "key_ambiguous" in t.outcomes
    assert t.value_columns == [] and t.keys == []


def test_label_columns_without_common_keys():
    a = _r_matrix(R_TERMS, _vcov(R_TERMS))
    stack = _pandas_stack(PY_TERMS, _vcov(PY_TERMS))
    # Without the statistics preset, index_0/index_1 are not renamed.
    _, t = one(a, stack, spec=CompareSpec(preset="none"))
    assert t.outcomes == ["no_common_keys"]
    assert not t.aligned_by_position and t.value_columns == []
    # Not the exact stack shape: no rename either.
    extra = Column("other", "float64", np.zeros(9))
    _, t = one(a, Frame("result", (*stack.columns, extra)))
    assert "no_common_keys" in t.outcomes
    assert not t.aligned_by_position and t.value_columns == []


def test_position_alignment_needs_labels_on_at_most_one_side():
    a = fr({"name": ["(Intercept)", "x", "z"], "value": [1.0, 2.0, 3.0]})  # R named vector
    b = fr({"value": [1.0, 3.0, 2.0]})  # 1-D numpy array
    _, t = one(a, b)
    assert t.aligned_by_position and t.outcomes == ["aligned_by_position"]
    assert t.only_a_columns == ["term"] and t.value_columns == ["value"]


def test_wide_square_matrix_is_melted():
    r_wide = _wide("rownames", R_TERMS, _vcov(R_TERMS))  # as.data.frame(vcov(fit))
    rep, t = one(r_wide, _pandas_stack(PY_TERMS, _vcov(PY_TERMS)))
    assert t.keys == ["row", "col"] and t.rows_only_a == t.rows_only_b == 0
    maps = {(m.side, m.kind, m.from_, m.to) for m in rep.mappings}
    assert ("a", "melt", "rownames", "row,col,value") in maps
    np.testing.assert_array_equal(t.a["value"].values, t.b["value"].values)
    # A missing cell keeps its mask through the melt.
    wide = _wide("index", PY_TERMS, _vcov(PY_TERMS))
    x = wide.column("x")
    masked = Column("x", "float64", x.values, mask=np.array([False, True, False]))
    cols = tuple(masked if c.name == "x" else c for c in wide.columns)
    _, t = one(_r_matrix(R_TERMS, _vcov(R_TERMS)), Frame("result", cols))
    vmask = t.b["value"].mask
    assert vmask is not None and int(vmask.sum()) == 1


def test_melt_needs_labels_equal_to_column_names():
    coefs = fr({"term": ["estimate", "x"], "estimate": [1.0, 2.0], "y": [3.0, 4.0]})
    rep, _ = one(coefs, coefs)
    assert not any(m.kind == "melt" for m in rep.mappings)
    wide = _wide("index", PY_TERMS, _vcov(PY_TERMS))
    rep, t = one(wide, wide, spec=CompareSpec(preset="none"))
    assert not any(m.kind == "melt" for m in rep.mappings)  # statistics preset only
    assert t.keys == ["index"]
    # Compared before normalisation: label "Intercept" vs column "intercept" does not count.
    odd = Frame(
        "result", (_string("index", ["Intercept"]), Column("intercept", "float64", np.ones(1)))
    )
    rep, _ = one(odd, odd)
    assert not any(m.kind == "melt" for m in rep.mappings)


def test_incidental_label_column_with_other_family_is_not_a_key():
    term = _string("term", ["x", "y"])
    est = Column("estimate", "float64", np.array([1.0, 2.0]))
    na_lgl = Column("df", "bool", np.zeros(2, np.uint8), mask=np.ones(2, bool))  # R all-NA
    na_str = Column("df", "string", np.zeros(2, np.int32), mask=np.ones(2, bool), labels=())
    _, t = one(Frame("r", (term, est, na_lgl)), Frame("r", (term, est, na_str)))
    assert t.keys == ["term"]
    assert t.type_mismatch == {"df": ("bool", "string")}
    assert "column_types_differ" in t.outcomes
    assert t.value_columns == ["estimate"] and t.rows_only_a == t.rows_only_b == 0
    # Same family but all missing on a side: never an automatic key; compared as a value.
    _, t = one(Frame("r", (term, est, na_lgl)), Frame("r", (term, est, na_lgl)))
    assert t.keys == ["term"]
    assert t.value_kinds == {"estimate": "numeric", "df": "numeric"}
    flag = Column("df", "bool", np.array([1, 0], np.uint8))
    _, t = one(Frame("r", (term, est, flag)), Frame("r", (term, est, na_lgl)))
    assert t.keys == ["term"] and "df" in t.value_columns


def test_declared_keys_never_fall_back():
    a = fr({"yr": [2001, 2002], "v": [1.0, 2.0]})
    b = fr({"yr": [2002, 2001], "v": [2.0, 1.0]})
    rep, t = one(a, b, spec=CompareSpec(keys=("year",)))  # typo for yr
    assert t.outcomes == ["key_missing"]
    assert not t.aligned_by_position and t.value_columns == []
    assert "declared_key_unused" in rep.outcomes
    # Keys spread over tables: each table uses the declared keys it has.
    coefs = fr({"term": ["x", "y"], "estimate": [1.0, 2.0]})
    fitted = Frame("fitted", (i32("id", [1, 2]), Column("fit", "float64", np.array([0.5, 0.6]))))
    other = fr({"value": [1.0]})
    spec = CompareSpec(keys=("term", "id"))
    tables = {"coefs": coefs, "fitted": fitted, "other": other}
    rep = align(tables, tables, spec=spec, data=None)
    by = {t.name: t for t in rep.tables}
    assert by["coefs"].keys == ["term"] and by["coefs"].outcomes == []
    assert by["fitted"].keys == ["id"] and by["fitted"].outcomes == []
    assert by["other"].outcomes == ["key_missing"] and by["other"].value_columns == []
    assert "declared_key_unused" not in rep.outcomes
    # A declared key found only in a table the other side lacks still counts as present.
    rep = align(
        {"only": fitted}, {"x": coefs, "y": coefs}, spec=CompareSpec(keys=("id",)), data=None
    )
    assert "declared_key_unused" not in rep.outcomes


def test_declared_key_ambiguous():
    a = fr({"term": ["x", "y"], "name": ["p", "q"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["x", "y"], "estimate": [1.0, 2.0]})
    _, t = one(a, b, spec=CompareSpec(keys=("term",)))
    assert "key_ambiguous" in t.outcomes and "key_missing" not in t.outcomes
    assert t.value_columns == []


def test_no_rows_matched_compares_nothing():
    a = fr({"term": ["a", "b"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["c", "d"], "estimate": [1.0, 2.0]})
    _, t = one(a, b)
    assert "no_rows_matched" in t.outcomes and "different_rows" in t.outcomes
    assert t.value_columns == [] and t.a == {} and t.value_kinds == {}
    assert t.rows_only_a == 2 and t.rows_only_b == 2


def test_intercept_rule_respects_data_columns():
    data = fr({"intercept": [1.0, 2.0], "y": [1.0, 2.0]}, name="data")
    a = fr({"term": ["(Intercept)", "x"], "estimate": [1.0, 2.0]})
    b = fr({"term": ["intercept", "x"], "estimate": [5.0, 2.0]})  # a regressor named intercept
    rep, t = one(a, b, data=data)
    assert ("b", "intercept", "Intercept") not in term_maps(rep)
    assert t.rows_only_a == 1 and t.rows_only_b == 1
    assert t.examples_only_b == [("intercept",)]


def test_statsmodels_summary2_vs_broom():
    a = fr(
        {
            "term": ["(Intercept)", "x"],
            "estimate": [1.0, 2.0],
            "std.error": [0.1, 0.2],
            "statistic": [1.0, 2.0],
            "p.value": [0.1, 0.2],
            "conf.low": [0.0, 1.0],
            "conf.high": [2.0, 3.0],
        }
    )
    b = fr(
        {
            "index": ["const", "x"],
            "Coef.": [1.0, 2.0],
            "Std.Err.": [0.1, 0.2],
            "z": [1.0, 2.0],
            "P>|z|": [0.1, 0.2],
            "[0.025": [0.0, 1.0],
            "0.975]": [2.0, 3.0],
        }
    )
    _, t = one(a, b)
    assert t.value_columns == ["estimate", "std_error", "p_value", "conf_low", "conf_high"]
    assert t.only_a_columns == ["statistic"] and t.only_b_columns == ["z"]
    assert t.rows_only_a == t.rows_only_b == 0
