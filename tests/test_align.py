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
# Names, keys and rows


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
    assert t.outcomes == rep.outcomes == ["different_columns"]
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
    a = fr({"term": ["x", "y"], "coef": [1.0, 2.0], "params": [1.0, 2.0], "se": [0.1, 0.2]})
    b = fr({"term": ["x", "y"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]})
    rep, t = one(a, b)
    assert "ambiguous_columns" in t.outcomes
    assert "ambiguous_columns" in rep.outcomes
    assert t.ambiguous == {"a": ["coef", "params"], "b": ["estimate"]}
    assert "estimate" not in t.value_columns
    assert "estimate" not in t.a and "estimate" not in t.b
    assert "estimate" not in t.only_b_columns
    assert t.value_columns == ["std_error"]
    assert "different_columns" not in t.outcomes  # estimate exists on both sides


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


def test_different_columns():
    a = fr({"term": ["x"], "estimate": [1.0], "robust_se": [0.1]})
    b = fr({"term": ["x"], "estimate": [1.0]})
    for spec in (STATS, CompareSpec(preset="none")):
        _, t = one(a, b, spec=spec)
        assert t.outcomes == ["different_columns"]
        assert t.only_a_columns == ["robust_se"] and t.value_columns == ["estimate"]
        assert t.values == {"a": 2, "b": 1}
    # rows named on one side only, by a vector's names or a matrix's positions, are paired
    # by position: no output is missing
    _, t = one(fr({"name": ["x", "y"], "value": [1.0, 2.0]}), fr({"value": [1.0, 2.0]}))
    assert t.outcomes == ["aligned_by_position"] and t.row_labels == ["term"]
    assert t.only_a_columns == [] and t.values == {"a": 2, "b": 2}
    matrix = fr({"row": [1, 2], "col": [1, 1], "value": [1.0, 2.0]})
    _, t = one(matrix, fr({"value": [1.0, 2.0]}))
    assert t.outcomes == ["aligned_by_position"] and t.row_labels == ["row", "col"]
    assert t.values == {"a": 2, "b": 2}
    # any other text or true/false column is output, with or without keys
    for extra in ({"converged": np.array([True, False])}, {"stars": ["***", ""]}):
        _, t = one(fr({"value": [1.0, 2.0], **extra}), fr({"value": [1.0, 2.0]}))
        assert t.only_a_columns == list(extra) and t.row_labels == []
        assert t.values == {"a": 4, "b": 2}


def test_a_name_that_means_labels_or_numbers_goes_by_what_the_column_holds():
    a = fr({"term": ["x", "z"], "estimate": [1.0, 2.0]})
    for names in ("term", "index", "Coefficient"):
        _, t = one(a, fr({names: ["x", "z"], "estimate": [1.0, 2.0]}))
        assert t.keys == ["term"] and t.value_columns == ["estimate"]
    for names in ("term", "index"):  # pyfixest calls the terms "Coefficient"
        rep, t = one(a, fr({names: ["x", "z"], "coefficient": [1.0, 2.0]}))
        assert t.keys == ["term"] and t.value_columns == ["estimate"] and t.outcomes == []
        assert ("b", "column", "coefficient", "estimate") in {
            (m.side, m.kind, m.from_, m.to) for m in rep.mappings
        }
    # numbers called "index" are no terms, also when they are a declared key
    n = fr({"index": [1, 2], "y": [1.0, 2.0]})
    _, t = one(n, n, spec=CompareSpec(keys=("index",)))
    assert t.keys == ["index"] and t.value_columns == ["y"]


MODEL = ["term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"]


@pytest.mark.parametrize(
    "names",
    [  # as the packages return them; None: they do not return it
        ["rownames", "Estimate", "Std. Error", "t value", "Pr(>|t|)", "2.5 %", "97.5 %"],  # lm
        ["term", "estimate", "std.error", "statistic", "p.value", "conf.low", "conf.high"],  # broom
        ["Parameter", "Coefficient", "SE", "t", "p", "CI_low", "CI_high"],  # parameters
        ["rownames", "coef", "se(coef)", "z", "Pr(>|z|)", None, None],  # survival::coxph
        ["rownames", "Value", "Std. Error", "z", "p", None, None],  # survival::survreg
        ["term", "estimate", "SE", "t.ratio", "p.value", "lower.CL", "upper.CL"],  # emmeans
        ["index", "Coef.", "Std.Err.", "t", "P>|t|", "[0.025", "0.975]"],  # statsmodels summary2
        ["index", "coef", "std err", "z", "P>|z|", None, None],  # statsmodels t_test
        ["Coefficient", "Estimate", "Std. Error", "t value", "Pr(>|t|)", "2.5%", "97.5%"],  # fixest
        ["index", "params", "bse", "tvalues", "pvalues", None, None],  # statsmodels attributes
        ["names", "coef", "se", "T", "pval", "CI2.5", "CI97.5"],  # pingouin
        ["covariate", "coef", "se(coef)", "z", "p", None, None],  # lifelines
        ["index", "coef", "se", "t_stat", "p_value", "ci_lower", "ci_upper"],  # glum
    ],
)  # fmt: skip
def test_model_tables_of_common_packages_line_up(names):
    est, se = [1.0, 2.0], [0.5, 0.25]
    cells = [["x", "z"], est, se, [2.0, 8.0], [0.04, 0.01], [0.0, 1.5], [2.0, 2.5]]
    ours = {n: c for n, c in zip(MODEL, cells, strict=True)}
    theirs = {n: c for n, c in zip(names, cells, strict=True) if n is not None}
    _, t = one(fr(ours), fr(theirs))
    assert t.keys == ["term"] and t.only_b_columns == [] and not t.ambiguous
    assert t.only_a_columns == [m for m, n in zip(MODEL, names, strict=True) if n is None]


def test_short_names_are_mapped_only_where_the_numbers_bear_them_out():
    model = {"term": ["x", "z"], "estimate": [1.0, 2.0], "std_error": [0.5, 0.25]}
    full = {**model, "statistic": [2.0, 8.0], "p_value": [0.04, 0.01]}
    # an event study: t is time and not the estimate over its standard error
    event = {**model, "t": [-1.0, 0.0], "p_value": [0.04, 0.01]}
    _, t = one(fr(full), fr(event))
    assert t.only_a_columns == ["statistic"] and t.only_b_columns == ["t"]
    _, t = one(fr(event), fr(event), spec=CompareSpec(keys=("t",)))
    assert t.keys == ["t"]
    # a proportion p, with no estimate in sight
    share = {"g": ["a", "b"], "p": [0.5, 0.1], "se": [0.1, 0.1], "z": [5.0, 1.0]}
    _, t = one(fr(share), fr({**share, "p_value": [0.0, 0.3]}))
    assert "p" in t.value_columns and t.only_b_columns == ["p_value"]
    # nor a number of parameters p beside a statistic, nor one row that fits by chance
    count = {"g": ["a", "b"], "p": [5, 10], "statistic": [1.0, 2.0]}
    _, t = one(fr(count), fr({"g": ["a", "b"], "statistic": [1.0, 2.0], "pvalue": [0.3, 0.2]}))
    assert t.only_a_columns == ["p"]
    chance = {"term": ["x"], "estimate": [0.202], "std_error": [0.1]}
    _, t = one(fr({**chance, "t": [2.0]}), fr({**chance, "statistic": [2.02]}))
    assert t.only_a_columns == ["t"]
    # F belongs to an analysis of variance and is no t
    anova = {"rownames": ["x", "Residuals"], "Sum Sq": [5.0, 6.0], "F value": [3.0, 4.0],
             "Pr(>F)": [0.1, 0.2]}  # fmt: skip
    other = {"index": ["x", "Residuals"], "sum_sq": [5.0, 6.0], "F": [3.0, 4.0],
             "PR(>F)": [0.1, 0.2]}  # fmt: skip
    _, t = one(fr(anova), fr(other))
    assert sorted(t.value_columns) == ["f_value", "p_value", "sum_sq"] and t.outcomes == []


def test_a_name_that_both_sides_use_is_renamed_on_both_or_on_neither():
    full = {"term": ["x", "z"], "coef": [1.0, 2.0], "se": [0.5, 0.25], "t": [2.0, 8.0],
            "p": [0.04, 0.01]}  # fmt: skip
    for missing in full:
        _, t = one(fr(full), fr({k: v for k, v in full.items() if k != missing}))
        assert len(t.value_columns) == (4 if missing == "term" else 3), missing
    # survival's Value against a vector, whose values the harness calls "value"
    survreg = {"rownames": ["x", "z"], "Value": [1.0, 2.0], "Std. Error": [0.5, 0.25]}
    _, t = one(fr(survreg), fr({"name": ["x", "z"], "value": [1.0, 2.0]}))
    assert t.value_columns == ["value"]
    # two names for one thing, the same on both sides
    both = {"term": ["x"], "ci_low": [1.0], "ci_lower": [2.0]}
    _, t = one(fr(both), fr(both))
    assert t.value_columns == ["ci_low", "ci_lower"] and not t.ambiguous
    a = {"term": ["x"], "estimate": [1.0], "coef": [3.0]}
    _, t = one(fr(a), fr({"term": ["x"], "coef": [3.0]}))
    assert t.value_columns == ["coef"] and t.only_a_columns == ["estimate"]


def test_a_column_already_called_so_keeps_its_name():
    # gtsummary returns both a term and a variable
    a = fr({"term": ["x", "z"], "estimate": [1.0, 2.0]})
    b = {"term": ["x", "z"], "variable": ["v", "w"], "estimate": [1.0, 2.0], "coef": [3.0, 4.0]}
    _, t = one(a, fr(b))
    assert t.keys == ["term"] and t.value_columns == ["estimate"] and not t.ambiguous
    assert t.only_b_columns == ["variable", "coef"]
    # R's data.frame() keeps row names beside a term column: the same names twice
    rep, t = one(a, fr({"rownames": ["x", "z"], "term": ["x", "z"], "estimate": [1.0, 2.0]}))
    assert t.outcomes == [] and t.only_b_columns == []
    assert "rownames" in {m.from_ for m in rep.mappings}
    # and beside any other text column, as after split() and rbind()
    # but not when the other side has only those names, or a key or a map asks for them
    fit = fr({"rownames": ["x", "z"], "predictor": ["x", "z"], "est": [1.0, 2.0]})
    _, t = one(fit, fr({"index": ["z", "x"], "coef": [2.0, 1.0]}))
    assert t.keys == ["term"] and t.only_a_columns == ["predictor"]
    twice = fr({"rownames": ["x", "z"], "rowname": ["x", "z"], "est": [1.0, 2.0]})
    _, t = one(twice, fr({"rowname": ["z", "x"], "est": [2.0, 1.0]}))
    assert not t.aligned_by_position and len(t.key_values) == 2
    _, t = one(fit, fit, spec=CompareSpec(keys=("rownames",)))
    assert len(t.keys) == 1 and "estimate" in t.value_columns
    grouped = {"g": ["a", "b"], "y": [1.0, 2.0]}
    _, t = one(fr({"rownames": ["a", "b"], **grouped}), fr(grouped))
    assert t.keys == ["g"] and t.outcomes == []


def test_summary_statistics_pair_only_when_left_over_on_both_sides():
    a = fr({"g": ["a", "b"], "n": [1, 2], "mean": [1.0, 2.0], "sd": [0.1, 0.2], "q25": [1.0, 1.5]})
    b = fr({"g": ["a", "b"], "count": [1, 2], "mean": [1.0, 2.0], "std": [0.1, 0.2],
            "25%": [1.0, 1.5]})  # fmt: skip
    _, t = one(a, b)
    assert sorted(t.value_columns) == ["mean", "n", "q25", "sd"] and t.outcomes == []
    both = {"g": ["a", "b"], "n": [1, 2], "count": [3, 4]}
    _, t = one(fr(both), fr(both))
    assert sorted(t.value_columns) == ["count", "n"]
    _, t = one(fr({"g": ["a", "b"], "sd": [0.1, 0.2]}), fr({**both, "g": ["a", "b"]}))
    assert t.value_columns == []


def test_term_labels_of_r_and_python_meet():
    data = Frame("data", (
        Column("x", "float64", np.array([1.5, 2.0])), Column("z", "float64", np.array([5.0, 3.0])),
        Column("yr", "float64", np.array([2001.0, 2002.0])),
        Column("d", "bool", np.array([1, 0], np.uint8)), _string("g", ["a:b", "b:a"]),
    ))  # fmt: skip

    def met(r: str, py: str) -> bool:
        a, b = (fr({"term": [label, "q"], "estimate": [1.0, 2.0]}) for label in (r, py))
        _, t = one(a, b, data=data)
        return len(t.key_values) == 2

    for r, py in (("z:x", "x:z"), ("I(x^2)", "I(x ** 2)"), ("log(x)", "np.log(x)"),
                  ("I(x^2):z", "z:I(x ** 2)"), ("factor(yr)2002", "C(yr)[T.2002.0]"),
                  ("dTRUE", "d[T.True]"), ("dTRUE", "d"), ("x:dTRUE", "d[T.True]:x"),
                  ("madeTRUE", "made[T.True]"), ("x:madeTRUE", "made[T.True]:x")):  # fmt: skip
        assert met(r, py), (r, py)
    for r, py in (("I(x^2)", "I(x ^ 2)"), ("log1p(x)", "np.log(x)"), ("dFALSE", "d"),
                  ("ga:b", "gb:a"), ("a:b", "b:a")):  # fmt: skip
        assert not met(r, py), (r, py)


def test_a_vector_takes_the_names_of_the_other_sides_only_columns():
    vector = fr({"name": ["x", "z"], "value": [1.0, 2.0]})
    rep, t = one(vector, fr({"term": ["z", "x"], "estimate": [2.0, 1.0]}))
    assert t.keys == ["term"] and t.value_columns == ["estimate"] and t.outcomes == []
    assert ("a", "column", "value", "estimate") in {
        (m.side, m.kind, m.from_, m.to) for m in rep.mappings
    }
    # its names too: R's tapply() against a grouped table
    _, t = one(vector, fr({"cluster": ["z", "x"], "y": [2.0, 1.0]}))
    assert t.keys == ["cluster"] and t.value_columns == ["y"] and t.outcomes == []
    # nothing names either side's values: paired in order
    _, t = one(fr({"value": [1.0, 2.0]}), fr({"y": [1.0, 2.0]}))
    assert t.aligned_by_position and t.value_columns == ["y"]
    # its labels are still terms, whatever the other side calls the column
    _, t = one(fr({"name": ["(Intercept)", "x"], "value": [1.0, 2.0]}),
               fr({"feature": ["const", "x"], "coef": [1.0, 2.0]}))  # fmt: skip
    assert t.keys == ["feature"] and len(t.key_values) == 2
    # two candidates, or a name on both sides: no guess
    _, t = one(vector, fr({"term": ["x", "z"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]}))
    assert t.value_columns == [] and t.only_a_columns == ["value"]
    _, t = one(fr({"term": ["x"], "beta": [1.0]}), fr({"term": ["x"], "estimate": [1.0]}))
    assert t.value_columns == []


def test_a_vector_of_text_or_booleans_is_compared_not_used_as_a_key():
    # "value" is the harness's name for a vector's values
    named = {"name": ["x1", "x2"]}
    _, t = one(fr({**named, "value": ["in", "out"]}), fr({**named, "value": ["in", "in"]}))
    assert t.keys == ["term"] and t.value_columns == ["value"]
    _, t = one(fr({"value": ["x1", "x2"]}), fr({"value": ["x1", "x9"]}))
    assert t.aligned_by_position and t.value_columns == ["value"]
    a, b = np.array([True, False]), np.array([True, True])
    _, t = one(fr({**named, "value": a}), fr({**named, "value": b}))
    assert t.keys == ["term"] and t.value_kinds == {"value": "numeric"}


def test_a_column_with_no_values_takes_the_other_sides_type():
    a = fr({"term": ["x", "y"], "estimate": [1.0, 2.0], "note": ["p", "q"]})
    gone = {"term": ["x", "y"], "estimate": [None, None], "note": [None, None]}
    _, t = one(a, fr(gone), spec=CompareSpec(keys=("term",)))
    assert t.type_mismatch == {}
    assert t.value_kinds == {"estimate": "numeric", "note": "exact"}


def test_dates_against_datetimes_are_a_type_difference():
    term = fr({"term": ["x", "y"]}).columns[0]
    day = Column("day", "date", np.array([1, 2], np.int32))
    when = Column("day", "datetime", np.array([86400.0, 172800.0]))
    _, t = one(Frame("result", (term, day)), Frame("result", (term, when)))
    assert t.type_mismatch == {"day": ("date", "datetime")} and t.value_columns == []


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
    b = fr({"term": ["x"], "params": [1.0], "coef": [5.0]})
    # Without a map, B is ambiguous (params and coef both mean estimate).
    _, t = one(a, b)
    assert t.ambiguous == {"b": ["params", "coef"]}
    spec = CompareSpec(column_map={"a": {"beta": "estimate"}, "b": {"coef": "raw_coef"}})
    rep, t = one(a, b, spec=spec)
    assert t.ambiguous == {}
    assert t.value_columns == ["estimate"]
    assert t.only_b_columns == ["raw_coef"]
    assert ("a", "beta", "estimate") in column_maps(rep)
    assert ("b", "coef", "raw_coef") in column_maps(rep)
    assert ("b", "params", "estimate") in column_maps(rep)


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
# What packages return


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


def test_intercept_lowercase():
    lower = fr({"term": ["intercept", "x"], "estimate": [1.0, 2.0], "std_error": [0.1, 0.2]})
    broom = fr({"term": ["(Intercept)", "x"], "estimate": [1.0, 2.0], "std.error": [0.1, 0.2]})
    statsmodels = fr({"index": ["const", "x"], "coef": [1.0, 2.0], "std_err": [0.1, 0.2]})
    for other in (broom, statsmodels):
        _, t = one(lower, other)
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
    assert rep.only_a_tables == {"vcov": 1} and rep.only_b_tables == {"extra": 1}
    assert "table_missing" in rep.outcomes
    # One table each with different names: matched anyway, and recorded.
    rep = align({"result": t1}, {"coefs": t1}, spec=STATS, data=None)
    assert [t.name for t in rep.tables] == ["result"]
    assert rep.only_a_tables == rep.only_b_tables == {}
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
# Position, matrices and rules that must not guess


def test_synonym_clash_never_aligns_by_position():
    a = fr({"variable": ["x", "y"], "name": ["p", "q"], "estimate": [1.0, 2.0]})
    b = fr({"index": ["y", "x"], "names": ["q", "p"], "estimate": [2.0, 1.0]})
    rep, t = one(a, b)
    assert "ambiguous_columns" in t.outcomes and "key_ambiguous" in t.outcomes
    assert not t.aligned_by_position and "aligned_by_position" not in t.outcomes
    assert t.value_columns == [] and t.a == {} and t.b == {}
    assert "key_ambiguous" in rep.outcomes
    # with the same names on both sides there is nothing to choose between
    _, t = one(a, a)
    assert t.keys == ["variable", "name"] and t.value_columns == ["estimate"]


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
    assert t.type_mismatch == {}  # neither holds a value, so they have no types to differ
    assert t.outcomes == [] and t.value_columns == ["estimate", "df"]
    assert t.rows_only_a == t.rows_only_b == 0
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
    a = fr({"variable": ["x", "y"], "name": ["p", "q"], "estimate": [1.0, 2.0]})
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
            "statistic": [10.0, 10.0],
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
            "z": [10.0, 10.0],
            "P>|z|": [0.1, 0.2],
            "[0.025": [0.0, 1.0],
            "0.975]": [2.0, 3.0],
        }
    )
    _, t = one(a, b)
    assert t.value_columns == [
        "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high",
    ]  # fmt: skip
    assert t.only_a_columns == t.only_b_columns == []
    assert t.rows_only_a == t.rows_only_b == 0
