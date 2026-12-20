from __future__ import annotations

import numpy as np
import pytest

from pyquivalent.frame import fingerprint
from pyquivalent.generators import GENERATORS, RecipeError, generate
from pyquivalent.generators.recipe import defaults

GOLDEN = {
    "cross_section/v1": "sha256:95ca581fc09965473482933f2cea4212b7f7d1196a5d45f75eaefa93dc57248a",
    "panel/v1": "sha256:2dc5aff241795c4ab45a5eb62a8f9002e66c3f760c2c911ff3a5b0879e6fe17e",
}


def vals(g, name):
    return g.frame.column(name).values


def test_defaults_shapes():
    g = generate("cross_section/v1", {}, 1000, 1)
    assert g.frame.nrows == 1000
    assert [c.name for c in g.frame.columns] == ["y", "x1", "x2"]
    assert g.frame.name == "data" and g.truth.name == "truth"
    p = generate("panel/v1", {}, 1000, 1)
    assert p.frame.nrows == 1000
    assert p.frame.column("unit").type == "category"
    assert p.frame.column("period").type == "category"
    assert p.frame.column("period").labels == tuple(f"p{i}" for i in range(1, 11))
    assert set(GENERATORS) == {"cross_section/v1", "panel/v1"}
    assert defaults("panel/v1")["periods"] == 10
    assert "periods" not in defaults("cross_section/v1")


def test_golden_output_and_the_seed_matters():
    for name, golden in GOLDEN.items():
        assert fingerprint(generate(name, {}, 1000, 1).frame) == golden
    assert (
        fingerprint(generate("cross_section/v1", {}, 1000, 2).frame) != GOLDEN["cross_section/v1"]
    )


def test_missing_rate():
    g = generate("cross_section/v1", {"missing": {"x1": 0.1}}, 10_000, 3)
    mask = g.frame.column("x1").mask
    assert mask is not None
    assert abs(mask.mean() - 0.1) < 0.01
    assert g.frame.column("x2").mask is None


def test_exact_collinearity():
    cov = {
        "x1": {"dist": "normal"},
        "x2": {"dist": "normal"},
        "x3": {"dist": "normal", "collinear_with": {"x2": 2.0}},
    }
    g = generate("cross_section/v1", {"covariates": cov, "outcome": {"coef": {}}}, 500, 1)
    assert np.array_equal(vals(g, "x3"), 2.0 * vals(g, "x2"))


def test_constant_column():
    cov = {"x1": {"dist": "normal"}, "x2": {"constant": 3.0}}
    g = generate("cross_section/v1", {"covariates": cov, "outcome": {"coef": {"x1": 1.0}}}, 200, 1)
    assert set(vals(g, "x2")) == {3.0}


def test_scale_and_ties():
    cov = {"x1": {"scale": 1e6}, "x2": {"ties": 5}}
    g = generate("cross_section/v1", {"covariates": cov}, 2000, 1)
    assert 1e5 < np.abs(vals(g, "x1")).mean() < 1e7
    assert len(np.unique(vals(g, "x2"))) == 5


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_logit_separation(model):
    params = {"outcome": {"model": model, "coef": {"x1": 0.5}}}
    plain = generate("cross_section/v1", params, 1000, 1)
    g = generate("cross_section/v1", {**params, "separation": True}, 1000, 1)
    x1, y = vals(g, "x1"), vals(g, "y")
    assert g.frame.column("y").type == "int32"
    # Complete separation on x1: every 1 lies at or above every 0, so the logit and probit
    # maximum-likelihood estimates do not exist. Setting y = 1 in x1's top decile alone
    # left the rest mixed, and the estimate existed (seen in a real comparison run).
    assert x1[y == 1].min() >= x1[y == 0].max()
    # as many ones as the model drew, so the outcome's share is unchanged
    assert y.sum() == vals(plain, "y").sum()
    assert 0 < y.sum() < len(y)


def test_panel_singletons_and_attrition():
    g = generate("panel/v1", {"singletons": 4}, 1000, 1)
    assert g.frame.nrows == 1000
    counts = np.bincount(vals(g, "unit"))
    assert (counts == 1).sum() == 4
    u = generate("panel/v1", {"balanced": False, "attrition": 0.2}, 1000, 1)
    counts = np.bincount(vals(u, "unit"))
    assert counts.min() < counts.max()
    assert u.frame.nrows <= 1000
    # Rows are ordered by unit then period.
    assert (np.diff(vals(u, "unit")) >= 0).all()


def test_nested_clusters():
    g = generate("panel/v1", {"clusters": {"n": 7}, "singletons": 3}, 1000, 1)
    unit, cl = vals(g, "unit"), vals(g, "cluster")
    assert g.frame.column("cluster").labels == tuple(f"c{i}" for i in range(1, 8))
    pairs = np.unique(np.stack([unit, cl]), axis=1)
    assert pairs.shape[1] == len(np.unique(unit))
    cs = generate("cross_section/v1", {"clusters": {"n": 5}}, 500, 1)
    assert cs.frame.column("cluster").type == "category"
    assert [c.name for c in cs.frame.columns] == ["y", "x1", "x2", "cluster"]


def test_iv_first_stage():
    iv = {"endog": "x1", "instruments": 2, "strength": 0.5, "endogeneity": 0.5}
    g = generate("cross_section/v1", {"iv": iv, "weights": {"dist": "uniform"}}, 5_000, 1)
    assert [c.name for c in g.frame.columns] == ["y", "x1", "x2", "z1", "z2", "w"]
    assert np.corrcoef(vals(g, "x1"), vals(g, "z1"))[0, 1] > 0.3
    w = vals(g, "w")
    assert (w >= 0.5).all() and (w <= 2.0).all()
    g1 = generate("cross_section/v1", {"iv": {"endog": "x1"}}, 5_000, 1)
    assert np.corrcoef(vals(g1, "x1"), vals(g1, "z1"))[0, 1] > 0.3


def test_recipe_errors():
    with pytest.raises(RecipeError, match="bogus"):
        generate("cross_section/v1", {"bogus": 1}, 100, 1)
    with pytest.raises(RecipeError, match="missing"):
        generate("cross_section/v1", {"missing": {"x1": 1.5}}, 100, 1)
    with pytest.raises(RecipeError, match="dist"):
        generate("cross_section/v1", {"covariates": {"x1": {"dist": "weird"}}}, 100, 1)
    with pytest.raises(RecipeError, match="periods"):
        generate("cross_section/v1", {"periods": 5}, 100, 1)
    with pytest.raises(RecipeError, match="generator"):
        generate("nope/v1", {}, 100, 1)
    with pytest.raises(RecipeError, match="coef"):
        generate("cross_section/v1", {"outcome": {"coef": {"nope": 1.0}}}, 100, 1)
    with pytest.raises(RecipeError, match="size"):
        generate("cross_section/v1", {}, 0, 1)
    with pytest.raises(RecipeError, match="mapping"):
        generate("cross_section/v1", [1, 2], 100, 1)


def test_truth_table():
    g = generate("cross_section/v1", {}, 100, 1)
    t = g.truth
    assert [c.name for c in t.columns] == ["term", "value"]
    assert t.column("term").type == "string"
    assert t.column("term").labels == ("intercept", "x1", "x2")
    assert list(t.column("value").values) == [0.5, 1.0, -0.5]


def test_other_models_and_features():
    rec = {
        "covariates": {
            "x1": {"dist": "normal"},
            "x2": {"dist": "binary", "p": 0.3},
            "x3": {"dist": "categorical", "levels": ["a", "b", "c"]},
            "x4": {"dist": "t", "df": 5, "corr": {"x1": 0.5}},
        },
        "outcome": {"model": "poisson", "coef": {"x1": 0.2, "x3": {"b": 0.3}}, "offset": "x4"},
        "errors": {"dist": "t", "sd": 2.0, "heteroskedastic": {"by": "x1", "strength": 0.3}},
        "missing": {"y": 0.05},
        "clusters": {"n": 10},
    }
    g = generate("cross_section/v1", rec, 3000, 5)
    assert g.frame.column("y").type == "int32"
    assert g.frame.column("x2").type == "int32"
    assert g.frame.column("x3").type == "category"
    assert g.frame.column("y").mask is not None
    assert (vals(g, "y") >= 0).all()
    assert list(g.truth.column("term").labels) == ["intercept", "x1", "x3:b"]
    lin = generate(
        "panel/v1",
        {
            "errors": {"ar1": 0.5, "cluster_corr": {"by": "unit", "rho": 0.3}},
            "outliers": {"rate": 0.05, "scale": 10},
            "fixed_effects": ["unit"],
        },
        1000,
        2,
    )
    assert lin.frame.nrows == 1000


def test_stream_isolation():
    a = generate("cross_section/v1", {}, 1000, 1)
    b = generate(
        "cross_section/v1", {"missing": {"x1": 0.2}, "weights": {"dist": "uniform"}}, 1000, 1
    )
    assert np.array_equal(vals(a, "x1"), vals(b, "x1"))
    assert np.array_equal(vals(a, "y"), vals(b, "y"))


def test_unit_labels_contiguous():
    for rec, size in (({"singletons": 9}, 1000), ({"balanced": False, "clusters": {"n": 4}}, 777)):
        g = generate("panel/v1", rec, size, 3)
        if rec.get("singletons"):  # exactly nine one-row units: the remainder is one
            counts = np.bincount(vals(g, "unit"))
            assert g.frame.nrows == 1000 and (counts == 1).sum() == 9
            assert counts.min() == 1 and (counts[counts > 1] >= 2).all()
        unit = g.frame.column("unit")
        m = len(np.unique(unit.values))
        assert unit.labels == tuple(f"u{i}" for i in range(1, m + 1))
        assert (np.diff(unit.values) >= 0).all() and unit.values.min() == 0
    pairs = np.unique(np.stack([vals(g, "unit"), vals(g, "cluster")]), axis=1)
    assert pairs.shape[1] == m


def test_substreams_never_collide():
    from pyquivalent.generators.cross_section import stream_for

    keys = [("cov", f"x{i}") for i in range(100)] + [("missing", f"x{i}") for i in range(100)]
    keys += [("err", ""), ("iv", ""), ("weights", ""), ("panel", "layout")]
    firsts = {float(stream_for(1, r, n).uniform(1)[0]) for r, n in keys}
    assert len(firsts) == len(keys)
    assert stream_for(1, "cov", "x1").uniform(1)[0] != stream_for(2, "cov", "x1").uniform(1)[0]
    a = generate("cross_section/v1", {}, 500, 1)
    rec = {"covariates": {"x2": {}, "x1": {}}}
    b = generate("cross_section/v1", rec, 500, 1)
    assert np.array_equal(vals(a, "x1"), vals(b, "x1"))


def test_partial_outcome_keeps_defaults():
    g = generate("cross_section/v1", {"outcome": {"model": "logit"}}, 200, 1)
    d = defaults("cross_section/v1")["outcome"]
    assert g.params["outcome"]["coef"] == d["coef"]
    assert g.params["outcome"]["intercept"] == d["intercept"]
    assert g.truth.column("term").labels == ("intercept", "x1", "x2")
    g2 = generate("cross_section/v1", {"outcome": {"intercept": None}}, 200, 1)
    assert g2.truth.column("term").labels == ("x1", "x2")


def test_corr_is_close_to_rho():
    cov = {
        "x1": {"dist": "normal", "sd": 3.0, "mean": 10.0},
        "x2": {"sd": 5.0, "corr": {"x1": 0.8}},
    }
    g = generate("cross_section/v1", {"covariates": cov}, 5_000, 1)
    assert abs(np.corrcoef(vals(g, "x1"), vals(g, "x2"))[0, 1] - 0.8) < 0.02
    assert abs(vals(g, "x2").std() - 5.0) < 0.1


def test_extreme_heteroskedasticity_stays_finite():
    rec = {"errors": {"heteroskedastic": {"by": "x1", "strength": 500.0}}}
    g = generate("cross_section/v1", rec, 500, 1)
    assert np.isfinite(vals(g, "y")).all()


def test_balanced_panel_records_no_attrition():
    """attrition only acts on unbalanced panels: a balanced one records it as null."""
    g = generate("panel/v1", {}, 1000, 1)
    assert g.params["balanced"] is True and g.params["attrition"] is None
    given = generate("panel/v1", {"attrition": 0.3}, 1000, 1)
    assert given.params["attrition"] is None
    assert fingerprint(given.frame) == fingerprint(g.frame)  # it never acted
    u = generate("panel/v1", {"balanced": False}, 1000, 1)
    assert u.params["attrition"] == 0.1
    # a defaulted recipe validates again to itself
    from pyquivalent.generators.recipe import validate

    assert validate("panel/v1", g.params) == g.params
