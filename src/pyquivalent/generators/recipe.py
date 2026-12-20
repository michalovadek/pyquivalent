"""Recipe defaults and validation for the ``cross_section/v1`` and ``panel/v1`` generators.

``validate`` returns a fully defaulted deep copy of the recipe, or raises
``RecipeError`` with a plain-language message that names the offending key
(for example ``covariates.x1.dist``).
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..frame import Frame

CROSS_SECTION = "cross_section/v1"
PANEL = "panel/v1"
RESERVED = ("y", "w", "unit", "period", "cluster")
_Z_NAME = re.compile(r"z\d+")
_PANEL_ONLY = ("singletons", "periods", "balanced", "attrition", "fixed_effects")
_MODELS = ("linear", "logit", "probit", "poisson")
_CONTINUOUS = ("normal", "uniform", "t", "skewed")
_OPTIONS = ("corr", "collinear_with", "constant", "scale", "ties")


class RecipeError(ValueError):
    """A recipe has an unknown key, a wrong type or an out-of-range value."""


@dataclass(frozen=True)
class Generated:
    frame: Frame  # name "data"
    truth: Frame  # name "truth": columns term (string), value (float64)
    params: dict  # fully defaulted recipe


def defaults(generator: str) -> dict:
    _check_generator(generator)
    out: dict[str, Any] = {
        "covariates": {"x1": {"dist": "normal"}, "x2": {"dist": "normal"}},
        "outcome": {"model": "linear", "coef": {"x1": 1.0, "x2": -0.5}, "intercept": 0.5},
        "errors": {"dist": "normal", "sd": 1.0},
        "weights": None,
        "iv": None,
        "missing": {},
        "outliers": None,
        "separation": False,
        "clusters": None,
    }
    if generator == PANEL:
        out.update(singletons=0, periods=10, balanced=True, attrition=0.1)
        out["fixed_effects"] = ["unit", "period"]
    return out


def _check_generator(generator: str) -> None:
    if generator not in (CROSS_SECTION, PANEL):
        raise RecipeError(f"unknown generator {generator!r}; choose {CROSS_SECTION!r} or {PANEL!r}")


# ---------------------------------------------------------------- primitives


def _num(v: Any, path: str, lo=None, hi=None, *, lo_open=False, hi_open=False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise RecipeError(f"{path} must be a finite number, got {v!r}")
    x = float(v)
    if lo is not None and (x < lo or (lo_open and x == lo)):
        raise RecipeError(f"{path} must be {'>' if lo_open else '>='} {lo}, got {x}")
    if hi is not None and (x > hi or (hi_open and x == hi)):
        raise RecipeError(f"{path} must be {'<' if hi_open else '<='} {hi}, got {x}")
    return x


def _int(v: Any, path: str, lo: int, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise RecipeError(f"{path} must be a whole number, got {v!r}")
    if v < lo or (hi is not None and v > hi):
        bound = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
        raise RecipeError(f"{path} must be {bound}, got {v}")
    return int(v)


def _bool(v: Any, path: str) -> bool:
    if not isinstance(v, bool):
        raise RecipeError(f"{path} must be true or false, got {v!r}")
    return v


def _map(v: Any, path: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(v, Mapping):
        raise RecipeError(f"{path} must be a mapping, got {v!r}")
    for k in v:
        if k not in allowed:
            raise RecipeError(
                f"unknown key {path + '.' + str(k)!r} (allowed: {', '.join(allowed)})"
            )
    return dict(v)


# ---------------------------------------------------------------- covariates


def _covariate(spec: Any, path: str, kinds: dict[str, str]) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise RecipeError(f"{path} must be a mapping, got {spec!r}")
    dist = spec.get("dist", "normal")
    known = ("normal", "uniform", "binary", "categorical", "t", "skewed")
    if dist not in known:
        raise RecipeError(f"{path}.dist: unknown distribution {dist!r}; choose from {known}")
    params = {
        "normal": ("mean", "sd"),
        "uniform": ("low", "high"),
        "binary": ("p",),
        "categorical": ("levels", "probs"),
        "t": ("df",),
        "skewed": ("alpha",),
    }[dist]
    opts = _OPTIONS if dist in _CONTINUOUS else ()
    s = _map(spec, path, ("dist", *params, *opts))
    out: dict[str, Any] = {"dist": dist}
    p = f"{path}."
    if dist == "normal":
        out["mean"] = _num(s.get("mean", 0.0), p + "mean")
        out["sd"] = _num(s.get("sd", 1.0), p + "sd", 0, lo_open=True)
    elif dist == "uniform":
        out["low"] = _num(s.get("low", 0.0), p + "low")
        out["high"] = _num(s.get("high", 1.0), p + "high")
        if out["high"] <= out["low"]:
            raise RecipeError(f"{path}.high must be greater than {path}.low")
    elif dist == "binary":
        out["p"] = _num(s.get("p", 0.5), p + "p", 0, 1)
    elif dist == "t":
        out["df"] = _int(s.get("df", 5), p + "df", 1, 30)
    elif dist == "skewed":
        out["alpha"] = _num(s.get("alpha", 4.0), p + "alpha")
    else:
        lv = s.get("levels", 3)
        if isinstance(lv, (list, tuple)):
            if (
                len(lv) < 2
                or not all(isinstance(x, str) and x for x in lv)
                or len(set(lv)) != len(lv)
            ):
                raise RecipeError(f"{path}.levels must list at least 2 distinct non-empty strings")
            out["levels"] = list(lv)
        else:
            n = _int(lv, p + "levels", 2, 1000)
            out["levels"] = n
        k = len(out["levels"]) if isinstance(out["levels"], list) else out["levels"]
        probs = s.get("probs")
        if probs is None:
            out["probs"] = None
        else:
            if not isinstance(probs, (list, tuple)) or len(probs) != k:
                raise RecipeError(f"{path}.probs must be a list of {k} positive numbers")
            out["probs"] = [_num(x, f"{path}.probs", 0, lo_open=True) for x in probs]
    for key in ("corr", "collinear_with"):
        if key in s:
            m = s[key]
            if not isinstance(m, Mapping) or len(m) != 1:
                raise RecipeError(f"{p}{key} must map exactly one earlier covariate to a number")
            ((other, val),) = m.items()
            if other not in kinds or kinds[other] == "categorical":
                raise RecipeError(
                    f"{p}{key}: {other!r} must be an earlier numeric covariate (covariates "
                    "are built in recipe order)"
                )
            if key == "corr":
                out[key] = {other: _num(val, f"{p}corr.{other}", -1, 1)}
            else:
                v = _num(val, f"{p}collinear_with.{other}")
                if v == 0:
                    raise RecipeError(f"{p}collinear_with.{other} must not be 0")
                out[key] = {other: v}
    if "constant" in s:
        out["constant"] = _num(s["constant"], p + "constant")
    if "scale" in s:
        out["scale"] = _num(s["scale"], p + "scale")
    if "ties" in s:
        out["ties"] = _int(s["ties"], p + "ties", 2, 100000)
    shaping = [k for k in ("corr", "collinear_with", "constant") if k in out]
    if len(shaping) > 1:
        raise RecipeError(f"{path}: {' and '.join(shaping)} cannot be combined")
    if "ties" in out and shaping and shaping[0] != "corr":
        raise RecipeError(f"{path}: ties cannot be combined with {shaping[0]}")
    return out


# ---------------------------------------------------------------- validate


def validate(generator: str, params: Any) -> dict[str, Any]:
    _check_generator(generator)
    panel = generator == PANEL
    base = defaults(generator)
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise RecipeError(f"the recipe must be a mapping, got {params!r}")
    for k in params:
        if k not in base:
            hint = " (panel/v1 only)" if k in _PANEL_ONLY else ""
            raise RecipeError(
                f"unknown recipe key {str(k)!r} for {generator}{hint}; "
                f"allowed keys: {', '.join(base)}"
            )
    given = copy.deepcopy(dict(params))
    raw = {k: given.get(k, v) for k, v in base.items()}
    out: dict[str, Any] = {}

    # covariates
    cov = raw["covariates"]
    if not isinstance(cov, Mapping):
        raise RecipeError(f"covariates must be a mapping of name to spec, got {cov!r}")
    kinds: dict[str, str] = {}
    out["covariates"] = {}
    for name, spec in cov.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise RecipeError(f"covariates: {name!r} is not a valid column name")
        if name in RESERVED or _Z_NAME.fullmatch(name):
            raise RecipeError(f"covariates.{name}: the name is reserved for a generated column")
        out["covariates"][name] = c = _covariate(spec, f"covariates.{name}", kinds)
        kinds[name] = c["dist"]
    numeric = [n for n, d in kinds.items() if d != "categorical"]

    # outcome
    oc = _map(raw["outcome"], "outcome", ("model", "coef", "intercept", "offset"))
    # Merge key by key: a partial outcome keeps the default coef/intercept it omits.
    oc = {**base["outcome"], **oc}
    model = oc.get("model", "linear")
    if model not in _MODELS:
        raise RecipeError(f"outcome.model: unknown model {model!r}; choose from {_MODELS}")
    coef = oc.get("coef", {})
    if not isinstance(coef, Mapping):
        raise RecipeError(f"outcome.coef must be a mapping, got {coef!r}")
    ocoef: dict[str, Any] = {}
    for name, val in coef.items():
        if name not in kinds:
            raise RecipeError(
                f"outcome.coef.{name}: no covariate with that name (coef defaults to "
                "x1 and x2 when omitted; set outcome.coef to match your covariates)"
            )
        if kinds[name] == "categorical":
            lv = out["covariates"][name]["levels"]
            labels = lv if isinstance(lv, list) else [f"l{i + 1}" for i in range(lv)]
            if not isinstance(val, Mapping) or not val:
                raise RecipeError(f"outcome.coef.{name} must map level labels to numbers")
            for lab in val:
                if lab not in labels:
                    raise RecipeError(f"outcome.coef.{name}.{lab}: not one of {labels}")
            ocoef[name] = {lab: _num(x, f"outcome.coef.{name}.{lab}") for lab, x in val.items()}
        else:
            ocoef[name] = _num(val, f"outcome.coef.{name}")
    out["outcome"] = {"model": model, "coef": ocoef}
    if oc["intercept"] is not None:  # null means no intercept
        out["outcome"]["intercept"] = _num(oc["intercept"], "outcome.intercept")
    if oc.get("offset") is not None:
        if model != "poisson":
            raise RecipeError("outcome.offset is only allowed with model 'poisson'")
        if oc["offset"] not in numeric:
            raise RecipeError(f"outcome.offset: {oc['offset']!r} is not a numeric covariate")
        out["outcome"]["offset"] = oc["offset"]

    # clusters (needed to validate error options)
    cl = raw["clusters"]
    if cl is None:
        out["clusters"] = None
    else:
        c = _map(cl, "clusters", ("n",))
        if "n" not in c:
            raise RecipeError("clusters.n is required (the number of clusters)")
        out["clusters"] = {"n": _int(c["n"], "clusters.n", 1, 1_000_000)}

    # iv
    iv = raw["iv"]
    endog = None
    if iv is None:
        out["iv"] = None
    else:
        d = _map(iv, "iv", ("endog", "instruments", "strength", "endogeneity"))
        if "endog" not in d:
            raise RecipeError("iv.endog is required (the name of the endogenous covariate)")
        endog = d["endog"]
        if endog not in kinds or kinds[endog] not in _CONTINUOUS:
            raise RecipeError(f"iv.endog: {endog!r} must be a continuous covariate")
        extra = [o for o in _OPTIONS if o in out["covariates"][endog]]
        if extra:
            raise RecipeError(f"covariates.{endog}: {extra[0]} cannot be used on the iv endog")
        for name, c in out["covariates"].items():
            for key in ("corr", "collinear_with"):
                if endog in c.get(key, {}):
                    raise RecipeError(f"covariates.{name}.{key}: cannot refer to the iv endog")
        out["iv"] = {
            "endog": endog,
            "instruments": _int(d.get("instruments", 1), "iv.instruments", 1, 20),
            "strength": _num(d.get("strength", 0.5), "iv.strength", 0),
            "endogeneity": _num(d.get("endogeneity", 0.5), "iv.endogeneity"),
        }

    # errors
    err_keys = ("dist", "sd", "df", "alpha", "heteroskedastic", "cluster_corr")
    er = _map(raw["errors"], "errors", err_keys + (("ar1",) if panel else ()))
    edist = er.get("dist", "normal")
    if edist not in ("normal", "t", "skewed"):
        raise RecipeError(
            f"errors.dist: unknown distribution {edist!r}; choose normal, t or skewed"
        )
    oe: dict[str, Any] = {
        "dist": edist,
        "sd": _num(er.get("sd", 1.0), "errors.sd", 0, lo_open=True),
    }
    if edist == "t":
        oe["df"] = _int(er.get("df", 5), "errors.df", 1, 30)
    elif "df" in er:
        raise RecipeError("errors.df only applies to dist 't'")
    if edist == "skewed":
        oe["alpha"] = _num(er.get("alpha", 4.0), "errors.alpha")
    elif "alpha" in er:
        raise RecipeError("errors.alpha only applies to dist 'skewed'")
    if er.get("heteroskedastic") is not None:
        h = _map(er["heteroskedastic"], "errors.heteroskedastic", ("by", "strength"))
        by = h.get("by")
        if by not in numeric:
            raise RecipeError(f"errors.heteroskedastic.by: {by!r} must be a numeric covariate")
        if by == endog:
            raise RecipeError("errors.heteroskedastic.by cannot be the iv endog")
        oe["heteroskedastic"] = {
            "by": by,
            "strength": _num(h.get("strength", 0.5), "errors.heteroskedastic.strength"),
        }
    if er.get("cluster_corr") is not None:
        h = _map(er["cluster_corr"], "errors.cluster_corr", ("by", "rho"))
        groups = [n for n, d in kinds.items() if d == "categorical"]
        groups += ["cluster"] if out["clusters"] else []
        groups += ["unit"] if panel else []
        if h.get("by") not in groups:
            raise RecipeError(
                f"errors.cluster_corr.by: {h.get('by')!r} is not a grouping column "
                f"(available: {groups})"
            )
        oe["cluster_corr"] = {
            "by": h["by"],
            "rho": _num(h.get("rho", 0.3), "errors.cluster_corr.rho", 0, 1, hi_open=True),
        }
    if er.get("ar1") is not None:
        oe["ar1"] = _num(er["ar1"], "errors.ar1", -1, 1, lo_open=True, hi_open=True)
    out["errors"] = oe

    # weights
    w = raw["weights"]
    if w is None:
        out["weights"] = None
    else:
        d = _map(w, "weights", ("dist", "low", "high"))
        if d.get("dist", "uniform") != "uniform":
            raise RecipeError("weights.dist: only 'uniform' is supported")
        low = _num(d.get("low", 0.5), "weights.low", 0, lo_open=True)
        high = _num(d.get("high", 2.0), "weights.high")
        if high <= low:
            raise RecipeError("weights.high must be greater than weights.low")
        out["weights"] = {"dist": "uniform", "low": low, "high": high}

    # outliers
    ol = raw["outliers"]
    if ol is None:
        out["outliers"] = None
    else:
        d = _map(ol, "outliers", ("rate", "scale"))
        if "rate" not in d:
            raise RecipeError("outliers.rate is required")
        if model != "linear":
            raise RecipeError("outliers are only supported with outcome.model 'linear'")
        out["outliers"] = {
            "rate": _num(d["rate"], "outliers.rate", 0, 1),
            "scale": _num(d.get("scale", 10.0), "outliers.scale", 0, lo_open=True),
        }

    # separation
    out["separation"] = _bool(raw["separation"], "separation")
    if out["separation"]:
        if model not in ("logit", "probit"):
            raise RecipeError("separation needs outcome.model 'logit' or 'probit'")
        if "x1" not in numeric:
            raise RecipeError("separation needs a numeric covariate named 'x1'")

    # panel-only
    if panel:
        out["singletons"] = _int(raw["singletons"], "singletons", 0)
        out["periods"] = _int(raw["periods"], "periods", 1, 10_000)
        out["balanced"] = _bool(raw["balanced"], "balanced")
        # attrition acts on unbalanced panels only: a balanced panel records it as None
        attrition = raw["attrition"]
        if attrition is None and not out["balanced"]:
            attrition = base["attrition"]
        if attrition is not None:
            attrition = _num(attrition, "attrition", 0, 1, hi_open=True)
        out["attrition"] = None if out["balanced"] else attrition
        fe = raw["fixed_effects"]
        if not isinstance(fe, (list, tuple)) or any(f not in ("unit", "period") for f in fe):
            raise RecipeError("fixed_effects must be a list drawn from 'unit' and 'period'")
        if len(set(fe)) != len(fe):
            raise RecipeError("fixed_effects must not repeat an entry")
        out["fixed_effects"] = list(fe)

    # missing (columns known now)
    columns = ["y", *kinds]
    if out["iv"]:
        columns += [f"z{i + 1}" for i in range(int(out["iv"]["instruments"]))]
    if panel:
        columns += ["unit", "period"]
    if out["clusters"]:
        columns.append("cluster")
    if out["weights"]:
        columns.append("w")
    ms = raw["missing"]
    if not isinstance(ms, Mapping):
        raise RecipeError(f"missing must map column names to rates, got {ms!r}")
    out["missing"] = {}
    for col, rate in ms.items():
        if col not in columns:
            raise RecipeError(f"missing.{col}: no such column (columns: {', '.join(columns)})")
        out["missing"][col] = _num(rate, f"missing.{col}", 0, 1)

    return {k: out[k] for k in base}
