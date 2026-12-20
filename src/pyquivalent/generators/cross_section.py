"""``cross_section/v1`` generator and the row-building core shared with ``panel/v1``.

Random streams: one sub-stream per role, keyed by ``(seed, role, name)`` and
seeded from the first 8 bytes of ``sha256("seed|role|name")``. Keys never
collide, and a stream does not depend on column order or on any other option.

Roles: ``cov|<name>``, ``missing|<name>``, ``err``, ``iv``, ``fe|unit``,
``fe|period``, ``weights``, ``outliers``, ``outcome``, ``clusters`` and, for
panel, ``panel|layout`` and ``panel|clusters``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..frame import Column, Frame
from .recipe import CROSS_SECTION, Generated, RecipeError, validate
from .rng import Stream, quantize

_ERF = np.frompyfunc(math.erfc, 1, 1)


@dataclass
class Layout:
    """Row structure: ``n`` slots, grouping columns, and the panel grid for AR(1)."""

    n: int
    cats: dict[str, Column] = field(default_factory=dict)  # output order: unit, period, cluster
    grid: tuple[int, int] | None = None  # (units, periods); first units*periods slots
    fe_levels: dict[str, int] = field(default_factory=dict)


def stream_for(seed: int, role: str, name: str = "") -> Stream:
    """The sub-stream for ``role`` (and column ``name``) under ``seed``."""
    digest = hashlib.sha256(f"{seed}|{role}|{name}".encode()).digest()
    return Stream(int.from_bytes(digest[:8], "little"))


def _float(name: str, values: np.ndarray, *, exact: bool = False) -> Column:
    return Column(name, "float64", values if exact else quantize(values))


def _labels(spec: dict[str, Any]) -> tuple[str, ...]:
    lv = spec["levels"]
    return tuple(lv) if isinstance(lv, list) else tuple(f"l{i + 1}" for i in range(lv))


def _covariates(rec: dict[str, Any], n: int, seed: int) -> dict[str, Column]:
    cols: dict[str, Column] = {}
    for name, s in rec["covariates"].items():
        st = stream_for(seed, "cov", name)
        dist = s["dist"]
        if dist == "binary":
            cols[name] = Column(name, "int32", st.bernoulli(s["p"], n).astype(np.int32))
            continue
        if dist == "categorical":
            labels = _labels(s)
            probs = s["probs"] if s["probs"] is not None else [1.0] * len(labels)
            cols[name] = Column(name, "category", st.categorical(n, probs), labels=labels)
            continue
        exact = False
        if "collinear_with" in s:
            ((other, k),) = s["collinear_with"].items()
            x = k * cols[other].values.astype(np.float64)
            exact = True  # a multiple of a quantised column; re-quantising would break exactness
        elif "constant" in s:
            x = np.full(n, s["constant"], dtype=np.float64)
        else:
            if dist == "normal":
                x = s["mean"] + s["sd"] * st.normal(n)
            elif dist == "uniform":
                x = s["low"] + (s["high"] - s["low"]) * st.uniform(n)
            elif dist == "t":
                x = st.student_t(n, s["df"])
            else:
                x = st.skewed(n, s["alpha"])
            if "corr" in s:
                # Standardise both columns, mix, then restore the draw's own mean and sd.
                ((other, rho),) = s["corr"].items()
                ov = cols[other].values.astype(np.float64)
                osd = float(ov.std())
                zo = (ov - ov.mean()) / osd if osd > 0 else np.zeros(n)
                m, sd = float(x.mean()), float(x.std())
                zt = (x - m) / sd
                x = m + sd * (rho * zo + math.sqrt(1 - rho * rho) * zt)
        if "ties" in s:
            lo, hi = float(x.min()), float(x.max())
            if hi > lo:
                idx = np.rint((x - lo) / (hi - lo) * (s["ties"] - 1))
                x = lo + idx * ((hi - lo) / (s["ties"] - 1))
        if "scale" in s:
            x = x * s["scale"]
        cols[name] = _float(name, x, exact=exact)
    return cols


def _group(by: str, cov: dict[str, Column], layout: Layout) -> Column:
    return layout.cats[by] if by in layout.cats else cov[by]


def _errors(rec: dict[str, Any], layout: Layout, cov: dict[str, Column], seed: int) -> np.ndarray:
    er, n = rec["errors"], layout.n
    st = stream_for(seed, "err")
    if er["dist"] == "normal":
        e = st.normal(n)
    elif er["dist"] == "t":
        e = st.student_t(n, er["df"])
    else:
        e = st.skewed(n, er["alpha"])
    if "ar1" in er and layout.grid is not None:
        units, periods = layout.grid
        m = units * periods
        g = e[:m].reshape(units, periods).copy()
        rho, innov = er["ar1"], math.sqrt(1 - er["ar1"] ** 2)
        for t in range(1, periods):
            g[:, t] = rho * g[:, t - 1] + innov * g[:, t]
        e[:m] = g.ravel()
    if "cluster_corr" in er:
        grp = _group(er["cluster_corr"]["by"], cov, layout)
        eff = st.normal(len(grp.labels or ()))
        rho = er["cluster_corr"]["rho"]
        e = math.sqrt(rho) * eff[grp.values] + math.sqrt(1 - rho) * e
    e = er["sd"] * e
    if "heteroskedastic" in er:
        h = er["heteroskedastic"]
        # The exponent is clipped at +/-50 so extreme strengths cannot overflow.
        expo = h["strength"] * cov[h["by"]].values.astype(np.float64)
        e = e * np.exp(np.clip(expo, -50.0, 50.0))
    return e


def _linear_predictor(rec: dict[str, Any], cov: dict[str, Column], layout: Layout, seed: int):
    oc = rec["outcome"]
    eta = np.full(layout.n, oc.get("intercept", 0.0), dtype=np.float64)
    for name, c in oc["coef"].items():
        col = cov[name]
        if isinstance(c, dict):
            lut = np.array([c.get(lab, 0.0) for lab in col.labels or ()], dtype=np.float64)
            eta += lut[col.values]
        else:
            eta += c * col.values.astype(np.float64)
    for dim in ("unit", "period"):
        if dim in rec.get("fixed_effects", ()):
            eff = stream_for(seed, "fe", dim).normal(layout.fe_levels[dim])
            eta += eff[layout.cats[dim].values]
    if "offset" in oc:
        eta += cov[oc["offset"]].values.astype(np.float64)
    return eta


def _outcome(rec, eta, e, seed) -> Column:
    model, n = rec["outcome"]["model"], eta.shape[0]
    if model == "linear":
        y = eta + e
        if rec["outliers"]:
            st = stream_for(seed, "outliers")
            hit = st.uniform(n) < rec["outliers"]["rate"]
            sign = np.where(st.uniform(n) < 0.5, -1.0, 1.0)
            y = y + hit * sign * rec["outliers"]["scale"] * rec["errors"]["sd"]
        return _float("y", y)
    st = stream_for(seed, "outcome")
    with np.errstate(over="ignore"):
        if model == "poisson":
            mu = quantize(np.exp(np.clip(eta, -30.0, 20.0)))
            y = np.minimum(st.poisson(mu), 2**31 - 1)
            return Column("y", "int32", y.astype(np.int32))
        if model == "logit":
            p = quantize(1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0))))
        else:
            p = quantize(0.5 * _ERF(-eta / math.sqrt(2.0)).astype(np.float64))
    return Column("y", "int32", st.bernoulli(p).astype(np.int32))


def build(
    rec: dict[str, Any], layout: Layout, seed: int, select: np.ndarray | None = None
) -> list[Column]:
    """The columns, in output order.

    ``select`` picks the surviving rows out of ``layout.n`` slots; everything
    is drawn at slot level so selection never shifts any stream.
    """
    n = layout.n
    cov = _covariates(rec, n, seed)
    e = _errors(rec, layout, cov, seed)
    zcols: list[Column] = []
    iv = rec["iv"]
    if iv:
        st = stream_for(seed, "iv")
        zs = [quantize(st.normal(n)) for _ in range(iv["instruments"])]
        v = st.normal(n)
        total = sum(zs[1:], zs[0])  # left to right, as before: the data stays identical
        cov[iv["endog"]] = _float(iv["endog"], iv["strength"] * total + iv["endogeneity"] * e + v)
        zcols = [_float(f"z{i + 1}", z, exact=True) for i, z in enumerate(zs)]
    eta = _linear_predictor(rec, cov, layout, seed)
    ycol = _outcome(rec, eta, e, seed)
    cols = [ycol, *cov.values(), *zcols, *layout.cats.values()]
    if rec["weights"]:
        w = rec["weights"]
        cols.append(
            _float("w", w["low"] + (w["high"] - w["low"]) * stream_for(seed, "weights").uniform(n))
        )
    for name, rate in rec["missing"].items():
        mask = stream_for(seed, "missing", name).uniform(n) < rate
        i = next(i for i, c in enumerate(cols) if c.name == name)
        cols[i] = dataclasses.replace(cols[i], mask=mask)
    if select is not None:
        cols = [
            dataclasses.replace(
                c, values=c.values[select], mask=None if c.mask is None else c.mask[select]
            )
            for c in cols
        ]
    if rec["separation"]:
        # Complete separation on x1: the rows with the largest x1 get y = 1, as many as the
        # model drew, and the rest y = 0. Every 1 then lies at or above every 0, so the logit
        # and probit maximum-likelihood estimates do not exist. (A continuous covariate
        # cannot separate any other way: forcing y = 1 in one tail while the rest stays
        # mixed leaves the estimate finite.)
        x1 = next(c for c in cols if c.name == "x1").values
        y = cols[0].values
        ones = int(np.count_nonzero(y == 1))
        sep = np.zeros_like(y)
        sep[np.argsort(x1, kind="stable")[len(y) - ones :]] = 1
        cols[0] = dataclasses.replace(cols[0], values=sep)
    return cols


def truth_frame(rec: dict[str, Any]) -> Frame:
    """The true coefficients of the recipe: term and value."""
    oc, rows = rec["outcome"], []
    if "intercept" in oc:
        rows.append(("intercept", oc["intercept"]))
    for name, c in oc["coef"].items():
        if isinstance(c, dict):
            rows.extend((f"{name}:{lab}", v) for lab, v in c.items())
        else:
            rows.append((name, c))  # for iv this is the structural coefficient
    return Frame.from_dict(
        "truth", {"term": [t for t, _ in rows], "value": np.array([v for _, v in rows], float)}
    )


def check_size(size: Any, seed: Any) -> None:
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise RecipeError(f"size must be a positive whole number, got {size!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise RecipeError(f"seed must be a non-negative whole number, got {seed!r}")


def generate(params: Any, size: int, seed: int) -> Generated:
    rec = validate(CROSS_SECTION, params)
    check_size(size, seed)
    layout = Layout(n=size)
    if rec["clusters"]:
        g = rec["clusters"]["n"]
        codes = stream_for(seed, "clusters").categorical(size, np.ones(g))
        labels = tuple(f"c{i + 1}" for i in range(g))
        layout.cats["cluster"] = Column("cluster", "category", codes, labels=labels)
    return Generated(Frame("data", tuple(build(rec, layout, seed))), truth_frame(rec), rec)
