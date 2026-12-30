"""The compare stage's parts: self-agreement, resolved packages and what it publishes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from runs import LSTSQ, py_side, submission

from pyquivalent.comparison import _Comparison
from pyquivalent.config import Limits
from pyquivalent.frame import Column, Frame, write_tables


def _se_frame(se: list, mask: list[bool] | None = None) -> Frame:
    terms = Column("term", "string", np.arange(3, dtype=np.int32), None, ("x1", "x2", "x3"))
    return Frame("result", (
        terms,
        Column("estimate", "float64", np.array([1.0, 2.0, 3.0])),
        Column("std_error", "float64", np.array(se, dtype=np.float64),
               None if mask is None else np.array(mask)),
    ))  # fmt: skip


def _out(tmp_path: Path, frames: dict[str, Frame]) -> _Comparison:
    for rel, frame in frames.items():
        write_tables({"result": frame}, tmp_path / rel)
    sub = submission(py_side(LSTSQ), py_side(LSTSQ))
    return _Comparison(tmp_path, sub, Limits())


def _proc(first: str | None, variants: tuple[str, ...] = (), same: bool = True) -> dict:
    return {"first": first, "variants": list(variants), "same": same}


def test_self_agreement_counts_missing_and_infinite_cells(tmp_path: Path) -> None:
    cmp = _out(tmp_path, {
        "p0/first": _se_frame([0.1, 0.2, 0.3]),
        "p0/variant_1": _se_frame([0.1, 0.0, np.inf], [False, True, False]),
    })  # fmt: skip
    sa = cmp.self_agreement("a", [_proc("p0/first", ("p0/variant_1",), same=False)])
    assert sa == {
        "varied": True, "min_digits": "-inf", "mismatches": 0, "not_comparable": 1,
    }  # fmt: skip


def test_self_agreement_aligns_processes_that_differ(tmp_path: Path) -> None:
    cmp = _out(tmp_path, {
        "p0/first": _se_frame([0.1, 0.2, 0.3]),
        "p1/first": _se_frame([0.1, 0.2, 0.3 + 3e-12]),
    })  # fmt: skip
    sa = cmp.self_agreement("a", [_proc("p0/first"), _proc("p1/first")])
    assert sa is not None and sa["varied"] is True
    assert sa["min_digits"] == pytest.approx(11.0, abs=0.1) and sa["not_comparable"] == 0


def test_resolved_marks_requested_packages_missing_from_the_environment() -> None:
    from pyquivalent.comparison import _resolved

    sub = submission(
        py_side("import pandas\ndef run(data):\n    return data", packages=["fancypkg==1.0"]),
        py_side(LSTSQ),
    )
    have = [
        {"name": "pandas", "version": "2.3", "source": "pypi", "sha": None},
        {"name": "numpy", "version": "2.2", "source": "pypi", "sha": None},
    ]
    out = _resolved(sub.a, have)
    assert out == [
        have[0],
        {"name": "fancypkg", "version": None, "source": "not_found_in_environment", "sha": None},
    ]


def test_resolved_skips_requests_without_a_package_name() -> None:
    """A bare URL request names no package, so it cannot be looked up: it is not reported
    as missing under a made-up name ("https")."""
    from pyquivalent.comparison import _resolved

    url = "https://codeload.github.com/o/r/tar.gz/" + "a" * 40
    sub = submission(py_side(LSTSQ, packages=[url, "pkg @ " + url]), py_side(LSTSQ))
    out = _resolved(sub.a, [{"name": "numpy", "version": "2", "source": "pypi", "sha": None}])
    assert [p["name"] for p in out] == ["numpy", "pkg", "pandas"]  # pandas: inferred
    assert out[1]["source"] == "not_found_in_environment"


def test_resolved_matches_local_refs_by_name_and_never_shows_a_path() -> None:
    from pyquivalent.comparison import _resolved
    from pyquivalent.submission import Side

    have = [
        {"name": "mypkg", "version": "0.1", "source": "local", "basename": "mypkg", "sha": None},
        {"name": "pyquivalent", "version": "0.1.0", "source": "local",
         "basename": "pyquivalent", "sha": None},
        {"name": "numpy", "version": "2", "source": "pypi", "sha": None},
    ]  # fmt: skip
    py = Side(language="python", code="", inferred=(), packages=(
        "mypkg @ file:///C:/Users/al/src/mypkg",  # named: found by its name
        "C:\\Users\\al\\src\\pyquivalent",  # a bare path: found by its directory's name
        "/home/al/src/elsewhere",  # a bare path the environment does not show: skipped
        "other @ file:///home/al/other",  # named and missing: reported by its name
    ))  # fmt: skip
    out = _resolved(py, have)
    assert [(p["name"], p["source"]) for p in out] == [
        ("mypkg", "local"), ("pyquivalent", "local"), ("other", "not_found_in_environment"),
    ]  # fmt: skip
    r_have = [{"name": "rpkg", "version": "1.0", "source": "local", "basename": "rpkg",
               "sha": None, "library": 1}]  # fmt: skip
    r = Side(language="r", code="", inferred=(), packages=(
        "local::C:\\Users\\al\\src\\rpkg", "local::/home/al/src/gone", "/home/al/src/gone2",
    ))  # fmt: skip
    assert [p["name"] for p in _resolved(r, r_have)] == ["rpkg"]
    for p in [*out, *_resolved(r, r_have)]:
        assert "/" not in p["name"] and "\\" not in p["name"]


def test_identical_processes_do_not_vary(tmp_path: Path) -> None:
    frame = _se_frame([0.1, 0.2, 0.3])
    cmp = _out(tmp_path, {f"p{i}/first": frame for i in range(3)})
    sa = cmp.self_agreement("a", [_proc(f"p{i}/first") for i in range(3)])
    assert sa == {"varied": False, "min_digits": None, "mismatches": 0, "not_comparable": 0}
    assert cmp.self_agreement("a", [_proc(None)]) is None  # no output at all
    lost = cmp.self_agreement("a", [_proc("p0/first"), _proc("gone/first")])
    assert lost is not None and lost["varied"] is False  # what cannot be read is no evidence
