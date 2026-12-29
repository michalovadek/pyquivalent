"""The record: JSON forms, extracts, input checks, outcomes, writing, schema and summary."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from pyquivalent import __version__
from pyquivalent.agreement import compare
from pyquivalent.align import align
from pyquivalent.frame import Column, Frame, fingerprint, value_fingerprint
from pyquivalent.record import (
    RECORD_VERSION,
    alignment_json,
    dumps,
    extract_tables,
    input_check,
    not_run_reason,
    size_outcomes,
    speed_json,
    worst_rows,
    write_record,
)
from pyquivalent.submission import CompareSpec
from pyquivalent.summary import format_summary
from pyquivalent.timing import SideSpeed, SpeedResult

# ---------------------------------------------------------------- extracts


def _big_frame(n: int) -> Frame:
    est = np.linspace(0.0, 1.0, n)
    return Frame(
        "result",
        (
            Column("term", "string", (np.arange(n) % 7).astype(np.int32), labels=tuple(
                f"t{i}" for i in range(7)
            )),
            Column("estimate", "float64", est, mask=np.arange(n) % 10 == 0),
            Column("k", "int32", np.arange(n, dtype=np.int32)),
            Column("flag", "bool", (np.arange(n) % 2).astype(np.uint8)),
        ),
    )  # fmt: skip


def test_extract_caps() -> None:
    n = 5000
    frame = _big_frame(n)
    small = Frame("other", (Column("v", "float64", np.array([0.1, np.nan, np.inf])),))
    ex = extract_tables({"result": frame, "other": small}, max_rows=1000, max_bytes=10**7)
    res = ex["result"]
    assert res["columns"] == ["term", "estimate", "k", "flag"]
    assert len(res["rows"]) == 1000 and res["nrows"] == n and res["truncated"] is True
    assert res["rows"][0] == ["t0", None, 0, False]  # masked -> null
    assert res["rows"][1] == ["t1", repr(float(np.linspace(0.0, 1.0, n)[1])), 1, True]
    # floats travel as repr strings, so non-finite values are never bare JSON tokens
    assert ex["other"] == {
        "columns": ["v"],
        "rows": [["0.1"], ["nan"], ["inf"]],
        "nrows": 3,
        "truncated": False,
    }
    dumps(ex)  # no NaN tokens: dumps refuses them

    # the byte cap applies to the side's whole extract
    capped = extract_tables({"result": frame, "other": small}, max_rows=1000, max_bytes=5000)
    assert len(dumps(capped).encode("utf-8")) <= 5000
    assert capped["result"]["truncated"] and 0 < len(capped["result"]["rows"]) < 1000
    assert capped["other"]["truncated"] and capped["other"]["rows"] == []
    # rows are cut whole, never a partial row
    assert all(len(r) == 4 for r in capped["result"]["rows"])


def test_extract_dates_and_strings_with_missing() -> None:
    frame = Frame(
        "r",
        (
            Column("d", "date", np.array([0, 19000], np.int32), mask=np.array([False, True])),
            Column("s", "string", np.array([0, 0], np.int32), mask=np.array([False, True]),
                   labels=("é",)),
            Column("t", "datetime", np.array([1.5, 0.0])),
        ),
    )  # fmt: skip
    ex = extract_tables({"r": frame}, max_rows=10, max_bytes=10_000)
    assert ex["r"]["rows"] == [["1970-01-01", "é", "1970-01-01T00:00:01.5"], [None, None,
                               "1970-01-01T00:00:00"]]  # fmt: skip


# ---------------------------------------------------------------- worst rows and alignment


def _table(name: str, terms: list[str], est: list[float]) -> Frame:
    return Frame.from_dict(name, {"term": terms, "estimate": np.array(est)})


def test_worst_rows_and_alignment_json() -> None:
    a = {"result": _table("result", ["a", "b", "c", "d"], [1.0, 2.0, 3.0, 4.0])}
    b = {"result": _table("result", ["a", "b", "c", "e"], [1.0, 2.0 + 1e-9, 3.0 + 1e-6, 4.0])}
    rep = align(a, b, spec=CompareSpec(), data=None)
    rows = worst_rows(rep, compare(rep))
    assert [r["column"] for r in rows] == ["estimate"]
    worst = rows[0]["rows"]
    assert [w["key"] for w in worst] == [["c"], ["b"]]  # identical rows are not listed
    assert worst[0]["a"] == "3.0" and worst[0]["b"] == repr(3.0 + 1e-6)
    assert 5.5 < worst[0]["digits"] < 6.5

    j = alignment_json(rep)
    t = j["tables"][0]
    assert t["keys"] == ["term"] and t["value_columns"] == ["estimate"]
    assert t["rows_only_a"] == 1 and t["examples_only_a"] == [["d"]]
    assert t["examples_only_b"] == [["e"]] and t["aligned_rows"] == 3
    assert "a" not in t and "b" not in t  # no column data
    assert j["outcomes"] == ["different_rows"]
    dumps(j)


# ---------------------------------------------------------------- input check


def _source() -> Frame:
    return Frame(
        "data",
        (
            Column("x", "float64", np.array([1.0, 2.0, 3.0])),
            Column("g", "category", np.array([0, 1, 0], np.int32), labels=("lo", "hi")),
            Column("s", "string", np.array([0, 1, 2], np.int32), labels=("u", "v", "w")),
            Column("k", "int32", np.array([1, 2, 3], np.int32)),
        ),
    )


def test_input_check_matched() -> None:
    src = _source()
    # an int column that arrives as float64 still matches by value
    as_float = Frame("data", (*src.columns[:3], Column("k", "float64", np.array([1.0, 2.0, 3.0]))))
    chk = input_check(src, {"a": src, "b": as_float})
    assert chk["matched"] is True and chk["differences"] == []
    want = {"fingerprint": fingerprint(src), "value_fingerprint": value_fingerprint(src)}
    assert chk["a"] == {**want, "conversions": []}
    assert chk["b"]["fingerprint"] != fingerprint(src)  # the strict fingerprint sees the type
    # ... and the widening is noted for that side (pandas: an int column with missing values)
    assert chk["b"]["conversions"] == [
        {"column": "k", "kind": "int_to_float", "from": "int32", "to": "float64"}
    ]


def test_input_check_reports_each_differing_column() -> None:
    src = _source()
    echo = Frame(
        "data",
        (
            Column("x", "float64", np.array([1.0, 0.0, 3.0]), mask=np.array([False, True, False])),
            Column("g", "category", np.array([1, 0, 1], np.int32), labels=("hi", "lo")),
            Column("s", "string", np.array([0, 1, 2], np.int32), labels=("u", "v", "W")),
            Column("k", "int32", np.array([1, 2, 4], np.int32)),
        ),
    )
    chk = input_check(src, {"a": src, "b": echo})
    assert chk["matched"] is False
    diffs = {d["column"]: d for d in chk["differences"]}
    assert all(d["side"] == "b" and d["field"] == "content" for d in chk["differences"])
    assert set(diffs) == {"x", "g", "s", "k"}
    # each entry describes the column on both sides in full, and names what differs
    x = diffs["x"]
    assert set(x["source"]) == {"type", "missing", "labels", "ordered", "checksum"}
    assert (x["source"]["missing"], x["echo"]["missing"]) == (0, 1)
    assert x["fields"] == ["missing", "checksum"]
    assert diffs["g"]["fields"] == ["labels", "checksum"]
    assert diffs["g"]["source"]["labels"] == ["lo", "hi"]
    assert diffs["g"]["echo"]["labels"] == ["hi", "lo"]
    assert diffs["s"]["fields"] == ["labels", "checksum"]
    assert diffs["k"]["fields"] == ["checksum"]
    assert diffs["k"]["source"]["checksum"] != diffs["k"]["echo"]["checksum"]


def test_input_check_reports_co_occurring_differences() -> None:
    """A column that changed type and lost values reports both, not only the first."""
    src = _source()
    labels = tuple(f"L{i}" for i in range(8))
    many = Frame("data", (Column("c", "category", np.arange(3, dtype=np.int32), labels=labels),))
    echo = Frame(
        "data",
        (
            Column("x", "string", np.array([0, 0, 1], np.int32),
                   mask=np.array([False, True, False]), labels=("1", "3")),
            *src.columns[1:],
        ),
    )  # fmt: skip
    chk = input_check(src, {"a": echo, "b": src})
    (d,) = chk["differences"]
    assert (d["side"], d["column"]) == ("a", "x")
    assert d["fields"] == ["type", "missing", "labels", "checksum"]
    assert (d["source"]["type"], d["echo"]["type"]) == ("float64", "string")
    assert (d["source"]["missing"], d["echo"]["missing"]) == (0, 1)
    assert d["source"]["labels"] is None and d["echo"]["labels"] == ["1", "3"]
    # labels are cut to the first five
    other = Frame("data", (Column("c", "category", np.arange(3, dtype=np.int32),
                                  labels=labels[::-1]),))  # fmt: skip
    (d,) = input_check(many, {"a": many, "b": other})["differences"]
    assert d["source"]["labels"] == ["L0", "L1", "L2", "L3", "L4"]
    assert d["echo"]["labels"] == ["L7", "L6", "L5", "L4", "L3"]


def test_input_check_missing_echo() -> None:
    src = _source()
    assert input_check(src, {"a": src, "b": None})["matched"] is None
    chk = input_check(src, {"a": None, "b": None})
    assert chk["matched"] is None and chk["a"] is None and chk["b"] is None


def test_input_check_column_set_and_rows() -> None:
    src = _source()
    fewer = Frame("data", src.columns[:2] + src.columns[3:])
    chk = input_check(src, {"a": fewer, "b": src})
    assert chk["matched"] is False
    assert [(d["column"], d["field"]) for d in chk["differences"]] == [("s", "present")]
    assert (chk["differences"][0]["source"], chk["differences"][0]["echo"]) == (True, False)
    short = Frame("data", tuple(Column(c.name, c.type, c.values[:2], None, c.labels)
                                for c in src.columns))  # fmt: skip
    chk = input_check(src, {"a": src, "b": short})
    assert chk["differences"][0]["field"] == "nrows"


# ---------------------------------------------------------------- outcomes


def test_extract_outweighs_call_needs_a_speed_measurement() -> None:
    from pyquivalent.record import extract_outweighs_call

    assert extract_outweighs_call(None) is False
    assert extract_outweighs_call({"extract_ns": [5], "per_call_ns": []}) is False
    calls = [1_000_000.0, 1_000_000.0, 9_000_000.0]
    assert extract_outweighs_call({"extract_ns": [5_000_000], "per_call_ns": calls}) is True
    assert extract_outweighs_call({"extract_ns": [500_000], "per_call_ns": calls}) is False


def test_size_outcomes() -> None:
    ok = {"a": "ok", "b": "ok"}
    none = {"a": None, "b": None}
    assert size_outcomes(statuses=ok, input_matched=True, modified=none) == []
    out = size_outcomes(
        statuses={"a": "ok", "b": "call_error"},
        input_matched=False,
        modified={"a": True, "b": None},
        alignment=["different_rows", "table_missing"],
        stochastic=True,
        extract_outweighs={"a": False, "b": True},
        warned={"a": True, "b": False},
    )
    assert out == [
        "inputs_differed",
        "side_b_errored",
        "different_rows",
        "table_missing",
        "modified_input",  # informational
        "extract_outweighs_call",  # informational: the time per call leaves extract() out
        "warned",  # informational: a side raised warnings during its calls
        "stochastic_monte_carlo",
    ]
    # the agreement's outcome comes after the alignment's
    assert size_outcomes(
        statuses=ok,
        input_matched=True,
        modified=none,
        alignment=["different_rows"],
        agreement=["values_not_comparable"],
    ) == ["different_rows", "values_not_comparable"]
    assert size_outcomes(
        statuses={"a": "crashed", "b": "load_error"}, input_matched=None, modified=none
    ) == ["both_errored"]
    assert size_outcomes(
        statuses={"a": "unsupported", "b": "timeout"}, input_matched=None, modified=none
    ) == ["returned_unsupported_object", "timed_out"]
    assert size_outcomes(
        statuses={"a": "install_failed", "b": "ok"},
        input_matched=None,
        modified=none,
        too_large=["b"],
        unreadable=["b"],
    ) == ["could_not_install", "output_too_large", "output_unreadable"]
    # a size where a side did not run says so, with the data problem when there is one
    for kind in ("could_not_fetch_source", "input_too_large", "data_invalid"):
        assert size_outcomes(
            statuses={"a": "not_run", "b": "not_run"},
            input_matched=None,
            modified=none,
            data_error=kind,
        ) == ["not_run", kind]
    assert size_outcomes(
        statuses={"a": "not_run", "b": "ok"}, input_matched=None, modified=none
    ) == ["not_run"]
    with pytest.raises(ValueError):
        size_outcomes(statuses=ok, input_matched=None, modified=none, data_error="oops")


def test_not_run_reason_is_validated() -> None:
    assert not_run_reason("not_run", "timed_out_at_smaller_size") == "timed_out_at_smaller_size"
    assert not_run_reason("not_run", "data_error") == "data_error"
    assert not_run_reason("not_run", "side_time_used") == "side_time_used"
    assert not_run_reason("ok", None) is None
    for status, reason in (("not_run", None), ("not_run", "bored"), ("ok", "data_error")):
        with pytest.raises(ValueError):
            not_run_reason(status, reason)


# ---------------------------------------------------------------- speed


def test_speed_json_scrubs_stop_errors() -> None:
    side = SideSpeed(per_call_ns=[2.5])
    errors = [{"side": "a", "pair": 0, "message": "C:/home/x failed"}]
    res = SpeedResult(pairs=1, rounds=[1], a=side, b=side, protocol={"stop_errors": errors})
    j = speed_json(res, scrub=lambda t: t.replace("C:/home/x", "<out>"))
    assert j["a"] == {"per_call_ns": [2.5], "extract_ns": []} and j["rounds"] == [1]
    assert j["protocol"]["stop_errors"][0]["message"] == "<out> failed"


# ---------------------------------------------------------------- writing


def test_write_record(tmp_path: Path) -> None:
    rec = {"b": 1, "a": "é", "envs": {"a": "sha256:abc"}}
    path = write_record(rec, {"sha256:abc": {"language": "r", "packages": []}}, tmp_path)
    assert path == tmp_path / "record.json"
    text = path.read_text(encoding="utf-8")
    assert "é" in text and text.index('"a"') < text.index('"b"')
    env = json.loads((tmp_path / "envs" / "abc.json").read_text(encoding="utf-8"))
    assert env == {"language": "r", "packages": []}
    with pytest.raises(ValueError):
        write_record({"x": math.nan}, {}, tmp_path / "nan")


# ---------------------------------------------------------------- a real record


TOP_KEYS = {
    "record_version", "pyquivalent_version", "submission", "run", "machine", "sides",
    "sizes", "envs",
}  # fmt: skip
SIZE_KEYS = {
    "size", "data", "data_error", "input_check", "sides", "alignment", "agreement",
    "speed", "outcomes", "extracts",
}  # fmt: skip
SIZE_SIDE_KEYS = {
    "status", "error", "log_tail", "not_run_reason", "startup_ns", "data_load_ns", "code_load_ns",
    "first_call_ns", "extract_ns", "extract_outweighs_call", "modified_input", "self_agreement",
    "warnings", "warnings_capped",
}  # fmt: skip


def test_record_schema_keys(py_run) -> None:
    _, rec = py_run
    assert set(rec) == TOP_KEYS
    assert rec["record_version"] == RECORD_VERSION == 2
    assert set(rec["submission"]) == {"id", "content_hash", "title", "normalized"}
    assert rec["submission"]["content_hash"].startswith("sha256:")
    assert set(rec["run"]) == {
        "id", "started", "finished", "trigger", "idempotency_key", "integrity",
        "compare_version", "compared_at",
    }  # fmt: skip
    assert rec["run"]["trigger"] == "local" and rec["run"]["integrity"] == "local"
    # the compare stage's own version and time, apart from the install-time version
    assert rec["run"]["compare_version"] == __version__ == rec["pyquivalent_version"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["run"]["compared_at"])
    assert rec["run"]["compared_at"] >= rec["run"]["finished"]
    assert set(rec["machine"]) == {
        "os", "os_version", "platform", "cpu_model", "cores", "memory_bytes", "runner_image",
    }  # fmt: skip
    assert rec["machine"]["cores"] >= 1 and rec["machine"]["memory_bytes"] > 0
    assert set(rec["sides"]) == {"a", "b"} and set(rec["envs"]) == {"a", "b"}
    for side in "ab":
        s = rec["sides"][side]
        assert s["stochastic"] is False and s["seed"] == 12345
        assert s["language"] == "python" and s["language_version"]
        assert s["env_hash"] == rec["envs"][side]
        assert s["install"]["status"] == "ok"
        assert s["environment"] == "current" and s["environment_basename"] is None
        assert s["threads"] >= 1 and "threadpool_info" in s
    size = rec["sizes"][0]
    assert set(size) == SIZE_KEYS
    for side in "ab":
        assert set(size["sides"][side]) == SIZE_SIDE_KEYS
        assert set(size["sides"][side]["self_agreement"]) == {
            "varied", "min_digits", "mismatches", "not_comparable", "variants", "processes",
        }  # fmt: skip
    assert set(size["input_check"]) == {"matched", "a", "b", "differences"}
    assert set(size["extracts"]) == {"a", "b", "worst_rows"}
    for key in ("kind", "id", "params", "seed", "nrows", "fingerprint", "value_fingerprint"):
        assert key in size["data"]
    assert set(size["speed"]["a"]) == {"per_call_ns", "extract_ns"}


def test_summary_of_a_real_record(py_run) -> None:
    _, rec = py_run
    text = format_summary(rec)
    lines = text.splitlines()
    assert rec["sides"]["a"]["language_version"] in lines[1]
    row = next(x for x in lines if x.split()[:1] == ["1,000"])
    assert row.endswith(" 3 of 3") and row.count("±") == 2 and "%" in row
    assert "Most differing values" in lines and "! Not comparable" not in lines
    assert lines[-1] == f"run {rec['run']['id']} (local)"
