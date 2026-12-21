"""The command-line tool: run, validate, compare and data."""

from __future__ import annotations

import functools
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

import pyquivalent.cli as cli
import pyquivalent.sandbox as sandbox
from pyquivalent.config import SpeedSettings
from pyquivalent.envs import InfraError
from pyquivalent.frame import read_frame

VALID = '''
title = "lstsq vs solve"

[a]
language = "python"
environment = "current"
code = """
import numpy as np
import pandas as pd

def run(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    beta = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)[0]
    return pd.DataFrame({"term": ["(Intercept)", "x1", "x2"], "estimate": beta})
"""

[b]
language = "python"
environment = "current"
code = """
import numpy as np
import pandas as pd

def run(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    beta = np.linalg.solve(X.T @ X, X.T @ data["y"].to_numpy())
    return pd.DataFrame({"term": ["(Intercept)", "x1", "x2"], "estimate": beta})
"""

[data]
generator = "cross_section/v1"
sizes = [10000]
seed = 1
'''


@pytest.fixture
def valid(tmp_path: Path) -> Path:
    path = tmp_path / "sub.toml"
    path.write_text(VALID, encoding="utf-8")
    return path


def test_cli_version_is_the_version_in_pyproject(capsys) -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"pyquivalent {version}"


def test_cli_validate_reports_problems(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('title = ""\n[a]\nlanguage = "julia"\ncode = "x"\n', encoding="utf-8")
    assert cli.main(["validate", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "title is missing or empty" in err
    assert "[a].language" in err and "[b] is missing" in err


def test_cli_validate_prints_normalised_json(valid: Path, capsys) -> None:
    assert cli.main(["validate", str(valid)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["a"]["frame"] == "pandas" and out["data"]["sizes"] == [10000]
    assert out["b"]["inferred"] == ["numpy", "pandas"]


def test_cli_runs_the_stages_and_prints_a_summary(
    valid: Path, tmp_path: Path, capsys, monkeypatch, tmp_cache
):
    # Fast rounds: the CLI's own settings stay, only pauses and the stop rule are relaxed.
    fast = functools.partial(SpeedSettings, pause_s=0.0, target_halfwidth=1.0)
    monkeypatch.setattr(cli, "SpeedSettings", fast)
    out = tmp_path / "run out"
    common = ["run", str(valid), "--out", str(out), "--sizes", "1000", "--quick",
              "--integrity", "shared-user"]  # fmt: skip
    assert cli.main([*common, "--stage", "install"]) == 0
    assert (out / "raw" / "envs.json").is_file() and not (out / "raw" / "execute.json").exists()
    assert cli.main([*common, "--stage", "execute"]) == 0
    assert (out / "raw" / "execute.json").is_file() and not (out / "record.json").exists()
    capsys.readouterr()
    assert cli.main([*common, "--stage", "compare"]) == 0
    printed = capsys.readouterr().out
    assert "size 1000" in printed and "digits" in printed and "B/A" in printed
    assert "lstsq vs solve" in printed
    rec = json.loads((out / "record.json").read_text(encoding="utf-8"))
    protocol = rec["sizes"][0]["speed"]["protocol"]
    assert (protocol["warmups"], protocol["min_rounds"], protocol["pairs"]) == (1, 3, 1)
    assert protocol["max_rounds"] == 3  # quick means 3 rounds, however noisy the machine
    assert rec["submission"]["normalized"]["data"]["sizes"] == [1000]
    assert rec["run"]["integrity"] == "shared-user" and rec["run"]["trigger"] == "local"

    # compare re-reads raw/ and prints the same summary
    assert cli.main(["compare", str(out)]) == 0
    again = capsys.readouterr().out
    assert again.split("record:")[0] == printed.split("record:")[0]


def test_cli_run_rejects_sizes_off_the_ladder(valid: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", str(valid), "--sizes", "1234"])
    assert exc.value.code == 2
    assert "1234" in capsys.readouterr().err


def test_cli_run_invalid_submission(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('title = "x"\n', encoding="utf-8")
    assert cli.main(["run", str(bad), "--out", str(tmp_path / "o")]) == 1
    assert "[a] is missing" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_refuses_a_foreign_raw_directory(valid: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "o"
    (out / "raw").mkdir(parents=True)
    (out / "raw" / "notes.txt").write_text("mine", encoding="utf-8")
    assert cli.main(["run", str(valid), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "not written by pyquivalent" in err and "Traceback" not in err
    assert (out / "raw" / "notes.txt").is_file()


def test_cli_compare_needs_an_executed_run(tmp_path: Path, capsys) -> None:
    assert cli.main(["compare", str(tmp_path / "nothing")]) == 2
    assert "Traceback" not in capsys.readouterr().err
    raw = tmp_path / "half" / "raw"
    raw.mkdir(parents=True)
    (raw / "submission.json").write_text(json.dumps(_normalised()), encoding="utf-8")
    (raw / "run.json").write_text("{}", encoding="utf-8")
    assert cli.main(["compare", str(tmp_path / "half")]) == 2
    err = capsys.readouterr().err
    assert "execute" in err and "Traceback" not in err


def _normalised() -> dict:
    import tomllib

    from pyquivalent.submission import parse_submission

    return parse_submission(tomllib.loads(VALID)).to_json()


def test_cli_infra_error_exits_75(valid: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    def down(*args, **kwargs):
        raise InfraError("cannot reach https://pypi.org/simple")

    monkeypatch.setattr(cli, "run_submission", down)
    assert cli.main(["run", str(valid), "--out", str(tmp_path / "o")]) == 75
    err = capsys.readouterr().err
    assert "cannot reach https://pypi.org/simple" in err and "retry" in err
    assert "Traceback" not in err


def test_cli_data_writes_frame(tmp_path: Path, capsys) -> None:
    out = tmp_path / "frame"
    params = ["--param", "outcome.model=logit", "--param", "outcome.intercept=0.25"]
    args = ["data", "cross_section/v1", *params, "--size", "200", "--seed", "3", "--out", str(out)]
    assert cli.main(args) == 0
    frame = read_frame(out)
    assert frame.nrows == 200 and (out / "manifest.R").is_file()
    assert set(np.unique(frame.column("y").values)) <= {0.0, 1.0}
    assert "200 rows" in capsys.readouterr().out


def test_cli_data_needs_a_seed(tmp_path: Path, capsys) -> None:
    args = ["data", "cross_section/v1", "--size", "10", "--out", str(tmp_path / "f")]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2 and "--seed" in capsys.readouterr().err


def test_cli_data_reports_recipe_errors(tmp_path: Path, capsys) -> None:
    args = ["data", "cross_section/v1", "--param", "outcome.model=quadratic", "--size", "10",
            "--seed", "1", "--out", str(tmp_path / "f")]  # fmt: skip
    assert cli.main(args) == 1
    assert "outcome.model" in capsys.readouterr().err


def test_default_out_dir() -> None:
    now = datetime(2026, 12, 16, 10, 15, 30, tzinfo=UTC)
    got = cli.default_out_dir("NIST Longley: R lm vs numpy lstsq!", now)
    assert got == Path("pyq-runs") / "20261216T101530Z-nist-longley-r-lm-vs-numpy-lstsq"
    assert cli.default_out_dir("ü", now) == Path("pyq-runs") / "20261216T101530Z-run"


def test_cli_sandbox_sets_the_integrity(valid: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    seen: dict = {}

    def fake_run(sub, out, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_submission", fake_run)
    monkeypatch.setattr(sandbox, "ROOT", tmp_path)  # as if set up
    (tmp_path / "side").mkdir()
    out = ["--out", str(tmp_path / "o")]
    assert cli.main(["run", str(valid), *out, "--integrity", "isolated-users"]) == 2
    assert "--sandbox systemd" in capsys.readouterr().err
    units = ["--sandbox", "systemd"]
    assert cli.main(["run", str(valid), *out, *units, "--integrity", "shared-user"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["run", str(valid), *out, *units])
    assert seen["integrity"] == "isolated-users" and seen["sandbox"].name == "systemd"
    seen.clear()
    with pytest.raises(SystemExit):
        cli.main(["run", str(valid), *out, "--integrity", "shared-user"])
    assert seen["integrity"] == "shared-user" and seen["sandbox"].name == "none"
    with pytest.raises(SystemExit):  # argparse refuses a sandbox it does not know
        cli.main(["run", str(valid), *out, "--sandbox", "docker"])


def test_cli_side_total_reaches_the_limits(valid: Path, tmp_path: Path, monkeypatch) -> None:
    seen: dict = {}

    def fake_run(sub, out, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_submission", fake_run)
    out = ["--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        cli.main(["run", str(valid), *out, "--side-total", "900"])
    assert seen["limits"].side_total_s == 900.0
    seen.clear()
    with pytest.raises(SystemExit):
        cli.main(["run", str(valid), *out])
    assert seen["limits"].side_total_s is None
    for bad in ("0", "-5", "x"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["run", str(valid), *out, "--side-total", bad])
        assert exc.value.code == 2


def test_cli_compare_reports_a_damaged_raw_directory(tmp_path: Path, capsys, monkeypatch) -> None:
    from pyquivalent.frame import FrameError

    raw = tmp_path / "run" / "raw"
    raw.mkdir(parents=True)
    (raw / "submission.json").write_text(json.dumps(_normalised()), encoding="utf-8")
    for name in ("run.json", "envs.json", "execute.json"):
        (raw / name).write_text("{}", encoding="utf-8")
    for exc in (FrameError("s10000/data: malformed manifest.json"), ValueError("bad JSON"),
                KeyError("limits")):  # fmt: skip

        def broken(*args, exc=exc, **kwargs):
            raise exc

        monkeypatch.setattr(cli, "compare_stage", broken)
        assert cli.main(["compare", str(tmp_path / "run")]) == 2
        err = capsys.readouterr().err
        assert "Traceback" not in err and "cannot compare" in err


def test_summary_shows_threads_per_side() -> None:
    from pyquivalent.summary import format_summary

    side = {"language": "python", "language_version": "3.13.1", "install": {"status": "ok"},
            "resolved": [], "threads": 4}  # fmt: skip
    text = format_summary({"run": {}, "submission": {}, "sizes": [],
                           "sides": {"a": side, "b": {**side, "threads": 1}}})  # fmt: skip
    lines = text.splitlines()
    assert any(x.startswith("A  Python 3.13.1, 4 threads:") for x in lines)
    assert any(x.startswith("B  Python 3.13.1, 1 thread:") for x in lines)


def _extract_line(size: dict) -> str | None:
    from pyquivalent.summary import format_summary

    rec = {"run": {}, "submission": {}, "sides": {}, "sizes": [{"size": 1000, **size}]}
    lines = [x for x in format_summary(rec).splitlines() if x.lstrip().startswith("extract ")]
    return lines[0].split(None, 1)[1] if lines else None


def test_summary_shows_extract_time_against_the_call() -> None:
    # warm samples when there was a speed measurement
    speed = {"a": {"extract_ns": [2_000_000, 3_000_000, 2_500_000], "per_call_ns": [10e6]},
             "b": {"extract_ns": [], "per_call_ns": [1e6]}}  # fmt: skip
    sides = {"a": {"status": "ok", "extract_ns": [9e6]}, "b": {"status": "ok", "extract_ns": []}}
    assert _extract_line({"speed": speed, "sides": sides}) == (
        "A 2.5 ms, 25% of a call; B none (not part of the speed ratio)"
    )
    # else each process's first call, said to be so
    sides = {"a": {"status": "ok", "extract_ns": [523e6], "first_call_ns": [10_000]},
             "b": {"status": "call_error", "extract_ns": []}}  # fmt: skip
    assert _extract_line({"speed": None, "sides": sides}) == (
        "A 523 ms (first call), 52,300x a call; B - (not part of the speed ratio)"
    )
    assert _extract_line({"sides": {"a": {"extract_ns": []}, "b": {"extract_ns": []}}}) is None


@pytest.mark.parametrize("bad", [[10**400], ["x"], [-5], [True], "x", [float("nan")]])
def test_summary_ignores_impossible_extract_times(bad) -> None:
    # a record is untrusted on the site: nothing in it may break the text
    sides = {"a": {"status": "ok", "extract_ns": bad}, "b": {"status": "ok", "extract_ns": []}}
    speed = {"a": {"extract_ns": bad, "per_call_ns": bad}, "b": {}}
    assert _extract_line({"speed": speed, "sides": sides}) is None


@pytest.mark.parametrize(("ns", "text"), [(850, "850 ns"), (12_300, "12.3 us"),
                                          (2.5e9, "2.5 s"), (4_000_000, "4 ms"),
                                          (999.6, "1 us"), (999_600, "1 ms"),
                                          (999_700_000, "1 s"), (1.5e12, "1,500 s")])  # fmt: skip
def test_summary_extract_time_units(ns, text) -> None:
    sides = {"a": {"status": "ok", "extract_ns": [ns]}, "b": {"status": "ok", "extract_ns": []}}
    line = _extract_line({"sides": sides})
    assert line is not None and line.startswith(f"A {text} (first call)")


def test_summary_says_when_the_wanted_r_did_not_run() -> None:
    from pyquivalent.summary import format_summary

    side = {"language": "r", "language_version": "4.4.3", "install": {"status": "ok"},
            "resolved": [], "threads": 1,
            "resolved_r": "4.3", "resolved_r_fallback": True}  # fmt: skip
    ok = {**side, "resolved_r_fallback": False}
    text = format_summary({"run": {}, "submission": {}, "sizes": [],
                           "sides": {"a": side, "b": ok}})  # fmt: skip
    a, b = text.splitlines()[-2:]
    assert a.startswith("A  R 4.4.3 (R 4.3 was wanted, but is not available here), 1 thread:")
    assert b.startswith("B  R 4.4.3, 1 thread:")


@pytest.mark.parametrize(
    ("given", "stages"),
    [
        ([], ("install", "execute", "compare")),  # --stage all, the default
        (["--stage", "install"], ("install",)),
        (["--stage", "execute"], ("execute",)),
        (["--stage", "compare"], ("compare",)),
    ],
)
def test_cli_stage_maps_to_run_submission(
    given, stages, valid: Path, tmp_path: Path, capsys, monkeypatch
) -> None:
    seen: dict = {}
    out = tmp_path / "o"

    def fake_run(sub, out_dir, **kwargs):
        seen.update(kwargs)
        if "compare" in kwargs["stages"]:
            raise SystemExit(0)  # the summary of a record is tested elsewhere
        return Path(out_dir) / "raw"

    monkeypatch.setattr(cli, "run_submission", fake_run)
    if "install" not in stages:
        _raw_for(valid, out)  # what the install stage left
    args = ["run", str(valid), "--out", str(out), "--integrity", "shared-user", *given]
    if "compare" in stages:
        with pytest.raises(SystemExit):
            cli.main(args)
    else:
        assert cli.main(args) == 0
        printed = capsys.readouterr().out
        assert ", ".join(stages) in printed and "raw" in printed
    assert seen["stages"] == stages


def test_cli_stage_rejects_unknown_stage(valid: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", str(valid), "--stage", "publish"])
    assert exc.value.code == 2 and "--stage" in capsys.readouterr().err


def test_cli_stage_execute_needs_install_first(valid: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "o"
    assert cli.main(["run", str(valid), "--out", str(out), "--stage", "execute"]) == 2
    err = capsys.readouterr().err
    assert "install" in err and "Traceback" not in err


def _raw_for(valid: Path, out: Path, sandbox: str = "none") -> None:
    """A raw/ as the install stage leaves it, for the submission in ``valid``."""
    from pyquivalent.submission import load_submission

    raw = out / "raw"
    raw.mkdir(parents=True)
    sub = load_submission(valid)
    (raw / "submission.json").write_text(json.dumps(sub.to_json()), encoding="utf-8")
    run = {"integrity": "shared-user", "sandbox": sandbox}
    (raw / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_cli_stage_refuses_a_raw_directory_of_another_submission(
    valid: Path, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "o"
    _raw_for(valid, out)
    args = ["run", str(valid), "--out", str(out), "--stage", "execute", "--sizes", "1000"]
    assert cli.main([*args, "--integrity", "shared-user"]) == 2  # --sizes changes the hash
    err = capsys.readouterr().err
    assert "different submission" in err and "Traceback" not in err


def test_cli_stage_refuses_a_different_sandbox(valid: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "o"
    _raw_for(valid, out, sandbox="systemd")
    args = ["run", str(valid), "--out", str(out), "--stage", "execute"]
    assert cli.main([*args, "--integrity", "shared-user"]) == 2
    assert "--sandbox" in capsys.readouterr().err


def test_cli_stage_keeps_the_traceback_of_a_real_error(
    valid: Path, tmp_path: Path, monkeypatch
) -> None:
    out = tmp_path / "o"
    _raw_for(valid, out)

    def broken(*args, **kwargs):
        raise ValueError("a bug inside the execute stage")

    monkeypatch.setattr(cli, "run_submission", broken)
    args = ["run", str(valid), "--out", str(out), "--stage", "execute"]
    with pytest.raises(ValueError, match="a bug inside"):
        cli.main([*args, "--integrity", "shared-user"])
    with pytest.raises(ValueError, match="a bug inside"):
        cli.main(["run", str(valid), "--out", str(out), "--stage", "compare"])


@pytest.mark.parametrize(("d", "text"), [(-0.03, "0.0"), (-0.2, "-0.2"), (14.56, "14.6"),
                                         (None, "n/a")])  # fmt: skip
def test_summary_digits_never_read_negative_zero(d, text) -> None:
    # A difference just above the scale gives digits a hair below 0 (seen on NIST Filip):
    # "-0.0" reads as a sign error. Real negative digits (down to -log10 2) keep their sign.
    from pyquivalent.summary import _digits

    assert _digits(d) == text


def _summary_lines(size: dict) -> list[str]:
    from pyquivalent.summary import format_summary

    rec = {"run": {}, "submission": {}, "sides": {}, "sizes": [{"size": 1000, **size}]}
    return format_summary(rec).splitlines()


def _col(name: str, worst: float | None, kind: str = "numeric", derived: bool = False) -> dict:
    return {"column": name, "kind": kind, "derived": derived, "worst": worst}


def _tables(**tables: list[dict]) -> list[dict]:
    return [{"table": k, "columns": v, "se_scale_max_z": None} for k, v in tables.items()]


def test_summary_shows_each_headline_column() -> None:
    # A difference on purpose (HC1 against HC3): the headline is the SEs' 2.3 digits; the
    # estimates' 14.6 is what makes the result readable.
    head = {"digits": 2.3, "column": "std_error", "table": "result", "key": ["x1"],
            "basis": "primary", "cells": 6, "with_digits": 6}  # fmt: skip
    cols = [_col("term", None, kind="exact"), _col("estimate", 14.6), _col("std_error", 2.3),
            _col("p_value", 3.0, derived=True)]  # fmt: skip
    lines = _summary_lines({"agreement": {"headline": head, "tables": _tables(result=cols)}})
    assert "  min by column   estimate 14.6, std_error 2.3" in lines
    # several tables: each column is named with its table
    two = _tables(coef=[_col("estimate", 14.6)], vcov=[_col("std_error", 2.3)])
    lines = _summary_lines({"agreement": {"headline": head, "tables": two}})
    assert "  min by column   coef.estimate 14.6, vcov.std_error 2.3" in lines
    # basis "all" (no estimate or std_error): every numeric column, derived ones excepted
    vals = _tables(result=[_col("x", 15.0), _col("y", 3.0), _col("n", None)])
    head_all = {**head, "basis": "all", "column": "y", "digits": 3.0}
    lines = _summary_lines({"agreement": {"headline": head_all, "tables": vals}})
    assert "  min by column   x 15.0, y 3.0, n n/a" in lines
    # a single column: the headline already says it
    one = _tables(result=[_col("value", 3.0)])
    lines = _summary_lines({"agreement": {"headline": head_all, "tables": one}})
    assert not any("by column" in x for x in lines)


def _aligned(name: str, keys: list[str], by_position: bool = False) -> dict:
    return {"name": name, "keys": keys, "aligned_by_position": by_position}


def test_summary_says_where_the_fewest_digits_are() -> None:
    head = {"digits": 14.2, "column": "estimate", "table": "result", "key": ["x2"],
            "basis": "primary", "cells": 6, "with_digits": 6}  # fmt: skip
    agreement = {"headline": head, "tables": _tables(result=[_col("estimate", 14.2)])}

    def line(alignment: dict | None, ag: dict = agreement) -> str:
        size = {"agreement": ag, "alignment": alignment}
        return next(x for x in _summary_lines(size) if x.startswith("  agreement "))

    keyed = {"tables": [_aligned("result", ["term"])]}
    assert line(keyed) == "  agreement       min 14.2 digits (estimate, term = x2)"
    # two key columns, as for a matrix
    cell = {**agreement, "headline": {**head, "column": "value", "key": ["x1", "x2"]}}
    two_keys = {"tables": [_aligned("result", ["row", "col"])]}
    assert line(two_keys, cell) == "  agreement       min 14.2 digits (value, row = x1, col = x2)"
    # rows paired by position: the key is the row's position, counted from 0
    at = {**agreement, "headline": {**head, "key": [0]}}
    by_position = {"tables": [_aligned("result", [], by_position=True)]}
    assert line(by_position, at) == "  agreement       min 14.2 digits (estimate, position 0)"
    # no key names to show (a record without the alignment): the key's values alone
    assert line(None) == "  agreement       min 14.2 digits (estimate, row x2)"
    # several tables: the headline's table is named
    tables = _tables(coef=[_col("estimate", 14.2)], vcov=[_col("value", 15.0)])
    two = {"headline": {**head, "table": "coef"}, "tables": tables}
    keyed_two = {"tables": [_aligned("coef", ["term"]), _aligned("vcov", ["row", "col"])]}
    assert line(keyed_two, two) == (
        "  agreement       min 14.2 digits (estimate in table coef, term = x2)"
    )


def test_summary_gives_the_largest_estimate_difference_in_standard_errors() -> None:
    tables = _tables(coef=[_col("estimate", 14.2)], other=[_col("estimate", 15.0)])
    tables[0]["se_scale_max_z"], tables[1]["se_scale_max_z"] = 3e-13, 1.54e-12
    lines = _summary_lines({"agreement": {"headline": None, "tables": tables}})
    assert "  estimates       max |A - B| / max(SE_A, SE_B) = 1.54e-12" in lines
    # without estimates and standard errors on both sides there is nothing to show
    lines = _summary_lines({"agreement": {"headline": None, "tables": _tables(result=[])}})
    assert not any(x.startswith("  estimates ") for x in lines)


def test_summary_shows_the_sides_warnings() -> None:
    many = [f"w{i}" for i in range(4)]
    sides = {"a": {"status": "ok", "warnings": []},
             "b": {"status": "ok", "warnings": many, "warnings_capped": True}}  # fmt: skip
    lines = _summary_lines({"sides": sides, "outcomes": ["warned"]})
    assert "  warnings        B w0 (+3 more, and others not kept)" in lines
    assert "  outcomes        warned (B)" in lines
    # both sides, each on its own line; long texts are cut
    glm = "glm.fit: algorithm did not converge"
    sides = {"a": {"status": "ok", "warnings": ["x" * 300]},
             "b": {"status": "ok", "warnings": [glm]}}  # fmt: skip
    lines = _summary_lines({"sides": sides, "outcomes": ["warned"]})
    i = lines.index("  outcomes        warned (A, B)")
    (a,) = [x for x in lines if x.startswith("  warnings        A ")]
    assert a.endswith("...") and len(a) <= 140
    assert lines[lines.index(a) + 1] == " " * 18 + "B " + glm
    assert i > lines.index(a)
    # no warnings, no line
    quiet = {"a": {"status": "ok", "warnings": []}, "b": {"status": "ok"}}
    assert not any("warnings" in x for x in _summary_lines({"sides": quiet}))
