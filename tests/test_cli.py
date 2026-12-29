"""The command-line tool: run, validate, compare and data."""

from __future__ import annotations

import functools
import io
import json
import sys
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
    assert "values compared" in printed and "median time per call" in printed
    assert "lstsq vs solve" in printed
    rec = json.loads((out / "record.json").read_text(encoding="utf-8"))
    speed = rec["sizes"][0]["speed"]
    protocol = speed["protocol"]
    assert (protocol["warmups"], protocol["min_rounds"], speed["pairs"]) == (1, 3, 1)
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


def test_cli_prints_the_bars_where_the_console_has_no_blocks(monkeypatch) -> None:
    # output piped on Windows is cp1252: it has ± but no blocks
    def shown(encoding: str) -> str:
        raw = io.BytesIO()
        monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding, newline=""))
        cli._print("██░ 1 ± 2 Ω")
        sys.stdout.flush()
        return raw.getvalue().decode(encoding)

    assert shown("utf-8") == "██░ 1 ± 2 Ω\n"
    assert shown("cp1252") == "##. 1 ± 2 ?\n"
    assert shown("ascii") == "##. 1 +/- 2 ?\n"


def test_cli_an_output_path_that_cannot_be_a_directory_is_a_usage_error(
    valid: Path, tmp_path: Path, capsys
) -> None:
    taken = tmp_path / "file"
    taken.write_text("mine", encoding="utf-8")
    generated = ["data", "cross_section/v1", "--size", "1000", "--seed", "1"]
    for args in (["run", str(valid)], generated):
        assert cli.main([*args, "--out", str(taken)]) == 2
        err = capsys.readouterr().err
        assert "cannot use" in err and "Traceback" not in err
    assert taken.read_text(encoding="utf-8") == "mine"
