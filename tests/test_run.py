"""Run orchestration: the install, execute and compare stages, end to end."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from runs import (
    FAST,
    LIMITS,
    LSTSQ,
    LSTSQ_SLOW_EXTRACT,
    LSTSQ_WARNS,
    SERIES_LSTSQ,
    SOLVE,
    load_record,
    py_side,
    submission,
)

import pyquivalent.execute as execute_mod
import pyquivalent.run as run_mod
from pyquivalent.comparison import _certified
from pyquivalent.config import Limits, cache_dir
from pyquivalent.data import DataTooLarge
from pyquivalent.envs import InfraError, InstallError
from pyquivalent.execute import _classify, _data_error, rng_seed
from pyquivalent.frame import Frame
from pyquivalent.generators import RecipeError
from pyquivalent.raw import Scrubber, tail_of
from pyquivalent.run import run_submission
from pyquivalent.summary import format_summary
from pyquivalent.worker import WorkerCrashed, WorkerError, WorkerTimeout


@pytest.fixture(autouse=True)
def _cache(tmp_cache):
    return tmp_cache


def test_python_vs_python_end_to_end(py_run) -> None:
    out, rec = py_run
    assert len(rec["sizes"]) == 1
    s = rec["sizes"][0]
    assert s["size"] == 1000 and s["data"]["nrows"] == 1000
    assert s["input_check"]["matched"] is True
    assert s["input_check"]["differences"] == []
    head = s["agreement"]["headline"]
    assert head["column"] == "estimate" and head["digits"] >= 10
    assert s["speed"] is not None and s["speed"]["ratio"] > 0
    assert s["speed"]["pairs"] == 2 and s["speed"]["protocol"]["ci_basis"] == "pairs"
    # batch copies are bounded by the data's size (3 float64 columns of 1000 rows)
    cap = (512 * 2**20) // (3 * 8 * 1000)
    assert s["speed"]["protocol"]["batch_k_cap"] == {"a": cap, "b": cap}
    assert s["speed"]["protocol"]["batch_k_capped"] == {"a": False, "b": False}
    assert s["outcomes"] == []
    for side in "ab":
        x = s["sides"][side]
        assert x["status"] == "ok" and x["error"] is None
        assert len(x["startup_ns"]) == 2 and len(x["first_call_ns"]) == 2
        assert x["modified_input"] is False
        assert x["self_agreement"] == {
            "varied": False, "min_digits": 16.0, "variants": 0, "processes": 2,
            "not_comparable": 0,
        }  # fmt: skip
        assert s["extracts"][side]["result"]["columns"] == ["term", "estimate"]
        env = rec["envs"][side]
        assert (out / "envs" / f"{env.split(':', 1)[1]}.json").is_file()
    assert s["alignment"]["tables"][0]["keys"] == ["term"]
    # the numba cache lives under raw/ during execution only
    assert not (out / "raw" / "numba-cache").exists()
    # no absolute path of the output directory leaks into the record
    text = (out / "record.json").read_text(encoding="utf-8")
    assert str(out) not in text and out.as_posix() not in text
    assert str(out).replace("\\", "\\\\") not in text


def test_process_outputs_live_under_out(py_run) -> None:
    out, _ = py_run
    entry = json.loads((out / "raw" / "s1000" / "execute.json").read_text(encoding="utf-8"))
    proc = entry["sides"]["a"]["processes"][0]
    assert proc["first"] == "raw/s1000/a/p0/out/first"
    assert proc["echo"] == "raw/s1000/a/p0/out/echo"
    assert (out / "raw" / "logs" / "s1000-a-p0.log").is_file()
    assert (out / "raw" / "s1000" / "a" / "p0" / "job" / "job.json").is_file()
    assert not (out / "raw" / "s1000" / "a" / "p0" / "work").exists()


PLANT = "import os\nos.path.lexists('planted') or os.symlink(os.devnull, 'planted')\n"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks: POSIX")
def test_links_planted_in_out_are_removed_before_the_record(tmp_path: Path) -> None:
    sub = submission(py_side(PLANT + LSTSQ), py_side(LSTSQ))
    out = tmp_path / "out"
    rec = load_record(run_submission(sub, out, limits=LIMITS, speed=FAST))
    assert not [p for p in (out / "raw").rglob("*") if p.is_symlink()]
    a = rec["sizes"][0]["sides"]["a"]
    assert "pyquivalent removed 1 links or special files from the output" in a["warnings"]
    assert rec["sizes"][0]["sides"]["b"]["warnings"] == []


def test_extract_and_warnings_reach_the_record_and_summary(tmp_path: Path) -> None:
    sub = submission(py_side(LSTSQ_WARNS), py_side(LSTSQ_SLOW_EXTRACT))
    rec = load_record(run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST))
    s = rec["sizes"][0]
    a, b = s["sides"]["a"], s["sides"]["b"]
    assert s["agreement"]["headline"]["digits"] >= 10
    # extract: timed apart, on each process's first call and on each warm sample
    assert b["status"] == "ok" and len(b["extract_ns"]) == len(b["first_call_ns"]) >= 1
    assert all(isinstance(t, int) and t >= 0 for t in b["extract_ns"])
    assert a["extract_ns"] == []  # no extract(): nothing to report
    assert all(t >= 0.05e9 for t in s["speed"]["b"]["extract_ns"])
    assert "extract_outweighs_call" in s["outcomes"]
    assert b["extract_outweighs_call"] is True and a["extract_outweighs_call"] is False
    # warnings: every call warns, listed once, scrubbed like error messages (<out>)
    assert "warned" in s["outcomes"]
    (text,) = a["warnings"]
    assert text.startswith("UserWarning: fit from <out>") and str(tmp_path) not in text
    assert a["warnings_capped"] is False and b["warnings"] == []
    summary = format_summary(rec)
    assert any(line.lstrip().startswith("extract") for line in summary.splitlines())
    assert "extract_outweighs_call (B)" in summary and "x a call" in summary
    assert "warned (A)" in summary and "A UserWarning: fit from <out>" in summary


def test_a_failing_side_leaves_the_other_to_run_alone(tmp_path: Path, monkeypatch) -> None:
    # Seed 0 starts B first, so B fails before A's first call: A must run again alone.
    monkeypatch.setattr(execute_mod, "rng_seed", lambda run_id, size: 0)
    sub = submission(py_side(LSTSQ), py_side(SOLVE.format(limit=500)), sizes=(1000,))
    rec = load_record(run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST))
    (large,) = rec["sizes"]

    a, b = large["sides"]["a"], large["sides"]["b"]
    assert a["status"] == "ok" and b["status"] == "call_error"
    assert b["error"]["phase"] == "call" and b["error"]["kind"] == "exception"
    assert "too many rows" in b["error"]["message"]
    assert "ValueError" in b["error"]["traceback"] and len(b["error"]["traceback"]) <= 4096
    assert isinstance(b["log_tail"], str)
    assert "side_b_errored" in large["outcomes"]
    assert large["speed"] is None and large["alignment"] is None and large["agreement"] is None
    # A's first call ran even though B failed first (B starts first with rng seed 0)
    assert len(a["first_call_ns"]) == 1
    assert len(large["extracts"]["a"]["result"]["rows"]) == 3
    assert large["extracts"]["b"] is None
    assert large["input_check"]["matched"] is True
    assert "call error" in format_summary(rec)


def test_timeout_marks_larger_sizes_not_run(tmp_path: Path) -> None:
    slow = LSTSQ.replace(
        "def run(data):\n", "def run(data):\n    import time\n    if len(data) > 500:\n"
        "        time.sleep(120)\n",
    )  # fmt: skip
    sub = submission(py_side(slow), py_side(LSTSQ), sizes=(1000, 10000))
    # B must start and finish within the budget. Where security software checks every new
    # process, starting Python can take 5-8 s, which a 10 s budget does not leave room for.
    limits = Limits(side_budget_s=30)
    rec = load_record(run_submission(sub, tmp_path / "out", limits=limits, speed=FAST))
    first, second = rec["sizes"]
    assert first["sides"]["a"]["status"] == "timeout"
    assert first["sides"]["a"]["error"]["kind"] == "timeout"
    assert "timed_out" in first["outcomes"]
    assert first["sides"]["b"]["status"] == "ok"
    assert first["extracts"]["b"]["result"]["nrows"] == 3
    assert second["sides"]["a"]["status"] == "not_run"
    assert second["sides"]["a"]["not_run_reason"] == "timed_out_at_smaller_size"
    assert second["sides"]["b"]["not_run_reason"] is None
    assert second["outcomes"] == ["not_run"]
    assert second["sides"]["a"]["startup_ns"] == []
    assert second["sides"]["b"]["status"] == "ok"  # the other side still runs alone
    assert second["extracts"]["b"]["result"]["nrows"] == 3
    assert second["speed"] is None


def test_side_total_stops_later_sizes(tmp_path: Path) -> None:
    slow_load = "import time\ntime.sleep(1)\n" + LSTSQ  # each process lives at least 1 s
    sub = submission(py_side(slow_load), py_side(slow_load), sizes=(1000, 10000))
    limits = Limits(side_budget_s=60, side_total_s=0.5)  # the first size uses it up
    rec = load_record(run_submission(sub, tmp_path / "out", limits=limits, speed=FAST))
    first, second = rec["sizes"]
    assert first["sides"]["a"]["status"] == first["sides"]["b"]["status"] == "ok"
    for s in "ab":
        assert second["sides"][s]["status"] == "not_run"
        assert second["sides"][s]["not_run_reason"] == "side_time_used"
    assert "its time limit was used up" in format_summary(rec)


def test_stage_split(tmp_path: Path) -> None:
    sub = submission(py_side(LSTSQ), py_side(SOLVE.format(limit=10**9)))
    split = tmp_path / "split"
    raw = run_submission(sub, split, limits=LIMITS, speed=FAST, stages=("install", "execute"))
    assert raw == split / "raw"
    assert (raw / "envs.json").is_file() and (raw / "s1000" / "execute.json").is_file()
    assert (raw / "submission.json").is_file()
    assert not (split / "record.json").exists()
    rec_split = load_record(run_submission(sub, split, stages=("compare",)))

    # raw/ is self-contained: compared elsewhere, it gives the same record (apart from
    # the time of the comparison)
    moved = tmp_path / "elsewhere" / "copy"
    shutil.copytree(raw, moved / "raw")
    raw.rename(split / "raw-away")  # the copy must not lean on the original
    rec_moved = load_record(run_submission(sub, moved, stages=("compare",)))
    assert rec_moved["run"].pop("compared_at") >= rec_split["run"].pop("compared_at")
    assert rec_moved == rec_split
    (split / "raw-away").rename(raw)
    # the stage files hold paths relative to the output directory (job files for the
    # harness, under work/, are not stage files)
    for path in [*raw.glob("*.json"), *raw.glob("s*/execute.json")]:
        text = path.read_text(encoding="utf-8")
        assert str(split) not in text and split.as_posix() not in text, path


def test_install_failure_on_one_side_still_runs_the_other(tmp_path: Path, monkeypatch) -> None:
    real = run_mod.build_environment
    home = Path.home()

    def fake_install(side, **kw):
        if "fakepkg" in side.packages:
            log = f"pak: package 'fakepkg' not found\ncache at {cache_dir()} for {home}\n"
            raise InstallError(f"could not install fakepkg (log in {home / 'x.log'})", log)
        return real(side, **kw)

    monkeypatch.setattr(run_mod, "build_environment", fake_install)
    # B asks for another environment than A (a package), so it is built, and fails
    sub = submission(py_side(LSTSQ), py_side(LSTSQ, packages=["fakepkg"]))
    out = tmp_path / "out"
    rec = load_record(run_submission(sub, out, limits=LIMITS, speed=FAST))
    install = rec["sides"]["b"]["install"]
    assert install["status"] == "install_failed" and "fakepkg" in install["error"]
    assert rec["envs"]["b"] is None and rec["envs"]["a"].startswith("sha256:")
    for size in rec["sizes"]:
        assert size["sides"]["b"]["status"] == "install_failed"
        a = size["sides"]["a"]
        assert a["status"] == "ok" and len(a["first_call_ns"]) == 1  # the healthy side ran
        assert size["extracts"]["a"]["result"]["nrows"] == 3
        assert size["input_check"]["matched"] is None  # only one echo
        assert size["outcomes"] == ["could_not_install"]
        assert size["alignment"] is None and size["speed"] is None
    assert "could not install" in format_summary(rec)
    # local paths (home, cache) are scrubbed from install errors and log tails
    text = (out / "record.json").read_text(encoding="utf-8")
    for form in (str(home), home.as_posix(), str(home).replace("\\", "\\\\")):
        assert form not in text
    assert "<cache>" in install["log_tail"] and "~" in install["error"]


def test_sides_asking_for_one_environment_share_its_build(tmp_path: Path, monkeypatch) -> None:
    built = []
    real = run_mod.build_environment
    monkeypatch.setattr(
        run_mod, "build_environment", lambda side, **kw: built.append(side) or real(side, **kw)
    )
    sub = submission(py_side(LSTSQ), py_side(SOLVE.format(limit=10**9)))  # same imports
    raw = run_submission(sub, tmp_path / "out", stages=("install",))
    assert len(built) == 1
    envs = json.loads((raw / "envs.json").read_text(encoding="utf-8"))
    assert envs["a"]["manifest"] == envs["b"]["manifest"] and envs["b"]["status"] == "ok"
    assert "same environment as side a" in (raw / "install-b.log").read_text(encoding="utf-8")


def test_install_passes_the_sandbox_and_run_to_the_builds(tmp_path: Path, monkeypatch) -> None:
    seen = []
    real = run_mod.build_environment

    def spy(side, **kw):
        seen.append((kw["side_name"], kw["sandbox"].name, kw["run_id"]))
        return real(side, **kw)

    monkeypatch.setattr(run_mod, "build_environment", spy)
    sub = submission(py_side(LSTSQ), py_side(SOLVE.format(limit=10**9)))  # one shared build
    raw = run_submission(sub, tmp_path / "out", stages=("install",))
    run_id = json.loads((raw / "run.json").read_text(encoding="utf-8"))["id"]
    assert seen == [("a", "none", run_id)]


def test_missing_tool_is_an_infra_error(tmp_path: Path, monkeypatch) -> None:
    def no_uv(*args, **kwargs):
        raise FileNotFoundError("uv not found on PATH; install it")

    monkeypatch.setattr(run_mod, "build_environment", no_uv)
    sub = submission(py_side(LSTSQ), py_side(LSTSQ))
    with pytest.raises(InfraError, match="uv not found"):
        run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST)


def test_data_error_kinds(tmp_path: Path) -> None:
    assert _data_error(DataTooLarge("2000000 rows exceeds max_rows=1000000"))["kind"] == (
        "input_too_large"
    )
    for exc in (FileNotFoundError("no.csv"), OSError("urlopen error [Errno 11001]")):
        assert _data_error(exc)["kind"] == "could_not_fetch_source"
    for exc in (
        ValueError("CSV line 3 has 1 cells, expected 2"),
        RecipeError("outcome.model must be one of ..."),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    ):
        assert _data_error(exc)["kind"] == "data_invalid", exc
    err = _data_error(ValueError("CSV line 3 has 1 cells, expected 2"))
    assert err["message"] == "ValueError: CSV line 3 has 1 cells, expected 2"

    # end to end: a malformed CSV runs neither side, and says why
    bad = tmp_path / "bad.csv"
    bad.write_text("x,y\n1,2\n3\n", encoding="utf-8")
    sub = submission(py_side(LSTSQ), py_side(LSTSQ), data={"csv": str(bad)})
    rec = load_record(run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST))
    (size,) = rec["sizes"]
    assert size["data_error"]["kind"] == "data_invalid"
    assert "line 3" in size["data_error"]["message"]
    assert size["outcomes"] == ["not_run", "data_invalid"]
    for side in "ab":
        assert size["sides"][side]["status"] == "not_run"
        assert size["sides"][side]["not_run_reason"] == "data_error"
    assert "data_invalid" in format_summary(rec)


def test_rng_seed_varies_with_run_and_size() -> None:
    seeds = {rng_seed(run, size) for run in ("r1", "r2") for size in (1000, 10000)}
    assert len(seeds) == 4 and all(0 <= x < 2**53 for x in seeds)  # exact in any JSON
    assert rng_seed("r1", 1000) == rng_seed("r1", 1000)


def test_scrubber(tmp_path: Path) -> None:
    out = tmp_path / "run out"
    scrub = Scrubber.for_run(out)
    text = f"{out}\\x.py | {out.as_posix()}/y | {str(out).replace(chr(92), chr(92) * 2)}"
    assert str(tmp_path) not in scrub(text) and scrub(text).count("<out>") == 3
    assert scrub(f"{Path.home() / 'a'}") == str(Path("~") / "a")
    assert scrub(f"{cache_dir() / 'envs'}").startswith("<cache>")
    assert scrub(None) is None
    if sys.platform == "win32":  # Windows paths compare without case
        assert scrub(str(out).upper()) == "<out>"


def test_scrubber_matches_whole_path_components() -> None:
    al = (Path(Path.cwd().anchor) / "home" / "al").as_posix()  # /home/al, C:/home/al
    scrub = Scrubber([(al, "~")])
    assert scrub(f"{al}ice/x.py") == f"{al}ice/x.py"  # another user, untouched
    assert scrub(f"{al}.backup/x") == f"{al}.backup/x"
    assert scrub(f"/x{al}/y") == f"/x{al}/y"  # not the same path
    assert scrub(f"{al}/x.py") == "~/x.py"
    assert scrub(f"in {al}.") == "in ~."  # a sentence's full stop is not a name
    assert scrub(f"'{al}' ({al})") == "'~' (~)"
    assert scrub(al) == "~"


def test_scrubber_registers_raw_and_resolved_spellings(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    raw = tmp_path / "a" / ".." / "b"
    scrub = Scrubber([(raw, "<out>")])
    assert scrub(f"{raw}{os.sep}x") == f"<out>{os.sep}x"
    assert scrub(f"{raw.resolve()}{os.sep}x") == f"<out>{os.sep}x"
    assert scrub(raw.as_posix() + "/x") == "<out>/x"


def test_scrub_before_truncating(tmp_path: Path) -> None:
    """A home path cut at the 4096-character boundary must not leave part of the name."""
    home = Path.home()
    name = home.name
    assert len(name) >= 3
    # the cut keeps the last 4092 characters: let it fall 3 characters before the end of
    # the home path, so truncating first would keep the end of the user name
    after = "\\x.py\n" + "#" * (4092 - 3 - len("\\x.py\n"))
    text = "#" * 5000 + str(home) + after
    assert text[-4092:].startswith(name[-3:])  # the trap is set
    scrub = Scrubber.for_run(tmp_path / "out")
    for got in (
        scrub.tail(text),
        _classify(WorkerError("call", "exception", text, text), "call", scrub)[1]["message"],
        _classify(WorkerError("call", "exception", text, text), "call", scrub)[1]["traceback"],
        _classify(WorkerCrashed(text, ""), "call", scrub)[1]["message"],
    ):
        assert got is not None and len(got) <= 4096
        assert name[-3:] not in got and "~" in got
    log = tmp_path / "worker.log"
    log.write_text(text, encoding="utf-8")
    got = tail_of(log, scrub)
    assert got is not None and name[-3:] not in got


def test_crash_output_cut_upstream_leaks_no_user_name(tmp_path: Path) -> None:
    """The worker keeps the end of stderr; a home path across that cut must not leave a
    fragment of the user name in the record (the scrubber cannot see a fragment). The cut
    keeps the user name and the four characters before it, so the record's own 4 KB cut
    (which drops a few more characters) cannot hide a leak by chance."""
    crash = """
import os
home = os.path.expanduser("~")
k = len(os.path.basename(home)) + 5
after = home[-k:] + "\\\\x\\n" + "#" * (4096 - k - 4) + "\\n"
os.write(2, ("start\\n" + "#" * 5000 + home[:-k] + after).encode("utf-8"))
os._exit(3)
"""
    sub = submission(py_side(LSTSQ), py_side(crash))
    rec = load_record(run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST))
    b = rec["sizes"][0]["sides"]["b"]
    assert b["status"] == "crashed" and "####" in b["error"]["message"]
    name = Path.home().name
    for text in (b["error"]["message"], b["log_tail"]):
        assert name[-3:] not in text
    assert rec["sizes"][0]["sides"]["a"]["status"] == "ok"


def test_integrity_must_be_a_known_level(tmp_path: Path) -> None:
    sub = submission(py_side(LSTSQ), py_side(LSTSQ))
    with pytest.raises(ValueError, match="integrity"):
        run_submission(sub, tmp_path / "out", integrity="trusted")
    assert not (tmp_path / "out").exists()


def test_certified_paths() -> None:
    cert = Frame.from_dict(
        "certified",
        {"term": ["intercept", "x1"], "value": np.array([1.0, 2.0]),
         "std_error": np.array([0.1, 0.2])},
    )  # fmt: skip
    # a named vector or Series: value against value
    series = {
        "result": Frame.from_dict(
            "result", {"index": ["(Intercept)", "x1"], "value": np.array([1.0, 2.0 + 2e-9])}
        )
    }
    got = _certified(series, cert, None, {})
    assert got["headline"]["column"] == "value" and 8.5 < got["headline"]["digits"] < 9.5
    assert "primary_column_missing" in got["outcomes"]
    # the side's own column map applies too: its "coef" is the estimate, compared with
    # the certified value, and its "se" with the certified std_error
    table = {
        "result": Frame.from_dict(
            "result",
            {
                "term": ["(Intercept)", "x1"],
                "coef": np.array([1.0, 2.0 + 2e-9]),
                "se": np.array([0.1, 0.2]),
            },
        )
    }
    got = _certified(table, cert, None, {"coef": "estimate"})
    cols = {c["column"]: c for c in got["tables"][0]["columns"]}
    assert set(cols) == {"estimate", "std_error"}
    assert got["headline"]["column"] == "estimate"
    assert cols["std_error"]["worst"] == 16.0 and got["outcomes"] == []
    assert _certified(None, cert, None, {}) is None


def test_certified_comparison_on_nist_longley(tmp_path: Path) -> None:
    frame_side = SERIES_LSTSQ.replace(
        'return pd.Series(beta, index=["(Intercept)"] + names)',
        'return pd.DataFrame({"term": ["(Intercept)"] + names, "b_est": beta})',
    )
    assert "b_est" in frame_side
    sub = submission(
        py_side(SERIES_LSTSQ),
        py_side(frame_side),
        data={"dataset": "nist/longley"},
        compare={"column_map": {"a": {"value": "estimate"}, "b": {"b_est": "estimate"}}},
    )
    rec = load_record(run_submission(sub, tmp_path / "out", limits=LIMITS, speed=FAST))
    assert len(rec["sizes"]) == 1  # datasets ignore size: run once
    s = rec["sizes"][0]
    assert s["size"] == 16 and s["data"]["id"] == "nist/longley"
    assert s["agreement"]["headline"]["column"] == "estimate"
    assert s["agreement"]["headline"]["digits"] >= 12  # the same numbers on both sides
    for side in "ab":
        cert = s["certified"][side]
        # each side's own map makes its column the estimate: the certified value is
        # renamed to match, so the estimate path is used on both sides
        assert cert["headline"]["column"] == "estimate"
        assert cert["headline"]["digits"] >= 6  # lstsq on an ill-conditioned problem
        cols = {c["column"]: c for c in cert["tables"][0]["columns"]}
        assert set(cols) == {"estimate"}
        assert cols["estimate"]["n"] == 7  # (Intercept) aligned with "intercept"
    assert "certified" in format_summary(rec)


def test_numba_cache_stochastic_side_and_variants(tmp_path: Path) -> None:
    seeded = """
import os
import numpy as np
import pandas as pd

def run(data):
    return pd.DataFrame({"term": ["draw"], "estimate": [np.random.normal()],
                         "cache": [os.environ.get("NUMBA_CACHE_DIR", "")]})
"""
    drifting = """
import os
import pandas as pd

calls = 0

def run(data):
    global calls
    calls += 1
    return pd.DataFrame({"term": ["draw"], "beta": [0.5 + calls * 1e-9],
                         "cache": [os.environ.get("NUMBA_CACHE_DIR", "")]})
"""
    # B's column needs B's column map, also when B is compared with itself
    sub = submission(
        py_side(seeded, stochastic=True, seed=7),
        py_side(drifting),
        compare={"column_map": {"b": {"beta": "estimate"}}},
    )
    out = tmp_path / "out"
    rec = load_record(run_submission(sub, out, limits=LIMITS, speed=FAST))
    assert rec["sides"]["a"]["stochastic"] is True and rec["sides"]["a"]["seed"] == 7
    assert rec["sides"]["b"]["stochastic"] is False
    s = rec["sizes"][0]
    assert "stochastic_monte_carlo" in s["outcomes"]
    # a seeded stochastic side repeats itself; B's output drifts from call to call
    assert s["sides"]["a"]["self_agreement"] == {
        "varied": False, "min_digits": None, "variants": 0, "processes": 1,
        "not_comparable": 0,
    }  # fmt: skip
    sb = s["sides"]["b"]["self_agreement"]
    assert sb["varied"] is True and sb["variants"] == 3 and sb["processes"] == 1
    assert sb["not_comparable"] == 0
    # a variant is the last result of a batch of k calls, so the drift is k x 1e-9
    assert 3.0 < sb["min_digits"] < 9.0
    # A against B goes through the same map (the differing "cache" text column is a key
    # there, so no row matches: align's rule, not this test's subject)
    mapped = [m for m in s["alignment"]["mappings"] if m["side"] == "b" and m["from"] == "beta"]
    assert mapped and mapped[0]["to"] == "estimate"
    for side in "ab":
        row = s["extracts"][side]["result"]["rows"][0]
        assert Path(row[2]) == (out / "raw" / "numba-cache" / side).resolve()
    assert not (out / "raw" / "numba-cache").exists()
    variants = sorted(
        p.name for p in (out / "raw" / "s1000" / "b" / "p0" / "out").glob("variant_*")
    )
    assert variants == ["variant_1", "variant_2", "variant_3"]


def test_classify_worker_failures() -> None:
    long_tb = "Traceback\n" + "x" * 10_000
    status, err = _classify(WorkerError("load", "exception", "bad code", long_tb), "load")
    assert status == "load_error" and err["phase"] == "load"
    assert len(err["traceback"]) <= 4096 and err["traceback"].endswith("x")
    status, err = _classify(WorkerError("call", "unsupported", "a function"), "call")
    assert status == "unsupported" and err["kind"] == "unsupported"
    assert _classify(WorkerError("call", "exception", "boom"), "call")[0] == "call_error"
    assert _classify(WorkerError("protocol", None, "bad n"), "call")[0] == "call_error"
    status, err = _classify(WorkerTimeout("call timed out after 3 s"), "call")
    assert (status, err["kind"], err["phase"]) == ("timeout", "timeout", "call")
    status, err = _classify(WorkerCrashed("worker exited (code 3)", "tail"), "load")
    assert (status, err["kind"], err["phase"]) == ("crashed", "crashed", "load")
    # a worker that cannot even be created, e.g. a seed R cannot take
    bad_seed = ValueError("seed must be an integer in [0, 2147483647]")
    status, err = _classify(bad_seed, "load")
    assert (status, err["kind"]) == ("load_error", "ValueError")


# ---------------------------------------------------------------- integrity


def test_integrity_follows_the_sandbox() -> None:
    from pyquivalent.run import derive_integrity
    from pyquivalent.sandbox import Sandbox, SystemdSandbox

    plain, units = Sandbox(), SystemdSandbox()
    assert derive_integrity(None, plain) == "local"
    assert derive_integrity("shared-user", plain) == "shared-user"
    assert derive_integrity("local", plain) == "local"
    assert derive_integrity(None, units) == "isolated-users"
    assert derive_integrity("isolated-users", units) == "isolated-users"
    with pytest.raises(ValueError, match="--sandbox systemd"):
        derive_integrity("isolated-users", plain)  # cannot be claimed without units
    with pytest.raises(ValueError, match="isolated-users"):
        derive_integrity("shared-user", units)


def test_execute_stage_refuses_another_sandbox(tmp_path: Path) -> None:
    from pyquivalent.run import StageError
    from pyquivalent.sandbox import SystemdSandbox

    sub = submission(py_side(LSTSQ), py_side(LSTSQ))
    run_submission(sub, tmp_path / "out", stages=("install",))
    units = SystemdSandbox(root=tmp_path / "srv")
    with pytest.raises(StageError, match=r"'none'.*'systemd'"):
        run_submission(sub, tmp_path / "out", stages=("execute",), sandbox=units)


def test_a_new_run_removes_the_old_raw_through_the_sandbox(tmp_path: Path) -> None:
    """A sandboxed run's raw/ can hold the sides' files: the sandbox removes it, never the
    runner's rmtree, which could follow a link a side left there."""
    from pyquivalent.sandbox import Sandbox

    removed: list[Path] = []

    class Recording(Sandbox):
        def remove(self, path: Path) -> None:
            removed.append(path)
            super().remove(path)

    out = tmp_path / "out"
    (out / "raw").mkdir(parents=True)
    (out / "raw" / "run.json").write_text("{}", encoding="utf-8")
    sub = submission(py_side(LSTSQ), py_side(LSTSQ))
    run_mod._start_run(sub, out, "local", Recording())
    assert removed == [out / "raw"]
