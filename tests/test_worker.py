"""Worker: starting a harness, calls, errors, timeouts, crashes, logs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from pyquivalent import worker as worker_mod
from pyquivalent.frame import write_frame
from pyquivalent.generators import generate
from pyquivalent.safetail import safe_tail
from pyquivalent.sandbox import Sandbox
from pyquivalent.worker import (
    Launch,
    Worker,
    WorkerCrashed,
    WorkerError,
    WorkerTimeout,
    describe,
    parse_event_line,
)


@pytest.fixture
def work(tmp_path: Path) -> Path:
    d = tmp_path / "dir with space"
    d.mkdir()
    return d


@pytest.fixture
def workers():
    started: list[Worker] = []
    yield started
    for w in started:
        w.kill_tree()
        w._close()


def _py_launch(work: Path) -> Launch:
    env = dict(os.environ, PYTHONUTF8="1")
    return Launch("python", Path(sys.executable), env, work)


def _job(work: Path, code: str, **extra) -> dict:
    data = work / "data"
    if not data.exists():
        write_frame(generate("cross_section/v1", {}, 100, 1).frame, data)
    job = {
        "code": textwrap.dedent(code),
        "data_dir": str(data),
        "echo_dir": str(work / "side" / "echo"),
        "frame": "pandas",
        "stochastic": False,
        "seed": 1,
    }
    job.update(extra)
    return job


def _make(workers, work: Path, code: str, **extra) -> Worker:
    w = Worker(_py_launch(work), _job(work, code, **extra), work / "w")
    workers.append(w)
    return w


OK = """
    def run(df):
        return df.head(3)
"""


def test_start_call_stop(workers, work, monkeypatch) -> None:
    # A process that exited on "exit" (and, on Windows, a terminated job object) leaves
    # nothing for taskkill / killpg to do; on Windows each taskkill costs about a second.
    calls = _record_tree_kills(monkeypatch)
    w = _make(workers, work, OK)
    ready = w.start(60)
    assert ready.lang_version.startswith("3.")
    assert ready.startup_ns > 0 and ready.data_load_ns > 0
    assert set(ready.timer_resolution_ns) == {"wall", "cpu"}
    r1 = w.call(3, save=work / "out", timeout_s=60)
    assert r1.n == 3 and r1.wall_ns > 0 and r1.same_as_first is True
    assert r1.modified_input is False
    assert (work / "out" / "outputs.json").exists()
    r2 = w.call(1, save=None, timeout_s=60)
    assert r2.modified_input is None
    w.stop()
    assert calls == []
    assert w._proc is not None and w._proc.poll() is not None


def test_error_event_raises_worker_error(workers, work) -> None:
    w = _make(workers, work, "def run(df):\n    return 1 / 0\n")
    w.start(60)
    with pytest.raises(WorkerError) as ei:
        w.call(1, save=None, timeout_s=60)
    assert ei.value.phase == "call" and ei.value.kind == "exception"
    assert "ZeroDivisionError" in (ei.value.traceback or "")
    # the harness keeps serving after a call error
    with pytest.raises(WorkerError):
        w.call(1, save=None, timeout_s=60)
    w.stop()


def test_load_error_has_no_kind_and_closes_the_log(workers, work) -> None:
    w = _make(workers, work, "def run(:\n")
    with pytest.raises(WorkerError) as ei:
        w.start(60)
    assert ei.value.phase == "load" and ei.value.kind is None
    assert "SyntaxError" in ei.value.message
    assert w._log is not None and w._log._fh.closed


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_timeout_kills_process_tree(workers, work) -> None:
    pidfile = work / "child.pid"
    code = f"""
        import subprocess, sys, time
        _c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        open({str(pidfile)!r}, "w").write(str(_c.pid))

        def run(df):
            time.sleep(600)
    """
    w = _make(workers, work, code)
    w.start(60)
    child = int(pidfile.read_text())
    assert _pid_alive(child)
    with pytest.raises(WorkerTimeout):
        w.call(1, save=None, timeout_s=0.5)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _pid_alive(child):
        time.sleep(0.2)
    assert not _pid_alive(child)
    assert w._proc is not None and w._proc.poll() is not None


def _record_tree_kills(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = worker_mod._kill_tree_pid

    def record(pid: int) -> None:
        calls.append(pid)
        real(pid)

    monkeypatch.setattr(worker_mod, "_kill_tree_pid", record)
    return calls


def test_kill_tree_without_job_object_kills_by_pid(workers, work, monkeypatch) -> None:
    # Without a job object (creation failed, or not Windows) a live process is killed by
    # PID with its tree.
    monkeypatch.setattr(worker_mod, "_make_job", lambda proc: None)
    calls = _record_tree_kills(monkeypatch)
    w = _make(workers, work, OK)
    w.start(60)
    assert w._proc is not None
    pid = w._proc.pid
    w.kill_tree()
    assert calls == [pid]
    assert w._proc.poll() is not None


def test_crash_with_lingering_child_is_crashed_not_timeout(workers, work) -> None:
    pidfile = work / "child.pid"
    code = f"""
        import os, subprocess, sys
        def run(df):
            sys.stderr.write("dying with a child\\n")
            sys.stderr.flush()
            c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            open({str(pidfile)!r}, "w").write(str(c.pid))
            os._exit(1)
    """
    w = _make(workers, work, code)
    w.start(60)
    t0 = time.monotonic()
    with pytest.raises(WorkerCrashed) as ei:
        w.call(1, save=None, timeout_s=30)
    assert time.monotonic() - t0 < 10
    assert "dying with a child" in ei.value.stderr_tail
    child = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _pid_alive(child):
        time.sleep(0.2)
    assert not _pid_alive(child)


def test_seed_validated(work) -> None:
    for bad in (-1, 2**31, True, "1", 1.5):
        with pytest.raises(ValueError):
            Worker(_py_launch(work), _job(work, OK, seed=bad), work / "w")
    Worker(_py_launch(work), _job(work, OK, seed=2**31 - 1), work / "w2")


def test_describe_failure(work) -> None:
    bad = Launch("python", Path(shutil.which("false") or "/bin/false"), os.environ.copy(), work)
    if sys.platform == "win32":
        bad = Launch("python", work / "nonexistent.exe", os.environ.copy(), work)
        with pytest.raises(OSError):
            describe(bad, work / "d.json", timeout_s=10)
    else:
        with pytest.raises(WorkerCrashed):
            describe(bad, work / "d.json", timeout_s=10)


# --------------------------------------------------------------- tails and privacy


def _straddling(n: int) -> str:
    """Text whose last ``n`` characters begin three characters before the end of the
    home path: a plain ``text[-n:]`` keeps the end of the user name."""
    home = str(Path.home())
    after = home[-3:] + "\\x\n" + "#" * (n - 7) + "\n"
    text = "start\n" + "#" * 5000 + home[:-3] + after
    assert text[-n:].startswith(Path.home().name[-3:])  # the trap is set
    return text


def test_safe_tail() -> None:
    assert safe_tail("short", 10) == "short"
    text = "aaaa\nbbbb\ncccc\n"
    assert safe_tail(text, 8) == "…\ncccc\n"  # the cut fell inside "bbbb": that line goes
    assert safe_tail(text, 7) == "…\ncccc\n"  # the cut fell on a line start
    # one long line: keep from the first space or quote after the cut, never a fragment
    assert safe_tail("see C:\\Users\\alice\\x y z", 17) == "… y z"
    assert safe_tail("open 'C:\\Users\\alice' now", 20) == "…' now"
    assert safe_tail("x" * 100, 10) == "…"
    for n in (3, 10, 100):
        for t in (text * 20, "x" * 500, _straddling(200)):
            assert len(safe_tail(t, n)) <= n
    name = Path.home().name
    got = safe_tail(_straddling(4096), 4096)
    assert name[-3:] not in got and got.endswith("#\n")


def test_crash_tail_never_starts_inside_a_path(workers, work) -> None:
    text = _straddling(worker_mod.STDERR_TAIL)
    code = f"""
        import os
        def run(df):
            os.write(2, {text!r}.encode("utf-8"))
            os._exit(1)
    """
    w = _make(workers, work, code)
    w.start(60)
    with pytest.raises(WorkerCrashed) as ei:
        w.call(1, save=None, timeout_s=60)
    tail = ei.value.stderr_tail
    assert len(tail) <= worker_mod.STDERR_TAIL and tail.rstrip().endswith("#")
    assert Path.home().name[-3:] not in tail and Path.home().name[-3:] not in str(ei.value)


# --------------------------------------------------------------- parsing and logging


def test_parse_event_line() -> None:
    assert parse_event_line('@@PYQ@@ {"event":"bye"}\r\n') == {"event": "bye"}
    assert parse_event_line("hello") is None
    assert parse_event_line("@@PYQ@@ not json") is None


def test_event_after_partial_user_line() -> None:
    assert parse_event_line('partial@@PYQ@@ {"event":"bye"}') == {"event": "bye"}


FAKE = """
import json, sys
sys.stdout.write("partial")
READY = {"event": "ready", "lang_version": "9", "timer_resolution_ns": {"wall": 1, "cpu": 1}}
READY.update(data_load_ns=1, code_load_ns=1)
sys.stdout.write("@@PYQ@@ " + json.dumps(READY) + "\\r\\n")
sys.stdout.write("user line\\r\\n")
sys.stdout.flush()
sys.stderr.write("to stderr\\n")
sys.stderr.flush()
for line in sys.stdin:
    cmd = json.loads(line)
    if cmd["cmd"] == "exit":
        print("@@PYQ@@ " + json.dumps({"event": "bye"}))
        break
"""


def test_fake_harness_partial_line_crlf_and_log(workers, work, monkeypatch) -> None:
    fake = work / "fake.py"
    fake.write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(worker_mod, "harness_path", lambda lang: fake)
    w = _make(workers, work, OK)
    assert w.start(60).lang_version == "9"
    w.stop()
    log = w.log_path.read_text(encoding="utf-8")
    assert "partial" in log and "user line" in log and "to stderr" in log
    assert "@@PYQ@@" not in log
    assert "\r" not in log


def test_log_is_capped_with_one_note(workers, work, monkeypatch) -> None:
    fake = work / "fake.py"
    fake.write_text(
        FAKE.replace(
            'sys.stderr.write("to stderr\\n")', 'sys.stderr.write("x" * 99 + "\\n" * 1)'
        ).replace(
            "sys.stderr.flush()", "sys.stderr.flush()\nfor _ in range(30000): print('y' * 99)"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(worker_mod, "harness_path", lambda lang: fake)
    w = _make(workers, work, OK)
    w.start(60)
    w.stop()
    data = w.log_path.read_bytes()
    assert len(data) <= 1_000_100
    assert data.count(b"log truncated") == 1


# ------------------------------------------------------------------------------ R


@pytest.mark.r
def test_r_worker(workers, work, rscript) -> None:
    env = dict(os.environ)
    launch = Launch("r", rscript, env, work)
    code = "run <- function(df) {\n  df[1:3, , drop = FALSE]\n}\n"
    job = _job(work, code)
    w = Worker(launch, job, work / "w")
    workers.append(w)
    ready = w.start(120)
    assert ready.startup_ns > 0
    r = w.call(2, save=work / "rout", timeout_s=120)
    assert r.n == 2 and r.wall_ns > 0 and r.modified_input is False
    assert (work / "rout" / "outputs.json").exists()
    w.stop()
    assert (work / "w" / "job.R").read_text(encoding="ascii").startswith("list(")


def test_worker_batch_cap_from_the_job(work) -> None:
    w = Worker(_py_launch(work), _job(work, OK, data_bytes=200 * 2**20), work / "w")
    assert w.batch_cap == 2  # 512 MB over 200 MB
    polars = Worker(_py_launch(work), _job(work, OK, data_bytes=200 * 2**20, frame="polars"),
                    work / "w2")  # fmt: skip
    assert polars.batch_cap is None
    assert Worker(_py_launch(work), _job(work, OK), work / "w3").batch_cap is None


# ------------------------------------------------------------------ the sandbox


class Recording(Sandbox):
    """Runs side processes plainly and records what the engine asked of the sandbox."""

    def __init__(self, isolated: bool = False) -> None:
        super().__init__()
        self.isolated = isolated
        self.commands: list[dict] = []
        self.stopped: list[str] = []

    def command(self, side, argv, env, *, unit, cwd, writable=(), network=False):
        self.commands.append(
            {"side": side, "argv": list(argv), "unit": unit, "cwd": cwd,
             "writable": list(writable), "network": network}
        )  # fmt: skip
        return super().command(side, argv, env, unit=unit, cwd=cwd)

    def stop(self, unit: str) -> None:
        self.stopped.append(unit)


def test_worker_starts_through_the_sandbox(workers, work) -> None:
    sb = Recording()
    out = work / "out"
    out.mkdir()
    w = Worker(
        _py_launch(work),
        _job(work, OK),
        work / "w",
        out_dir=out,
        sandbox=sb,
        side="b",
        unit="pyq-b-1",
        side_writable=[work / "home"],
    )
    workers.append(w)
    w.start(60)
    w.stop()
    [c] = sb.commands
    assert c["side"] == "b" and c["unit"] == "pyq-b-1" and c["cwd"] == out
    assert c["writable"] == [out, work / "home"] and c["network"] is False
    assert c["argv"][-2:] == ["run", str(work / "w" / "job.json")]


def test_a_side_is_charged_for_its_start_and_calls_only(workers, work) -> None:
    """Time between calls (the other side's calls, the runner's own work) is not the side's."""
    from pyquivalent.execute import _Proc, _TrackedWorker

    proc = _Proc(0, work / "p0")
    w = _TrackedWorker(_py_launch(work), _job(work, OK), work / "w", proc)
    workers.append(w)
    t0 = time.monotonic()
    w.start(60)
    time.sleep(1.5)
    w.call(1, save=None, timeout_s=60)
    w.stop()
    assert 0 < proc.seconds < time.monotonic() - t0 - 1.4


def test_kill_tree_stops_the_unit(workers, work) -> None:
    sb = Recording(isolated=True)
    w = Worker(_py_launch(work), _job(work, OK), work / "w", sandbox=sb, unit="pyq-a-7")
    workers.append(w)
    w.start(60)
    w.kill_tree()
    assert "pyq-a-7" in sb.stopped


def test_describe_runs_through_the_sandbox(work) -> None:
    sb = Recording()
    desc = describe(_py_launch(work), work / "describe.json", sandbox=sb, side="a", unit="d-1")
    assert desc["lang_version"]
    [c] = sb.commands
    assert c["unit"] == "d-1" and c["network"] is False


@pytest.mark.parametrize(
    ("value", "want"),
    [(5, 5), (0, 0), (5.7, 5), (-1, None), (2**63, None), (10**400, None), (True, None),
     ("5", None), (float("nan"), None), (float("inf"), None), (None, None)],
)  # fmt: skip
def test_reported_nanoseconds_are_bounded(value, want) -> None:
    # extract_ns comes from the harness's stdout, which the side's own code can write to
    from pyquivalent import worker as worker_mod

    assert worker_mod.reported_ns(value) == want


def test_reported_warnings_are_bounded() -> None:
    # warning texts come from the harness's stdout, which the side's own code can write to
    from pyquivalent import worker as worker_mod

    texts = worker_mod.reported_texts
    assert texts(["a", "b"]) == ("a", "b")
    assert texts("a") == () and texts(None) == () and texts({"a": 1}) == ()
    assert texts(["a", 1, None, "", "b"]) == ("a", "b")  # strings only, never empty
    assert len(texts([f"w{i}" for i in range(50)])) == worker_mod.MAX_WARNINGS == 20
    long = texts(["x" * 900])[0]
    assert len(long) == worker_mod.WARNING_CHARS == 500 and long.endswith("...")
