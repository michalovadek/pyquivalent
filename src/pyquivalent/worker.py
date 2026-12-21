"""Run one side (R or Python) as a harness subprocess and drive it over JSON lines.

The harness protocol is documented in ``harness/harness.py`` and ``harness/harness.R``.
A worker starts the harness, waits for ``ready``, sends ``call`` commands, collects
results, enforces timeouts, kills the whole process tree when needed and captures all
user output (stderr and non-protocol stdout) to a log capped at 1 MB.

The ``job`` mapping given to :class:`Worker` holds ``code`` (the user's source text),
``data_dir``, ``echo_dir``, ``stochastic`` and ``seed`` (an int in ``[0, 2**31 - 1]``,
because R cannot take larger seeds), optionally ``data_bytes`` (the size of the data's
pyq-frame files, which bounds the batch size: ``batch_cap``) and, for Python sides,
``frame`` (``"pandas"`` or ``"polars"``). The worker writes the code to ``code.py`` or
``code.R`` in its workdir (UTF-8) and the harness job file to ``job.json`` (Python) or
``job.R`` (R).
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

from pyquivalent.config import BATCH_COPY_BYTES
from pyquivalent.frame import r_literal
from pyquivalent.harness import harness_path
from pyquivalent.safetail import MARK, safe_tail
from pyquivalent.sandbox import Sandbox

PREFIX = "@@PYQ@@ "
LOG_CAP = 1_000_000
STDERR_TAIL = 4096  # characters of stderr kept for crash messages (see _keep_stderr)
MAX_SEED = 2**31 - 1
_EOF = object()
_UNITS = itertools.count(1)  # unit names for workers given none


@dataclass(frozen=True)
class Launch:
    language: Literal["r", "python"]
    executable: Path  # python in the venv, or Rscript
    env: Mapping[str, str]  # full environment for the child
    cwd: Path


@dataclass(frozen=True)
class Ready:
    lang_version: str
    timer_resolution_ns: dict[str, int]
    data_load_ns: int
    code_load_ns: int
    startup_ns: int  # measured by the engine: Popen -> ready


@dataclass(frozen=True)
class CallResult:
    n: int
    wall_ns: int
    cpu_ns: int
    same_as_first: bool
    variant_dir: str | None
    modified_input: bool | None
    extract_ns: int | None = None  # the code's extract(result), timed apart; None if none
    # warnings first raised in this call event (distinct texts), and whether the process
    # has dropped any for being over MAX_WARNINGS
    warnings: tuple[str, ...] = ()
    warnings_capped: bool = False


MAX_WARNINGS = 20  # distinct warning texts kept per process (the harnesses' limit too)
WARNING_CHARS = 500  # each cut to this length


def cut_warning(text: str) -> str:
    return text if len(text) <= WARNING_CHARS else text[: WARNING_CHARS - 3] + "..."


def reported_texts(value: object) -> tuple[str, ...]:
    """Warning texts the harness reported: non-empty strings only, at most MAX_WARNINGS,
    each cut to WARNING_CHARS. They arrive on the harness's stdout, which the side's own
    code can write to."""
    if not isinstance(value, list):
        return ()
    return tuple(cut_warning(v) for v in value if isinstance(v, str) and v)[:MAX_WARNINGS]


def merge_warnings(seen: list[str], texts: Iterable[str]) -> bool:
    """Add to ``seen`` the texts it lacks, in order, up to MAX_WARNINGS; True if any
    distinct text was dropped for want of room."""
    dropped = False
    for t in texts:
        if t not in seen:
            if len(seen) < MAX_WARNINGS:
                seen.append(t)
            else:
                dropped = True
    return dropped


def reported_ns(value: object) -> int | None:
    """A nanosecond count the harness reported, or None unless it is a non-negative number
    below 2**63: it arrives on the harness's stdout, which the side's own code can write to."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value) if 0 <= value < 2**63 else None


class WorkerError(Exception):
    """A load or call error reported by the harness."""

    def __init__(
        self,
        phase: str,
        kind: str | None,
        message: str,
        traceback: str | None = None,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.kind = kind
        self.message = message
        self.traceback = traceback


class WorkerTimeout(Exception):
    pass


class WorkerCrashed(Exception):
    """The process died without an error event; carries the stderr tail."""

    def __init__(self, message: str, stderr_tail: str = "") -> None:
        super().__init__(message)
        self.stderr_tail = stderr_tail


def parse_event_line(line: str) -> dict | None:
    """Return the protocol event in ``line``, or None if it is user output.

    An event is any line that *contains* the prefix; the JSON is the text after the first
    occurrence, so a partial user line printed before the event cannot hide it.
    """
    line = line.rstrip("\r\n")
    idx = line.find(PREFIX)
    if idx < 0:
        return None
    try:
        obj = json.loads(line[idx + len(PREFIX) :])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _spawn(
    cmd: list[str], env: Mapping[str, str], cwd: Path | None, stdin: int
) -> subprocess.Popen[bytes]:
    common: dict[str, Any] = {
        "stdin": stdin,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": dict(env),
        "cwd": None if cwd is None else str(cwd),
    }
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        return cast("subprocess.Popen[bytes]", subprocess.Popen(cmd, creationflags=flags, **common))
    return cast("subprocess.Popen[bytes]", subprocess.Popen(cmd, start_new_session=True, **common))


def _make_job(proc: subprocess.Popen[bytes]) -> Any:
    """Windows: put the process in a kill-on-close job object, so that descendants can be
    killed even after their parent died (taskkill /T cannot find them then)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", _Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _Extended()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok or not k32.AssignProcessToJobObject(job, int(cast(Any, proc)._handle)):
            k32.CloseHandle(job)
            return None
        return job
    except (OSError, AttributeError, ValueError):
        return None


def _terminate_job(job: Any) -> bool:
    """Kill every process in the job object; True if Windows reports success."""
    if sys.platform != "win32":
        return False
    import ctypes

    k32 = ctypes.WinDLL("kernel32")
    k32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    return bool(k32.TerminateJobObject(job, 1))


def _close_job(job: Any) -> None:
    if sys.platform != "win32":
        return
    import ctypes

    k32 = ctypes.WinDLL("kernel32")
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle(job)


def _kill_tree_pid(pid: int) -> None:
    if sys.platform == "win32":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                capture_output=True,
                timeout=30,
                check=False,
            )
    else:
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)


def batch_cap(data_bytes: int | None, language: str, frame: str | None) -> int | None:
    """The most calls a timed batch may make: each call gets a fresh copy of the data and
    the harness holds all k copies at once, so ``max(1, BATCH_COPY_BYTES // data_bytes)``.
    None (no cap) when the size is unknown, and for polars, whose ``clone`` shares the
    buffers. ``data_bytes`` counts the pyq-frame files; a side's in-memory copy can be
    larger (a pandas string column holds 8-byte pointers where the file has 4-byte codes),
    so the bound is approximate."""
    if not data_bytes or data_bytes < 0 or (language == "python" and frame == "polars"):
        return None
    return max(1, BATCH_COPY_BYTES // int(data_bytes))


def _check_seed(job: Mapping) -> None:
    seed = job.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}")


def _command(launch: Launch, *args: str) -> list[str]:
    """The harness command, before a sandbox wraps it."""
    return [str(launch.executable), str(harness_path(launch.language)), *args]


@dataclass
class _Log:
    path: Path
    cap: int = LOG_CAP
    _size: int = 0
    _truncated: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._fh = self.path.open("wb")

    def write(self, text: str) -> None:
        data = (text + "\n").encode("utf-8", "replace")
        with self._lock:
            if self._fh.closed or self._truncated:
                return
            if self._size + len(data) > self.cap:
                self._truncated = True
                self._fh.write(b"[pyquivalent: log truncated at 1 MB]\n")
            else:
                self._fh.write(data)
                self._size += len(data)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()


def _lines(stream: Any):
    for raw in iter(stream.readline, b""):
        yield raw.decode("utf-8", "replace").rstrip("\r\n")


class Worker:
    """One harness process. ``workdir`` receives the code and job files before the process
    starts; ``out_dir`` (default ``workdir``) is where it writes and runs; ``log_path``
    (default ``workdir/worker.log``) is the log of everything it printed. ``sandbox``
    starts the process as ``unit`` of ``side``, which may write ``out_dir`` and
    ``side_writable``, has no network and is stopped after ``runtime_max_s``."""

    def __init__(
        self,
        launch: Launch,
        job: Mapping,
        workdir: Path,
        *,
        out_dir: Path | None = None,
        log_path: Path | None = None,
        sandbox: Sandbox | None = None,
        side: str = "a",
        unit: str = "",
        side_writable: Sequence[Path] = (),
        runtime_max_s: float | None = None,
    ) -> None:
        _check_seed(job)
        self.launch = launch
        frame = job.get("frame", "pandas") if launch.language == "python" else None
        self.batch_cap = batch_cap(job.get("data_bytes"), launch.language, frame)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.out_dir = Path(out_dir) if out_dir is not None else self.workdir
        self.log_path = Path(log_path) if log_path is not None else self.workdir / "worker.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sandbox = sandbox if sandbox is not None else Sandbox()
        self.side = side
        self.unit = unit or f"pyq-{side}-{os.getpid()}-{next(_UNITS)}"
        self.side_writable = tuple(side_writable)
        self.runtime_max_s = runtime_max_s
        self._spawned_at: float | None = None
        self.lifetime_s = 0.0  # spawn to close
        py = launch.language == "python"
        code_file = self.workdir / ("code.py" if py else "code.R")
        code_file.write_text(job["code"], encoding="utf-8", newline="\n")
        spec: dict[str, Any] = {
            "code_file": str(code_file),
            "data_dir": str(job["data_dir"]),
            "echo_dir": str(job["echo_dir"]),
            "write_echo": bool(job.get("write_echo", True)),
            "stochastic": bool(job["stochastic"]),
            "seed": job["seed"],
        }
        if py:
            spec["frame"] = job.get("frame", "pandas")
            self._job_file = self.workdir / "job.json"
            self._job_file.write_text(json.dumps(spec), encoding="utf-8")
        else:
            self._job_file = self.workdir / "job.R"
            self._job_file.write_text(r_literal(spec), encoding="ascii")
        self._proc: subprocess.Popen[bytes] | None = None
        self._events: queue.Queue[Any] = queue.Queue()
        self._log: _Log | None = None
        # The end of stderr, as whole lines (``_keep_stderr``).
        self._stderr_lines: collections.deque[str] = collections.deque()
        self._stderr_chars = 0
        self._stderr_dropped = False
        self._stderr_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._job: Any = None

    # -- plumbing ---------------------------------------------------------------

    def _read_stdout(self, stream: Any, log: _Log) -> None:
        try:
            for line in _lines(stream):
                idx = line.find(PREFIX)
                event = parse_event_line(line)
                if event is None:
                    log.write(line)
                    continue
                if idx > 0:
                    log.write(line[:idx])
                self._events.put(event)
        except (ValueError, OSError):
            pass
        finally:
            self._events.put(_EOF)

    def _read_stderr(self, stream: Any, log: _Log) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace")
                self._keep_stderr(line)
                log.write(line.rstrip("\r\n"))
        except (ValueError, OSError):
            pass

    def _keep_stderr(self, line: str) -> None:
        """Keep the end of stderr, at most STDERR_TAIL characters, in whole lines.

        Lines are dropped whole from the front, so the tail never begins inside a line (a
        path cut there would leave a fragment, say the end of a user name, that later
        scrubbing cannot recognise). A single line longer than the room is cut by
        ``safe_tail``. Two characters are kept free for the "…" mark of dropped lines.
        """
        room = STDERR_TAIL - 2
        with self._stderr_lock:
            if len(line) > room:
                body = line.rstrip("\r\n")
                end = line[len(body) :]
                line = safe_tail(body, room - len(end)) + end  # carries its own mark
                self._stderr_lines.clear()
                self._stderr_chars, self._stderr_dropped = 0, False
            self._stderr_lines.append(line)
            self._stderr_chars += len(line)
            while self._stderr_chars > room:
                self._stderr_chars -= len(self._stderr_lines.popleft())
                self._stderr_dropped = True

    def _tail(self) -> str:
        for t in self._threads:
            t.join(timeout=0.5)
        with self._stderr_lock:
            body = "".join(self._stderr_lines)
            return MARK + "\n" + body if self._stderr_dropped else body

    def _next_event(self, timeout_s: float, what: str) -> dict:
        assert self._proc is not None
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            try:
                item = self._events.get(timeout=max(min(0.2, remaining), 0.001))
            except queue.Empty:
                if self._proc.poll() is None:
                    if remaining <= 0.2:
                        self.kill_tree()
                        raise WorkerTimeout(f"{what} timed out after {timeout_s} s") from None
                    continue
                # The process exited but stdout may stay open (a lingering grandchild).
                try:
                    item = self._events.get(timeout=0.5)  # an event already in flight
                except queue.Empty:
                    item = _EOF
            if item is _EOF:
                self._events.put(_EOF)
                self._crash(what)
            return cast("dict", item)

    def _crash(self, what: str) -> NoReturn:
        assert self._proc is not None
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._proc.wait(timeout=5)
        self._kill_orphans()
        self.kill_tree()
        tail = self._tail()
        code = self._proc.poll()
        raise WorkerCrashed(f"worker exited (code {code}) during {what}\n{tail}", tail)

    def _expect(self, timeout_s: float, what: str, want: str) -> dict:
        deadline = time.monotonic() + timeout_s
        while True:
            ev = self._next_event(max(deadline - time.monotonic(), 0.001), what)
            kind = ev.get("event")
            if kind == "error":
                raise WorkerError(
                    str(ev.get("phase", "")),
                    ev.get("kind"),
                    str(ev.get("message", "")),
                    ev.get("traceback"),
                )
            if kind == want:
                return ev

    def _send(self, obj: Mapping) -> None:
        """One command line: an R literal for R (base R has no JSON parser), else JSON."""
        assert self._proc is not None and self._proc.stdin is not None
        line = r_literal(obj) if self.launch.language == "r" else json.dumps(obj)
        try:
            self._proc.stdin.write((line + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, ValueError):
            tail = self._tail()
            raise WorkerCrashed(f"worker closed its input\n{tail}", tail) from None

    # -- public API -------------------------------------------------------------

    def start(self, timeout_s: float) -> Ready:
        self._log = _Log(self.log_path)
        t0 = time.perf_counter_ns()
        try:
            cmd, env, cwd = self.sandbox.command(
                self.side,
                _command(self.launch, "run", str(self._job_file)),
                self.launch.env,
                unit=self.unit,
                cwd=self.out_dir,
                writable=[self.out_dir, *self.side_writable],
                network=False,
                runtime_max_s=self.runtime_max_s,
            )
            self._spawned_at = time.monotonic()
            proc = _spawn(cmd, env, cwd, subprocess.PIPE)
            self._proc = proc
            self._job = _make_job(proc)
            assert proc.stdout is not None and proc.stderr is not None
            self._threads = [
                threading.Thread(
                    target=self._read_stdout, args=(proc.stdout, self._log), daemon=True
                ),
                threading.Thread(
                    target=self._read_stderr, args=(proc.stderr, self._log), daemon=True
                ),
            ]
            for t in self._threads:
                t.start()
            ev = self._expect(timeout_s, "start", "ready")
        except BaseException:
            self._close()
            raise
        startup = time.perf_counter_ns() - t0
        res = ev.get("timer_resolution_ns") or {}
        return Ready(
            lang_version=str(ev.get("lang_version", "")),
            timer_resolution_ns={str(k): int(v) for k, v in res.items()},
            data_load_ns=int(ev["data_load_ns"]),
            code_load_ns=int(ev["code_load_ns"]),
            startup_ns=startup,
        )

    def call(self, n: int, *, save: Path | None, timeout_s: float) -> CallResult:
        """``n`` calls on fresh copies of the data, after a full garbage collection."""
        self._send({"cmd": "call", "n": n, "save": str(save) if save else ""})
        ev = self._expect(timeout_s, "call", "result")
        mi = ev.get("modified_input")
        return CallResult(
            n=int(ev["n"]),
            wall_ns=int(ev["wall_ns"]),
            cpu_ns=int(ev["cpu_ns"]),
            same_as_first=bool(ev["same_as_first"]),
            variant_dir=ev.get("variant_dir"),
            modified_input=None if mi is None else bool(mi),
            extract_ns=reported_ns(ev.get("extract_ns")),
            warnings=reported_texts(ev.get("warnings")),
            warnings_capped=ev.get("warnings_capped") is True,
        )

    def stop(self) -> None:
        """Ask the harness to exit, then make sure its process tree is gone."""
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                with contextlib.suppress(WorkerCrashed):
                    self._send({"cmd": "exit"})
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        try:
                            item = self._events.get(timeout=max(deadline - time.monotonic(), 0.01))
                        except queue.Empty:
                            break
                        if item is _EOF:
                            break
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self._proc.wait(timeout=max(deadline - time.monotonic(), 0.01))
        finally:
            self._close()  # kills the tree

    def _kill_orphans(self) -> None:
        """Kill leftovers of a dead process (its group stays alive while members live)."""
        if self._proc is None:
            return
        if self._job is not None:
            _terminate_job(self._job)
        else:
            _kill_tree_pid(self._proc.pid)

    def kill_tree(self) -> None:
        if self._proc is None:
            return
        if self.sandbox.isolated:  # the unit's cgroup holds every process it started
            self.sandbox.stop(self.unit)
        # A terminated job object (Windows) took every process in it, descendants included.
        # Otherwise kill by PID, but only while the process lives: on POSIX a reaped group
        # leader means nothing is left to signal, and on Windows taskkill /T cannot find the
        # descendants of an exited process (the job object exists for that case) while each
        # taskkill costs about a second. Orphans of a crash are handled by _kill_orphans.
        job_done = self._job is not None and _terminate_job(self._job)
        if not job_done and self._proc.poll() is None:
            _kill_tree_pid(self._proc.pid)
        with contextlib.suppress(OSError):
            self._proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._proc.wait(timeout=10)

    def _close(self) -> None:
        self.kill_tree()
        if self._spawned_at is not None and not self.lifetime_s:
            self.lifetime_s = time.monotonic() - self._spawned_at
        for t in self._threads:
            t.join(timeout=2)
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
            # Closing a pipe a reader thread is blocked on can deadlock; a surviving
            # holder keeps the thread alive, so leave those (daemon) readers to finish.
            for s, t in zip((proc.stdout, proc.stderr), self._threads, strict=False):
                if s is not None and not t.is_alive():
                    with contextlib.suppress(OSError, ValueError):
                        s.close()
        if self._job is not None:
            _close_job(self._job)
            self._job = None
        if self._log is not None:
            self._log.close()


def describe(
    launch: Launch,
    out: Path,
    timeout_s: float = 120,
    *,
    sandbox: Sandbox | None = None,
    side: str = "a",
    unit: str = "",
    network: bool = False,
) -> dict:
    """Run the harness's ``describe`` command (through ``sandbox``, as ``unit`` of
    ``side``, writing only ``out``'s directory) and return the parsed JSON."""
    out = Path(out)
    sb = sandbox if sandbox is not None else Sandbox()
    unit = unit or f"pyq-{side}-{os.getpid()}-{next(_UNITS)}"
    cmd, env, cwd = sb.command(
        side,
        _command(launch, "describe", str(out)),
        launch.env,
        unit=unit,
        cwd=launch.cwd,
        writable=[out.parent],
        network=network,
    )
    proc = _spawn(cmd, env, cwd, subprocess.DEVNULL)
    try:
        _, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if sb.isolated:
            sb.stop(unit)
        _kill_tree_pid(proc.pid)
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=10)
        raise WorkerTimeout(f"describe timed out after {timeout_s} s") from None
    tail = safe_tail(err.decode("utf-8", "replace"), STDERR_TAIL)
    if proc.returncode != 0:
        raise WorkerCrashed(f"describe failed (exit {proc.returncode})\n{tail}", tail)
    from pyquivalent.raw import read_side_text  # raw imports this module

    return json.loads(read_side_text(out))
