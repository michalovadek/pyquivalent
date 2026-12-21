"""The execute stage: materialise the data, run both sides, keep what they produced.

For each size, in ascending order (datasets and CSV files ignore the size and run once),
the data is written to ``raw/s<size>/data`` and ``timing.measure`` runs both sides with a
budget of ``2 x side_budget_s``. Input echoes, first outputs and variants stay under
``raw/s<size>/<side>/p<pair>/``, and ``raw/s<size>/execute.json`` lists them with the
statuses, errors, timings and the speed result (see ``raw``).

**Failures.** When ``measure`` raises a side's worker error, that side gets its status
(``load_error``, ``call_error``, ``unsupported``, ``timeout`` or ``crashed``), the error
(traceback cut to 4 KB) and its log tail. If the other side has no first output yet, its
first call is made in a fresh process, so its output is still recorded. A side that could
not run at a size runs nothing there, and the other side then makes its first call alone
(no speed): a side that failed to install (``install_failed`` at every size), and a side
that timed out (``not_run`` at every larger size, reason ``timed_out_at_smaller_size``),
and, with ``Limits.side_total_s``, a side whose processes have together spent that long
starting and in calls (``not_run`` at every later size, reason ``side_time_used``).
Data that cannot be prepared gives ``not_run`` on both sides (reason ``data_error``) and
a ``data_error`` of kind ``could_not_fetch_source``, ``input_too_large`` or
``data_invalid``. ``InfraError`` propagates. Error texts are scrubbed of local paths, then
cut to 4 KB. Only a side's first process at a size writes its input echo.

**Start order.** Each size's ``measure`` gets its own ``rng_seed``, derived from the run
id and the size, so the order in which sides start varies between sizes and runs but is
reproducible from the record.

**NUMBA_CACHE_DIR** is ``raw/numba-cache/<side>`` during the stage, removed at its end;
in a sandbox with side areas it is ``<area>/numba``.

**The sandbox** (``pyquivalent.sandbox``) starts every process as a unit of its side, which
may write only its own ``out/`` and, in a sandbox with side areas, the side's ``home`` and
``numba`` directories. Once a size's processes have all ended, the sandbox hands their
output back to the runner (``reclaim``) and ``raw.drop_links`` removes any link or special
file a side left there, noted as a warning of that process, before anything is read.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from . import record
from .config import Limits, SpeedSettings, cache_dir
from .data import DataTooLarge, Materialized, materialize
from .envs import InfraError, InstallError, common
from .frame import write_frame
from .machine import machine_info
from .raw import (
    SIDES,
    Scrubber,
    drop_links,
    launch_from,
    load_submission,
    now,
    read_json,
    side_of,
    tail_of,
    write_json,
)
from .sandbox import Sandbox
from .submission import Submission
from .timing import measure
from .worker import (
    CallResult,
    Launch,
    Ready,
    Worker,
    WorkerCrashed,
    WorkerError,
    WorkerTimeout,
    cut_warning,
    merge_warnings,
)


@dataclass
class _Proc:
    """One harness process, as the run saw it."""

    pair: int
    dir: Path
    phase: str = "load"  # "call" once ready
    ready: Ready | None = None
    first: CallResult | None = None
    same: bool = True
    variants: list[str] = field(default_factory=list)  # directory names under dir
    warnings: list[str] = field(default_factory=list)  # distinct, in order, MAX_WARNINGS
    warnings_capped: bool = False
    seconds: float = 0.0  # how long the process spent starting and in calls


class _TrackedWorker(Worker):
    """A Worker that notes its start, first saved call, self-consistency and time in a
    _Proc, so they survive an exception raised inside ``measure``. The time counted is
    the time spent in ``start`` and ``call``: between calls the side waits for the other."""

    def __init__(self, launch: Launch, job: Mapping, workdir: Path, proc: _Proc, **kw: Any) -> None:
        super().__init__(launch, job, workdir, **kw)
        self.proc = proc

    @contextlib.contextmanager
    def _timed(self) -> Generator[None]:
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.proc.seconds += time.monotonic() - t0

    def start(self, timeout_s: float) -> Ready:
        with self._timed():
            ready = super().start(timeout_s)
        self.proc.ready, self.proc.phase = ready, "call"
        return ready

    def call(self, n: int, *, save: Path | None, timeout_s: float) -> CallResult:
        with self._timed():
            res = super().call(n, save=save, timeout_s=timeout_s)
        p = self.proc
        if save is not None and p.first is None:
            p.first = res
        p.same = p.same and res.same_as_first
        if res.variant_dir:
            p.variants.append(Path(res.variant_dir).name)
        dropped = merge_warnings(p.warnings, res.warnings)
        p.warnings_capped = p.warnings_capped or dropped or res.warnings_capped
        return res


def _classify(
    exc: BaseException, phase: str, scrub: Callable[[str | None], str | None] | None = None
) -> tuple[str, dict]:
    """A side's status and error record for a worker exception raised in ``phase``. The
    message and traceback are scrubbed (``scrub``), then cut to ``record.TEXT_MAX``."""

    def text(t: str | None) -> str | None:
        return record.truncate(scrub(t) if scrub is not None else t)

    if isinstance(exc, WorkerError):
        ph = exc.phase or phase
        if ph == "load":
            status = "load_error"
        else:
            status = "unsupported" if exc.kind == "unsupported" else "call_error"
        return status, {
            "phase": ph,
            "kind": exc.kind,
            "message": text(exc.message),
            "traceback": text(exc.traceback),
        }
    if isinstance(exc, WorkerTimeout):
        status, kind = "timeout", "timeout"
    elif isinstance(exc, WorkerCrashed):
        status, kind = "crashed", "crashed"
    else:  # the worker could not be created or started (bad seed, missing executable)
        status, kind = ("load_error" if phase == "load" else "call_error"), type(exc).__name__
    return status, {
        "phase": phase,
        "kind": kind,
        "message": text(str(exc)),
        "traceback": None,
    }


def _data_error(exc: BaseException) -> dict:
    """The kind of a data problem: ``input_too_large`` (over ``max_rows``, or a download
    over its limit), ``could_not_fetch_source`` (a file or URL that could not be read) or
    ``data_invalid`` (malformed CSV, a bad recipe, a failed data script)."""
    if isinstance(exc, DataTooLarge):
        kind = "input_too_large"
    elif isinstance(exc, OSError):
        kind = "could_not_fetch_source"
    else:
        kind = "data_invalid"
    return {"kind": kind, "message": f"{type(exc).__name__}: {exc}"}


def rng_seed(run_id: str, size: int) -> int:
    """The seed of one size's ``measure`` (start and round order)."""
    digest = hashlib.sha256(f"{run_id}|{size}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**53 - 1)  # exact in any JSON reader


@dataclass
class _Size:
    """One size's execution state."""

    dir: Path
    status: dict[str, str] = field(default_factory=dict)
    error: dict[str, dict | None] = field(default_factory=lambda: dict.fromkeys(SIDES))
    tail: dict[str, str | None] = field(default_factory=lambda: dict.fromkeys(SIDES))
    reason: dict[str, str | None] = field(default_factory=lambda: dict.fromkeys(SIDES))
    procs: dict[str, list[_Proc]] = field(default_factory=lambda: {s: [] for s in SIDES})
    data_bytes: int | None = None  # the data's pyq-frame files (bounds the batch size)


class _Execution:
    def __init__(
        self,
        out_dir: Path,
        sub: Submission,
        envs: Mapping[str, Mapping],
        limits: Limits,
        speed: SpeedSettings,
        sandbox: Sandbox,
    ) -> None:
        self.out_dir, self.raw = out_dir, out_dir / "raw"
        self.sandbox = sandbox
        self.sub, self.limits, self.speed = sub, limits, speed
        self.run_id = str(read_json(self.raw / "run.json")["id"])
        self.install_failed = {s for s in SIDES if envs[s]["status"] != "ok"}
        self.timed_out: set[str] = set()
        self.used: dict[str, float] = dict.fromkeys(SIDES, 0.0)  # seconds, see side_total_s
        self.numba = self.raw / "numba-cache"
        self.launches: dict[str, Launch] = {}
        self.side_writable: dict[str, list[Path]] = {}
        for s in SIDES:
            if s in self.install_failed:
                continue
            launch = launch_from(envs[s]["launch"])
            area = sandbox.area(s)
            if area is None:
                cache = self.numba / s
                cache.mkdir(parents=True, exist_ok=True)
                self.side_writable[s] = []
            else:
                cache = area / "numba"
                self.side_writable[s] = [area / "home", cache]
            self.launches[s] = replace(launch, env={**launch.env, "NUMBA_CACHE_DIR": str(cache)})
        self.scrub = Scrubber.for_run(out_dir)

    # -- helpers ------------------------------------------------------------------

    def rel(self, path: Path) -> str:
        return path.relative_to(self.out_dir).as_posix()

    def plan(self) -> list[int | None]:
        if self.sub.data.kind in ("dataset", "csv"):
            return [None]  # the size is ignored: run once
        sizes: list[int | None] = [*sorted(set(self.sub.data.sizes))]
        return sizes

    def materialize(self, size: int | None) -> tuple[Materialized | None, dict | None]:
        try:
            mat = materialize(
                self.sub.data, size or 0, cache=cache_dir(), max_rows=self.limits.max_rows
            )
        except InfraError:
            raise
        except (OSError, ValueError, RuntimeError, InstallError) as exc:
            err = _data_error(exc)
            return None, {**err, "message": self.scrub.tail(err["message"])}
        return mat, None

    def time_left(self, side: str) -> float | None:
        """The seconds ``side`` has left of ``side_total_s`` (None: no limit)."""
        total = self.limits.side_total_s
        return None if total is None else max(total - self.used[side], 0.0)

    # -- workers ------------------------------------------------------------------

    def log_path(self, st: _Size, side: str, pair: int) -> Path:
        return self.raw / "logs" / f"{st.dir.name}-{side}-p{pair}.log"

    def worker(self, side: str, pair: int, st: _Size) -> Worker:
        pdir = st.dir / side / f"p{pair}"
        proc = _Proc(pair, pdir)
        st.procs[side].append(proc)
        s = side_of(self.sub, side)
        out = pdir / "out"
        pdir.mkdir(parents=True, exist_ok=True)  # the runner's, before the side gets out/
        self.sandbox.give(side, out)
        job: dict[str, Any] = {
            "code": s.code,
            "data_dir": str(st.dir / "data"),
            "echo_dir": str(out / "echo"),
            "write_echo": len(st.procs[side]) == 1,  # the size's input check reads one
            "stochastic": s.stochastic,
            "seed": s.seed,
            "data_bytes": st.data_bytes,
        }
        if s.language == "python":
            job["frame"] = s.frame or "pandas"
        return _TrackedWorker(
            self.launches[side],
            job,
            pdir / "job",
            proc,
            out_dir=out,
            log_path=self.log_path(st, side, pair),
            sandbox=self.sandbox,
            side=side,
            unit=self.sandbox.unit_name(side, self.run_id),
            side_writable=self.side_writable[side],
        )

    def fail(self, st: _Size, side: str, exc: BaseException) -> None:
        procs = st.procs[side]
        status, error = _classify(exc, procs[-1].phase if procs else "load", self.scrub)
        st.status[side], st.error[side] = status, error
        if procs:
            st.tail[side] = tail_of(self.log_path(st, side, procs[-1].pair), self.scrub)

    def single(self, side: str, st: _Size) -> None:
        """One process, one saved first call: the output of a side that runs alone."""
        timeout = self.limits.side_budget_s
        failure: BaseException | None = None
        worker: Worker | None = None
        try:
            worker = self.worker(side, 0, st)
            worker.start(timeout)
            worker.call(1, save=st.procs[side][-1].dir / "out" / "first", timeout_s=timeout)
        except Exception as exc:
            failure = exc
        finally:
            if worker is not None:
                with contextlib.suppress(Exception):
                    worker.stop()
        if failure is not None:  # after stop(), so the log is complete
            self.fail(st, side, failure)

    def measure(self, st: _Size, size: int) -> dict | None:
        """Both sides through ``timing.measure``; the speed JSON, or None on a failure."""
        try:
            res = measure(
                lambda side, pair: self.worker(side, pair, st),
                settings=self.speed,
                budget_s=2 * self.limits.side_budget_s,
                outdir=st.dir,
                rng_seed=rng_seed(self.run_id, size),
            )
        except Exception as exc:
            side = getattr(exc, "side", None)
            if side not in SIDES:
                raise
            self.fail(st, side, exc)
            other = "b" if side == "a" else "a"
            if not any(p.first for p in st.procs[other]):
                for p in st.procs[other]:
                    self.used[other] += p.seconds
                    self.sandbox.remove(p.dir)
                st.procs[other] = []
                self.single(other, st)
            return None
        return record.speed_json(res, scrub=self.scrub)

    def sweep(self, st: _Size) -> None:
        """After every process of the size has ended: take their output back from the
        sides and remove what could make a later read follow a link."""
        if not any(st.procs.values()):
            return
        self.sandbox.reclaim(st.dir)
        for procs in st.procs.values():
            for p in procs:
                dropped = drop_links(p.dir / "out")
                if dropped:
                    note = f"pyquivalent removed {dropped} links or special files from the output"
                    p.warnings_capped = merge_warnings(p.warnings, [note]) or p.warnings_capped

    # -- one size -----------------------------------------------------------------

    def proc_json(self, p: _Proc) -> dict:
        r, f = p.ready, p.first
        out = p.dir / "out"
        echo, first = out / "echo", out / "first"
        return {
            "pair": p.pair,
            "lang_version": r.lang_version if r else None,
            "timer_resolution_ns": dict(r.timer_resolution_ns) if r else None,
            "startup_ns": r.startup_ns if r else None,
            "data_load_ns": r.data_load_ns if r else None,
            "code_load_ns": r.code_load_ns if r else None,
            "first_call_ns": f.wall_ns if f else None,
            "first_cpu_ns": f.cpu_ns if f else None,
            "extract_ns": f.extract_ns if f else None,
            "modified_input": f.modified_input if f else None,
            # scrubbed like error messages, then cut again (a replacement can be longer)
            "warnings": [cut_warning(self.scrub(w) or "") for w in p.warnings],
            "warnings_capped": p.warnings_capped,
            "same": p.same,
            "echo": self.rel(echo) if (echo / "manifest.json").is_file() else None,
            "first": self.rel(first) if f and (first / "outputs.json").is_file() else None,
            "variants": [
                self.rel(out / v) for v in p.variants if (out / v / "outputs.json").is_file()
            ],
        }

    def size(self, size: int | None) -> str:
        mat, data_error = self.materialize(size)
        label = size if size is not None else (mat.frame.nrows if mat else 0)
        st = _Size(self.raw / f"s{label}")
        if st.dir.exists():
            self.sandbox.remove(st.dir)
        st.dir.mkdir(parents=True)
        for s in SIDES:
            if s in self.install_failed:
                st.status[s] = "install_failed"
            elif self.time_left(s) == 0.0:
                st.status[s], st.reason[s] = "not_run", "side_time_used"
            elif s in self.timed_out:
                st.status[s], st.reason[s] = "not_run", "timed_out_at_smaller_size"
            elif mat is None:
                st.status[s], st.reason[s] = "not_run", "data_error"
        runnable = [s for s in SIDES if s not in st.status]
        data_rel = cert_rel = None
        speed = None
        if mat is not None and runnable:
            write_frame(mat.frame, st.dir / "data")  # always re-written: adds manifest.R
            data_rel = self.rel(st.dir / "data")
            st.data_bytes = mat.frame.nbytes
            if mat.certified is not None:
                write_frame(mat.certified, st.dir / "certified")
                cert_rel = self.rel(st.dir / "certified")
        if len(runnable) == 2:
            speed = self.measure(st, label)
        elif runnable:
            self.single(runnable[0], st)
        self.sweep(st)
        for s in SIDES:
            self.used[s] += sum(p.seconds for p in st.procs[s])
            st.status.setdefault(s, "ok")
            if st.status[s] == "timeout":
                self.timed_out.add(s)
        entry = {
            "size": label,
            "data": mat.info if mat else None,
            "data_error": data_error,
            "data_dir": data_rel,
            "certified_dir": cert_rel,
            "speed": speed,
            "sides": {
                s: {
                    "status": st.status[s],
                    "error": st.error[s],
                    "log_tail": st.tail[s],
                    "not_run_reason": st.reason[s],
                    "processes": [self.proc_json(p) for p in st.procs[s]],
                }
                for s in SIDES
            },
        }
        write_json(st.dir / "execute.json", entry)
        return st.dir.name


def execute_stage(
    out_dir: Path,
    *,
    limits: Limits,
    speed: SpeedSettings,
    sandbox: Sandbox | None = None,
) -> None:
    """Run every size of the submission in ``out_dir/raw`` (after the install stage), each
    side process through ``sandbox`` (default: none)."""
    raw = out_dir / "raw"
    sub = load_submission(raw)
    envs = read_json(raw / "envs.json")
    started = now()
    ex = _Execution(out_dir, sub, envs, limits, speed, sandbox or Sandbox())
    names: list[str] = []
    try:
        for size in ex.plan():
            names.append(ex.size(size))
    finally:
        common.rmtree(ex.numba)
    write_json(
        raw / "execute.json",
        {
            "started": started,
            "finished": now(),
            "machine": machine_info(),
            "limits": asdict(limits),
            "speed": asdict(speed),
            "sizes": names,
        },
    )
