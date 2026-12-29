"""Speed: each side's time per call, measured on one machine.

``measure`` runs ``pairs`` fresh process pairs. In each pair it starts A and B in a random
order, takes one saved first call on each, runs ``warmups`` discarded calls, calibrates a
batch size k per side and then runs rounds. A round calls both sides once, in a random
order, with ``pause_s`` after every call, and once before the first round, so that a timed
call never starts while the other side's thread pool is still busy. A sample is one batch
of k calls: its time over k is one entry of the side's ``per_call_ns``.

A pair stops once it has ``min_rounds`` rounds and the t half-width of its log ratios of
B's time to A's, ``t(0.975, n-1) * sd / sqrt(n)`` over n rounds, is below
``target_halfwidth``, once it has ``max_rounds`` rounds when that is set (``--quick``: 3,
whatever the precision), or when its share of the budget runs out. The ratios decide only
how long to measure.

Budget (``budget_s`` covers both sides, every pair, one size; tracked with
``time.monotonic``):

- Starting a process and the first call each time out after the side's half of the
  budget, ``budget_s / 2``. Every later call times out after
  ``max(30 s, 20 x the median warm-up call time x calls in the batch)``, capped by the
  budget left less 1.5 times the pair's stop time (at least 0.1 s), so that stopping still
  fits. Exceeding that uncapped timeout raises ``WorkerTimeout``. When the cap was lower,
  the timeout means the budget ran out: the partial round is dropped, the worker is
  killed, no further pair runs, and the result so far is returned.
- A step (a warm-up call, a round, each call within a round, a new pair) starts only if
  1.5 times its expected duration fits in the budget left; otherwise the pair's rounds, or
  the pairs, stop and ``protocol["budget_exhausted"]`` is set. A round cut short this way
  is not counted (its one sample stays in ``per_call_ns``).
- When the rounds of a pair begin, the time left, less 1.5 times the pair's own stop time
  (once measured), is split between the pairs still to run, after reserving 1.5 times each
  later pair's fixed cost (start-up, first calls, warm-ups and stop). If the shares would
  be too small for ``min_rounds`` rounds each, fewer pairs are run. A new pair starts only
  if 1.5 times the last pair's fixed cost plus one round fits.
- A first call longer than ``budget_s / 20`` reduces the protocol to 1 warm-up, 1 pair and
  3 minimum rounds (``protocol["reduced"]``).

Batch size: k is calibrated (``calibrate_k``), then capped by the worker's ``batch_cap``,
because a batch holds k fresh copies of the data at once (``worker.batch_cap``: 512 MB
over the data's size; none for polars). ``protocol["batch_k_cap"]`` records the cap per
side and ``protocol["batch_k_capped"]`` whether it lowered k.

``pairs`` counts the pairs with rounds; ``rounds`` lists every pair run, zeros included.
When no round fits at all, ``pairs`` is 0 and ``per_call_ns`` can be empty.

Worker exceptions propagate after both workers of the pair are stopped (or killed), with an
attribute ``side`` (``"a"`` or ``"b"``) naming the side that raised. A worker whose stop
fails after a successful pair is killed and listed in ``protocol["stop_errors"]``.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pyquivalent.config import SpeedSettings
from pyquivalent.worker import CallResult, Ready, Worker, WorkerTimeout

Side = Literal["a", "b"]
SIDES: tuple[Side, Side] = ("a", "b")

TIMEOUT_FLOOR_S = 30.0
TIMEOUT_FACTOR = 20
REDUCE_FRACTION = 1 / 20  # a first call longer than this share of the budget reduces
REDUCED_WARMUPS, REDUCED_PAIRS, REDUCED_MIN_ROUNDS = 1, 1, 3
HEADROOM = 1.5  # a step starts only if HEADROOM x its expected duration fits
MIN_CAPPED_TIMEOUT_S = 0.1  # a budget-capped timeout is never shorter than this
K_CAP = 10_000  # calls per batch

# The 0.975 quantiles of the standard normal and of Student's t for df = 1..30.
Z975 = 1.959963984540054
T975 = (
    12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
    2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
    2.200985160, 2.178812830, 2.160368656, 2.144786688, 2.131449546,
    2.119905299, 2.109815578, 2.100922040, 2.093024054, 2.085963447,
    2.079613845, 2.073873068, 2.068657610, 2.063898562, 2.059538553,
    2.055529439, 2.051830516, 2.048407142, 2.045229642, 2.042272456,
)  # fmt: skip


def calibrate_k(per_call_ns: int, resolution_ns: int, min_sample_ns: int, factor: int) -> int:
    """Calls per sample so that a sample lasts ``max(min_sample_ns, factor x resolution)``."""
    target = max(min_sample_ns, factor * resolution_ns)
    k = -(-target // max(per_call_ns, 1))  # integer ceiling
    return min(max(1, k), K_CAP)


def t975(df: int) -> float:
    """The 0.975 quantile of Student's t: tabulated for df 1-30; above, the Cornish-Fisher
    expansion ``z + (z^3 + z) / (4 df)`` (coverage error below 4e-4)."""
    if df <= len(T975):
        return T975[df - 1]
    return Z975 + (Z975**3 + Z975) / (4 * df)


# -- results ------------------------------------------------------------------------


@dataclass
class SideSpeed:
    """One side's warm samples. Its processes' start-up and first calls are recorded per
    process with the side (``sizes[].sides``), not here."""

    per_call_ns: list[float]  # warm samples / k (protocol["batch_k"])
    # the code's extract(), once per warm sample event; not in per_call_ns
    extract_ns: list[int] = field(default_factory=list)


@dataclass
class SpeedResult:
    pairs: int  # pairs with at least one round
    rounds: list[int]  # per pair run, zeros included
    a: SideSpeed
    b: SideSpeed
    protocol: dict  # the settings actually used, including reductions


# -- measurement --------------------------------------------------------------------


@contextmanager
def _tag(side: Side) -> Generator[None]:
    """Name the side on any exception raised inside the block."""
    try:
        yield
    except Exception as exc:
        exc.side = side  # ty: ignore[missing-attribute]
        raise


@dataclass
class _SideLog:
    """Everything one side reports, across pairs."""

    ks: list[int] = field(default_factory=list)
    k_cap: int | None = None  # the worker's batch_cap (data size), None for no cap
    k_capped: bool = False  # the cap lowered k in some pair
    per_call_ns: list[float] = field(default_factory=list)
    extract_ns: list[int] = field(default_factory=list)

    def sample(self, r: CallResult, k: int) -> None:
        self.per_call_ns.append(r.wall_ns / k)
        if r.extract_ns is not None:
            self.extract_ns.append(r.extract_ns)

    def speed(self) -> SideSpeed:
        return SideSpeed(list(self.per_call_ns), list(self.extract_ns))


@dataclass
class _PairSide:
    """One side's state within a pair."""

    worker: Worker
    ready: Ready | None = None
    first_ns: int = 0
    first_s: float = 0.0  # engine-side duration, without the pause
    warm_ns: list[int] = field(default_factory=list)
    warm_s: list[float] = field(default_factory=list)
    k: int = 1
    per_call_ns: float = 0.0  # median warm-up call (or the first call without warm-ups)
    extract_ns: int = 0  # the code's extract(), last seen: once per call event

    def expected_call_s(self) -> float:
        """One call event of one call, as the engine sees it (extract and overhead too)."""
        return statistics.median(self.warm_s) if self.warm_s else self.first_s

    def expected_batch_s(self, k: int) -> float:
        """A call event of ``k`` calls: k times a one-call event without its extract() (the
        call with its fresh data copy and the protocol), plus one extract()."""
        extract_s = self.extract_ns / 1e9
        return k * max(self.expected_call_s() - extract_s, 0.0) + extract_s


class _BudgetOut(Exception):
    """A call exceeded a timeout that the budget had lowered: the budget ran out."""

    def __init__(self, side: Side) -> None:
        super().__init__(f"side {side}: the budget ran out during a call")
        self.side: Side = side


class _Measurement:
    def __init__(
        self,
        make_worker: Callable[[Side, int], Worker],
        settings: SpeedSettings,
        budget_s: float,
        outdir: Path,
        rng_seed: int,
    ) -> None:
        self.make_worker = make_worker
        self.settings = settings
        self.budget_s = budget_s
        self.side_budget_s = budget_s / 2
        self.outdir = Path(outdir)
        self.rng_seed = rng_seed
        self.order = random.Random(rng_seed)
        self.deadline = time.monotonic() + budget_s
        self.pairs = settings.pairs
        self.warmups = settings.warmups
        self.min_rounds = settings.min_rounds
        self.reduced = False
        self.exhausted = False
        self.stop_s = 0.0  # the longest time stopping a pair's workers took so far
        self.stop_errors: list[dict] = []
        self.logs = {s: _SideLog() for s in SIDES}
        # per pair, each round's log ratio of B's time to A's: the stopping rule's input
        self.log_ratios: list[list[float]] = []

    # -- budget -----------------------------------------------------------------

    def left(self) -> float:
        return self.deadline - time.monotonic()

    def fits(self, expected_s: float, until: float | None = None) -> bool:
        end = self.deadline if until is None else until
        return time.monotonic() + HEADROOM * expected_s <= end

    def timeout(self, batch_ns: float) -> tuple[float, bool]:
        """The timeout for a batch, and whether the budget lowered it.

        The budget cap leaves room to stop the pair: it is the time left less
        ``HEADROOM x stop_s``, but at least ``MIN_CAPPED_TIMEOUT_S``.
        """
        full = max(TIMEOUT_FLOOR_S, TIMEOUT_FACTOR * batch_ns / 1e9)
        cap = max(self.left() - HEADROOM * self.stop_s, MIN_CAPPED_TIMEOUT_S)
        return min(full, cap), cap < full

    def pause(self) -> None:
        if self.settings.pause_s > 0:
            time.sleep(self.settings.pause_s)

    # -- protocol ---------------------------------------------------------------

    def run(self) -> SpeedResult:
        cost: tuple[float, float] | None = None  # (setup, round) seconds of the last pair
        p = 0
        while p < self.pairs:
            if cost is not None and not self.fits(sum(cost)):
                self.exhausted = True
                break
            cost = self.pair(p)
            p += 1
        return self.result()

    def pair(self, p: int) -> tuple[float, float]:
        """Run pair ``p``; return its fixed cost (setup and stop) and typical round, in s."""
        t0 = time.monotonic()
        workers: dict[Side, Worker] = {}
        self.log_ratios.append([])
        setup_s = round_s = 0.0
        ok = False
        try:
            for side in SIDES:
                with _tag(side):
                    workers[side] = self.make_worker(side, p)
            st = {side: _PairSide(workers[side]) for side in SIDES}
            order = self.order.sample(SIDES, 2)
            for side in order:
                with _tag(side):
                    st[side].ready = workers[side].start(self.side_budget_s)
            for side in order:
                self.first_call(p, side, st[side])
            try:
                self.warm_up(order, st)
                for side in SIDES:
                    self.calibrate(side, st[side])
                setup_s = time.monotonic() - t0
                round_s = self.rounds(p, setup_s + self.stop_s, st)
            except _BudgetOut as out:
                # The call ran into the end of the budget, not into its own timeout: keep
                # what was measured, kill that worker and run no further pair.
                workers[out.side].kill_tree()
                self.exhausted = True
                self.pairs = p + 1
            ok = True
        finally:
            t_stop = time.monotonic()
            self.stop(p, workers, ok)
            self.stop_s = max(self.stop_s, time.monotonic() - t_stop)
        return setup_s + self.stop_s, round_s

    def call(
        self,
        side: Side,
        ps: _PairSide,
        n: int,
        save: Path | None,
        timeout_s: float,
        capped: bool = False,
    ) -> tuple[CallResult, float]:
        """One call. A timeout that the budget lowered is ``_BudgetOut``."""
        t0 = time.monotonic()
        try:
            with _tag(side):
                res = ps.worker.call(n, save=save, timeout_s=timeout_s)
        except WorkerTimeout:
            if capped:
                raise _BudgetOut(side) from None
            raise
        elapsed = time.monotonic() - t0
        ps.extract_ns = res.extract_ns or 0
        return res, elapsed

    def first_call(self, p: int, side: Side, ps: _PairSide) -> None:
        save = self.outdir / side / f"p{p}" / "out" / "first"  # raw's process layout
        res, elapsed = self.call(side, ps, 1, save, self.side_budget_s)
        ps.first_ns, ps.first_s = res.wall_ns, elapsed
        if res.wall_ns / 1e9 > self.budget_s * REDUCE_FRACTION and not self.reduced:
            self.reduced = True
            self.warmups = min(self.warmups, REDUCED_WARMUPS)
            self.pairs = min(self.pairs, p + REDUCED_PAIRS)
            self.min_rounds = min(self.min_rounds, REDUCED_MIN_ROUNDS)

    def warm_up(self, order: list[Side], st: dict[Side, _PairSide]) -> None:
        for _ in range(self.warmups):
            for side in order:
                ps = st[side]
                if not self.fits(ps.expected_call_s()):
                    self.exhausted = True
                    return
                typical_ns = statistics.median(ps.warm_ns) if ps.warm_ns else ps.first_ns
                timeout = self.timeout(typical_ns + ps.extract_ns)
                res, elapsed = self.call(side, ps, 1, None, *timeout)
                ps.warm_ns.append(res.wall_ns)
                ps.warm_s.append(elapsed)

    def calibrate(self, side: Side, ps: _PairSide) -> None:
        """k for the side's samples, at most the worker's ``batch_cap`` (the fresh copies
        of the data a batch holds must fit in memory)."""
        assert ps.ready is not None
        ps.per_call_ns = statistics.median(ps.warm_ns) if ps.warm_ns else float(ps.first_ns)
        ps.k = calibrate_k(
            round(ps.per_call_ns),
            ps.ready.timer_resolution_ns,
            self.settings.min_sample_ns,
            self.settings.resolution_factor,
        )
        log = self.logs[side]
        cap = ps.worker.batch_cap
        log.k_cap = cap
        if cap is not None and ps.k > cap:
            ps.k, log.k_capped = cap, True
        log.ks.append(ps.k)

    def share_end(self, p: int, fixed_s: float, round_s: float) -> float:
        """When this pair's rounds must end; may lower the number of pairs.

        The time left, less this pair's stop and each later pair's fixed cost (setup and
        stop, ``fixed_s``), all with headroom, is split equally between the pairs left.
        """
        left = self.left() - HEADROOM * self.stop_s
        m = self.pairs - p  # pairs still to run, this one included

        def share(m: int) -> float:
            return (left - (m - 1) * HEADROOM * fixed_s) / m

        while m > 1 and share(m) < HEADROOM * round_s * self.min_rounds:
            m -= 1
        if p + m < self.pairs:
            self.pairs = p + m
            self.exhausted = True
        return time.monotonic() + share(m)

    def converged(self, logs: list[float]) -> bool:
        """The t half-width of the pair's log ratios is below the target."""
        n = len(logs)
        if n < 2:
            return False
        halfwidth = t975(n - 1) * statistics.stdev(logs) / math.sqrt(n)
        return halfwidth < self.settings.target_halfwidth

    def rounds(self, p: int, fixed_s: float, st: dict[Side, _PairSide]) -> float:
        """Run the pair's rounds; return the typical round duration (s)."""
        logs = self.log_ratios[p]
        pause = self.settings.pause_s
        expected = sum(ps.expected_batch_s(ps.k) + pause for ps in st.values())
        end = self.share_end(p, fixed_s, expected)
        durations: list[float] = []
        self.pause()  # no timed call starts right after the other side's call
        while True:
            if durations:
                expected = statistics.median(durations)
            if len(logs) >= self.min_rounds and self.converged(logs):
                break
            if self.settings.max_rounds is not None and len(logs) >= self.settings.max_rounds:
                break
            if not self.fits(expected, end):
                self.exhausted = True
                break
            t0 = time.monotonic()
            per_call: dict[Side, float] = {}
            for side in self.order.sample(SIDES, 2):
                ps = st[side]
                if not self.fits(ps.expected_batch_s(ps.k)):
                    break
                batch_ns = ps.k * ps.per_call_ns + ps.extract_ns
                res, _ = self.call(side, ps, ps.k, None, *self.timeout(batch_ns))
                self.pause()
                self.logs[side].sample(res, ps.k)
                per_call[side] = max(res.wall_ns, 1) / ps.k
            if len(per_call) < 2:  # the budget ran out mid-round: do not count it
                self.exhausted = True
                break
            logs.append(math.log(per_call["b"] / per_call["a"]))
            durations.append(time.monotonic() - t0)
        return expected

    def stop(self, p: int, workers: dict[Side, Worker], ok: bool) -> None:
        """Stop every worker, killing any whose stop fails.

        After a successful pair a failed stop is recorded in ``stop_errors`` and the
        measurement stands; while an exception propagates, stop failures are ignored so
        they never mask it.
        """
        for side, worker in workers.items():
            try:
                worker.stop()
            except Exception as exc:
                with suppress(Exception):
                    worker.kill_tree()
                if ok:
                    message = f"{type(exc).__name__}: {exc}"
                    self.stop_errors.append({"side": side, "pair": p, "message": message})

    def result(self) -> SpeedResult:
        s = self.settings
        protocol = {
            "warmups": self.warmups,
            "min_rounds": self.min_rounds,
            "max_rounds": s.max_rounds,
            "target_halfwidth": s.target_halfwidth,
            "pause_s": s.pause_s,
            "min_sample_ns": s.min_sample_ns,
            "resolution_factor": s.resolution_factor,
            "budget_s": self.budget_s,
            "rng_seed": self.rng_seed,
            "reduced": self.reduced,
            "budget_exhausted": self.exhausted,
            "batch_k": {side: list(self.logs[side].ks) for side in SIDES},
            # the most copies of the data a batch may hold (None: no cap), and whether it
            # lowered k (worker.batch_cap)
            "batch_k_cap": {side: self.logs[side].k_cap for side in SIDES},
            "batch_k_capped": {side: self.logs[side].k_capped for side in SIDES},
            "stop_errors": list(self.stop_errors),
        }
        return SpeedResult(
            pairs=sum(1 for logs in self.log_ratios if logs),
            rounds=[len(logs) for logs in self.log_ratios],
            a=self.logs["a"].speed(),
            b=self.logs["b"].speed(),
            protocol=protocol,
        )


def measure(
    make_worker: Callable[[Literal["a", "b"], int], Worker],
    *,
    settings: SpeedSettings,
    budget_s: float,
    outdir: Path,
    rng_seed: int = 0,
) -> SpeedResult:
    """Time both sides' calls (see the module docstring for the protocol).

    ``make_worker(side, pair)`` returns an un-started Worker with its own workdir and echo
    directory; ``measure`` starts and stops it. The first call of each process is saved to
    ``outdir/<side>/p<pair>/out/first``.
    """
    return _Measurement(make_worker, settings, budget_s, outdir, rng_seed).run()
