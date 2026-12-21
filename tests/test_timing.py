"""Speed measurement: calibration, intervals, reading, and the measure() protocol."""

from __future__ import annotations

import math
import os
import sys
import textwrap
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pyquivalent.timing as timing_mod
from pyquivalent.config import SpeedSettings
from pyquivalent.frame import write_frame
from pyquivalent.generators import generate
from pyquivalent.speedstats import K_CAP, calibrate_k, pair_t_ci, reading, t975
from pyquivalent.timing import measure
from pyquivalent.worker import (
    CallResult,
    Launch,
    Ready,
    Worker,
    WorkerCrashed,
    WorkerError,
    WorkerTimeout,
)

# -- pure functions -----------------------------------------------------------------


def test_calibrate_k() -> None:
    assert calibrate_k(1_000_000, 100, 10_000_000, 100) == 10
    assert calibrate_k(50_000_000, 100, 10_000_000, 100) == 1
    # a coarse timer dominates the minimum sample: 100 x 200 us = 20 ms -> 20 calls of 1 ms
    assert calibrate_k(1_000_000, 200_000, 10_000_000, 100) == 20
    # rounding up, a zero-length call and the cap
    assert calibrate_k(3_000_000, 100, 10_000_000, 100) == 4
    assert calibrate_k(0, 100, 10_000_000, 100) == 10_000
    assert calibrate_k(10, 100, 10_000_000, 100) == 10_000


def test_reading() -> None:
    # the ratio is B / A: above 1 means B takes longer, so A is faster
    assert reading((1.1, 1.3)) == "a_faster"
    assert reading((0.7, 0.9)) == "b_faster"
    assert reading((0.9, 1.1)) == "indistinguishable"
    assert reading((1.0, 1.2)) == "indistinguishable"
    assert reading((0.8, 1.0)) == "indistinguishable"
    assert reading((math.nan, math.nan)) == "indistinguishable"


def _t_coverage(t: float, df: int) -> float:
    """P(|T| <= t) for Student's t with df degrees of freedom, by numerical integration."""
    x = np.linspace(0.0, t, 400_001)
    c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    f = np.exp(c - (df + 1) / 2 * np.log1p(x * x / df))
    return 2 * float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(x)))


def test_t975_table_gives_95_percent_coverage() -> None:
    # each tabulated quantile must cover exactly 95% of the Student t density
    for df in range(1, 31):
        assert _t_coverage(t975(df), df) == pytest.approx(0.95, abs=1e-7), df
    with pytest.raises(ValueError):
        t975(0)


def test_t975_beyond_the_table() -> None:
    # Above df 30 the Cornish-Fisher expansion z + (z^3 + z) / (4 df) takes over: close to
    # 95% coverage, continuous and decreasing across the end of the table, tending to z.
    for df in (31, 32, 40, 60, 120, 1000):
        assert _t_coverage(t975(df), df) == pytest.approx(0.95, abs=5e-4), df
    assert t975(30) > t975(31) > t975(32) > 1.959963984540054
    assert t975(30) - t975(31) < 0.01 and t975(31) - t975(32) < 0.01
    assert t975(60) == pytest.approx(2.000298, abs=1e-3)  # textbook t(0.975, 60)
    assert t975(10**6) == pytest.approx(1.959963984540054, abs=1e-5)


def test_pair_t_ci_exact_on_pair_means() -> None:
    # Pair means of the log ratios are 0, 0.1 and 0.2, whatever the number of rounds:
    # centre 0.1, sd 0.1, se 0.1 / sqrt(3), t(0.975, 2) = 4.302652730.
    pairs = [[1.0] * 5, [math.exp(0.1)] * 2, [math.exp(0.2)] * 9]
    ratio, ci, basis = pair_t_ci(pairs)
    assert basis == "pairs"
    assert ratio == pytest.approx(1.1051709180756477, rel=1e-12)  # exp(0.1): pairs weigh equally
    assert ci == pytest.approx((0.8620743396105227, 1.4168183670934786), rel=1e-9)
    # pairs without rounds do not count
    assert pair_t_ci([*pairs, []]) == (ratio, ci, basis)


def test_pair_t_ci_single_pair_uses_rounds() -> None:
    # One pair: a t-interval over its rounds. Logs 0, .1, .2, .3: centre .15,
    # sd 0.12909944, n 4, t(0.975, 3) = 3.182446305.
    rounds = [math.exp(x) for x in (0.0, 0.1, 0.2, 0.3)]
    ratio, ci, basis = pair_t_ci([[], rounds])
    assert basis == "rounds"
    assert ratio == pytest.approx(1.161834242728283, rel=1e-12)
    assert ci == pytest.approx((0.9460820068761058, 1.426788373275525), rel=1e-9)
    # with a between-process allowance tau0 = 0.03 the half-width becomes
    # sqrt(t_part^2 + (1.96 x 0.03)^2); the centre stays
    ratio2, ci, basis = pair_t_ci([rounds], process_allowance=0.03)
    assert ratio2 == ratio and basis == "rounds"
    assert ci == pytest.approx((0.9383092718835179, 1.438607555125572), rel=1e-9)
    # a single round has no spread to estimate
    ratio, ci, basis = pair_t_ci([[2.0]])
    assert ratio == pytest.approx(2.0) and basis == "rounds"
    assert all(math.isnan(x) for x in ci)


def test_pair_t_ci_edge_cases() -> None:
    ratio, ci, basis = pair_t_ci([[2.0, 2.0], [2.0, 2.0, 2.0]])
    assert ratio == pytest.approx(2.0) and ci == pytest.approx((2.0, 2.0)) and basis == "pairs"
    with pytest.raises(ValueError):
        pair_t_ci([])
    with pytest.raises(ValueError):
        pair_t_ci([[], []])
    with pytest.raises(ValueError):
        pair_t_ci([[1.0, 0.0]])


def test_pair_t_ci_allowance_only_widens_single_pairs() -> None:
    pairs = [[1.0] * 5, [math.exp(0.1)] * 2, [math.exp(0.2)] * 9]
    assert pair_t_ci(pairs, process_allowance=0.03) == pair_t_ci(pairs)


def _single_pair_rounds(rng, log_ratio: float, tau: float, sigma: float) -> np.ndarray:
    """One process pair's rounds, drawn until measure()'s stop rule (5 rounds, t
    half-width below 0.02) is met."""
    shift = rng.normal(0.0, tau)
    logs: list[float] = []
    while True:
        logs.append(log_ratio + shift + rng.normal(0.0, sigma))
        n = len(logs)
        if n >= 5 and t975(n - 1) * np.std(logs, ddof=1) / math.sqrt(n) < 0.02:
            return np.exp(logs)


def test_single_pair_interval_allows_for_process_variation() -> None:
    # A vs A at P = 1, processes differing by tau = 1%: without an allowance the rounds
    # interval misreads about half the runs; with tau0 = 0.03 at most 10% may exclude 1.
    # A true 1.2x difference must still read a_faster.
    rng = np.random.default_rng(11)
    excluded = 0
    for _ in range(200):
        _, ci, basis = pair_t_ci(
            [_single_pair_rounds(rng, 0.0, 0.01, 0.01)], process_allowance=0.03
        )
        excluded += reading(ci) != "indistinguishable"
    assert basis == "rounds"
    assert excluded / 200 <= 0.10
    for _ in range(200):
        rounds = _single_pair_rounds(rng, math.log(1.2), 0.01, 0.01)
        _, ci, _ = pair_t_ci([rounds], process_allowance=0.03)
        assert reading(ci) == "a_faster"


def test_pair_t_ci_is_calibrated_with_few_pairs() -> None:
    # A vs A with between-process variation (tau) as large as the round noise (sigma): the
    # interval should exclude 1 in about 5% of runs. 200 seeded runs at P = 3.
    rng = np.random.default_rng(2026)
    tau = sigma = 0.01
    excluded = 0
    for _ in range(200):
        pairs = [np.exp(rng.normal(0.0, tau) + rng.normal(0.0, sigma, size=10)) for _ in range(3)]
        _, (lo, hi), _ = pair_t_ci(pairs)
        excluded += lo > 1 or hi < 1
    assert excluded / 200 <= 0.10


# -- measure() with in-process fake workers -----------------------------------------
#
# Real workers are subprocesses: slow to start and unable to report chosen timings. The
# fake mirrors the Worker interface (start/call/stop/kill_tree with full Ready and
# CallResult values) so the protocol itself can be checked quickly and exactly. Tests about
# the budget also replace the clock: `timing.time` becomes a VirtualClock whose time moves
# only when a fake "sleeps", so the outcome does not depend on how loaded the machine is.


class VirtualClock:
    """Stands in for the ``time`` module inside ``pyquivalent.timing``."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += max(s, 0.0)


@pytest.fixture
def clock(monkeypatch) -> VirtualClock:
    c = VirtualClock()
    monkeypatch.setattr(timing_mod, "time", c)
    return c


@dataclass
class Fake:
    side: str
    pair: int
    log: list
    per_call_ns: int = 1_000_000  # what the harness reports per call
    sleep_s: float = 0.0  # time spent per call of a batch
    start_sleep_s: float = 0.0
    stop_sleep_s: float = 0.0
    cpu_res_ns: int = 100
    fail_at: tuple[str, int] | None = None  # ("start", 0) or ("call", <call number>)
    exc: type[Exception] = WorkerError
    stall_at: int | None = None  # this call takes stall_s instead of sleep_s * n
    stall_pair: int | None = None  # ... only in this pair, if given
    stall_s: float = 0.0
    variant_at: int | None = None
    noisy: bool = False
    factors: tuple[float, ...] = ()  # per-call multipliers, indexed by call number
    batch_cap: int | None = None  # as Worker.batch_cap: copies a batch may hold
    extract_ns: int | None = None  # what the harness reports for the code's extract()
    extract_sleep_s: float = 0.0  # time extract() takes, once per call event
    clock: Any = time
    calls: list = field(default_factory=list)
    started: bool = False
    stopped: bool = False
    killed: bool = False

    def _fail(self) -> None:
        if self.exc is WorkerError:
            raise WorkerError("call", "exception", f"boom {self.side}")
        raise self.exc(f"boom {self.side}")

    def start(self, timeout_s: float) -> Ready:
        self.log.append((self.side, self.pair, "start", timeout_s))
        if self.fail_at == ("start", 0):
            self._fail()
        self.clock.sleep(self.start_sleep_s)
        self.started = True
        return Ready("3.13.0", {"wall": 100, "cpu": self.cpu_res_ns}, 10, 20, 30)

    def call(self, n: int, *, save: Path | None, timeout_s: float) -> CallResult:
        assert self.started and not self.stopped and not self.killed
        number = len(self.calls) + 1
        self.calls.append({"n": n, "save": save, "timeout_s": timeout_s})
        self.log.append((self.side, self.pair, "call", number))
        if self.fail_at == ("call", number):
            self._fail()
        stall = number == self.stall_at and self.stall_pair in (None, self.pair)
        duration = (self.stall_s if stall else self.sleep_s * n) + self.extract_sleep_s
        if duration > timeout_s:  # as Worker does: wait out the timeout, kill, raise
            self.clock.sleep(timeout_s)
            self.killed = True
            raise WorkerTimeout(f"call timed out after {timeout_s} s")
        self.clock.sleep(duration)
        if save is not None:
            save.mkdir(parents=True, exist_ok=True)
            (save / "outputs.json").write_text("{}", encoding="utf-8")
        per_call = self.per_call_ns
        if self.noisy:
            phase = 1.0 if self.side == "b" else 0.0  # sides must not vary in step
            per_call = int(per_call * (1.0 + 0.4 * math.sin(number * 1.7 + phase)))
        if self.factors:
            per_call = int(per_call * self.factors[number % len(self.factors)])
        variant = None
        if self.variant_at == number:
            variant = f"{self.side}/p{self.pair}/variant_1"
        return CallResult(
            n=n,
            wall_ns=n * per_call,
            cpu_ns=n * per_call // 2,
            same_as_first=variant is None,
            variant_dir=variant,
            modified_input=(self.side == "b") if number == 1 else None,
            extract_ns=self.extract_ns,
        )

    def stop(self) -> None:
        self.log.append((self.side, self.pair, "stop"))
        self.clock.sleep(self.stop_sleep_s)
        self.stopped = True

    def kill_tree(self) -> None:
        self.killed = True


class Factory:
    def __init__(self, clock: VirtualClock | None = None, **per_side) -> None:
        self.clock = clock
        self.per_side = per_side  # "a" / "b" -> dict of Fake fields
        self.log: list = []
        self.made: list[Fake] = []

    def __call__(self, side, pair):
        extra = {"clock": self.clock} if self.clock is not None else {}
        fake = Fake(side, pair, self.log, **extra, **self.per_side.get(side, {}))
        self.made.append(fake)
        return fake

    def fake(self, side: str, pair: int) -> Fake:
        return next(f for f in self.made if f.side == side and f.pair == pair)


FAST = SpeedSettings(pairs=2, warmups=2, min_rounds=4, pause_s=0.0)


def test_measure_ratio_and_record(tmp_path: Path) -> None:
    # A: 1 ms per call -> k = 10; B: 3 ms per call -> k = ceil(10 / 3) = 4. B/A = 3 exactly.
    make = Factory(a={"per_call_ns": 1_000_000}, b={"per_call_ns": 3_000_000})
    res = measure(make, settings=FAST, budget_s=100, outdir=tmp_path)

    assert res.ratio == pytest.approx(3.0)
    assert res.ci95 == pytest.approx((3.0, 3.0))
    assert res.reading == "a_faster"
    # constant ratios converge as soon as min_rounds is reached
    assert res.pairs == 2 and res.rounds == [4, 4]

    assert res.a.batch_k == 10 and res.b.batch_k == 4
    assert res.a.per_call_ns == [1_000_000.0] * 8
    assert res.b.per_call_ns == [3_000_000.0] * 8
    # 10 ms samples against a 100 ns CPU timer: long enough for a CPU/wall ratio
    assert res.a.cpu_wall == pytest.approx(0.5)

    assert res.protocol["reduced"] is False
    assert res.protocol["pairs"] == 2 and res.protocol["warmups"] == 2
    assert res.protocol["min_rounds"] == 4
    assert res.protocol["budget_exhausted"] is False
    assert res.protocol["ci_basis"] == "pairs"
    assert res.protocol["stop_errors"] == []

    for fake in make.made:
        assert fake.stopped and not fake.killed
        # first call saved, then 2 warm-ups, then 4 samples of k calls
        k = 10 if fake.side == "a" else 4
        assert [c["n"] for c in fake.calls] == [1, 1, 1, k, k, k, k]
        assert fake.calls[0]["save"] == tmp_path / fake.side / f"p{fake.pair}" / "out" / "first"
        assert all(c["save"] is None for c in fake.calls[1:])
        assert (tmp_path / fake.side / f"p{fake.pair}" / "out" / "first" / "outputs.json").exists()


def test_measure_pauses_only_before_timed_calls(tmp_path: Path, clock: VirtualClock) -> None:
    # One pair, 2 warm-ups, 2 rounds: one pause before the rounds and one after each of the
    # 4 timed calls, none after the saved first calls or the warm-ups.
    settings = SpeedSettings(pairs=1, warmups=2, min_rounds=2, max_rounds=2, pause_s=0.0)
    t0 = clock.now
    measure(Factory(clock), settings=settings, budget_s=100, outdir=tmp_path / "none")
    plain = clock.now - t0
    t0 = clock.now
    paused = replace(settings, pause_s=0.25)
    measure(Factory(clock), settings=paused, budget_s=100, outdir=tmp_path / "paused")
    assert clock.now - t0 - plain == pytest.approx(5 * 0.25)


def test_measure_stops_on_the_t_halfwidth(tmp_path: Path) -> None:
    # B's per-call time alternates 2 ms x e^(+-0.03) by call number, so the log ratios
    # alternate log 2 +- 0.03. The t half-width t(n-1) sd / sqrt(n) first drops below 0.02
    # at n = 12 (n = 11: 0.0211, n = 12: 0.0199); a normal 1.96 rule would stop at 10.
    factors = (math.exp(0.03), math.exp(-0.03))
    make = Factory(b={"per_call_ns": 2_000_000, "factors": factors})
    settings = SpeedSettings(pairs=1, warmups=2, min_rounds=2, pause_s=0.0)
    res = measure(make, settings=settings, budget_s=100, outdir=tmp_path)
    assert res.rounds == [12]
    assert res.protocol["budget_exhausted"] is False
    assert res.protocol["max_rounds"] is None
    assert res.ratio == pytest.approx(2.0, rel=1e-3)


def test_measure_stops_at_max_rounds(tmp_path: Path) -> None:
    # The same noise as above would need 12 rounds; max_rounds = 5 stops the pair at 5,
    # with the wider interval that leaves, and the budget is not what stopped it.
    factors = (math.exp(0.03), math.exp(-0.03))
    make = Factory(b={"per_call_ns": 2_000_000, "factors": factors})
    settings = SpeedSettings(pairs=1, warmups=2, min_rounds=2, max_rounds=5, pause_s=0.0)
    res = measure(make, settings=settings, budget_s=100, outdir=tmp_path)
    assert res.rounds == [5]
    assert res.protocol["budget_exhausted"] is False
    assert res.protocol["max_rounds"] == 5


def test_measure_cpu_wall_needs_long_samples(tmp_path: Path) -> None:
    # 10 ms samples, 15.6 ms CPU timer (Windows): far below 50 x resolution
    make = Factory(a={"cpu_res_ns": 15_600_000}, b={"cpu_res_ns": 15_600_000})
    res = measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert res.a.cpu_wall is None and res.b.cpu_wall is None


def test_measure_alternates_in_seeded_random_order(tmp_path: Path) -> None:
    def run(seed: int) -> list:
        make = Factory()
        measure(make, settings=FAST, budget_s=100, outdir=tmp_path / str(seed), rng_seed=seed)
        return make.log

    def rounds(log: list, pair: int) -> list[tuple[str, ...]]:
        # calls after the first call and the 2 warm-ups are samples, in rounds of two
        samples = [s for s, p, what, *rest in log if what == "call" and p == pair and rest[0] > 3]
        return [tuple(samples[i : i + 2]) for i in range(0, len(samples), 2)]

    def starts(log: list) -> tuple[str, ...]:
        return tuple(s for s, p, what, *_ in log if what == "start" and p == 0)

    logs = [run(seed) for seed in range(8)]
    assert run(0) == logs[0]
    for log in logs:
        for pair in (0, 1):
            assert len(rounds(log, pair)) == 4
            assert all(sorted(r) == ["a", "b"] for r in rounds(log, pair))
    round_orders = {r for log in logs for r in rounds(log, 0)}
    assert round_orders == {("a", "b"), ("b", "a")}
    assert {starts(log) for log in logs} == {("a", "b"), ("b", "a")}


def test_measure_timeouts(tmp_path: Path, clock: VirtualClock) -> None:
    make = Factory(clock)
    measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    # starting and the first call get the side's share of the budget
    starts = [e[3] for e in make.log if e[2] == "start"]
    assert starts == [50.0] * 4
    fake = make.fake("a", 0)
    assert fake.calls[0]["timeout_s"] == 50.0
    # later calls get max(30, 20 x median warm-up) ...
    assert all(c["timeout_s"] == 30.0 for c in fake.calls[1:])

    make = Factory(clock)
    measure(make, settings=FAST, budget_s=10, outdir=tmp_path / "small")
    fake = make.fake("b", 1)
    assert fake.calls[0]["timeout_s"] == 5.0
    # ... capped by the remaining budget (no time passes on the virtual clock here)
    assert all(c["timeout_s"] == 10.0 for c in fake.calls[1:])


def test_measure_keeps_warm_extract_times(tmp_path: Path) -> None:
    make = Factory(a={"extract_ns": 2_000_000})
    res = measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert res.a.extract_ns == [2_000_000] * 8  # one per sample event, not the first calls
    assert res.b.extract_ns == []


def test_measure_timeouts_allow_for_extract(tmp_path: Path, clock: VirtualClock) -> None:
    # 1 ms calls, but extract() takes 2 s once per call event: 20 x 2 s = 40 s > 30 s
    make = Factory(clock, a={"extract_ns": 2_000_000_000})
    measure(make, settings=FAST, budget_s=1000, outdir=tmp_path)
    later = [c["timeout_s"] for c in make.fake("a", 0).calls[2:]]
    assert later and all(t >= 40.0 for t in later)
    assert all(c["timeout_s"] == 30.0 for c in make.fake("b", 0).calls[1:])


def test_measure_plans_one_extract_per_batch(tmp_path: Path, clock: VirtualClock) -> None:
    # 1 ms calls in batches of k = 10, and a 0.5 s extract() once per batch: a round takes
    # about 1 s, not 10 x 0.5 s, so the 4 rounds of both pairs fit a 40 s budget.
    side = {"sleep_s": 0.001, "per_call_ns": 1_000_000, "extract_ns": 500_000_000,
            "extract_sleep_s": 0.5}  # fmt: skip
    make = Factory(clock, a=side, b=side)
    res = measure(make, settings=FAST, budget_s=40, outdir=tmp_path)
    assert res.rounds == [4, 4] and res.protocol["budget_exhausted"] is False


def test_expected_batch_counts_each_calls_overhead_but_one_extract() -> None:
    # a call event's overhead (the fresh data copy, IPC) comes with every call of a batch;
    # extract() runs once per event
    from pyquivalent.timing import _PairSide

    ps = _PairSide(worker=None, first_ns=100_000, first_s=0.0021)  # type: ignore[arg-type]
    ps.extract_ns = 1_000_000  # 1 ms of the 2.1 ms event
    assert ps.expected_batch_s(1) == pytest.approx(0.0021)
    assert ps.expected_batch_s(100) == pytest.approx(100 * 0.0011 + 0.001)


def test_measure_long_calls_scale_the_timeout(tmp_path: Path) -> None:
    # 2 s per call: 20 x 2 s = 40 s > 30 s
    make = Factory(a={"per_call_ns": 2_000_000_000}, b={"per_call_ns": 2_000_000_000})
    settings = SpeedSettings(pairs=1, warmups=2, min_rounds=2, pause_s=0.0)
    measure(make, settings=settings, budget_s=1000, outdir=tmp_path)
    fake = make.fake("a", 0)
    assert fake.calls[-1]["timeout_s"] == pytest.approx(40.0)


def test_measure_reduced_protocol(tmp_path: Path, clock: VirtualClock) -> None:
    # first call 100 ms > budget_s / 20 = 50 ms
    make = Factory(clock, a={"per_call_ns": 100_000_000}, b={"per_call_ns": 20_000_000})
    settings = SpeedSettings(pairs=3, warmups=3, min_rounds=5, pause_s=0.0)
    res = measure(make, settings=settings, budget_s=1.0, outdir=tmp_path)
    assert res.protocol["reduced"] is True
    assert res.protocol["pairs"] == 1
    assert res.protocol["warmups"] == 1
    assert res.protocol["min_rounds"] == 3
    assert res.pairs == 1 and res.rounds == [3]
    assert [f.pair for f in make.made] == [0, 0]
    for fake in make.made:
        assert len(fake.calls) == 1 + 1 + 3
    assert res.ratio == pytest.approx(0.2)
    # a single pair: the interval comes from its rounds, widened by the default
    # between-process allowance 0.03 (constant rounds: half-width 1.96 x 0.03)
    assert res.protocol["ci_basis"] == "rounds"
    assert res.protocol["process_allowance"] == 0.03
    assert res.ci95 == pytest.approx((0.18857906587326473, 0.2121126213812203), rel=1e-9)


def test_measure_not_reduced_below_threshold(tmp_path: Path, clock: VirtualClock) -> None:
    # first call 40 ms < budget_s / 20 = 50 ms
    make = Factory(clock, a={"per_call_ns": 40_000_000}, b={"per_call_ns": 40_000_000})
    res = measure(make, settings=FAST, budget_s=1.0, outdir=tmp_path)
    assert res.protocol["reduced"] is False
    assert res.protocol["warmups"] == 2


def test_measure_stops_rounds_when_budget_runs_out(tmp_path: Path, clock: VirtualClock) -> None:
    # Noisy ratios never reach the target half-width, so only the budget stops the rounds.
    settings = SpeedSettings(pairs=2, warmups=1, min_rounds=3, pause_s=0.0)
    make = Factory(
        clock,
        a={"sleep_s": 0.02, "per_call_ns": 20_000_000, "noisy": True},
        b={"sleep_s": 0.02, "per_call_ns": 26_000_000, "noisy": True},
    )
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=2.0, outdir=tmp_path)
    assert clock.now - t0 <= 2.0
    assert res.protocol["budget_exhausted"] is True
    assert res.pairs == 2
    assert all(r >= 3 for r in res.rounds)
    # each pair gets about its share of the budget (about 22 rounds of 40 ms), not all of it
    assert abs(res.rounds[0] - res.rounds[1]) <= 3
    assert math.isfinite(res.ratio)
    assert all(f.stopped for f in make.made)


def test_measure_no_rounds_fit_the_budget(tmp_path: Path, clock: VirtualClock) -> None:
    settings = SpeedSettings(pairs=1, warmups=1, min_rounds=3, pause_s=0.0)
    side = {"sleep_s": 0.3, "per_call_ns": 300_000_000}
    make = Factory(clock, a=side, b=side)
    res = measure(make, settings=settings, budget_s=2.0, outdir=tmp_path)
    assert res.rounds == [0] and res.pairs == 0
    assert math.isnan(res.ratio)
    assert all(math.isnan(x) for x in res.ci95)
    assert res.reading == "indistinguishable"
    assert res.protocol["budget_exhausted"] is True
    assert res.protocol["pairs"] == 0 and res.protocol["ci_basis"] is None
    assert res.a.per_call_ns == [] and res.a.cpu_wall is None
    # the first output is still there for the comparison
    assert (tmp_path / "a" / "p0" / "out" / "first" / "outputs.json").exists()


def test_measure_budget_runs_out_mid_round(tmp_path: Path, clock: VirtualClock) -> None:
    # Both sides' second sample (call 4) takes 0.932 s, just inside its budget-capped
    # timeout (0.94 s), leaving 8 ms. Whichever side runs first in that round eats the
    # budget, so the other must not be called with no time left: the partial round is
    # dropped and the rounds stop, without a timeout.
    settings = SpeedSettings(pairs=1, warmups=1, min_rounds=1000, pause_s=0.0)
    side = {"sleep_s": 0.01, "per_call_ns": 10_000_000, "stall_at": 4, "stall_s": 0.932}
    make = Factory(clock, a=side, b=side)
    res = measure(make, settings=settings, budget_s=1.0, outdir=tmp_path)
    assert res.rounds == [1]
    assert res.protocol["budget_exhausted"] is True
    assert all(c["timeout_s"] > 0 for f in make.made for c in f.calls)
    assert sorted(len(f.calls) for f in make.made) == [3, 4]
    assert not any(f.killed for f in make.made)


@pytest.mark.parametrize(("stall_at", "rounds"), [(2, [0]), (5, [2])])
def test_measure_budget_capped_timeout_is_not_an_error(
    tmp_path: Path, clock: VirtualClock, stall_at: int, rounds: list[int]
) -> None:
    # A's call `stall_at` (2: first warm-up; 5: third sample) would take 100 s. Its timeout
    # is capped by the 5 s budget (below the 30 s floor), so the timeout means the budget
    # ran out: the pair ends, the partial round is dropped, and the result is returned.
    # (noisy ratios never converge; 2 pairs of at least 3 rounds fit the plan)
    settings = SpeedSettings(pairs=2, warmups=1, min_rounds=3, pause_s=0.0)
    side = {"sleep_s": 0.01, "per_call_ns": 10_000_000, "noisy": True}
    make = Factory(clock, a={**side, "stall_at": stall_at, "stall_s": 100.0}, b=side)
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=5.0, outdir=tmp_path)
    assert res.rounds == rounds
    assert res.protocol["budget_exhausted"] is True
    assert clock.now - t0 <= 5.0
    assert [f.pair for f in make.made] == [0, 0]  # no further pair
    assert make.fake("a", 0).killed and all(f.stopped for f in make.made)


def test_measure_capped_timeout_leaves_room_to_stop(tmp_path: Path, clock: VirtualClock) -> None:
    # Stopping a pair takes 1 s (measured in pair 0). In pair 1, A's call 5 stalls; its
    # budget-capped timeout must end 1.5 x 1 s before the deadline, so that stopping the
    # workers still fits in the budget.
    # (noisy ratios never converge, so only the budget ends the rounds)
    settings = SpeedSettings(pairs=2, warmups=1, min_rounds=3, pause_s=0.0)
    side = {"sleep_s": 0.01, "per_call_ns": 10_000_000, "noisy": True, "stop_sleep_s": 0.5}
    stall = {"stall_at": 5, "stall_s": 100.0, "stall_pair": 1}
    make = Factory(clock, a={**side, **stall}, b=side)
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=10.0, outdir=tmp_path)
    assert res.protocol["budget_exhausted"] is True
    assert len(res.rounds) == 2 and res.rounds[1] >= 1
    stalled = make.fake("a", 1)
    assert stalled.killed and len(stalled.calls) == 5
    assert clock.now - t0 <= 10.0


def test_measure_uncapped_timeout_raises(tmp_path: Path, clock: VirtualClock) -> None:
    # With 1000 s of budget the 30 s timeout is not capped: exceeding it is a real timeout.
    settings = SpeedSettings(pairs=2, warmups=1, min_rounds=1000, pause_s=0.0)
    side = {"sleep_s": 0.01, "per_call_ns": 10_000_000}
    make = Factory(clock, a={**side, "stall_at": 5, "stall_s": 100.0}, b=side)
    with pytest.raises(WorkerTimeout) as ei:
        measure(make, settings=settings, budget_s=1000.0, outdir=tmp_path)
    assert ei.value.side == "a"  # ty: ignore[missing-attribute]
    assert all(f.stopped for f in make.made)


def test_measure_skips_pairs_that_do_not_fit(tmp_path: Path, clock: VirtualClock) -> None:
    # Each pair spends 1.2 s starting and warming up; 3 s cannot hold 3 (or 2) pairs.
    settings = SpeedSettings(pairs=3, warmups=1, min_rounds=1, pause_s=0.0)
    side = {"start_sleep_s": 0.5, "sleep_s": 0.05, "per_call_ns": 50_000_000}
    make = Factory(clock, a=side, b=side)
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=3.0, outdir=tmp_path)
    assert clock.now - t0 <= 3.0
    assert res.protocol["reduced"] is False
    assert res.pairs == 1 and res.protocol["pairs"] == 1
    assert res.rounds == [2]  # one round has no spread, so the t rule needs two
    assert res.protocol["budget_exhausted"] is True
    assert len(make.made) == 2


def test_measure_counts_stop_time_in_the_pair_cost(tmp_path: Path, clock: VirtualClock) -> None:
    # Stopping takes 2 s per pair (1 s per worker), everything else is instant. A second
    # pair cannot fit in the 1 s left after the first, so it must not be started.
    settings = SpeedSettings(pairs=3, warmups=1, min_rounds=1, pause_s=0.0)
    make = Factory(clock, a={"stop_sleep_s": 1.0}, b={"stop_sleep_s": 1.0})
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=3.0, outdir=tmp_path)
    assert clock.now - t0 <= 3.0
    assert res.pairs == 1 and res.rounds == [2]
    assert res.protocol["budget_exhausted"] is True


def test_measure_reserves_stop_time_for_the_last_pair(tmp_path: Path, clock: VirtualClock) -> None:
    # Stopping takes 1 s per pair. Pair 0 measures it; pair 1's rounds must then leave
    # 1.5 x 1 s for its own stop, so the run ends within the budget (about 5.5 of 6 s).
    settings = SpeedSettings(pairs=2, warmups=1, min_rounds=3, pause_s=0.0)
    side = {"sleep_s": 0.02, "per_call_ns": 20_000_000, "noisy": True, "stop_sleep_s": 0.5}
    make = Factory(clock, a=side, b=side)
    t0 = clock.now
    res = measure(make, settings=settings, budget_s=6.0, outdir=tmp_path)
    assert res.pairs == 2
    assert clock.now - t0 <= 6.0


@pytest.mark.parametrize(("side", "exc"), [("a", WorkerError), ("b", WorkerCrashed)])
def test_measure_error_tags_side_and_stops_both(tmp_path: Path, side, exc) -> None:
    other = "b" if side == "a" else "a"
    make = Factory(**{side: {"fail_at": ("call", 3), "exc": exc}})
    with pytest.raises(exc) as ei:
        measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert getattr(ei.value, "side", None) == side
    assert [f.pair for f in make.made] == [0, 0]
    assert make.fake(side, 0).stopped and make.fake(other, 0).stopped


def test_measure_start_error_stops_the_other_side(tmp_path: Path) -> None:
    make = Factory(a={"fail_at": ("start", 0)})
    with pytest.raises(WorkerError) as ei:
        measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert ei.value.side == "a"  # ty: ignore[missing-attribute]
    assert all(f.stopped for f in make.made) and len(make.made) == 2


class BadStop(Fake):
    def stop(self) -> None:
        raise OSError("stop failed")


def test_measure_stops_both_when_stop_fails(tmp_path: Path) -> None:
    made: list[Fake] = []

    def make(side, pair):
        cls = BadStop if side == "a" else Fake
        made.append(cls(side, pair, [], fail_at=("call", 2) if side == "b" else None))
        return made[-1]

    with pytest.raises(WorkerError) as ei:
        measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert ei.value.side == "b"  # ty: ignore[missing-attribute]
    assert made[0].side == "a" and made[0].killed


def test_measure_keeps_result_when_stop_fails(tmp_path: Path) -> None:
    made: list[Fake] = []

    def make(side, pair):
        made.append((BadStop if side == "a" else Fake)(side, pair, []))
        return made[-1]

    res = measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert res.rounds == [4, 4] and res.ratio == pytest.approx(1.0)
    assert res.protocol["stop_errors"] == [
        {"side": "a", "pair": 0, "message": "OSError: stop failed"},
        {"side": "a", "pair": 1, "message": "OSError: stop failed"},
    ]
    assert all(f.killed for f in made if f.side == "a")


# -- measure() with real Python workers ---------------------------------------------

# Waits by spinning: sleep overshoots by a few ms on some systems (macOS runners), which
# pulls a 2x ratio towards 1.
WAIT = """
import time
def run(data):
    end = time.perf_counter() + {s}
    while time.perf_counter() < end:
        pass
    return {{"v": 1.0}}
"""


def _python_sides(tmp_path: Path, codes: dict[str, str]):
    data = tmp_path / "data"
    write_frame(generate("cross_section/v1", {}, 100, 1).frame, data)
    env = dict(os.environ, PYTHONUTF8="1")

    def make(side, pair):
        side_dir = tmp_path / "raw" / side / f"p{pair}"
        job = {
            "code": textwrap.dedent(codes[side]),
            "data_dir": str(data),
            "echo_dir": str(side_dir / "echo"),
            "frame": "pandas",
            "stochastic": False,
            "seed": 1,
        }
        launch = Launch("python", Path(sys.executable), env, tmp_path)
        return Worker(launch, job, tmp_path / "work" / side / f"p{pair}")

    return make


@pytest.mark.slow
def test_measure_detects_2x(tmp_path: Path) -> None:
    make = _python_sides(tmp_path, {"a": WAIT.format(s=0.02), "b": WAIT.format(s=0.04)})
    # one pair: its interval adds the between-process allowance and still excludes 1 at 2x
    settings = SpeedSettings(pairs=1, warmups=1, min_rounds=5, pause_s=0.0)
    t0 = time.monotonic()
    res = measure(make, settings=settings, budget_s=90, outdir=tmp_path / "out")
    print(
        f"2x: ratio={res.ratio:.3f} ci={res.ci95} rounds={res.rounds} "
        f"in {time.monotonic() - t0:.1f}s"
    )
    assert 1.7 <= res.ratio <= 2.3
    assert res.reading == "a_faster"
    assert res.pairs == 1 and all(r >= 5 for r in res.rounds)
    assert res.a.batch_k == 1 and res.b.batch_k == 1
    for side in "ab":
        assert (tmp_path / "out" / side / "p0" / "out" / "first" / "outputs.json").exists()


# ---------------------------------------------------------------- batch copies


def test_batch_cap() -> None:
    from pyquivalent.config import BATCH_COPY_BYTES
    from pyquivalent.worker import batch_cap

    assert BATCH_COPY_BYTES == 512 * 2**20
    assert batch_cap(30 * 10**6, "python", "pandas") == BATCH_COPY_BYTES // (30 * 10**6) == 17
    assert batch_cap(10**9, "python", "pandas") == 1  # never below one copy
    assert batch_cap(30 * 10**6, "r", None) == 17  # R copies with serialize()
    assert batch_cap(30 * 10**6, "python", "polars") is None  # clone shares buffers
    assert batch_cap(None, "python", "pandas") is None  # size unknown (an older job)
    assert batch_cap(0, "r", None) is None


def test_measure_caps_batches_by_data_size(tmp_path: Path) -> None:
    # 1 us per call asks for k = 10,000 copies; A's data allows 3, B has no cap
    make = Factory(a={"per_call_ns": 1_000, "batch_cap": 3}, b={"per_call_ns": 1_000})
    res = measure(make, settings=FAST, budget_s=100, outdir=tmp_path)
    assert res.protocol["batch_k_cap"] == {"a": 3, "b": None}
    assert res.protocol["batch_k_capped"] == {"a": True, "b": False}
    assert res.protocol["batch_k"]["a"] == [3, 3] and res.a.batch_k == 3
    assert res.b.batch_k == K_CAP
    assert all(c["n"] <= 3 for f in make.made if f.side == "a" for c in f.calls)
    # a cap above the calibrated k is recorded but does not bind
    loose = Factory(a={"per_call_ns": 1_000_000, "batch_cap": 50}, b={"per_call_ns": 1_000_000})
    res = measure(loose, settings=FAST, budget_s=100, outdir=tmp_path / "loose")
    assert res.protocol["batch_k_cap"] == {"a": 50, "b": None}
    assert res.protocol["batch_k_capped"] == {"a": False, "b": False}
    assert res.a.batch_k == 10
