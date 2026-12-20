"""The speed statistics: batch calibration, the estimate and its interval.

Pure functions, used by ``timing``; ``pair_t_ci`` says why the published interval is a
t-interval on pair means.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

K_CAP = 10_000
Z975 = 1.959963984540054  # the 0.975 quantile of the standard normal

# Two-sided 95% quantiles of Student's t, t(0.975, df) for df = 1..30 (1.96 above).
T975 = (
    12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
    2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
    2.200985160, 2.178812830, 2.160368656, 2.144786688, 2.131449546,
    2.119905299, 2.109815578, 2.100922040, 2.093024054, 2.085963447,
    2.079613845, 2.073873068, 2.068657610, 2.063898562, 2.059538553,
    2.055529439, 2.051830516, 2.048407142, 2.045229642, 2.042272456,
)  # fmt: skip


def calibrate_k(first_call_ns: int, resolution_ns: int, min_sample_ns: int, factor: int) -> int:
    """Calls per sample so that a sample lasts ``max(min_sample_ns, factor x resolution)``."""
    target = max(min_sample_ns, factor * resolution_ns)
    k = -(-target // max(first_call_ns, 1))  # integer ceiling
    return min(max(1, k), K_CAP)


def t975(df: int) -> float:
    """The 0.975 quantile of Student's t with ``df`` degrees of freedom.

    Exact (tabulated) for df 1-30; above, the Cornish-Fisher expansion
    ``z + (z^3 + z) / (4 df)``, which joins the table smoothly (coverage error below 4e-4)
    and tends to z = 1.95996.
    """
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    if df <= len(T975):
        return T975[df - 1]
    return Z975 + (Z975**3 + Z975) / (4 * df)


def _t_halfwidth(logs: np.ndarray) -> float:
    """Half-width of the 95% t-interval for the mean of ``logs``; inf below 2 values."""
    if logs.size < 2:
        return math.inf
    return t975(logs.size - 1) * float(logs.std(ddof=1)) / math.sqrt(logs.size)


def pair_t_ci(
    ratios_by_pair: Sequence[Sequence[float]],
    *,
    process_allowance: float = 0.0,
) -> tuple[float, tuple[float, float], str]:
    """The published speed estimate: ``(ratio, ci95, basis)``.

    With P ≥ 2 pairs that have rounds, each pair is summarised by the mean of its log
    ratios, m_j, and the pairs weigh equally: ``ratio = exp(mean(m_j))`` and
    ``ci95 = exp(mean(m_j) ± t(0.975, P-1) · sd(m_j) / sqrt(P))``; basis ``"pairs"``. With
    a single pair the interval is the same t-interval over its rounds (df = n-1); basis
    ``"rounds"``, and NaN bounds for a single round. A single pair's interval cannot see
    how much processes differ, so ``process_allowance`` (tau0, a log-scale sd) widens it:
    ``half = sqrt((t(0.975, n-1) · s / sqrt(n))^2 + (1.96 · tau0)^2)``. It does not apply
    to the ``"pairs"`` basis, whose spread already includes the processes.

    Why not the hierarchical bootstrap: intervals should exclude 1 in
    about 5% of A-vs-A runs. Most of the noise lives between processes, and with P = 1-3
    pairs a percentile bootstrap over pairs cannot see it, so its intervals excluded 1 in
    10-50% of simulated A-vs-A runs. The t-interval on pair means keeps the 5% for P ≥ 2.
    Without the allowance a ``"rounds"`` interval (P = 1) reflects only the noise within
    one process: with CPython processes differing by 1-3%, it misread 32-85% of simulated
    A-vs-A runs as a speed difference.
    """
    arrays = [np.asarray(r, dtype=float) for r in ratios_by_pair if len(r) > 0]
    if not arrays:
        raise ValueError("no ratios")
    if not all(np.all(np.isfinite(a) & (a > 0)) for a in arrays):
        raise ValueError("ratios must be positive and finite")
    if len(arrays) == 1:
        logs, basis = np.log(arrays[0]), "rounds"
    else:
        logs, basis = np.array([np.log(a).mean() for a in arrays]), "pairs"
    centre = float(logs.mean())
    half = _t_halfwidth(logs)
    if math.isinf(half):
        return math.exp(centre), (math.nan, math.nan), basis
    if basis == "rounds":
        half = math.hypot(half, 1.96 * process_allowance)
    return math.exp(centre), (math.exp(centre - half), math.exp(centre + half)), basis


def reading(ci: tuple[float, float]) -> Literal["a_faster", "b_faster", "indistinguishable"]:
    """The ratio is B over A: an interval above 1 means A is faster."""
    lo, hi = ci
    if lo > 1:
        return "a_faster"
    if hi < 1:
        return "b_faster"
    return "indistinguishable"
