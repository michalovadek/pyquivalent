"""Seeded random stream built only on NumPy's raw PCG64 bit stream.

NEP 19 guarantees the PCG64 raw output is stable, so every transform here is
our own and generated data is reproducible forever. Every method consumes a
deterministic number of raw 64-bit draws, stated in its docstring.
"""

from __future__ import annotations

import math

import numpy as np

_TWO_NEG_53 = 2.0**-53
_POISSON_NORMAL_ABOVE = 1000.0


class Stream:
    """A seeded stream of random variates drawn from PCG64 raw output."""

    def __init__(self, seed: int) -> None:
        self._bg = np.random.PCG64(seed)

    def _raw(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.empty(0, dtype=np.uint64)
        return self._bg.random_raw(n)

    def uniform(self, n: int) -> np.ndarray:
        """Float64 uniforms in (0, 1). Consumes exactly ``n`` raw draws."""
        raw = self._raw(n)
        return ((raw >> np.uint64(11)).astype(np.float64) + 0.5) * _TWO_NEG_53

    def normal(self, n: int) -> np.ndarray:
        """Standard normals by Box-Muller.

        Consumes ``2 * ceil(n / 2)`` raw draws (one pair per two variates).
        """
        m = (n + 1) // 2
        u = self.uniform(2 * m)
        r = np.sqrt(-2.0 * np.log(u[:m]))
        theta = 2.0 * math.pi * u[m:]
        out = np.empty(2 * m, dtype=np.float64)
        out[0::2] = r * np.cos(theta)
        out[1::2] = r * np.sin(theta)
        return out[:n]

    def student_t(self, n: int, df: int) -> np.ndarray:
        """Student t, ``normal / sqrt(chi2 / df)``; integer ``df <= 30``.

        chi2 is a sum of ``df`` squared normals. Consumes
        ``(1 + df) * 2 * ceil(n / 2)`` raw draws.
        """
        if int(df) != df or not 1 <= df <= 30:
            raise ValueError("df must be an integer in 1..30")
        z = self.normal(n)
        chi2 = np.zeros(n, dtype=np.float64)
        for _ in range(int(df)):
            chi2 += self.normal(n) ** 2
        return z / np.sqrt(chi2 / df)

    def skewed(self, n: int, alpha: float) -> np.ndarray:
        """Skew-normal: ``delta*|z0| + sqrt(1-delta^2)*z1``.

        ``delta = alpha / sqrt(1 + alpha^2)``. Consumes ``4 * ceil(n / 2)``
        raw draws (two normal blocks).
        """
        delta = alpha / math.sqrt(1.0 + alpha * alpha)
        z0 = self.normal(n)
        z1 = self.normal(n)
        return delta * np.abs(z0) + math.sqrt(1.0 - delta * delta) * z1

    def bernoulli(self, p: np.ndarray | float, n: int | None = None) -> np.ndarray:
        """``uniform < p``. Consumes ``n`` raw draws (``n = p.size`` for arrays)."""
        parr = np.asarray(p, dtype=np.float64)
        if n is None:
            if parr.ndim == 0:
                raise ValueError("n is required when p is a scalar")
            n = parr.size
        return self.uniform(n) < parr

    def poisson(self, lam: np.ndarray) -> np.ndarray:
        """Poisson variates as int64.

        For ``lam <= 1000``: exactly one uniform per variate, inverted by
        sequential CDF search (scaled by ``exp(c)`` to avoid underflow for
        large ``lam``). For ``lam > 1000``: one normal per variate,
        ``round(lam + sqrt(lam) * z)`` floored at 0, drawn in pairs.

        Raw draws consumed: ``n_small + 2 * ceil(n_big / 2)`` where ``n_small``
        and ``n_big`` count the elements with ``lam <= 1000`` and ``> 1000``.
        The small-lambda uniforms are drawn first, then the normals.
        """
        lam = np.asarray(lam, dtype=np.float64)
        out = np.zeros(lam.shape, dtype=np.int64)
        flat_lam = lam.ravel()
        flat = out.ravel()
        big = flat_lam > _POISSON_NORMAL_ABOVE
        small_idx = np.flatnonzero(~big)
        big_idx = np.flatnonzero(big)

        if small_idx.size:
            u = self.uniform(small_idx.size)
            flat[small_idx] = _poisson_invert(flat_lam[small_idx], u)
        if big_idx.size:
            z = self.normal(big_idx.size)
            lb = flat_lam[big_idx]
            flat[big_idx] = np.maximum(np.rint(lb + np.sqrt(lb) * z), 0).astype(np.int64)
        return flat.reshape(lam.shape)

    def categorical(self, n: int, probs: list[float] | np.ndarray) -> np.ndarray:
        """Category codes (int32) by cumulative sums. Consumes ``n`` raw draws."""
        p = np.asarray(probs, dtype=np.float64)
        cum = np.cumsum(p / p.sum())
        codes = np.searchsorted(cum, self.uniform(n), side="right")
        return np.minimum(codes, len(p) - 1).astype(np.int32)


def _poisson_invert(lam: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inversion by sequential search, one uniform per variate."""
    # Scale pmf and target by exp(c) so exp(-lam + c) cannot underflow.
    c = np.maximum(lam - 700.0, 0.0)
    scale = np.exp(c)
    target = u * scale
    p = np.exp(-lam + c)
    cdf = p.copy()
    k = np.zeros(lam.shape, dtype=np.int64)
    cap = (lam + 40.0 * np.sqrt(lam + 1.0) + 100.0).astype(np.int64)
    active = np.flatnonzero((target > cdf) & (k < cap))
    step = 0
    while active.size:
        step += 1
        p[active] *= lam[active] / step
        cdf[active] += p[active]
        k[active] = step
        active = active[(target[active] > cdf[active]) & (k[active] < cap[active])]
    return k


def quantize(x: np.ndarray, sig: int = 10) -> np.ndarray:
    """Round to ``sig`` significant digits via decimal string formatting.

    Exact and platform independent (unlike ``np.round``). Zeros and
    non-finite values pass through unchanged; dtype is float64.
    """
    arr = np.asarray(x, dtype=np.float64)
    out = arr.copy()
    mask = np.isfinite(arr) & (arr != 0.0)
    if mask.any():
        out[mask] = np.char.mod(f"%.{sig - 1}e", arr[mask]).astype(np.float64)
    return out
