"""``panel/v1`` generator: units nested in clusters, observed over periods.

Rows are ordered by unit then period. With ``R = size - singletons`` regular
rows, there are ``R // periods`` full units plus, if ``R % periods = r > 0``, one
partial unit with ``r`` rows. When ``r == 1`` the last full unit gives up one
row (``periods - 1``) and the partial unit has 2, so no regular unit is a
one-row unit (impossible only for ``periods == 2``, where the stray row is
dropped and ``size - 1`` rows result). ``attrition`` (unbalanced panels only)
drops each unit's rows from a random period onwards, which can leave fewer than
``size`` rows. ``singletons`` extra units are appended, one row each, in a
random period. Unit labels are ``u1..um`` in row order, with no gaps. Draws are
made on the full grid, so attrition and trimming never shift any random stream.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ..frame import Column, Frame
from .cross_section import Layout, build, check_size, stream_for, truth_frame
from .recipe import PANEL, Generated, RecipeError, validate


def generate(params: Any, size: int, seed: int) -> Generated:
    rec = validate(PANEL, params)
    check_size(size, seed)
    periods, k = rec["periods"], rec["singletons"]
    if k >= size:
        raise RecipeError(f"singletons ({k}) must be smaller than size ({size})")
    regular = size - k
    full, rem = divmod(regular, periods)
    counts = [periods] * full + ([rem] if rem else [])
    if rem == 1 and full >= 1:
        if periods >= 3:
            counts[-2], counts[-1] = periods - 1, 2
        else:
            counts[-1] = 0
    units = len(counts)
    total_units = units + k
    slots = units * periods + k
    st = stream_for(seed, "panel", "layout")

    unit = np.concatenate([np.repeat(np.arange(units), periods), units + np.arange(k)])
    period = np.concatenate(
        [np.tile(np.arange(periods), units), st.categorical(k, np.ones(periods))]
    ).astype(np.int32)
    keep = (np.arange(periods)[None, :] < np.array(counts)[:, None]).ravel()
    if not rec["balanced"]:
        drop = st.uniform(units * periods).reshape(units, periods) < rec["attrition"]
        drop[:, 0] = False
        keep &= (np.cumsum(drop, axis=1) == 0).ravel()
    select = np.concatenate([np.flatnonzero(keep), units * periods + np.arange(k)])

    layout = Layout(n=slots, grid=(units, periods))
    layout.fe_levels = {"unit": total_units, "period": periods}
    layout.cats["unit"] = Column(
        "unit", "category", unit.astype(np.int32),
        labels=tuple(f"u{i + 1}" for i in range(total_units)),
    )  # fmt: skip
    layout.cats["period"] = Column(
        "period", "category", period, labels=tuple(f"p{i + 1}" for i in range(periods))
    )
    if rec["clusters"]:
        g = rec["clusters"]["n"]
        of_unit = stream_for(seed, "panel", "clusters").categorical(total_units, np.ones(g))
        layout.cats["cluster"] = Column(
            "cluster", "category", of_unit[unit], labels=tuple(f"c{i + 1}" for i in range(g))
        )

    cols = build(rec, layout, seed, select)
    # Drop unit labels that no longer have any row (trimming can remove whole units).
    i = next(i for i, c in enumerate(cols) if c.name == "unit")
    present = np.unique(cols[i].values)
    remap = np.full(total_units, -1, dtype=np.int32)
    remap[present] = np.arange(present.size, dtype=np.int32)
    cols[i] = dataclasses.replace(
        cols[i],
        values=remap[cols[i].values],
        labels=tuple(f"u{j + 1}" for j in range(present.size)),
    )
    return Generated(Frame("data", tuple(cols)), truth_frame(rec), rec)
