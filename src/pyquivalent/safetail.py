"""The end of a text without a fragment at its start (no imports: usable everywhere).

Text kept by its end (stderr tails, installer logs) later passes through a scrubber that
hides local paths such as the home directory. A path the cut runs through would arrive as
a fragment (``ova\\x.py``, the end of a user name) that no scrubber can recognise, so a
tail must never begin inside one.
"""

from __future__ import annotations

import re

MARK = "…"  # marks text cut from the front
_BOUNDARY = re.compile(r"[\s'\"]")


def safe_tail(text: str, n: int) -> str:
    """At most ``n`` characters from the end of ``text``, starting at a clean boundary.

    Text of up to ``n`` characters is returned as it is. Otherwise the result is
    ``MARK`` plus a newline, then the kept text from its first whole line on: when the cut
    does not fall on a line start, the partial first line is dropped. When the kept text
    has no newline at all, it starts after ``MARK`` at the first whitespace or quote,
    which ends any path the cut ran through (a path separator would not: after
    ``C:\\Users\\alice`` cut inside ``Users``, the next separator still leads to
    ``\\alice``). Without such a boundary only ``MARK`` is left.
    """
    if len(text) <= n:
        return text
    keep = max(n - 2, 0)  # room for MARK and a newline
    start = len(text) - keep
    kept = text[start:]
    if text[start - 1] == "\n":
        return MARK + "\n" + kept
    newline = kept.find("\n")
    if newline >= 0:
        return MARK + "\n" + kept[newline + 1 :]
    boundary = _BOUNDARY.search(kept)
    return MARK + (kept[boundary.start() :] if boundary else "")
