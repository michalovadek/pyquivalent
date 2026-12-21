"""The ``raw/`` directory: what each stage of a run leaves for the next.

Each stage reads only ``raw/``, so the stages can run in separate processes or on
separate machines. The layout of a run's ``out_dir``::

    raw/
      run.json             run identity: id, start, trigger, integrity, version
      submission.json      the normalised submission
      envs.json            per side: install status and error, manifest, hash, launch
      install-<side>.log   installer output
      execute.json         machine, start and finish, limits, speed settings, size dirs
      numba-cache/<side>/  NUMBA_CACHE_DIR, during execution only
      logs/                one log per process: s<size>-<side>-p<pair>.log
      s<size>/
        execute.json       data info, statuses, errors, timings, speed, output paths
        data/              the input data; certified/ for a certified dataset
        <side>/p<pair>/    one process: job/ (its code and job file, written before it
                           starts) and out/ (echo/, first/, variant_<i>/: the only place
                           it writes, and its working directory)
    record.json
    envs/<hash>.json

Paths in the stage files are relative to ``out_dir``, with POSIX separators. Error
messages, log tails and stop errors pass through a ``Scrubber``, which hides local paths
(see there), before they are cut to length. A launch is stored as its difference from
the installing process's environment, never as a full copy (which could hold secrets).

**What a side wrote** is read only after its process has ended, and never through a link
it could have planted: ``drop_links`` removes links and special files from a process's
output first, and ``read_side_text`` refuses to open anything but a regular file.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import cache_dir
from .harness import harness_path
from .record import TEXT_MAX, truncate
from .submission import Side, Submission, parse_submission
from .worker import Launch

SIDES = ("a", "b")


def now() -> str:
    """The current UTC time, ISO 8601 to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def drop_links(path: Path) -> int:
    """Remove every symbolic link, FIFO, socket and device under ``path`` without following
    any link; return how many. A missing ``path`` gives 0."""
    if not path.is_dir() or path.is_symlink():
        return 0
    dropped = 0
    for top, dirs, files in os.walk(path, followlinks=False):
        for name in [*dirs, *files]:
            entry = Path(top) / name
            mode = entry.lstat().st_mode
            if stat.S_ISREG(mode) or stat.S_ISDIR(mode):
                continue
            entry.unlink()
            dropped += 1
        dirs[:] = [d for d in dirs if (Path(top) / d).is_dir()]  # the links are gone
    return dropped


def read_side_text(path: Path) -> str:
    """The UTF-8 text of a regular file a side wrote; a link (where the platform can refuse
    to follow one), a FIFO or anything else raises ``OSError``."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)  # a FIFO: no wait
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{path} is not a regular file")
        return fh.read().decode("utf-8")


def tail_of(path: Path, scrub: Callable[[str], str | None] | None = None) -> str | None:
    """The end of a text file (``record.TEXT_MAX`` characters), or None if unreadable.
    ``scrub`` is applied to the whole text first, so the cut never splits a hidden path."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return truncate(scrub(text) if scrub is not None else text)


class Scrubber:
    """Hide local paths in text.

    ``Scrubber.for_run(out_dir)`` hides the run's output directory (``<out>``), the
    pyquivalent cache (``<cache>``), the harness directory (``<harness>``) and the home
    directory (``~``). Each place is registered as given and resolved, each spelling as
    written, with forward slashes and with doubled backslashes (as in a repr), ignoring
    case on Windows. A spelling matches only as whole path components: ``/home/al`` hides
    ``/home/al/x`` but leaves ``/home/alice`` and ``/home/al.bak`` alone. The longest
    spelling wins, so an output directory inside the home directory becomes ``<out>``.

    Scrub before cutting text to length (``tail``): a cut through a path would leave a
    fragment that no longer matches.
    """

    MIN_CHARS = 4  # a shorter "path" (say "/") would match ordinary text
    # Characters that continue a path component: a match must not touch them.
    _BEFORE = r"(?<![\w.-])"
    _AFTER = r"(?![\w-]|\.[\w-])"  # a lone trailing "." (a full stop) is not a name

    def __init__(self, places: Sequence[tuple[Path | str, str]]) -> None:
        self._fold = sys.platform == "win32"
        names: dict[str, str] = {}
        for place, name in places:
            given = Path(place)
            for path in (given, given.resolve()):
                if not path.is_absolute():
                    continue  # a relative spelling would match ordinary words
                for text in (str(path), path.as_posix(), str(path).replace("\\", "\\\\")):
                    if len(text) >= self.MIN_CHARS:
                        names.setdefault(self._key(text), name)
        ordered = sorted(names, key=len, reverse=True)
        flags = re.IGNORECASE if self._fold else 0
        self._names = names
        self._re = (
            re.compile(
                self._BEFORE + "(?:" + "|".join(re.escape(t) for t in ordered) + ")" + self._AFTER,
                flags,
            )
            if names
            else None
        )

    @classmethod
    def for_run(cls, out_dir: Path) -> Scrubber:
        return cls(
            (
                (out_dir, "<out>"),
                (cache_dir(), "<cache>"),
                (harness_path("python").parent, "<harness>"),
                (Path.home(), "~"),
            )
        )

    def _key(self, text: str) -> str:
        return text.lower() if self._fold else text

    def __call__(self, text: str | None) -> str | None:
        if text is None or self._re is None:
            return text
        return self._re.sub(lambda m: self._names[self._key(m.group(0))], text)

    def tail(self, text: str | None, limit: int = TEXT_MAX) -> str | None:
        """``text`` scrubbed, then cut to its last ``limit`` characters."""
        return truncate(self(text), limit)


def side_of(sub: Submission, name: str) -> Side:
    return sub.a if name == "a" else sub.b


def load_submission(raw: Path) -> Submission:
    return parse_submission(read_json(raw / "submission.json"))


def launch_json(launch: Launch) -> dict:
    """A launch as its difference from this process's environment."""
    base = os.environ
    return {
        "language": launch.language,
        "executable": str(launch.executable),
        "prefix": list(launch.prefix),
        "env_set": {k: v for k, v in launch.env.items() if base.get(k) != v},
        "env_unset": sorted(k for k in base if k not in launch.env),
    }


def launch_from(j: Mapping[str, Any], prefix: tuple[str, ...] | None = None) -> Launch:
    """The launch stored by ``launch_json``, on this process's environment. ``prefix``
    (for example ``("sudo", "-u", "pyq-a", "--")``) replaces the stored one if given."""
    env = dict(os.environ)
    for key in j["env_unset"]:
        env.pop(key, None)
    env.update(j["env_set"])
    pre = tuple(j["prefix"]) if prefix is None else tuple(prefix)
    return Launch(j["language"], Path(j["executable"]), env, Path.cwd(), pre)
