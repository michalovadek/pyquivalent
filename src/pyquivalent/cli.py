"""The command-line tool.

- ``pyquivalent run <file> [--out DIR] [--sizes 10000,...] [--quick] [--integrity L]
  [--sandbox none|systemd] [--side-total SECONDS] [--stage install|execute|compare|all]``
  runs a submission and prints the summary. The exit code is 0 whatever the sides'
  agreement: the record holds degrees, never verdicts. ``--stage`` runs one stage only; the
  later ones need the same file, ``--out`` and ``--sizes``, and execute the same
  ``--sandbox``. A stage before compare prints where ``raw/`` is. ``--sandbox systemd``
  (Linux) runs every side process as a systemd unit of the side's own user, ``pyq-a`` or
  ``pyq-b`` (``pyquivalent.sandbox``), which makes the integrity ``isolated-users``;
  without it ``--integrity`` is ``local`` (the default) or ``shared-user``. An
  inconsistent combination is a usage error.
- ``pyquivalent --version`` prints the engine's version.
- ``pyquivalent validate <file>`` prints the normalised submission, or its problems.
- ``pyquivalent compare <out_dir>`` reruns only the compare stage on ``out_dir/raw``.
- ``pyquivalent sandbox-script`` prints the path of the Linux sandbox's setup script
  (``sudo bash "$(pyquivalent sandbox-script)" setup``; see ``pyquivalent.sandbox``).
- ``pyquivalent data <generator> [--param k=v] --size N --seed S --out DIR`` writes
  generated data as a pyq-frame. Dotted keys set nested recipe values
  (``outcome.model=logit``), and values are read as JSON where they parse.

Exit codes: 0 done, 1 an invalid submission or recipe, 2 a usage error (including an
output directory that cannot be used), 75 an infrastructure failure (an outage, or a
missing uv or Rscript; retry once fixed).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .comparison import compare_stage
from .config import SIZE_LADDER, Limits, SpeedSettings
from .envs import InfraError
from .frame import FrameError, fingerprint, write_frame
from .generators import GENERATORS, RecipeError, generate
from .record import INTEGRITY_LEVELS
from .run import STAGES, StageError, derive_integrity, run_submission
from .sandbox import SCRIPT, sandbox_named
from .submission import SubmissionError, load_submission
from .summary import format_summary

EXIT_INVALID = 1
EXIT_USAGE = 2
EXIT_TEMPFAIL = 75  # sysexits EX_TEMPFAIL: try again later
QUICK = {"pairs": 1, "min_rounds": 3, "max_rounds": 3, "warmups": 1}
STAGE_CHOICES = (*STAGES, "all")
PLAIN = {"█": "#", "░": ".", "±": "+/-"}  # the summary's symbols where they cannot be shown


def _encodable(c: str, encoding: str) -> str:
    try:
        c.encode(encoding)
    except UnicodeEncodeError:
        return PLAIN.get(c, "?")
    return c


def _print(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    try:
        print(text, file=stream)
    except UnicodeEncodeError:  # a console or a pipe that cannot show the text
        enc = getattr(stream, "encoding", None) or "ascii"
        print("".join(_encodable(c, enc) for c in text), file=stream)


def _slug(text: str, limit: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:limit].rstrip("-") or "run"


def default_out_dir(title: str, now: datetime | None = None) -> Path:
    """``pyq-runs/<UTC timestamp>-<slug of title>``."""
    now = now or datetime.now(UTC)
    return Path("pyq-runs") / f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{_slug(title)}"


def _sizes(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(s.replace("_", "")) for s in text.split(",") if s.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"sizes must be whole numbers, got {text!r}") from None
    bad = [s for s in sizes if s not in SIZE_LADDER]
    if not sizes or bad:
        ladder = ", ".join(str(s) for s in SIZE_LADDER)
        raise argparse.ArgumentTypeError(f"sizes {list(bad)} are not on the ladder ({ladder})")
    return sizes


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, got {text!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(f"expected a positive number of seconds, got {text!r}")
    return value


def _param(text: str) -> tuple[list[str], Any]:
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        parsed: Any = json.loads(value)
    except ValueError:
        parsed = value
    return key.strip().split("."), parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyquivalent", description="Compare two implementations on identical data."
    )
    parser.add_argument("--version", action="version", version=f"pyquivalent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a submission and print the summary")
    run.add_argument("file", type=Path)
    run.add_argument("--out", type=Path, help="output directory (default: pyq-runs/...)")
    run.add_argument("--sizes", type=_sizes, help="comma-separated sizes, e.g. 1000,10000")
    run.add_argument("--quick", action="store_true", help="1 pair, 1 warm-up, 3 rounds")
    run.add_argument(
        "--integrity",
        choices=INTEGRITY_LEVELS,
        help="the record's integrity (default: isolated-users with --sandbox systemd, else local)",
    )
    run.add_argument(
        "--sandbox",
        choices=("none", "systemd"),
        default="none",
        help="start side processes as they are (none) or as systemd units of the users "
        "pyq-a and pyq-b (systemd, Linux)",
    )
    run.add_argument(
        "--side-total",
        type=_seconds,
        metavar="SECONDS",
        help="time each side may run across all sizes (default: no limit)",
    )
    run.add_argument(
        "--stage",
        choices=STAGE_CHOICES,
        default="all",
        help="run one stage only (default: all); later stages need the same file, --out, "
        "--sizes and --sandbox",
    )
    val = sub.add_parser("validate", help="print the normalised submission or its problems")
    val.add_argument("file", type=Path)
    cmp = sub.add_parser("compare", help="rerun the compare stage on an output directory")
    cmp.add_argument("out_dir", type=Path)
    sub.add_parser("sandbox-script", help="print the path of the Linux sandbox's setup script")
    data = sub.add_parser("data", help="write generated data as a pyq-frame")
    data.add_argument("generator", choices=sorted(GENERATORS))
    data.add_argument("--param", type=_param, action="append", default=[], metavar="K=V")
    data.add_argument("--size", type=int, required=True)
    data.add_argument("--seed", type=int, required=True)
    data.add_argument("--out", type=Path, required=True)
    return parser


def _make_directory(out: Path) -> bool:
    """Create the output directory; False, with a message, when that is impossible."""
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _print(f"pyquivalent: cannot use {out}: {exc}", err=True)
        return False
    return True


def _report(record_path: Path) -> None:
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    _print(format_summary(rec))
    _print(f"record: {record_path}")


def _run(args: argparse.Namespace) -> int:
    try:
        sub = load_submission(args.file)
    except (SubmissionError, OSError) as exc:
        _print(str(exc), err=True)
        return EXIT_INVALID
    if args.sizes:
        sub = replace(sub, data=replace(sub.data, sizes=args.sizes))
    speed = SpeedSettings()
    if args.quick:
        speed = replace(speed, **QUICK)
    out = args.out or default_out_dir(sub.title)
    try:
        sandbox = sandbox_named(args.sandbox)
        integrity = derive_integrity(args.integrity, sandbox)
    except ValueError as exc:
        _print(f"pyquivalent: {exc}", err=True)
        return EXIT_USAGE
    stages = STAGES if args.stage == "all" else (args.stage,)
    if "install" in stages and not _make_directory(out):
        return EXIT_USAGE
    try:
        path = run_submission(
            sub,
            out,
            limits=Limits(side_total_s=args.side_total),
            speed=speed,
            integrity=integrity,
            stages=stages,
            sandbox=sandbox,
        )
    except StageError as exc:
        _print(f"pyquivalent: cannot run the {args.stage} stage: {exc}", err=True)
        return EXIT_USAGE
    except InfraError as exc:
        _print(f"pyquivalent: infrastructure failure, retry later or once fixed: {exc}", err=True)
        return EXIT_TEMPFAIL
    except FileExistsError as exc:
        _print(f"pyquivalent: cannot use {out}: {exc}", err=True)
        return EXIT_USAGE
    if "compare" not in stages:
        _print(f"pyquivalent: stage {', '.join(stages)} done; raw outputs in {path}")
        return 0
    _report(path)
    return 0


def _validate(args: argparse.Namespace) -> int:
    try:
        sub = load_submission(args.file)
    except (SubmissionError, OSError) as exc:
        _print(str(exc), err=True)
        return EXIT_INVALID
    _print(json.dumps(sub.to_json(), indent=2, ensure_ascii=False))
    return 0


def _compare(args: argparse.Namespace) -> int:
    raw = args.out_dir / "raw"
    missing = [n for n in ("submission.json", "run.json", "envs.json", "execute.json")
               if not (raw / n).is_file()]  # fmt: skip
    if missing:
        _print(
            f"pyquivalent: {raw} is not an executed run (missing {', '.join(missing)}); "
            "run the install and execute stages first",
            err=True,
        )
        return EXIT_USAGE
    try:
        path = compare_stage(args.out_dir.resolve())
    except (FrameError, ValueError, KeyError, TypeError, OSError) as exc:
        # a damaged raw/: a stage file or an output that cannot be read
        what = f"{type(exc).__name__}: {exc}"
        _print(f"pyquivalent: cannot compare {raw}, which looks damaged ({what})", err=True)
        return EXIT_USAGE
    _report(path)
    return 0


def _data(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {}
    for path, value in args.param:
        node = params
        for key in path[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                _print(f"--param {'.'.join(path)}: {key} is already a value", err=True)
                return EXIT_INVALID
        node[path[-1]] = value
    try:
        gen = generate(args.generator, params, args.size, args.seed)
    except RecipeError as exc:
        _print(f"invalid generator parameters: {exc}", err=True)
        return EXIT_INVALID
    if not _make_directory(args.out):
        return EXIT_USAGE
    write_frame(gen.frame, args.out)
    frame = gen.frame
    _print(
        f"wrote {frame.nrows} rows x {len(frame.columns)} columns to {args.out} "
        f"({fingerprint(frame)})"
    )
    return 0


def _sandbox_script(args: argparse.Namespace) -> int:
    _print(str(SCRIPT))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers = {"run": _run, "validate": _validate, "compare": _compare, "data": _data,
                "sandbox-script": _sandbox_script}  # fmt: skip
    return handlers[args.command](args)
