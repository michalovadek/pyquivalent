"""The run record: JSON forms, extracts, input checks, outcomes and files.

There is one record per run, with schema version ``RECORD_VERSION``. Everything here is a
pure function of what the run measured. The compare stage can therefore rebuild a record
from ``raw/`` on any machine; only ``run.compared_at`` differs.

**Numbers.** Floats are written with Python's ``repr``, which round-trips exactly. NaN
and the infinities are never written as bare JSON tokens. In summaries (speed, digits)
they become null (``to_json_safe``). Cell values in extracts and worst rows are written
as repr strings (``"0.1"``, ``"nan"``, ``"inf"``). ``dumps`` refuses NaN outright, so
nothing slips through.

**Contract.** The top-level keys are ``record_version, pyquivalent_version,
submission{id, content_hash, title, normalized}, run{id, started, finished, trigger,
idempotency_key, integrity, compare_version, compared_at}, machine{...}, sides{a, b},
sizes[...], envs{a, b}``. ``pyquivalent_version`` is the version that installed and
executed the run; ``run.compare_version`` and ``run.compared_at`` are the version and UTC
time of the compare stage that built this record. ``run.integrity`` is one of
``INTEGRITY_LEVELS``: ``local`` (a local run, the default), ``isolated-users`` (each side
as its own OS user, Linux CI; only with a launch prefix per side, see ``run``) or
``shared-user``. Besides the keys the engine plan names, these are part of the contract:

- **No local paths** (``publish``): ``submission.normalized`` keeps only the basename of
  a local CSV file or environment path, and shows a requested local package ref (also in
  ``sides.<x>.packages``) as ``"<name> (local)"`` (its ``content_hash`` is computed on
  that form);
  ``envs/<hash>.json`` is the published manifest (local package sources as
  ``"source": "local"`` plus ``basename``, ``requested`` refs as in the submission,
  threadpoolctl library paths as file names, every string scrubbed), and ``<hash>`` and
  ``envs.<x>`` are its hash.
- ``sides.<x>.environment``: ``managed``, ``current`` or ``local`` (a path; its last
  component in ``environment_basename``, else null).
- ``sides.<x>.resolved[]``: ``{name, version, source, sha}`` (``basename`` for a local
  source; ``library``, its index on ``.libPaths()``, for R) for each package the side
  requested or imports; one the environment lacks has ``source``
  ``not_found_in_environment`` and null ``version``.
- ``sides.<x>.r`` (the version the submission asked for), ``sides.<x>.resolved_r`` (the
  version the side wanted: that one, or on CI the R release at a pinned side's as-of date;
  null for Python and unmanaged sides) and ``sides.<x>.resolved_r_fallback`` (true when
  that version could not be had and the default R ran: ``language_version`` says which).
- ``sides.<x>.threadpool_info`` (threadpoolctl's report, Python, else null) and
  ``sides.<x>.cold_start``: ``{fresh_numba_cache, bytecode_compiled_at_install}`` (true,
  or null when unknown or not applicable).
- ``sizes[].data``: for a CSV file, ``id`` is its basename; for a URL, the URL without
  credentials, with ``fetched_at`` and ``cache_hit``; both carry ``file_sha256``.
- ``sizes[].input_check.<x>.conversions[]``: ``{column, kind: "int_to_float", from,
  to}`` for each int32 column that side loaded as float64 (values still match).
- ``sizes[].agreement``: ``tables[].columns[].not_comparable`` (numeric columns: cells
  missing on one side only, or infinities that differ); ``not_comparable[]``: ``{table,
  column, cells, finite}`` for each numeric column with such cells (cells missing, NaN or
  the same infinity on both sides are identical and not listed); ``outcomes``;
  ``headline``: null when no numeric column is in its pool, else ``{digits, table,
  column, key, exact_mismatches, basis, cells, with_digits, not_comparable,
  not_comparable_columns, agreeing_without_digits, reason}``, where ``basis`` is
  ``primary`` (estimate and standard error, when either is compared) or ``all``, and
  ``digits`` (with ``table``, ``column``, ``key``) is null with a ``reason`` when no cell
  of the pool has digits: ``no comparable primary values`` when some could not be
  compared, ``no finite primary values on either side`` when all agree without digits
  (``... values ...`` for basis ``all``).
- ``sizes[].speed.protocol.batch_k_cap`` and ``.batch_k_capped`` (``{a, b}``: the most
  data copies a batch may hold, and whether that lowered k). ``sizes[].speed.<x>`` holds
  the warm samples only (``batch_k``, ``per_call_ns``, ``cpu_wall``, ``extract_ns``); each
  process's start-up, load and first-call times are under ``sizes[].sides.<x>``.

- ``sizes[].data_error``: ``{kind, message}`` when the data could not be prepared, with
  ``kind`` one of ``could_not_fetch_source``, ``input_too_large`` or ``data_invalid``
  (it is also an outcome); otherwise null.
- ``sizes[].certified``: ``{a, b}`` for a certified dataset, each the AgreementReport JSON
  of that side against the certified values plus that alignment's ``outcomes``; else
  null.
- ``sizes[].sides.<x>.extract_ns``: per process, the time of the code's
  ``extract(result)`` on the first call's result (timed apart, never in the speed
  ratio); an empty list when the code defines no ``extract`` or no process finished a
  first call. ``speed.<x>.extract_ns`` holds the warm samples' times (one per sample
  event), and ``sizes[].sides.<x>.extract_outweighs_call`` is true when extract took
  longer than a call (``extract_scale``; outcome ``extract_outweighs_call``).
- ``sizes[].sides.<x>.warnings``: the distinct warnings the side raised during its calls
  and ``extract`` at this size, in the order first seen, over every process: Python's as
  ``Category: message``, R's as the message. Only warnings the side's code let through
  (its own filters, ``suppressWarnings``) and only after loading; at most 20, each cut to
  500 characters and scrubbed like error messages. ``warnings_capped`` is true when more
  were raised than are kept. Outcome ``warned``.
- ``sizes[].sides.<x>.log_tail`` (the end of the failing process's log, scrubbed of
  local paths) and ``sizes[].sides.<x>.not_run_reason``: one of ``NOT_RUN_REASONS``
  (``timed_out_at_smaller_size``, ``data_error``, ``side_time_used``) when the status is
  ``not_run``, else
  null (``not_run_reason`` checks this).
- ``sizes[].sides.<x>.self_agreement.processes``: how many processes gave an output;
  ``.not_comparable``: cells without digits across the self-comparisons (``min_digits``
  covers finite pairs only).
- ``sizes[].speed.reading`` is null whenever ``ci95`` is null (no interval, no reading).
- ``sizes[].input_check.differences[]``: ``{side, column, field, source, echo}``, where
  ``source`` describes the source data and ``echo`` that side's input echo:

  - ``nrows`` (``column`` null): the two row counts (integers);
  - ``present``: whether the column exists in each (booleans, exactly one true);
  - ``position``: the column's index among the columns both have, in each (integers);
  - ``content``: the column in full on each side (``{type, missing, labels`` (the first
    five, or null for a column without labels), ``ordered, checksum}``), plus
    ``fields``, the facts that differ (``type`` only across value families: int32
    against float64 is no difference).
- ``sizes[].alignment.tables[].aligned_rows``; ``sizes[].extracts.<x>.<table>.nrows`` and
  ``.truncated``.

**Outcomes** for each size, in this order:

1. ``inputs_differed`` (``data_changed`` is reserved for the regeneration check,
   a rerun whose data no longer matches its recorded fingerprint; the engine does not
   raise it yet);
2. ``side_a_errored`` / ``side_b_errored`` / ``both_errored`` (a load or call error, or a
   crash);
3. ``returned_unsupported_object``, ``timed_out``, ``not_run`` (a side did not run at
   this size: see its ``not_run_reason``), ``could_not_install``;
4. the data problem, if any: ``could_not_fetch_source`` (a file or URL that could not be
   read), ``input_too_large`` (over ``max_rows``, or a download over its limit) or
   ``data_invalid`` (malformed CSV, a bad recipe);
5. ``output_too_large``, and ``output_unreadable`` (an output directory the engine
   cannot read: a harness fault);
6. the alignment outcomes (``table_missing``, ``different_rows``, ... from ``align``);
7. ``values_not_comparable`` (from ``agreement``): a compared numeric column has cells one
   side is missing or whose infinities differ; the agreement's ``not_comparable`` names
   the columns, and its headline counts the cells;
8. informational: ``modified_input`` (a side's function modified its input;
   ``sizes[].sides.<x>.modified_input`` says which), ``extract_outweighs_call`` (a side's
   ``extract(result)``, which the speed ratio leaves out, took longer than a call:
   ``sizes[].sides.<x>.extract_outweighs_call`` says which; see ``extract_scale``),
   ``warned`` (a side raised warnings during its calls: ``sizes[].sides.<x>.warnings``),
   and ``stochastic_monte_carlo`` when either side is stochastic.

Each outcome appears once.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .agreement import AgreementReport
from .align import AlignmentReport, _datetime_text
from .frame import Column, Frame, _effective_mask, _first_appearance, fingerprint, value_fingerprint
from .timing import SpeedResult

RECORD_VERSION = 1
TEXT_MAX = 4096  # error tracebacks and log tails, in characters
LABELS_SHOWN = 5
STATUSES = (
    "ok", "load_error", "call_error", "unsupported", "timeout", "crashed", "install_failed",
    "not_run",
)  # fmt: skip
ERRORED = frozenset({"load_error", "call_error", "crashed"})
DATA_ERRORS = ("could_not_fetch_source", "input_too_large", "data_invalid")
NOT_RUN_REASONS = ("timed_out_at_smaller_size", "data_error", "side_time_used")
INTEGRITY_LEVELS = ("local", "isolated-users", "shared-user")
RUN_KEYS = (
    "id", "started", "finished", "trigger", "idempotency_key", "integrity", "compare_version",
    "compared_at",
)  # fmt: skip
MACHINE_KEYS = (
    "os", "os_version", "platform", "cpu_model", "cores", "memory_bytes", "runner_image",
)  # fmt: skip
_HEX = re.compile(r"[0-9a-f]{1,128}")


# ---------------------------------------------------------------- JSON


def to_json_safe(obj: Any) -> Any:
    """``obj`` with tuples as lists, numpy scalars as Python ones and non-finite floats
    as None, recursively."""
    if isinstance(obj, Mapping):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dumps(obj: Any) -> str:
    """Compact JSON with sorted keys and UTF-8 text; raises ValueError on NaN or inf."""
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def truncate(text: str | None, limit: int = TEXT_MAX) -> str | None:
    """The last ``limit`` characters of ``text``, marked when cut."""
    if text is None or len(text) <= limit:
        return text
    return "...\n" + text[-(limit - 4) :]


def cell_json(v: Any) -> Any:
    """A key or cell value: floats as repr strings, everything else as is."""
    if isinstance(v, np.generic):
        v = v.item()
    return repr(v) if isinstance(v, float) else v


def key_json(key: tuple | None) -> list | None:
    return None if key is None else [cell_json(v) for v in key]


# ---------------------------------------------------------------- alignment and speed


def alignment_json(rep: AlignmentReport) -> dict:
    """The alignment report without column data."""
    tables = []
    for t in rep.tables:
        tables.append(
            {
                "name": t.name,
                "keys": list(t.keys),
                "value_columns": list(t.value_columns),
                "value_kinds": dict(t.value_kinds),
                "only_a_columns": list(t.only_a_columns),
                "only_b_columns": list(t.only_b_columns),
                "ambiguous": {s: list(v) for s, v in t.ambiguous.items()},
                "type_mismatch": {n: list(v) for n, v in t.type_mismatch.items()},
                "aligned_rows": len(t.key_values),
                "rows_only_a": t.rows_only_a,
                "rows_only_b": t.rows_only_b,
                "examples_only_a": [key_json(k) for k in t.examples_only_a],
                "examples_only_b": [key_json(k) for k in t.examples_only_b],
                "aligned_by_position": t.aligned_by_position,
                "outcomes": list(t.outcomes),
            }
        )
    mappings = [
        {"side": m.side, "kind": m.kind, "from": m.from_, "to": m.to, "table": m.table}
        for m in rep.mappings
    ]
    return to_json_safe(
        {
            "tables": tables,
            "only_a_tables": list(rep.only_a_tables),
            "only_b_tables": list(rep.only_b_tables),
            "mappings": mappings,
            "outcomes": list(rep.outcomes),
        }
    )


def speed_json(res: SpeedResult, scrub: Callable[[str], str | None] | None = None) -> dict:
    """The speed result without directories. A NaN ratio (no rounds) or a NaN interval
    (one round) is written as null, and without an interval there is no reading (null).
    ``scrub`` hides local paths in the protocol's stop errors."""
    lo, hi = res.ci95
    ci = [lo, hi] if math.isfinite(lo) and math.isfinite(hi) else None
    protocol = to_json_safe(res.protocol)
    if scrub is not None:
        for err in protocol.get("stop_errors") or []:
            err["message"] = scrub(err.get("message") or "")
    return to_json_safe(
        {
            "ratio": res.ratio if math.isfinite(res.ratio) else None,
            "ci95": ci,
            "reading": res.reading if ci is not None else None,
            "pairs": res.pairs,
            "rounds": list(res.rounds),
            "a": asdict(res.a),
            "b": asdict(res.b),
            "protocol": protocol,
        }
    )


# ---------------------------------------------------------------- extracts


def _cells(col: Column, n: int) -> list[Any]:
    """The first ``n`` cells of ``col``: floats as repr strings, None where missing."""
    vals = col.values[:n]
    out: list[Any]
    if col.type == "float64":
        out = [repr(v) for v in np.asarray(vals, dtype=np.float64).tolist()]
    elif col.type == "int32":
        out = np.asarray(vals, dtype=np.int64).tolist()
    elif col.type == "bool":
        out = [bool(v) for v in np.asarray(vals).tolist()]
    elif col.type in ("string", "category"):
        labels = col.labels or ()
        out = [labels[c] if 0 <= c < len(labels) else None for c in np.asarray(vals).tolist()]
    elif col.type == "date":
        out = np.asarray(vals, dtype=np.int64).astype("datetime64[D]").astype(str).tolist()
    else:  # datetime: seconds since the epoch
        out = [_datetime_text(v) for v in np.asarray(vals, dtype=np.float64).tolist()]
    if col.mask is not None:
        for i in np.flatnonzero(np.asarray(col.mask[:n], dtype=bool)).tolist():
            out[i] = None
    return out


def extract_tables(tables: Mapping[str, Frame], *, max_rows: int, max_bytes: int) -> dict:
    """One side's output extract: per table ``{"columns", "rows", "nrows", "truncated"}``
    with at most ``max_rows`` rows each, and at most ``max_bytes`` of JSON (``dumps``) in
    all. Rows are kept whole, in table order, until the byte budget runs out."""
    out: dict[str, dict] = {}
    for name, frame in tables.items():
        k = min(frame.nrows, max_rows)
        cols = [_cells(c, k) for c in frame.columns]
        rows = [list(r) for r in zip(*cols, strict=True)] if cols else []
        out[name] = {
            "columns": [c.name for c in frame.columns],
            "rows": rows,
            "nrows": frame.nrows,
            "truncated": k < frame.nrows,
        }
    if len(dumps(out).encode("utf-8")) <= max_bytes:
        return out
    # Cut to the byte budget: the skeleton first (with "truncated": false, the longer
    # token), then whole rows, table by table, while they fit.
    skeleton = {n: {**t, "rows": [], "truncated": False} for n, t in out.items()}
    left = max_bytes - len(dumps(skeleton).encode("utf-8"))
    for t in out.values():
        kept: list[list] = []
        for row in t["rows"]:
            size = len(dumps(row).encode("utf-8")) + (1 if kept else 0)  # + the comma
            if size > left:
                break
            kept.append(row)
            left -= size
        if len(kept) < len(t["rows"]):
            left = -1  # later tables get nothing: rows are kept in order
        t["truncated"] = t["truncated"] or len(kept) < len(t["rows"])
        t["rows"] = kept
    return out


def worst_rows(rep: AlignmentReport, agreement: AgreementReport) -> list[dict]:
    """Per compared numeric column, the rows with the fewest digits of agreement (below the
    cap) that ``agreement`` (``compare(rep)``) kept, as ``{key, a, b, digits}`` with values
    as repr strings."""
    out: list[dict] = []
    for t, ta in zip(rep.tables, agreement.tables, strict=True):
        for c in ta.columns:
            if not c.worst_rows:
                continue
            a, b = t.a[c.column].values, t.b[c.column].values
            rows = [
                {
                    "key": key_json(t.key_values[i] if i < len(t.key_values) else None),
                    "a": repr(float(a[i])),
                    "b": repr(float(b[i])),
                    "digits": d,
                }
                for i, d in c.worst_rows
            ]
            out.append({"table": t.name, "column": c.column, "rows": rows})
    return out


# ---------------------------------------------------------------- the input check

_FACTS = ("type", "missing", "labels", "ordered", "checksum")


def _facts(col: Column) -> dict[str, Any]:
    """What the value fingerprint sees of one column: its type, missing cells (NaN
    included), labels in order (first appearance for strings, the first five shown),
    ordered flag and a checksum of the values."""
    mask = _effective_mask(col, numeric=True)
    if col.type == "string":
        labels: list[str] | None = list(_first_appearance(col, mask)[1])
    elif col.type == "category":
        labels = list(col.labels or ())
    else:
        labels = None
    return {
        "type": col.type,
        "missing": 0 if mask is None else int(mask.sum()),
        "labels": labels,
        "ordered": bool(col.ordered),
        "checksum": value_fingerprint(Frame("column", (col,))),
    }


def _family(ctype: str) -> str:
    return "numeric" if ctype in ("int32", "float64") else ctype


def _differences(source: Frame, echo: Frame, side: str) -> list[dict]:
    """How one side's echo differs from the source data: the row count, columns missing
    on either side, columns out of order, and every column whose content differs (with
    both descriptions in full and the facts that differ)."""

    def diff(column: str | None, field: str, src: Any, got: Any, **extra: Any) -> dict:
        return {"side": side, "column": column, "field": field, "source": src, "echo": got,
                **extra}  # fmt: skip

    out = []
    if source.nrows != echo.nrows:
        out.append(diff(None, "nrows", source.nrows, echo.nrows))
    src = {c.name: c for c in source.columns}
    got = {c.name: c for c in echo.columns}
    shared_src = [n for n in src if n in got]
    shared_got = [n for n in got if n in src]
    for name in [*src, *(n for n in got if n not in src)]:
        if name not in got or name not in src:
            out.append(diff(name, "present", name in src, name in got))
            continue
        if shared_src.index(name) != shared_got.index(name):
            out.append(diff(name, "position", shared_src.index(name), shared_got.index(name)))
        fs, fg = _facts(src[name]), _facts(got[name])
        fields = [
            f
            for f in _FACTS
            if (_family(fs[f]) != _family(fg[f]) if f == "type" else fs[f] != fg[f])
        ]
        if fields:
            for facts in (fs, fg):
                if facts["labels"] is not None:
                    facts["labels"] = facts["labels"][:LABELS_SHOWN]
            out.append(diff(name, "content", fs, fg, fields=fields))
    return out


def conversions(source: Frame, echo: Frame) -> list[dict]:
    """The type conversions a side made while loading the data, from its echo: an int32
    column that arrived as float64 (pandas, for an int column with missing values; R, for
    one holding -2^31) is ``int_to_float``. Values still match."""
    got = {c.name: c for c in echo.columns}
    return [
        {"column": c.name, "kind": "int_to_float", "from": "int32", "to": "float64"}
        for c in source.columns
        if c.type == "int32" and c.name in got and got[c.name].type == "float64"
    ]


def input_check(source: Frame, echoes: Mapping[str, Frame | None]) -> dict:
    """Compare each side's input echo with the source data.

    ``matched`` is True when the value fingerprints of the source and both echoes are
    equal, False when an echo differs, and None when an echo is missing and none differs.
    Each side's entry lists its ``conversions`` (see there).
    """
    want = value_fingerprint(source)
    out: dict[str, Any] = {"matched": None, "differences": []}
    found: list[bool] = []
    for side in ("a", "b"):
        echo = echoes.get(side)
        if echo is None:
            out[side] = None
            continue
        vfp = value_fingerprint(echo)
        out[side] = {
            "fingerprint": fingerprint(echo),
            "value_fingerprint": vfp,
            "conversions": conversions(source, echo),
        }
        found.append(vfp == want)
        if vfp != want:
            out["differences"] += _differences(source, echo, side)
    if not all(found):
        out["matched"] = False
    elif len(found) == 2:
        out["matched"] = True
    return to_json_safe(out)


# ---------------------------------------------------------------- outcomes


def not_run_reason(status: str, reason: str | None) -> str | None:
    """``reason`` if it fits ``status``: one of ``NOT_RUN_REASONS`` for ``not_run``, None
    for every other status; otherwise ValueError."""
    if status == "not_run":
        if reason not in NOT_RUN_REASONS:
            raise ValueError(f"status not_run needs a reason from {NOT_RUN_REASONS}: {reason!r}")
    elif reason is not None:
        raise ValueError(f"status {status!r} has no not_run reason, got {reason!r}")
    return reason


def size_outcomes(
    *,
    statuses: Mapping[str, str],
    input_matched: bool | None,
    modified: Mapping[str, bool | None],
    data_error: str | None = None,
    too_large: Iterable[str] = (),
    unreadable: Iterable[str] = (),
    alignment: Sequence[str] = (),
    agreement: Sequence[str] = (),
    stochastic: bool = False,
    extract_outweighs: Mapping[str, bool] | None = None,
    warned: Mapping[str, bool] | None = None,
) -> list[str]:
    """The structural outcomes of one size (see the module docstring for the order).
    ``data_error`` is the kind of data problem, one of ``DATA_ERRORS``; ``agreement`` holds
    the agreement's outcomes (``values_not_comparable``)."""
    if data_error is not None and data_error not in DATA_ERRORS:
        raise ValueError(f"unknown data error kind {data_error!r}")
    out: list[str] = []
    if input_matched is False:
        out.append("inputs_differed")
    errored = [s for s in ("a", "b") if statuses.get(s) in ERRORED]
    if len(errored) == 2:
        out.append("both_errored")
    elif errored:
        out.append(f"side_{errored[0]}_errored")
    flags = {
        "returned_unsupported_object": "unsupported",
        "timed_out": "timeout",
        "not_run": "not_run",
        "could_not_install": "install_failed",
    }
    out += [name for name, status in flags.items() if status in statuses.values()]
    if data_error is not None:
        out.append(data_error)
    if list(too_large):
        out.append("output_too_large")
    if list(unreadable):
        out.append("output_unreadable")
    out += alignment
    out += agreement
    if any(v is True for v in modified.values()):
        out.append("modified_input")
    if any(v is True for v in (extract_outweighs or {}).values()):
        out.append("extract_outweighs_call")
    if any(v is True for v in (warned or {}).values()):
        out.append("warned")
    if stochastic:
        out.append("stochastic_monte_carlo")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- extract() times


def clean_ns(x: object) -> list[float]:
    """The non-negative finite numbers below 2**63 in the list ``x``; anything else is left
    out (a record is untrusted where the site reads it)."""
    out: list[float] = []
    for v in x if isinstance(x, list) else []:
        if isinstance(v, bool) or not isinstance(v, int | float):
            continue
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if 0 <= v < 2**63:
            out.append(float(v))
    return out


def extract_scale(side: object, speed_side: object) -> tuple[float, float | None, bool] | None:
    """A side's ``extract(result)`` time and its call's (medians, ns), and whether they are
    warm: from the speed measurement's samples when there is one, else from each process's
    first call. None when the side has no extract time; the call time is None if unknown."""
    sp = speed_side if isinstance(speed_side, Mapping) else {}
    warm = clean_ns(sp.get("extract_ns"))
    if warm:
        calls = clean_ns(sp.get("per_call_ns"))
        return statistics.median(warm), statistics.median(calls) if calls else None, True
    sd = side if isinstance(side, Mapping) else {}
    first = clean_ns(sd.get("extract_ns"))
    if first:
        calls = clean_ns(sd.get("first_call_ns"))
        return statistics.median(first), statistics.median(calls) if calls else None, False
    return None


def extract_outweighs_call(side: object, speed_side: object) -> bool:
    """True when the side's warm extract() took longer than one of its warm calls
    (``extract_scale``). First calls are no evidence: their one-off costs (loading a
    namespace in extract, say) differ."""
    sc = extract_scale(side, speed_side)
    return sc is not None and sc[2] and sc[1] is not None and sc[0] > sc[1]


# ---------------------------------------------------------------- the record


def build_record(
    *,
    submission: Mapping[str, Any],
    run: Mapping[str, Any],
    machine: Mapping[str, Any],
    sides: Mapping[str, Any],
    sizes: Sequence[Mapping[str, Any]],
    envs: Mapping[str, str | None],
    pyquivalent_version: str = __version__,
) -> dict:
    """Assemble the record. ``submission`` holds ``id``, ``content_hash``,
    ``title`` and ``normalized``; ``envs`` maps each side to its environment hash (None
    when it could not be installed)."""
    return to_json_safe(
        {
            "record_version": RECORD_VERSION,
            "pyquivalent_version": pyquivalent_version,
            "submission": {k: submission[k] for k in ("id", "content_hash", "title", "normalized")},
            "run": {k: run[k] for k in RUN_KEYS},
            "machine": {k: machine.get(k) for k in MACHINE_KEYS},
            "sides": {"a": sides["a"], "b": sides["b"]},
            "sizes": list(sizes),
            "envs": {"a": envs.get("a"), "b": envs.get("b")},
        }
    )


def write_record(record: dict, envs: dict[str, dict], out: Path) -> Path:
    """Write ``out/record.json`` and ``out/envs/<hash>.json`` for each environment
    manifest in ``envs`` (keyed by its ``sha256:`` hash). Sorted keys, UTF-8 text."""
    out = Path(out)
    text = dumps(record)  # raises before anything is written
    files = {}
    for env_hash, manifest in envs.items():
        hex_part = env_hash.split(":", 1)[-1]
        if not _HEX.fullmatch(hex_part):
            raise ValueError(f"not an environment hash: {env_hash!r}")
        files[hex_part] = dumps(manifest)
    out.mkdir(parents=True, exist_ok=True)
    for hex_part, body in files.items():
        (out / "envs").mkdir(exist_ok=True)
        (out / "envs" / f"{hex_part}.json").write_text(body + "\n", encoding="utf-8")
    path = out / "record.json"
    tmp = path.with_name("record.json.part")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
