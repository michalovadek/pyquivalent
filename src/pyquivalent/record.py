"""The run record: JSON forms, extracts, input checks, outcomes and files.

There is one record per run, with schema version ``RECORD_VERSION``. Everything here is a
pure function of what the run measured, so the compare stage can rebuild a record from
``raw/``; only ``run.compared_at`` differs.

**Numbers.** Floats are written with Python's ``repr``, which round-trips exactly. NaN
and the infinities are never written as bare JSON tokens. Cell values in extracts and
worst rows are repr strings (``"0.1"``, ``"nan"``, ``"inf"``), and the digits of an
infinite difference are ``"-inf"`` (``agreement.digits_json``). ``dumps`` refuses NaN
outright, so nothing slips through.

**Contract.** The top-level keys are ``record_version, pyquivalent_version,
submission{id, content_hash, title, normalized}, run{id, started, finished, trigger,
idempotency_key, integrity, compare_version, compared_at}, machine{...}, sides{a, b},
sizes[...], envs{a, b}``. ``pyquivalent_version`` is the version that installed and
executed the run; ``run.compare_version`` and ``run.compared_at`` are the version and UTC
time of the compare stage that built this record. ``run.integrity`` is one of
``INTEGRITY_LEVELS``: ``local`` (a local run, the default), ``isolated-users`` (each side
as its own OS user, Linux; only with ``--sandbox systemd``, see ``run``) or
``shared-user``. These too are part of the contract:

- **No local paths** (``publish``): ``submission.normalized`` keeps only the basename of
  a local CSV file or environment path, and shows a requested local package ref (also in
  ``sides.<x>.packages``) as ``"<name> (local)"`` (its ``content_hash`` is computed on
  that form, without the title and description);
  ``envs/<hash>.json`` is the published manifest (local package sources as
  ``"source": "local"`` plus ``basename``, ``requested`` refs as in the submission,
  every string scrubbed), and ``<hash>`` and
  ``envs.<x>`` are its hash.
- ``sides.<x>.environment``: ``managed``, ``current`` or ``local`` (a path; its last
  component in ``environment_basename``, else null).
- ``sides.<x>.resolved[]``: ``{name, version, source, sha}`` (``basename`` for a local
  source; ``library``, its index on ``.libPaths()``, for R) for each package the side
  requested or imports; one the environment lacks has ``source``
  ``not_found_in_environment`` and null ``version``.
- ``sides.<x>.r`` (the version the submission asked for), ``sides.<x>.resolved_r`` (the
  version the side wanted: that one or, with ``PYQ_RIG_ADD=1``, the R release at a pinned
  side's as-of date; null when neither applies) and ``sides.<x>.resolved_r_fallback`` (true when
  that version could not be had and the default R ran: ``language_version`` says which).
- ``sizes[].data``: for a CSV file, ``id`` is its basename; for a URL, the URL without
  credentials, with ``fetched_at`` and ``cache_hit``; both carry ``file_sha256``.
- ``sizes[].agreement``: ``{tables, headline, values, not_comparable, outcomes}``, defined in
  ``agreement``. ``headline`` is ``{digits, table, column, key}``, the fewest digits over
  every numeric column except p-values, or null when no pair of values there has digits.
  ``values`` is ``{compared, on_a, on_b, identical, missing_on_both, infinite_on_both}``.
  ``not_comparable[]`` is ``{kind, table, column, key, count, a, b}`` for everything that
  has no counterpart. In ``tables[].columns[]``, ``worst`` is the column's fewest digits,
  ``cells`` its rows by class, ``not_comparable`` its cells missing on one side only and
  ``mismatches`` a text column's cells that differ.
- ``sizes[].speed.<x>`` holds the warm samples only (``per_call_ns``, ``extract_ns``); each
  process's start-up, load and first-call times are under ``sizes[].sides.<x>``.
- ``sizes[].data_error``: ``{kind, message}`` when the data could not be prepared, with
  ``kind`` one of ``could_not_fetch_source``, ``input_too_large`` or ``data_invalid``
  (it is also an outcome); otherwise null.
- ``sizes[].sides.<x>.extract_ns``: per process, the time of the code's
  ``extract(result)`` on the first call's result (timed apart from the
  call); an empty list when the code defines no ``extract`` or no process finished a
  first call. ``speed.<x>.extract_ns`` holds the warm samples' times (one per sample
  event), and ``sizes[].sides.<x>.extract_outweighs_call`` is true when extract took
  longer than a call (outcome ``extract_outweighs_call``).
- ``sizes[].sides.<x>.status``: ``ok``, ``load_error``, ``call_error``, ``unsupported``,
  ``timeout``, ``crashed``, ``install_failed`` or ``not_run``; ``.error`` is ``{phase, kind,
  message, traceback}``, or null.
- ``sizes[].sides.<x>.warnings``: the distinct warnings the side raised during its calls
  and ``extract`` at this size, in the order first seen, over every process: Python's as
  ``Category: message``, R's as the message. Only warnings the side's code let through
  (its own filters, ``suppressWarnings``) and only after loading; at most 20, each cut to
  500 characters and scrubbed like error messages. ``warnings_capped`` is true when more
  were raised than are kept. Outcome ``warned``.
- ``sizes[].sides.<x>.log_tail`` (the end of the failing process's log, scrubbed of
  local paths) and ``sizes[].sides.<x>.not_run_reason``: ``timed_out_at_smaller_size``,
  ``data_error`` or ``side_time_used`` when the status is ``not_run``, else null.
- ``sizes[].sides.<x>.self_agreement``: ``{varied, min_digits, mismatches,
  not_comparable}``, defined in ``comparison``.
- ``sizes[].input_check``: ``{matched, differences}``. ``differences[]`` is ``{side, column,
  fields}``: ``fields`` is ``["nrows"]`` (with a null ``column``), ``["present"]`` for a
  column that only one of the source and the side's echo has, or the facts in which a
  column differs: ``position``, ``type`` (int32 against float64 is no difference),
  ``missing``, ``labels``, ``ordered`` and ``checksum``.
- ``sizes[].alignment.tables[].aligned_rows`` and ``.row_labels`` (columns that name the
  rows of a table without keys); ``sizes[].alignment.only_a_tables`` and
  ``.only_b_tables`` (each table's name and its number of output values);
  ``sizes[].extracts.<x>.<table>.nrows`` and ``.truncated``.
- ``sizes[].extracts.worst_rows[]``: ``{table, column, rows}``, with ``rows[]`` as ``{key,
  a, b, digits}``, fewest digits first: the first row that differs infinitely, then up to
  five finite rows below 16 digits.

**Outcomes** of each size are listed once each, in the order ``size_outcomes`` adds them;
``docs/records.md`` explains them all.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .agreement import AgreementReport, digits_json, key_json
from .align import AlignmentReport, _datetime_text
from .frame import Column, Frame, _effective_mask, _first_appearance, value_fingerprint
from .timing import SpeedResult

RECORD_VERSION = 2
TEXT_MAX = 4096  # error tracebacks and log tails, in characters
ERRORED = frozenset({"load_error", "call_error", "crashed"})
DATA_ERRORS = ("could_not_fetch_source", "input_too_large", "data_invalid")
INTEGRITY_LEVELS = ("local", "isolated-users", "shared-user")
RUN_KEYS = (
    "id", "started", "finished", "trigger", "idempotency_key", "integrity", "compare_version",
    "compared_at",
)  # fmt: skip
MACHINE_KEYS = (
    "os", "os_version", "platform", "cpu_model", "cores", "memory_bytes",
)  # fmt: skip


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
                "only_a_columns": list(t.only_a_columns),
                "only_b_columns": list(t.only_b_columns),
                "ambiguous": {s: list(v) for s, v in t.ambiguous.items()},
                "type_mismatch": {n: list(v) for n, v in t.type_mismatch.items()},
                "row_labels": list(t.row_labels),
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
            "only_a_tables": dict(rep.only_a_tables),
            "only_b_tables": dict(rep.only_b_tables),
            "mappings": mappings,
            "outcomes": list(rep.outcomes),
        }
    )


def speed_json(res: SpeedResult) -> dict:
    return to_json_safe(asdict(res))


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
    """Per compared numeric column, the rows with the fewest digits of agreement that
    ``agreement`` (``compare(rep)``) kept, as ``{key, a, b, digits}`` with values as repr
    strings."""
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
                    "digits": digits_json(d),
                }
                for i, d in c.worst_rows
            ]
            out.append({"table": t.name, "column": c.column, "rows": rows})
    return out


# ---------------------------------------------------------------- the input check


def _facts(col: Column) -> dict[str, Any]:
    """What the value fingerprint sees of one column. Whole and decimal numbers are of one
    type: pandas loads whole numbers with missing values as decimals."""
    mask = _effective_mask(col, numeric=True)
    labels = _first_appearance(col, mask)[1] if col.type == "string" else col.labels
    return {
        "type": "number" if col.type in ("int32", "float64") else col.type,
        "missing": 0 if mask is None else int(mask.sum()),
        "labels": tuple(labels or ()),
        "ordered": bool(col.ordered),
        "checksum": value_fingerprint(Frame("column", (col,))),
    }


def _differences(source: Frame, echo: Frame, side: str) -> list[dict]:
    """How one side's echo differs from the source data (see the module docstring)."""

    def diff(column: str | None, fields: list[str]) -> dict:
        return {"side": side, "column": column, "fields": fields}

    out = [diff(None, ["nrows"])] if source.nrows != echo.nrows else []
    src = {c.name: c for c in source.columns}
    got = {c.name: c for c in echo.columns}
    shared_src = [n for n in src if n in got]
    shared_got = [n for n in got if n in src]
    for name in {**src, **got}:
        if name not in got or name not in src:
            out.append(diff(name, ["present"]))
            continue
        fields = ["position"] if shared_src.index(name) != shared_got.index(name) else []
        want, have = _facts(src[name]), _facts(got[name])
        fields += [f for f in want if want[f] != have[f]]
        if fields:
            out.append(diff(name, fields))
    return out


def input_check(source: Frame, echoes: Mapping[str, Frame | None]) -> dict:
    """Compare each side's input echo with the source data.

    ``matched`` is True when the value fingerprints of the source and both echoes are
    equal, False when an echo differs, and None when an echo is missing and none differs.
    """
    want = value_fingerprint(source)
    got = {side: echo for side, echo in echoes.items() if echo is not None}
    differ = [side for side, echo in got.items() if value_fingerprint(echo) != want]
    return {
        "matched": False if differ else (True if len(got) == len(echoes) else None),
        "differences": [d for side in differ for d in _differences(source, got[side], side)],
    }


# ---------------------------------------------------------------- outcomes


def size_outcomes(
    *,
    statuses: Mapping[str, str],
    input_matched: bool | None,
    data_error: str | None = None,
    too_large: Iterable[str] = (),
    unreadable: Iterable[str] = (),
    alignment: Sequence[str] = (),
    agreement: Sequence[str] = (),
    stochastic: bool = False,
    extract_outweighs: Mapping[str, bool] | None = None,
    warned: Mapping[str, bool] | None = None,
) -> list[str]:
    """The structural outcomes of one size. ``data_error`` is the kind of data problem;
    ``agreement`` holds the agreement's outcomes (``values_not_comparable``)."""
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


def extract_outweighs_call(speed_side: object) -> bool:
    """True when a side's extract() took longer than one of its calls (medians of the speed
    measurement's samples). First calls are no evidence: their one-off costs (loading a
    namespace in extract, say) differ."""
    samples = speed_side if isinstance(speed_side, Mapping) else {}
    extract, calls = clean_ns(samples.get("extract_ns")), clean_ns(samples.get("per_call_ns"))
    return bool(extract and calls) and statistics.median(extract) > statistics.median(calls)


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
        files[env_hash.split(":", 1)[-1]] = dumps(manifest)
    out.mkdir(parents=True, exist_ok=True)
    for hex_part, body in files.items():
        (out / "envs").mkdir(exist_ok=True)
        (out / "envs" / f"{hex_part}.json").write_text(body + "\n", encoding="utf-8")
    path = out / "record.json"
    tmp = path.with_name("record.json.part")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
