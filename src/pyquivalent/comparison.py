"""The compare stage: build the record from ``raw/`` alone (see ``raw`` for the layout).

For each size it reads the data, the input echoes and the first outputs, then computes
the input check, the alignment and agreement, the certified comparison (a certified
dataset only), self-agreement, the outcomes and the extracts. It writes
``out_dir/record.json`` and ``out_dir/envs/<hash>.json``. The record is a function of
``raw/`` only: comparing the same ``raw/`` again, anywhere, gives the same record, apart
from ``run.compared_at`` (and ``run.compare_version``, the version comparing).

**Self-agreement** of a side: within a process, each variant (an output that differed
from that process's first) against its first output; across processes, each process's
first output against the first process's. Both outputs are that side's, so the side's
own ``column_map`` applies to both (the submission's preset and keys as given). A
process whose first output is bit-identical to the first process's reuses one comparison
of the base output with itself, so it gets exactly what aligning it would give (the cap,
or no digits when nothing numeric is compared or the alignment is blocked). ``varied``
says whether any output differed at all, ``min_digits`` is the fewest digits found over
finite pairs (None when nothing numeric was compared or a comparison was blocked), and
``not_comparable`` counts the cells that had no digits
(one output missing a value the other has, or infinities that differ).

**Certified values** (NIST datasets): each side's outputs, under the side's own
``column_map``, are aligned against the certified table (``term``, ``value``,
``std_error``). The certified ``value`` is the estimate, so it is renamed to
``estimate`` when the side has an estimate column; a side with only a ``value`` column (a
named vector or Series) is compared value to value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import __version__, record
from .agreement import SelfAgreement, compare, self_agreement
from .align import align, side_names
from .config import Limits
from .envs import common
from .frame import Frame, FrameError, FrameTooLarge, fingerprint, read_frame, read_tables
from .publish import local_ref, public_location, public_ref, publish_manifest
from .raw import SIDES, Scrubber, load_submission, now, read_json, side_of
from .submission import CompareSpec, Side, Submission, _norm, _pkg_name
from .worker import merge_warnings, reported_texts

# The certified table (columns term, value, std_error): its value is the estimate.
CERTIFIED_MAP = {"value": "estimate"}


def _flag(values: list[bool | None]) -> bool | None:
    """True if any process says True, False if any says False, else None."""
    if any(v is True for v in values):
        return True
    return False if any(v is False for v in values) else None


def _side_spec(spec: CompareSpec, side: str) -> CompareSpec:
    """``spec`` for comparing a side with itself: its column map on both outputs."""
    own = dict(spec.column_map.get(side, {}))
    return replace(spec, column_map={"a": own, "b": dict(own)})


def _certified(
    tables: Mapping[str, Frame] | None,
    cert: Frame,
    data: Frame | None,
    side_map: Mapping[str, str],
) -> dict | None:
    """A side's outputs (under its own ``side_map``) against the certified values: the
    AgreementReport JSON, plus the alignment's outcomes."""
    if tables is None:
        return None
    column_map = {"a": dict(side_map)}
    if "estimate" in side_names(tables, "a", CompareSpec(column_map={"a": dict(side_map)})):
        column_map["b"] = dict(CERTIFIED_MAP)
    spec = CompareSpec(preset="statistics", column_map=column_map)
    rep = align(tables, {"result": cert}, spec=spec, data=data)
    agreement = compare(rep).to_json()
    return {**agreement, "outcomes": list(dict.fromkeys([*rep.outcomes, *agreement["outcomes"]]))}


def _fingerprints(tables: Mapping[str, Frame]) -> dict[str, str]:
    return {n: fingerprint(f) for n, f in tables.items()}


class _Comparison:
    def __init__(self, out_dir: Path, sub: Submission, limits: Limits) -> None:
        self.out_dir, self.sub, self.limits = out_dir, sub, limits

    def tables(self, rel: str) -> dict[str, Frame]:
        return read_tables(self.out_dir / rel, max_bytes=self.limits.output_max_bytes)

    def frame(self, rel: str | None) -> Frame | None:
        if not rel:
            return None
        try:
            return read_frame(self.out_dir / rel)
        except FrameError:
            return None

    def self_agreement(
        self, side: str, procs: list[dict], base: dict[str, Frame] | None
    ) -> dict | None:
        """``base``: the side's first output, as ``size`` already read it (None if it
        could not, and then neither can this)."""
        spec = _side_spec(self.sub.compare, side)
        firsts: list[dict[str, Frame] | None] = []
        for p in procs:
            if p["first"] and base is not None and not any(f is not None for f in firsts):
                firsts.append(base)
                continue
            try:
                firsts.append(self.tables(p["first"]) if p["first"] else None)
            except FrameError:
                firsts.append(None)
        present = [f for f in firsts if f is not None]
        if not present:
            return None
        base = present[0]
        base_fp = _fingerprints(base)
        varied = not all(p["same"] for p in procs)
        found: list[SelfAgreement] = []
        variants = 0
        identical: SelfAgreement | None = None  # the base against itself, computed once
        for p, first in zip(procs, firsts, strict=True):
            for v in p["variants"]:
                variants += 1
                varied = True
                try:
                    other = self.tables(v)
                except FrameError:
                    found.append(SelfAgreement(None, 0, True))
                    continue
                if first is None:
                    found.append(SelfAgreement(None, 0, True))
                else:
                    found.append(self_agreement(first, other, spec))
            if first is not None and first is not base:
                if _fingerprints(first) == base_fp:  # bit-identical: one alignment for all
                    if identical is None:
                        identical = self_agreement(base, base, spec)
                    found.append(identical)
                    continue
                varied = True
                found.append(self_agreement(base, first, spec))
        scored = [f.digits for f in found if f.digits is not None]
        blocked = not found or any(f.blocked for f in found)
        return {
            "varied": varied,
            "min_digits": None if blocked or not scored else min(scored),
            "variants": variants,
            "processes": len(present),
            "not_comparable": sum(f.not_comparable for f in found),
        }

    def size(self, ex: Mapping[str, Any]) -> dict:
        data = read_frame(self.out_dir / ex["data_dir"]) if ex.get("data_dir") else None
        outputs: dict[str, dict[str, Frame] | None] = {}
        too_large: list[str] = []
        unreadable: list[str] = []
        echoes: dict[str, Frame | None] = {}
        sides: dict[str, dict] = {}
        for s in SIDES:
            x = ex["sides"][s]
            procs = x["processes"]
            firsts = [p["first"] for p in procs if p["first"]]
            outputs[s] = None
            if firsts:
                try:
                    outputs[s] = self.tables(firsts[0])
                except FrameTooLarge:
                    too_large.append(s)
                except FrameError:
                    unreadable.append(s)
            echoes[s] = self.frame(next((p["echo"] for p in procs if p["echo"]), None))

            def times(key: str, procs: list[dict] = procs) -> list[int]:
                return [p[key] for p in procs if p[key] is not None]

            sides[s] = {
                "status": x["status"],
                "error": x["error"],
                "log_tail": x["log_tail"],
                "not_run_reason": record.not_run_reason(x["status"], x.get("not_run_reason")),
                "startup_ns": times("startup_ns"),
                "data_load_ns": times("data_load_ns"),
                "code_load_ns": times("code_load_ns"),
                "first_call_ns": times("first_call_ns"),
                "extract_ns": [p["extract_ns"] for p in procs if p.get("extract_ns") is not None],
                "modified_input": _flag([p["modified_input"] for p in procs]),
                "self_agreement": self.self_agreement(s, procs, outputs[s]),
                **_warnings(procs),
            }
        check = record.input_check(data, echoes) if data is not None else None
        speed_raw = ex.get("speed") or {}
        for s in SIDES:
            sides[s]["extract_outweighs_call"] = record.extract_outweighs_call(
                sides[s], speed_raw.get(s)
            )

        alignment = agreement = None
        worst: list[dict] = []
        a, b = outputs["a"], outputs["b"]
        if a is not None and b is not None:
            rep = align(a, b, spec=self.sub.compare, data=data)
            alignment = record.alignment_json(rep)
            report = compare(rep)
            agreement = report.to_json()
            worst = record.worst_rows(rep, report)
        certified = None
        cert = self.frame(ex.get("certified_dir"))
        if cert is not None:
            cmap = self.sub.compare.column_map
            certified = {s: _certified(outputs[s], cert, data, cmap.get(s, {})) for s in SIDES}

        outcomes = record.size_outcomes(
            statuses={s: sides[s]["status"] for s in SIDES},
            input_matched=check["matched"] if check else None,
            modified={s: sides[s]["modified_input"] for s in SIDES},
            data_error=(ex.get("data_error") or {}).get("kind"),
            too_large=too_large,
            unreadable=unreadable,
            alignment=alignment["outcomes"] if alignment else (),
            agreement=agreement["outcomes"] if agreement else (),
            stochastic=self.sub.a.stochastic or self.sub.b.stochastic,
            extract_outweighs={s: sides[s]["extract_outweighs_call"] for s in SIDES},
            warned={s: bool(sides[s]["warnings"]) for s in SIDES},
        )
        lim = self.limits
        extracts: dict[str, Any] = {}
        for s in SIDES:
            tables = outputs[s]
            extracts[s] = (
                None
                if tables is None
                else record.extract_tables(
                    tables, max_rows=lim.extract_max_rows, max_bytes=lim.extract_max_bytes
                )
            )
        extracts["worst_rows"] = worst
        return {
            "size": ex["size"],
            "data": ex["data"],
            "data_error": ex.get("data_error"),
            "input_check": check,
            "sides": sides,
            "alignment": alignment,
            "agreement": agreement,
            "certified": certified,
            "speed": ex.get("speed"),
            "outcomes": outcomes,
            "extracts": extracts,
        }


NOT_FOUND = "not_found_in_environment"
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def _bare(ref: str, lang: str) -> str:
    """A requested ref without R's ``type::`` prefix."""
    ref = ref.strip()
    return ref.split("::", 1)[-1] if lang == "r" else ref


def _warnings(procs: list[dict]) -> dict[str, Any]:
    """The distinct warnings of a side's processes at one size, in the order first seen
    (at most ``MAX_WARNINGS``), and whether any were dropped."""
    seen: list[str] = []
    capped = any(p.get("warnings_capped") is True for p in procs)
    for p in procs:
        capped = merge_warnings(seen, reported_texts(p.get("warnings"))) or capped
    return {"warnings": seen, "warnings_capped": capped}


def _resolved(side: Side, packages: list[dict]) -> list[dict]:
    """The installed versions of the packages a side asked for (or its code imports),
    then each such package the environment does not have, with source
    ``not_found_in_environment``. A local ref is matched by the package name it gives
    (Python ``name @ file:///...``), else by its location's basename against the
    packages' names and recorded basenames; one that matches nothing is skipped, so a
    path is never shown as a name. A bare URL request names no package and is skipped.
    A package in several R libraries is listed once, from the first library (the one R
    loads)."""
    lang = side.language
    named: list[str] = []
    bare: set[str] = set()  # basenames of local refs that give no name
    for ref in side.packages:
        local = local_ref(ref, lang)
        if local is None:
            if not _URL.match(_bare(ref, lang)):
                named.append(_pkg_name(ref, lang))
        elif local[0] is not None:
            named.append(_pkg_name(local[0], lang))
        else:
            bare.add(local[1])
    wanted = named + list(side.inferred)
    names = {_norm(n, lang) for n in wanted}
    bare_names = {_norm(b, lang) for b in bare}
    found: dict[str, dict] = {}
    for p in packages:
        name = str(p.get("name") or "")
        key = _norm(name, lang)
        if not name or key in found:
            continue
        if key in names or key in bare_names or p.get("basename") in bare:
            found[key] = p
    missing = [
        {"name": n, "version": None, "source": NOT_FOUND, "sha": None}
        for n in dict.fromkeys(wanted)
        if _norm(n, lang) not in found
    ]
    return [*found.values(), *missing]


def _environment(side: Side) -> tuple[str, str | None]:
    """How a side's environment is published: ``managed``, ``current`` or ``local`` (a
    path, of which only the basename is kept)."""
    if side.environment is None:
        return "managed", None
    if side.environment == "current":
        return "current", None
    return "local", public_location(side.environment)


def _cold_start(side: Side, managed: bool | None) -> dict:
    """How cold each side starts: every run gets a fresh ``NUMBA_CACHE_DIR`` (execute stage); Python
    bytecode is compiled at install for managed environments (``uv pip install
    --compile-bytecode``) and unknown for others; R has no such step (None)."""
    compiled = (True if managed else None) if side.language == "python" else None
    return {"fresh_numba_cache": True, "bytecode_compiled_at_install": compiled}


def _side_record(
    sub: Submission,
    name: str,
    env: Mapping[str, Any],
    published: Mapping[str, Any] | None,
    env_hash: str | None,
    sizes: list[dict],
    scrub: Scrubber,
) -> dict:
    side = side_of(sub, name)
    m = published or {}
    timer = next(
        (
            p["timer_resolution_ns"]
            for ex in sizes
            for p in ex["sides"][name]["processes"]
            if p["timer_resolution_ns"]
        ),
        None,
    )
    environment, environment_name = _environment(side)
    return {
        "language": side.language,
        "language_version": m.get("language_version"),
        "implementation": m.get("implementation"),
        "code": side.code,
        "packages": [public_ref(p, side.language) for p in side.packages],
        "inferred": list(side.inferred),
        "resolved": _resolved(side, m.get("packages") or []) if published else [],
        "environment": environment,
        "environment_basename": environment_name,
        "managed": env.get("managed"),
        "threads": env.get("threads"),
        "threads_env": m.get("threads_env"),
        "threadpool_info": m.get("threadpool_info"),
        "cold_start": _cold_start(side, env.get("managed")),
        "frame": side.frame,
        "python": side.python,
        "r": side.r,
        "resolved_r": m.get("resolved_r"),
        "resolved_r_fallback": m.get("resolved_r_fallback"),
        "stochastic": side.stochastic,
        "seed": side.seed,
        "as_of": env.get("as_of"),
        "env_hash": env_hash,
        "blas": m.get("blas"),
        "lapack": m.get("lapack"),
        "locale": m.get("locale"),
        "timer_resolution_ns": timer,
        "install": {
            "status": env["status"],
            "error": scrub(env.get("error")),
            "log_tail": scrub(env.get("log_tail")),
        },
    }


def compare_stage(out_dir: Path) -> Path:
    """Build and write the record of the run in ``out_dir/raw``; return its path.

    The environment manifests are published first (``publish.publish_manifest``: local
    sources reduced to names, then scrubbed of local paths), and the record copies only
    published values. Each published manifest is written under its own hash, which the
    record names."""
    raw = out_dir / "raw"
    sub = load_submission(raw)
    run = read_json(raw / "run.json")
    envs = read_json(raw / "envs.json")
    executed = read_json(raw / "execute.json")
    scrub = Scrubber.for_run(out_dir)
    cmp = _Comparison(out_dir, sub, Limits(**executed["limits"]))
    size_execs = [read_json(raw / name / "execute.json") for name in executed["sizes"]]
    published: dict[str, dict | None] = dict.fromkeys(SIDES)
    hashes: dict[str, str | None] = dict.fromkeys(SIDES)
    for s in SIDES:
        if envs[s]["status"] == "ok" and envs[s].get("manifest") is not None:
            published[s] = publish_manifest(envs[s]["manifest"], scrub, drop=common.VOLATILE_KEYS)
            hashes[s] = common.env_hash(published[s] or {})
    content_hash = sub.content_hash()
    rec = record.build_record(
        submission={
            "id": content_hash.split(":", 1)[1][:16],
            "content_hash": content_hash,
            "title": sub.title,
            "normalized": sub.public_json(),
        },
        run={
            **run,
            "finished": executed["finished"],
            "compare_version": __version__,
            "compared_at": now(),
        },  # fmt: skip
        machine=executed["machine"],
        sides={
            s: _side_record(sub, s, envs[s], published[s], hashes[s], size_execs, scrub)
            for s in SIDES
        },
        sizes=[cmp.size(ex) for ex in size_execs],
        envs=hashes,
        pyquivalent_version=run["pyquivalent_version"],
    )
    manifests: dict[str, dict] = {}
    for s, m in published.items():
        h = hashes[s]
        if m is not None and h is not None:
            manifests[h] = m
    return record.write_record(rec, manifests, out_dir)
