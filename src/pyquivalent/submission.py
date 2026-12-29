"""Submissions: the user's request, parsed, validated and normalised."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from . import infer
from .config import SIZE_LADDER
from .data import DataSpec
from .generators import recipe
from .publish import public_submission

Language = Literal["r", "python"]

_SIDE_KEYS = (
    "language", "code", "packages", "threads", "frame", "python", "r",
    "environment", "stochastic", "seed", "inferred", "subject",
)  # fmt: skip
_TOP_KEYS = ("title", "description", "os", "variation_of", "a", "b", "data", "compare")
_DATA_SOURCES = ("generator", "csv")
_DATA_KEYS = (*_DATA_SOURCES, "params", "seed", "sizes")
_COMPARE_KEYS = ("preset", "keys", "column_map", "order_matters")
SHA = re.compile(r"[0-9a-f]{40}")
MAX_SEED = 2**31 - 1  # R's set.seed takes a 32-bit signed integer
# "4.4" or "4.4.1", "3.12" or "3.12.4": rig and uv get it as an argument, so nothing else
VERSION = re.compile(r"\d+\.\d+(?:\.\d+)?", re.ASCII)
# A GitHub tarball of one commit: https://codeload.github.com/<owner>/<repo>/tar.gz/<sha>
CODELOAD = re.compile(
    r"https?://codeload\.github\.com/([\w.-]+)/([\w.-]+)/(?:legacy\.)?(?:tar\.gz|zip)/"
    r"([0-9a-f]{40})(?![0-9a-f])"
)
# What names one version: in Python name==version (no "*") or a git URL of one GitHub commit
_PY_EQ = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*([^\s;,*=]+)(?=[\s;,]|$)"
)
_PY_GITHUB = re.compile(r"github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?@([0-9a-f]{40})\b")
_PAK_NAME = re.compile(r"^([A-Za-z0-9.]+)=")  # pak's "name=ref" form
_PAK_VERSION = re.compile(r"\d[\w.\-]*")
_PAK_GITHUB = re.compile(r"([\w.-]+)/([\w.-]+)(?:/.*)?")  # owner/repo[/subdir]
_GITHUB_URL = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?")


@dataclass(frozen=True)
class Side:
    language: Language
    code: str
    packages: tuple[str, ...]  # requested refs (pak refs for R, PEP 508 for Python)
    inferred: tuple[str, ...]  # names inferred from code and not already requested
    threads: int | None = None  # None = all cores
    frame: Literal["pandas", "polars"] | None = None  # Python only; default "pandas"
    python: str | None = None  # e.g. "3.13"
    r: str | None = None  # e.g. "4.4" or "4.4.1": the default R if it matches, else rig's
    environment: str | None = None  # None = managed; "current" or a path = unmanaged
    stochastic: bool = False
    seed: int = 12345
    subject: str | None = None  # the package under test (a name); None: the first package

    def to_json(self) -> dict:
        out = {
            "language": self.language,
            "code": self.code,
            "packages": list(self.packages),
            "inferred": list(self.inferred),
            "threads": self.threads,
            "frame": self.frame,
            "python": self.python,
            "r": self.r,
            "environment": self.environment,
            "stochastic": self.stochastic,
            "seed": self.seed,
        }
        if self.subject is not None:  # only when set: other submissions keep their hash
            out["subject"] = self.subject
        return out


@dataclass(frozen=True)
class CompareSpec:
    preset: Literal["statistics", "none"] = "statistics"
    keys: tuple[str, ...] | None = None
    column_map: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    order_matters: bool = False


class SubmissionError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("invalid submission:\n" + "\n".join(f"- {p}" for p in self.problems))


def _pkg_name(ref: str, language: str) -> str:
    """Bare, comparable package name of a requested ref."""
    ref = ref.strip()
    if language == "r":
        if m := _PAK_NAME.match(ref):
            return m.group(1)
        ref = ref.split("::", 1)[-1]
        ref = re.split(r"[@#(\s]", ref, maxsplit=1)[0]
        return ref.rsplit("/", 1)[-1]
    m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", ref)
    return _norm(m.group(0) if m else ref, "python")


def _norm(name: str, language: str) -> str:
    """A package name as compared: as written for R, PEP 503-normalised for Python."""
    return name if language == "r" else re.sub(r"[-_.]+", "-", name).lower()


def exact_version(ref: str, language: str) -> tuple[str, str, str] | None:
    """The one release or commit a requested ref names, where its date can be looked up
    (``envs.asof``): ``("pypi" or "cran", name, version)`` or ``("github", "owner/repo",
    commit or tag)``. None for a range, a wildcard, a branch or any other source."""
    ref = ref.strip()
    if language == "python":
        if m := _PY_EQ.match(ref):
            return "pypi", m.group(1), m.group(2)
        if m := _PY_GITHUB.search(ref) or CODELOAD.search(ref):
            return "github", f"{m.group(1)}/{m.group(2)}", m.group(3)
        return None
    kind, _, rest = _PAK_NAME.sub("", ref).rpartition("::")
    body, _, at = rest.rpartition("@")
    kind = kind.lower()
    commit = SHA.fullmatch(at)
    if not commit and not _PAK_VERSION.fullmatch(at):
        return None
    m = _GITHUB_URL.fullmatch(body) if kind == "git" else _PAK_GITHUB.fullmatch(body)
    if m and kind in ("", "github", "git"):
        return "github", f"{m.group(1)}/{m.group(2)}", at
    if body and "/" not in body and not commit and kind in ("", "cran", "standard"):
        return "cran", body, at
    return None


def ref_pinned(ref: str, language: str) -> bool:
    """True if a requested ref names one exact version or commit (:func:`exact_version`)."""
    return exact_version(ref, language) is not None


def side_is_pinned(s: Side) -> bool:
    """A side is pinned when it names at least one package, nothing was inferred and every
    requested ref is pinned: its newest pin then dates the whole environment. A side with no
    package at all has nothing to date it, so it takes the latest releases."""
    return (
        bool(s.packages) and not s.inferred and all(ref_pinned(p, s.language) for p in s.packages)
    )


@dataclass(frozen=True)
class Submission:
    title: str
    description: str
    a: Side
    b: Side
    data: DataSpec
    compare: CompareSpec
    os: tuple[str, ...] = ("linux",)
    variation_of: str | None = None

    def to_json(self) -> dict:
        d = self.data
        data = {d.kind: d.source, "params": dict(d.params), "seed": d.seed, "sizes": list(d.sizes)}
        c = self.compare
        return {
            "title": self.title,
            "description": self.description,
            "os": list(self.os),
            "variation_of": self.variation_of,
            "a": self.a.to_json(),
            "b": self.b.to_json(),
            "data": data,
            "compare": {
                "preset": c.preset,
                "keys": None if c.keys is None else list(c.keys),
                "column_map": {k: dict(v) for k, v in c.column_map.items()},
                "order_matters": c.order_matters,
            },
        }

    def public_json(self) -> dict:
        """``to_json`` as published: local CSV and environment paths reduced to their
        basenames, URL credentials hidden (``publish.public_submission``)."""
        return public_submission(self.to_json())

    def content_hash(self) -> str:
        """``sha256:`` of the public form, without title and description."""
        j = self.public_json()
        j.pop("title")
        j.pop("description")
        blob = json.dumps(j, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def is_pinned(self, side: Literal["a", "b"]) -> bool:
        return side_is_pinned(self.a if side == "a" else self.b)


# ------------------------------------------------------------------ parsing


def _str_list(v: Any, path: str, problems: list[str]) -> tuple[str, ...] | None:
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return tuple(v)
    problems.append(f"{path} must be a list of text values")
    return None


def _unknown(raw: Mapping, allowed: tuple[str, ...], path: str, problems: list[str]) -> None:
    for k in raw:
        if k not in allowed:
            problems.append(f"{path}: unknown key {k!r}; allowed keys: {', '.join(allowed)}")


def _parse_side(raw: Any, name: str, problems: list[str]) -> Side | None:
    path = f"[{name}]"
    if not isinstance(raw, Mapping):
        problems.append(f"{path} is missing or is not a table")
        return None
    n0 = len(problems)
    _unknown(raw, _SIDE_KEYS, path, problems)
    lang = raw.get("language")
    if lang not in ("r", "python"):
        problems.append(f'{path}.language must be "r" or "python", got {lang!r}')
    code = raw.get("code")
    if not isinstance(code, str) or not code.strip():
        problems.append(f"{path}.code is missing or empty")
    pk = raw.get("packages", [])
    packages = _str_list(pk, f"{path}.packages", problems)
    threads = raw.get("threads")
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, int) or threads < 1
    ):
        problems.append(f"{path}.threads must be a whole number of at least 1 (omit for all cores)")
    frame = raw.get("frame")
    if lang == "r" and frame is not None:
        problems.append(f"{path}.frame applies to Python sides only; remove it from an R side")
    elif frame is not None and frame not in ("pandas", "polars"):
        problems.append(f'{path}.frame must be "pandas" or "polars", got {frame!r}')
    elif lang == "python" and frame is None:
        frame = "pandas"
    for key in ("python", "r", "environment"):
        if key in raw and raw[key] is not None and not isinstance(raw[key], str):
            problems.append(f"{path}.{key} must be text")
    for key, tool, example in (("r", "R", "4.4 or 4.4.1"), ("python", "Python", "3.12 or 3.12.4")):
        version = raw.get(key)
        if version is None:
            continue
        if lang in ("r", "python") and lang != key:
            problems.append(f"{path}.{key} applies to {tool} sides only; remove it from this side")
        elif isinstance(version, str) and not VERSION.fullmatch(version):
            problems.append(f"{path}.{key} must be a version number of {tool} such as {example}")
        elif raw.get("environment") is not None:
            problems.append(
                f"{path}.{key} can't be combined with environment: an existing {tool} runs as it is"
            )
    stochastic = raw.get("stochastic", False)
    if not isinstance(stochastic, bool):
        problems.append(f"{path}.stochastic must be true or false")
    seed = raw.get("seed", 12345)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        problems.append(
            f"{path}.seed must be a whole number from 0 to {MAX_SEED} (R's set.seed range)"
        )
    if len(problems) > n0 or lang not in ("r", "python") or packages is None:
        return None
    assert isinstance(code, str)
    have = {_pkg_name(p, lang) for p in packages}
    found = infer.r_packages(code) if lang == "r" else infer.python_packages(code)
    inferred = tuple(n for n in found if _norm(n, lang) not in have)
    subject = raw.get("subject")
    if subject is not None:
        names = [_pkg_name(p, lang) for p in packages] + list(inferred)
        want = _norm(subject.strip(), lang) if isinstance(subject, str) else None
        match = next((n for n in names if _norm(n, lang) == want), None)
        if match is None:
            listed = ", ".join(names) or "none"
            problems.append(
                f"{path}.subject must name one of the side's packages ({listed}), got {subject!r}"
            )
            return None
        # stored as the package is named; the first package is the subject anyway, so
        # naming it changes nothing (and makes no new submission)
        subject = None if match == names[0] else match
    return Side(
        language=lang,
        code=code,
        packages=packages,
        inferred=inferred,
        threads=threads,
        frame=frame,
        python=raw.get("python"),
        r=raw.get("r"),
        environment=raw.get("environment"),
        stochastic=stochastic,
        seed=seed,
        subject=subject,
    )


def _parse_data(raw: Any, problems: list[str]) -> DataSpec | None:
    if not isinstance(raw, Mapping):
        problems.append("[data] is missing or is not a table")
        return None
    n0 = len(problems)
    _unknown(raw, _DATA_KEYS, "[data]", problems)
    present = [k for k in _DATA_SOURCES if k in raw]
    if len(present) != 1:
        problems.append(
            "[data] must set exactly one of generator or csv; "
            + (f"found {', '.join(present)}" if present else "found none")
        )
    seed = raw.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        problems.append("[data].seed must be a whole number of at least 0")
    sizes = raw.get("sizes", [10_000])
    if (
        not isinstance(sizes, (list, tuple))
        or not sizes
        or any(isinstance(s, bool) or not isinstance(s, int) for s in sizes)
    ):
        problems.append("[data].sizes must be a non-empty list of whole numbers")
        sizes = None
    else:
        bad = [s for s in sizes if s not in SIZE_LADDER]
        if bad:
            problems.append(
                f"[data].sizes {bad} are not on the size ladder; choose from "
                f"{', '.join(str(s) for s in SIZE_LADDER)}"
            )
    params = raw.get("params", {})
    if not isinstance(params, Mapping):
        problems.append("[data.params] must be a table")
        params = {}
    if len(present) != 1:
        return None
    kind = present[0]
    value = raw[kind]
    if not isinstance(value, str) or not value.strip():
        problems.append(f"[data].{kind} must be non-empty text")
    elif kind == "generator":
        try:
            recipe.validate(value, params)
        except recipe.RecipeError as e:
            problems.append(f"[data] generator parameters: {e}")
    if kind != "generator" and params:
        problems.append(f"[data.params] only applies to generators, not {kind}")
    if len(problems) > n0 or sizes is None:
        return None
    return DataSpec(
        kind=cast(Any, kind),
        source=value,
        params=dict(params),
        seed=seed,
        # For csv the sizes are kept as given; callers run once.
        sizes=tuple(sizes),
    )


def _parse_compare(raw: Any, problems: list[str]) -> CompareSpec:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        problems.append("[compare] must be a table")
        return CompareSpec()
    _unknown(raw, _COMPARE_KEYS, "[compare]", problems)
    preset = raw.get("preset", "statistics")
    if preset not in ("statistics", "none"):
        problems.append(f'[compare].preset must be "statistics" or "none", got {preset!r}')
    keys = raw.get("keys")
    if keys is not None:
        keys = _str_list(keys, "[compare].keys", problems)
    cmap = raw.get("column_map", {})
    out: dict[str, dict[str, str]] = {}
    if not isinstance(cmap, Mapping) or any(k not in ("a", "b") for k in cmap):
        problems.append("[compare].column_map may only have tables named a and b")
    else:
        for side, m in cmap.items():
            if not isinstance(m, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in m.items()
            ):
                problems.append(
                    f"[compare].column_map.{side} must map column names to column names"
                )
            else:
                out[side] = dict(m)
    om = raw.get("order_matters", False)
    if not isinstance(om, bool):
        problems.append("[compare].order_matters must be true or false")
    return CompareSpec(
        preset=preset if preset in ("statistics", "none") else "statistics",
        keys=keys,
        column_map=out,
        order_matters=om is True,
    )


def parse_submission(raw: Mapping) -> Submission:
    """Validate and normalise ``raw``; collect every problem, then raise once."""
    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise SubmissionError(["the submission must be a table of settings"])
    _unknown(raw, _TOP_KEYS, "submission", problems)
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        problems.append("title is missing or empty")
    desc = raw.get("description", "")
    if not isinstance(desc, str):
        problems.append("description must be text")
    os_ = raw.get("os", ["linux"])
    os_t = _str_list(os_, "os", problems)
    if os_t is not None:
        bad = [o for o in os_t if o not in ("linux", "macos", "windows")]
        if bad or not os_t:
            problems.append("os must be a non-empty list of linux, macos or windows")
    var = raw.get("variation_of")
    if var is not None and not isinstance(var, str):
        problems.append("variation_of must be text")
    a = _parse_side(raw.get("a"), "a", problems)
    b = _parse_side(raw.get("b"), "b", problems)
    data = _parse_data(raw.get("data"), problems)
    compare = _parse_compare(raw.get("compare"), problems)
    if problems or a is None or b is None or data is None or os_t is None:
        raise SubmissionError(problems)
    assert isinstance(title, str) and isinstance(desc, str)
    return Submission(
        title=title,
        description=desc,
        a=a,
        b=b,
        data=data,
        compare=compare,
        os=os_t,
        variation_of=var,
    )


def _beside(location: str | None, base: Path) -> str | None:
    """A relative local path resolved against ``base``; anything else as it is."""
    if location is None or location == "current" or "://" in location:
        return location
    p = Path(location).expanduser()
    return location if p.is_absolute() else str((base / p).resolve())


def load_submission(path: Path) -> Submission:
    """Read a submission file. A relative CSV path or environment path in it is resolved
    against the file's own directory, not the working directory."""
    sub = _load(Path(path))
    base = Path(path).resolve().parent
    data = sub.data
    if data.kind == "csv":
        data = replace(data, source=_beside(data.source, base))
    a = replace(sub.a, environment=_beside(sub.a.environment, base))
    b = replace(sub.b, environment=_beside(sub.b.environment, base))
    return replace(sub, a=a, b=b, data=data)


def _load(path: Path) -> Submission:
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise SubmissionError([f"{path.name}: expected a .toml or .json file"])
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as e:
        raise SubmissionError([f"{path.name} is not valid {suffix[1:].upper()}: {e}"]) from e
    return parse_submission(raw)
