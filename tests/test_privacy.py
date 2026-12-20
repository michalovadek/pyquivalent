"""Privacy: nothing a run publishes holds the home path."""

from __future__ import annotations

import json
import secrets
import sys
import urllib.parse
from importlib import metadata
from pathlib import Path

import pytest

from pyquivalent.envs import common


def _spellings(path: Path) -> set[str]:
    text = str(path)
    forms = {text, path.as_posix(), text.replace("\\", "\\\\"), text.replace("\\", "/")}
    forms.add(urllib.parse.quote(path.as_posix()))
    return {f.casefold() for f in forms if len(f) > 3}


def _strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_published_files_hold_no_home_path(py_run) -> None:
    """A dev-venv side (environment = "current") lists packages installed from local
    directories, such as an editable pyquivalent under the home directory: nothing the
    run publishes may hold the home path, in any spelling."""
    out, rec = py_run
    files = [out / "record.json", *sorted((out / "envs").glob("*.json"))]
    assert len(files) >= 2
    forms = _spellings(Path.home()) | _spellings(Path.home().resolve())
    for path in files:
        text = path.read_text(encoding="utf-8")
        low = text.casefold()
        for form in forms:
            assert form not in low, (path.name, form)
        for s in _strings(json.loads(text)):
            for form in forms:
                assert form not in s.casefold(), (path.name, s)
    # each published manifest is stored under its own hash
    for side in "ab":
        env = json.loads((out / "envs" / f"{rec['envs'][side].split(':', 1)[1]}.json").read_text(
            encoding="utf-8"))  # fmt: skip
        assert common.env_hash(env) == rec["envs"][side] == rec["sides"][side]["env_hash"]
    direct = metadata.distribution("pyquivalent").read_text("direct_url.json") or "{}"
    if json.loads(direct).get("dir_info", {}).get("editable"):
        pkgs = {p["name"]: p for p in env["packages"]}
        assert pkgs["pyquivalent"]["source"] == "local"
        assert pkgs["pyquivalent"]["basename"] == Path(sys.prefix).parent.name


R_COEF = "function(data) coef(lm(y ~ x1 + x2, data))\n"


@pytest.mark.r
def test_requested_local_refs_publish_no_path(tmp_path, tmp_cache, rscript) -> None:
    """Sides that request packages by local path (Python ``name @ file:///...`` and a bare
    directory, R ``local::...``) publish only names, and never a path as a name. The run
    is also the suite's R-against-Python run (lm against numpy's lstsq)."""
    from runs import FAST, LIMITS, SERIES_LSTSQ, load_record, py_side, submission

    from pyquivalent.run import run_submission

    home = Path.home()
    repo = Path(__file__).resolve().parents[1]
    # Paths outside the home directory are not scrubbed, so they must never be published
    # at all: one created under the test's directory, one at a fixed system location.
    token = f"pyqoutside{secrets.token_hex(4)}"
    made = tmp_path / token / "pypkg2"
    made.mkdir(parents=True)
    system = Path("D:/" if sys.platform == "win32" else "/opt") / token / "pkgd"
    py_refs = [f"mypkg @ {(home / 'src' / 'mypkg').as_uri()}", str(repo), str(made), str(system)]
    r_refs = [f"local::{home / 'src' / 'rlocalpkg'}", f"local::{tmp_path / token / 'rpkg2'}"]
    sub = submission(
        py_side(SERIES_LSTSQ, packages=py_refs),
        {"language": "r", "code": R_COEF, "environment": "current", "packages": r_refs},
    )
    out = tmp_path / "out"
    rec = load_record(run_submission(sub, out, limits=LIMITS, speed=FAST))
    s = rec["sizes"][0]
    assert rec["sides"]["b"]["language"] == "r"
    assert s["sides"]["a"]["status"] == "ok" and s["sides"]["b"]["status"] == "ok"
    assert s["input_check"]["matched"] is True
    table = s["alignment"]["tables"][0]
    assert table["keys"] == ["term"] and table["aligned_rows"] == 3
    assert table["rows_only_a"] == 0 and table["rows_only_b"] == 0
    assert s["agreement"]["headline"]["digits"] >= 10 and s["speed"] is not None
    forms = _spellings(home) | _spellings(home.resolve())
    for path in [out / "record.json", *sorted((out / "envs").glob("*.json"))]:
        text = path.read_text(encoding="utf-8")
        for form in forms:
            assert form not in text.casefold(), (path.name, form)
        for s in _strings(json.loads(text)):
            for form in forms:
                assert form not in s.casefold(), (path.name, s)
        assert token not in text, path.name  # no part of a non-home path
    a, b = rec["sides"]["a"], rec["sides"]["b"]
    assert a["packages"] == ["mypkg (local)", f"{repo.name} (local)", "pypkg2 (local)",
                             "pkgd (local)"]  # fmt: skip
    assert b["packages"] == ["rlocalpkg (local)", "rpkg2 (local)"]
    # the environment manifests list the requests in the same public form
    for side in (a, b):
        env = json.loads((out / "envs" / f"{side['env_hash'].split(':', 1)[1]}.json")
                         .read_text(encoding="utf-8"))  # fmt: skip
        assert set(side["packages"]) <= set(env["requested"])
    assert rec["submission"]["normalized"]["a"]["packages"] == a["packages"]
    for side in (a, b):
        for p in side["resolved"]:
            assert "/" not in p["name"] and "\\" not in p["name"]
    names = {p["name"]: p["source"] for p in a["resolved"]}
    assert names["mypkg"] == "not_found_in_environment"  # named, and not installed
    assert "rlocalpkg" not in {p["name"] for p in b["resolved"]}  # unresolvable: skipped
