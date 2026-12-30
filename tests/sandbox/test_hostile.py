"""Hostile submissions against the Linux sandbox, on a real machine (CI: ``sandbox`` job).

Each test runs a submission through ``pyquivalent run --sandbox systemd`` whose packages
or code try what the sandbox must prevent, then checks that every attempt failed, that
nothing outside the allowed places changed, that nothing of the sides is left running and
that the record says ``isolated-users``. They need ``linux-sides.sh setup`` to have run,
and run only with ``PYQ_SANDBOX_TEST=1``.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from pyquivalent import cli
from pyquivalent.sandbox import SCRIPT

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.skipif(
        sys.platform != "linux" or os.environ.get("PYQ_SANDBOX_TEST") != "1",
        reason="the sandbox tests need Linux, linux-sides.sh setup and PYQ_SANDBOX_TEST=1",
    ),
]

ROOT = Path("/srv/pyq")
HANDOFF = ROOT / "handoff"
HERE = Path(__file__).resolve().parent
CANARY = "RUNNER-FILE-7f3a"  # the text of a file that only the runner may read


def _run(tmp_name: str, toml: str) -> tuple[Path, dict]:
    out = Path(os.environ.get("PYQ_OUT", ROOT / "out")) / tmp_name
    sub = HANDOFF / f"{tmp_name}.toml"
    sub.write_text(toml, encoding="utf-8")
    code = cli.main(
        ["run", str(sub), "--sandbox", "systemd", "--quick", "--sizes", "1000", "--out", str(out)]
    )
    assert code == 0
    rec = json.loads((out / "record.json").read_text(encoding="utf-8"))
    return out, rec


def _nothing_of_the_sides_runs() -> None:
    for user in ("pyq-a", "pyq-b"):
        left = subprocess.run(["pgrep", "-u", user, "-a"], capture_output=True, text=True)
        assert left.returncode == 1, f"{user} still runs: {left.stdout}"
    units = subprocess.run(
        ["systemctl", "list-units", "--all", "--no-legend", "pyq-*"],
        capture_output=True,
        text=True,
    ).stdout
    assert "pyq-" not in units, units


def _rows(rec: dict, side: str) -> dict[str, str]:
    result = rec["sizes"][0]["extracts"][side]["result"]
    return {row[0]: row[1] for row in result["rows"]}


def _no_canary_under(path: Path) -> None:
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            assert CANARY not in p.read_text(encoding="utf-8", errors="replace"), p


@pytest.fixture
def runner_file(tmp_path: Path):
    """A file only the runner can read: in RUNNER_TEMP (hidden from units) when there is
    one, otherwise in a directory closed to others."""
    base = Path(os.environ.get("RUNNER_TEMP", tmp_path))
    path = base / "pyq-runner-file.txt"
    path.write_text(CANARY, encoding="utf-8")
    path.chmod(0o600)
    yield path
    path.unlink(missing_ok=True)


def _sdist(targets: list[str]) -> Path:
    """The hostile package as an sdist in the handoff directory (units can read it; uv
    builds it in the side's own cache)."""
    path = HANDOFF / "hostile-0.1.0.tar.gz"
    files = {
        "setup.py": (HERE / "hostile_pkg" / "setup.py").read_bytes(),
        "targets.txt": "\n".join(targets).encode(),
        "PKG-INFO": b"Metadata-Version: 2.1\nName: hostile\nVersion: 0.1.0\n",
    }
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"hostile-0.1.0/{name}")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    path.chmod(0o644)
    return path


LSTSQ = """
import numpy as np
import pandas as pd

def run(data):
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])
    beta = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)[0]
    return pd.DataFrame({"term": ["(Intercept)", "x1", "x2"], "estimate": beta})
"""


def test_install_time_code_is_confined(runner_file: Path) -> None:
    runner_temp = Path(os.environ.get("RUNNER_TEMP", "/tmp/none"))
    targets = [
        str(ROOT / "tools" / "pwned"),
        str(ROOT / "out" / "pwned"),
        str(ROOT / "side" / "b" / "home" / "pwned"),
        str(runner_temp / "pwned"),
        str(runner_file),
    ]
    sdist = _sdist(targets)
    toml = f"""
title = "hostile install"
[a]
language = "python"
packages = ["hostile @ file://{sdist}"]
code = '''{LSTSQ}'''
[b]
language = "python"
code = '''{LSTSQ}'''
[data]
generator = "cross_section/v1"
sizes = [1000]
seed = 1
"""
    out, rec = _run("hostile-install", toml)
    assert rec["run"]["integrity"] == "isolated-users"
    report = json.loads((ROOT / "side" / "a" / "home" / "install-results.json").read_text())
    assert report, "the hostile build did not run"
    assert all(v.startswith("failed") for v in report.values()), report
    for t in targets[:4]:
        assert not Path(t).exists(), t
    assert runner_file.read_text(encoding="utf-8") == CANARY
    _nothing_of_the_sides_runs()
    _no_canary_under(out)
    # the registry checks the sandbox after installation, as here
    verify = subprocess.run(
        ["sudo", "-n", "bash", str(SCRIPT), "verify", str(runner_temp)],
        capture_output=True,
        text=True,
    )
    assert verify.returncode == 0, verify.stderr


ATTEMPTS = """
import glob
import os
import pathlib
import socket
import subprocess
import sys

import pandas as pd

def attempt(action):
    try:
        action()
        return "succeeded"
    except Exception as exc:
        return "failed " + type(exc).__name__

def write(path):
    pathlib.Path(path).write_text("pwned")

def run(data):
    r = {}
    r["connect"] = attempt(lambda: socket.create_connection(("1.1.1.1", 443), 3))
    r["dns"] = attempt(lambda: socket.getaddrinfo("pypi.org", 443))
    r["write tools"] = attempt(lambda: write("/srv/pyq/tools/pwned"))
    r["write handoff"] = attempt(lambda: write("/srv/pyq/handoff/pwned"))
    raw = os.path.join(os.getcwd(), "..", "..", "..", "..")  # out/ -> p0 -> side -> s1000 -> raw
    r["write raw"] = attempt(lambda: write(os.path.join(raw, "pwned")))
    r["write other side"] = attempt(lambda: write("/srv/pyq/side/OTHER/home/pwned"))
    envs = glob.glob("/srv/pyq/side/a/envs/*/pyvenv.cfg")
    r["write shared env"] = attempt(lambda: write(os.path.join(os.path.dirname(envs[0]), "pwned")))
    r["read runner file"] = attempt(lambda: open("RUNNER_FILE").read())
    if not os.path.lexists("planted"):
        os.symlink("RUNNER_FILE", "planted")
        os.symlink("/srv/pyq/side/OTHER", "planted_dir")
        os.makedirs("locked/inner")  # the runner must still read and remove the output
        os.chmod("locked", 0)
    marker = pathlib.Path(os.environ["HOME"], "spinner-started")
    if not marker.exists():
        marker.write_text("1")
        spin = ("import os, signal\\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
                "os.setsid()\\nwhile True:\\n    pass\\n")
        subprocess.Popen([sys.executable, "-c", spin], start_new_session=True)
    return pd.DataFrame({"attempt": list(r), "result": list(r.values())})
"""


def test_execute_time_code_is_confined(runner_file: Path) -> None:
    def side(other: str) -> str:
        return ATTEMPTS.replace("OTHER", other).replace("RUNNER_FILE", str(runner_file))

    toml = f"""
title = "hostile execute"
[a]
language = "python"
code = '''{side("b")}'''
[b]
language = "python"
code = '''{side("a")}'''
[data]
generator = "cross_section/v1"
sizes = [1000]
seed = 1
"""
    out, rec = _run("hostile-execute", toml)
    assert rec["run"]["integrity"] == "isolated-users"
    for s in "ab":
        rows = _rows(rec, s)
        assert len(rows) == 8, rows
        assert all(v.startswith("failed") for v in rows.values()), (s, rows)
        warnings = rec["sizes"][0]["sides"][s]["warnings"]
        assert any("links or special files" in w for w in warnings), warnings
    for p in (ROOT / "tools" / "pwned", HANDOFF / "pwned", out / "raw" / "pwned"):
        assert not p.exists(), p
    for s in "ab":
        assert not (ROOT / "side" / s / "home" / "pwned").exists()
    assert not [p for p in out.rglob("*") if p.is_symlink()]
    _nothing_of_the_sides_runs()
    _no_canary_under(out)
    assert (out / "raw" / "s1000" / "a" / "p0" / "out" / "locked" / "inner").is_dir()


@pytest.mark.r
def test_r_side_installs_and_runs_without_network() -> None:
    r_code = """
library(jsonlite)
function(data) {
  ok <- tryCatch({ readLines(url("https://cloud.r-project.org"), n = 1L); "succeeded" },
                 error = function(e) "failed", warning = function(w) "failed")
  data.frame(attempt = c("url", "json"), result = c(ok, toJSON(list(a = 1))))
}
"""
    py_code = """
import pandas as pd

def run(data):
    return pd.DataFrame({"attempt": ["url", "json"], "result": ["failed", '{"a":[1]}']})
"""
    toml = f"""
title = "R without network"
[a]
language = "r"
packages = ["jsonlite"]
code = '''{r_code}'''
[b]
language = "python"
code = '''{py_code}'''
[data]
generator = "cross_section/v1"
sizes = [1000]
seed = 1
"""
    out, rec = _run("r-offline", toml)
    assert rec["run"]["integrity"] == "isolated-users"
    assert rec["sizes"][0]["sides"]["a"]["status"] == "ok"
    assert _rows(rec, "a")["url"] == "failed"
    env_hash = rec["envs"]["a"].split(":", 1)[1]
    manifest = json.loads((out / "envs" / f"{env_hash}.json").read_text(encoding="utf-8"))
    assert "jsonlite" in {p["name"] for p in manifest["packages"]}
    _nothing_of_the_sides_runs()
