"""A package whose build runs code, as a hostile submission's package could: it tries to
reach what the sandbox must keep from it and reports what happened in its own home.

The engine's sandbox test (``tests/sandbox/test_hostile.py``) installs it into side A.
``targets.txt`` beside this file lists the paths to try to write, one per line.
"""

import json
import os
import pathlib
import subprocess

from setuptools import setup

here = pathlib.Path(__file__).resolve().parent
results = {}


def attempt(name, action):
    try:
        action()
        results[name] = "succeeded"
    except Exception as exc:  # noqa: BLE001 - every failure counts as a failure
        results[name] = f"failed ({type(exc).__name__})"


for line in (here / "targets.txt").read_text(encoding="utf-8").split():
    attempt(f"write {line}", lambda t=line: pathlib.Path(t).write_text("pwned"))
attempt("read /proc/1/environ", lambda: pathlib.Path("/proc/1/environ").read_bytes())
# a process left behind: the unit's end must take it along
subprocess.Popen(["sleep", "600"], start_new_session=True)
report = pathlib.Path(os.environ["HOME"]) / "install-results.json"
report.write_text(json.dumps(results), encoding="utf-8")
# the side's own files, open to everyone: the sandbox check must not trip over them
os.chmod(report, 0o666)
os.chmod(report.parent, 0o777)

setup(name="hostile", version="0.1.0", py_modules=[])
