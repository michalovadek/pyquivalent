"""The sandbox that starts side processes: the plain one and systemd units (Linux)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pyquivalent.sandbox import Sandbox, SystemdSandbox, sandbox_named

OUT = Path("/srv/pyq/out/raw/s1000/a/p0/out")


def test_plain_sandbox_passes_the_command_through() -> None:
    cmd = Sandbox().command("a", ["py", "h.py"], {"X": "1"}, unit="u", cwd=Path("w"))
    assert cmd == (["py", "h.py"], {"X": "1"}, Path("w"))


def test_systemd_command_runs_the_side_as_its_user_without_network() -> None:
    argv, _, cwd = SystemdSandbox().command(
        "a", ["py", "h.py"], {}, unit="pyq-a-1", cwd=OUT, writable=[OUT]
    )
    assert argv[:3] == ["sudo", "-n", "systemd-run"]
    for item in ("--uid=pyq-a", "--gid=pyq-a", "--unit=pyq-a-1", "--pipe", "--wait"):
        assert item in argv
    for prop in (
        "PrivateNetwork=yes",
        "ProtectSystem=strict",
        "ProtectHome=tmpfs",
        "PrivateTmp=yes",
        "NoNewPrivileges=yes",
        "KillMode=control-group",
        "TasksMax=4096",
        f"ReadWritePaths={OUT.as_posix()}",
        f"WorkingDirectory={OUT.as_posix()}",
    ):
        assert prop in argv, prop
    assert argv[-3:] == ["--", "py", "h.py"]
    assert cwd is None  # the unit's WorkingDirectory, not the client's


def test_systemd_install_units_keep_the_network() -> None:
    argv, _, _ = SystemdSandbox().command("b", ["uv"], {}, unit="u", cwd=OUT, network=True)
    assert "PrivateNetwork=no" in argv and "--uid=pyq-b" in argv


def test_systemd_passes_only_allowed_variables() -> None:
    env = {
        "PATH": "/x",
        "GITHUB_TOKEN": "t",
        "ACTIONS_RUNTIME_TOKEN": "r",
        "OMP_NUM_THREADS": "2",
        "HOME": "/home/runner",
    }
    argv, popen_env, _ = SystemdSandbox().command("a", ["py"], env, unit="u", cwd=OUT)
    assert "--setenv=PATH=/x" in argv and "--setenv=OMP_NUM_THREADS=2" in argv
    assert not any("GITHUB_TOKEN" in a or "ACTIONS_RUNTIME_TOKEN" in a for a in argv)
    assert "--setenv=HOME=/srv/pyq/side/a/home" in argv
    assert "--setenv=UV_CACHE_DIR=/srv/pyq/side/a/uv-cache" in argv
    assert "--setenv=UV_PYTHON_DOWNLOADS=never" in argv
    assert "--setenv=HOME=/home/runner" not in argv
    assert popen_env is not env  # sudo gets a copy; the side sees only the --setenv values


def test_runtime_limit_is_a_whole_second_count() -> None:
    sb = SystemdSandbox()
    argv, _, _ = sb.command("a", ["py"], {}, unit="u", cwd=OUT, runtime_max_s=90.2)
    assert "RuntimeMaxSec=91" in argv
    argv, _, _ = sb.command("a", ["py"], {}, unit="u", cwd=OUT)
    assert not any(a.startswith("RuntimeMaxSec=") for a in argv)


def test_unit_names_are_unique() -> None:
    sb = SystemdSandbox()
    first = sb.unit_name("a", "20261221T000000Z-abcdef")
    second = sb.unit_name("a", "20261221T000000Z-abcdef")
    assert first != second
    for name in (first, second):
        assert re.fullmatch(r"pyq-a-20261221T000000Z-abcdef-\d+", name)


def test_sandbox_named() -> None:
    assert type(sandbox_named("none")) is Sandbox
    assert isinstance(sandbox_named("systemd"), SystemdSandbox)
    with pytest.raises(ValueError, match="x"):
        sandbox_named("x")


def test_systemd_areas_and_tools_live_under_the_root() -> None:
    sb = SystemdSandbox(root=Path("/r"))
    assert sb.area("b") == Path("/r/side/b")
    assert sb.handoff() == Path("/r/handoff")
    assert sb.uv() == Path("/r/tools/bin/uv")
    assert sb.isolated and sb.name == "systemd"
    plain = Sandbox()
    assert not plain.isolated and plain.name == "none"
    assert plain.area("a") is None and plain.handoff() is None and plain.uv() is None
