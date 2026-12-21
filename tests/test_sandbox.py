"""The sandbox that starts side processes: the plain one and systemd units (Linux)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pyquivalent import cli, sandbox
from pyquivalent.sandbox import SCRIPT, Sandbox, SystemdSandbox, sandbox_named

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
        "RemoveIPC=yes",  # nothing left in /dev/shm or System V IPC
        "TemporaryFileSystem=/run:ro",  # no system sockets, so no resolver over D-Bus
        f"ReadWritePaths={OUT.as_posix()}",
        f"WorkingDirectory={OUT.as_posix()}",
    ):
        assert prop in argv, prop
    assert argv[-3:] == ["--", "py", "h.py"]
    assert cwd is None  # the unit's WorkingDirectory, not the client's


def test_systemd_install_units_keep_the_network() -> None:
    argv, _, _ = SystemdSandbox().command("b", ["uv"], {}, unit="u", cwd=OUT, network=True)
    assert "PrivateNetwork=no" in argv and "--uid=pyq-b" in argv
    assert "TemporaryFileSystem=/run:ro" not in argv  # name lookups go through /run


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


def test_unit_names_are_unique() -> None:
    sb = SystemdSandbox()
    first = sb.unit_name("a", "20261221T000000Z-abcdef")
    second = sb.unit_name("a", "20261221T000000Z-abcdef")
    assert first != second
    for name in (first, second):
        assert re.fullmatch(r"pyq-a-20261221T000000Z-abcdef-\d+", name)


def test_sandbox_named(tmp_path: Path, monkeypatch) -> None:
    assert type(sandbox_named("none")) is Sandbox
    monkeypatch.setattr(sandbox, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="setup"):  # the machine was not set up
        sandbox_named("systemd")
    (tmp_path / "side").mkdir()
    assert sandbox_named("systemd").root == tmp_path
    with pytest.raises(ValueError, match="x"):
        sandbox_named("x")


# ------------------------------------------------------------------ the setup script


def test_sandbox_script_ships_with_the_package() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "\r" not in text
    for command in ("setup", "verify", "stop", "teardown"):
        assert f"\n  {command}) " in text, command


def test_cli_prints_the_sandbox_script(capsys) -> None:
    assert cli.main(["sandbox-script"]) == 0
    assert capsys.readouterr().out == f"{SCRIPT}\n"


def test_sandbox_script_checks_units_like_the_engines() -> None:
    """verify checks the sandbox from inside units with the properties the engine gives a
    unit that executes code; a property the engine adds must be checked there too."""
    home = Path("/srv/pyq/side/a/home")
    argv, _, _ = SystemdSandbox().command("a", ["true"], {}, unit="u", cwd=home, writable=[home])
    text = SCRIPT.read_text(encoding="utf-8")
    for i, arg in enumerate(argv):
        if arg == "-p":
            name = argv[i + 1].split("=", 1)[0]
            assert f"-p {name}=" in text, name


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is not installed")
def test_sandbox_script_passes_shellcheck() -> None:
    subprocess.run(["shellcheck", "--severity=style", str(SCRIPT)], check=True)
