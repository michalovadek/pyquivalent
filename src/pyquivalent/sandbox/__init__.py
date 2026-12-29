"""How a side's processes are started and stopped.

``Sandbox`` runs them as the current user: the record's integrity is then ``local`` or
``shared-user``. ``SystemdSandbox`` (Linux) runs every side process, at installation and at
execution, as a transient systemd service of its own, started with ``sudo -n systemd-run``
as the side's user (``pyq-a`` or ``pyq-b``):

- the file system is read-only (``ProtectSystem=strict``) except the paths a process is
  given (``ReadWritePaths``), ``/home`` is an empty tmpfs (``ProtectHome=tmpfs``) and
  ``/tmp`` is the unit's own (``PrivateTmp``);
- a unit that executes code has its own network namespace with only loopback
  (``PrivateNetwork=yes``), and ``/run``, where the system's sockets are, is an empty
  tmpfs, so it cannot reach the resolver over D-Bus either; an installing unit keeps both;
- shared memory and IPC objects of the side's user are removed when its units end
  (``RemoveIPC=yes``);
- every process the unit starts belongs to its cgroup, and stopping the unit kills them
  all (``KillMode=control-group``);
- variables reach the unit only through ``--setenv``, from ``SANDBOX_ENV_VARS``, so none
  of the runner's other variables (tokens) does. ``HOME`` and ``UV_CACHE_DIR`` point into
  the side's own area.

Each side owns an area under the sandbox root (``side/<s>/envs``, ``uv-cache``, ``home``,
``numba``), which ``linux-sides.sh setup`` creates. ``handoff/`` holds files the runner
gives a unit to read, and ``tools/bin/uv`` is a copy of uv the units can run. ``SCRIPT``
is that setup script (``pyquivalent sandbox-script`` prints its path).
"""

from __future__ import annotations

import contextlib
import itertools
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..config import THREAD_VARS
from ..errors import InfraError

SCRIPT = Path(__file__).with_name("linux-sides.sh")

# What a side's process needs from its launch environment: only these are passed on to a
# unit, never the runner's other variables, which can hold secrets.
SANDBOX_ENV_VARS = (
    *THREAD_VARS, "PYTHONUTF8", "VIRTUAL_ENV", "PATH", "R_LIBS_USER", "R_LIBS_SITE",
    "R_PROFILE_USER", "R_ENVIRON_USER", "NUMBA_CACHE_DIR", "LANG", "LC_ALL", "TZ",
    "HOME", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR",
    "UV_PYTHON_DOWNLOADS", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_INDEX",
    "UV_EXTRA_INDEX_URL", "UV_NATIVE_TLS", "UV_SYSTEM_CERTS", "UV_INSECURE_HOST",
    "GIT_TERMINAL_PROMPT", "GCM_INTERACTIVE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR",
)  # fmt: skip

ROOT = Path("/srv/pyq")
TASKS_MAX = 4096
SUDO_TIMEOUT_S = 30


class Sandbox:
    """No sandbox: side processes run as the current user, with its environment."""

    isolated = False
    name = "none"

    def __init__(self) -> None:
        self._count = itertools.count(1)

    def command(
        self,
        side: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        *,
        unit: str,
        cwd: Path,
        writable: Sequence[Path] = (),
        network: bool = False,
    ) -> tuple[list[str], dict[str, str], Path | None]:
        """The argv, environment and working directory to give ``Popen`` for one side
        process. ``unit`` names it, ``writable`` lists the paths it may write and
        ``network`` keeps its network; the plain sandbox enforces none of these."""
        return list(argv), dict(env), cwd

    def stop(self, unit: str) -> None:
        """Make sure nothing of ``unit`` still runs."""

    def give(self, side: str, path: Path) -> None:
        """Create the directory ``path`` for ``side`` to write in."""
        path.mkdir(parents=True, exist_ok=True)

    def remove(self, path: Path) -> None:
        """Remove a directory tree the engine made and a side may have written in."""
        from ..envs.common import rmtree  # envs imports worker, which imports this module

        rmtree(path)

    def reclaim(self, path: Path) -> None:
        """Hand what the sides wrote under ``path`` back to the runner."""

    def area(self, side: str) -> Path | None:
        """The side's own directory (envs, uv-cache, home, numba), if the sandbox has one."""
        return None

    def handoff(self) -> Path | None:
        """A directory the runner writes and every unit can read, if the sandbox has one."""
        return None

    def uv(self) -> Path | None:
        """The uv a unit runs, if not the runner's own."""
        return None

    def pythons(self) -> Path | None:
        """Where uv puts the Pythons that units run (``UV_PYTHON_INSTALL_DIR``), if fixed."""
        return None

    def unit_name(self, side: str, run_id: str) -> str:
        return f"pyq-{side}-{run_id}-{next(self._count)}"


class SystemdSandbox(Sandbox):
    """Each side process a transient systemd service of its own (see the module docstring)."""

    isolated = True
    name = "systemd"

    def __init__(self, root: Path = ROOT, users: Mapping[str, str] | None = None) -> None:
        super().__init__()
        self.root = Path(root)
        self.users = dict(users or {"a": "pyq-a", "b": "pyq-b"})

    def command(
        self,
        side: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        *,
        unit: str,
        cwd: Path,
        writable: Sequence[Path] = (),
        network: bool = False,
    ) -> tuple[list[str], dict[str, str], Path | None]:
        user = self.users[side]
        area = self.area(side)
        side_env = {
            **env,
            "HOME": (area / "home").as_posix(),
            "UV_CACHE_DIR": (area / "uv-cache").as_posix(),
            "UV_PYTHON_DOWNLOADS": "never",
        }
        props = [
            f"WorkingDirectory={Path(cwd).as_posix()}",
            "NoNewPrivileges=yes",
            "ProtectSystem=strict",
            "ProtectHome=tmpfs",
            "PrivateTmp=yes",
            f"PrivateNetwork={'no' if network else 'yes'}",
            "KillMode=control-group",
            f"TasksMax={TASKS_MAX}",
            "RemoveIPC=yes",
        ]
        if not network:
            props.append("TemporaryFileSystem=/run:ro")
        props += [f"ReadWritePaths={Path(p).as_posix()}" for p in writable]
        cmd = [
            "sudo", "-n", "systemd-run", "--quiet", "--pipe", "--wait", "--collect",
            "--service-type=exec", f"--unit={unit}", f"--uid={user}", f"--gid={user}",
        ]  # fmt: skip
        for prop in props:
            cmd += ["-p", prop]
        cmd += [f"--setenv={k}={side_env[k]}" for k in SANDBOX_ENV_VARS if k in side_env]
        return [*cmd, "--", *argv], dict(os.environ), None

    def _sudo(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["sudo", "-n", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=SUDO_TIMEOUT_S,
            check=False,
        )

    def stop(self, unit: str) -> None:
        service = f"{unit}.service"
        for args in (
            ("systemctl", "kill", "--signal=SIGKILL", "--kill-whom=all", service),
            ("systemctl", "stop", service),
        ):
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                self._sudo(*args)

    def give(self, side: str, path: Path) -> None:
        user = self.users[side]
        done = self._sudo("install", "-d", "-o", user, "-g", user, "-m", "0755", str(path))
        if done.returncode != 0:
            msg = done.stderr.decode("utf-8", "replace").strip()
            raise InfraError(f"cannot create {path} for {user}: {msg}")

    def remove(self, path: Path) -> None:
        self._sudo("rm", "-rf", "--one-file-system", "--", str(path))

    def reclaim(self, path: Path) -> None:
        if sys.platform == "win32":
            raise RuntimeError("the systemd sandbox runs on Linux only")
        owner = f"{os.getuid()}:{os.getgid()}"
        for args in (("chown", "-R", "-h", owner, str(path)), ("chmod", "-R", "u+rwX", str(path))):
            done = self._sudo(*args)
            if done.returncode != 0:
                msg = done.stderr.decode("utf-8", "replace").strip()
                raise InfraError(f"cannot take back {path} from the sides: {msg}")

    def area(self, side: str) -> Path:
        return self.root / "side" / side

    def handoff(self) -> Path:
        return self.root / "handoff"

    def uv(self) -> Path:
        return self.root / "tools" / "bin" / "uv"

    def pythons(self) -> Path:
        return self.root / "tools" / "python"


def sandbox_named(name: str) -> Sandbox:
    """The sandbox for ``--sandbox NAME``: ``none`` or ``systemd``."""
    if name == "none":
        return Sandbox()
    if name == "systemd":
        if not (ROOT / "side").is_dir():
            raise ValueError(
                f"{ROOT} is not set up for the sides: run "
                'sudo bash "$(pyquivalent sandbox-script)" setup first'
            )
        return SystemdSandbox(ROOT)
    raise ValueError(f"unknown sandbox {name!r}; choose none or systemd")
