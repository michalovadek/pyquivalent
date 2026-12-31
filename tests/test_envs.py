"""Environments: discovery, thread settings, isolation, caching and generator scripts."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pytest

from pyquivalent.envs import (
    Environment,
    InfraError,
    InstallError,
    build_environment,
    common,
    python_env,
    r_env,
    thread_env,
)
from pyquivalent.record import truncate
from pyquivalent.sandbox import Sandbox
from pyquivalent.submission import Side
from pyquivalent.worker import Launch, WorkerCrashed

MANIFEST_KEYS = {
    "language", "language_version", "implementation", "platform", "blas", "lapack", "locale",
    "packages", "requested", "resolved_python", "repos", "as_of",
}  # fmt: skip
THREAD_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS",
    "R_DATATABLE_NUM_THREADS",
)  # fmt: skip


def _fake_rscript(path: Path) -> Path:
    path.parent.mkdir(parents=True)
    path.write_text("")
    return path


def _py_side(**kw) -> Side:
    kw = {"packages": (), "inferred": (), "frame": "pandas"} | kw
    return Side(language="python", code="def f(data):\n    return data\n", **kw)


def _r_side(**kw) -> Side:
    kw = {"packages": (), "inferred": ()} | kw
    return Side(language="r", code="function(data) data", **kw)


def _norm(p: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


# ---------------------------------------------------------------- find_rscript


def test_find_rscript_env_override(monkeypatch, tmp_path):
    exe = _fake_rscript(tmp_path / "x y" / "Rscript.exe")
    monkeypatch.setenv("PYQ_RSCRIPT", str(exe))
    assert r_env.find_rscript() == exe


def test_find_rscript_windows_glob(monkeypatch, tmp_path):
    root = tmp_path / "Program Files" / "R"
    for v in ("R-4.2.3", "R-4.4.3", "R-4.10.0"):
        _fake_rscript(root / v / "bin" / "Rscript.exe")
    monkeypatch.delenv("PYQ_RSCRIPT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    # Off Windows, shutil.which would take its Windows branch too and fail.
    monkeypatch.setattr(r_env.shutil, "which", lambda name: None)
    monkeypatch.setattr(r_env.sys, "platform", "win32")
    monkeypatch.setattr(r_env, "_WINDOWS_R_ROOT", root)
    assert r_env.find_rscript() == root / "R-4.10.0" / "bin" / "Rscript.exe"


def test_find_rscript_env_override_must_exist(monkeypatch, tmp_path):
    monkeypatch.setenv("PYQ_RSCRIPT", str(tmp_path / "nowhere" / "Rscript.exe"))
    with pytest.raises(FileNotFoundError, match="PYQ_RSCRIPT"):
        r_env.find_rscript()


def test_find_rscript_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("PYQ_RSCRIPT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(r_env.sys, "platform", "linux")
    with pytest.raises(FileNotFoundError, match="PYQ_RSCRIPT"):
        r_env.find_rscript()


# ---------------------------------------------------------------- thread_env


def test_thread_env():
    env = thread_env(3)
    for var in THREAD_VARS:
        assert env[var] == "3", var
    assert env["PYTHONUTF8"] == "1"
    # The run sets NUMBA_CACHE_DIR per run and side (and removes it); no temp dirs here.
    assert "NUMBA_CACHE_DIR" not in env
    with pytest.raises(ValueError):
        thread_env(0)


# ---------------------------------------------------------------- failure classification

_UV_GIT_FAILURE = (
    "   Updating https://github.com/{repo} (0123456789abcdef0123456789abcdef01234567)\n"
    "error: Failed to download and build `foo @ git+https://github.com/{repo}"
    "@0123456789abcdef0123456789abcdef01234567`\n"
    "  cause: Git operation failed\n"
    "  cause: failed to clone into: C:\\Users\\x\\AppData\\Local\\uv\\cache\\git-v1\\db\\d645\n"
    "  cause: failed to fetch commit `0123456789abcdef0123456789abcdef01234567`\n"
    "  cause: process didn't exit successfully: `git.exe fetch --force --update-head-ok "
    "'https://github.com/{repo}' '+0123456789abcdef0123456789abcdef01234567:refs/commit/"
    "0123456789abcdef0123456789abcdef01234567'` (exit code: 128)\n"
    "         --- stderr\n"
    "         {stderr}\n"
)


@pytest.mark.parametrize(
    "log",
    [
        # uv
        "error: Request failed after 3 retries\n  Caused by: Failed to fetch: "
        "`https://pypi.org/simple/tabulate/`\n  Caused by: error sending request for url\n"
        "  Caused by: client error (Connect)\n  Caused by: dns error: No such host is known. "
        "(os error 11001)",
        "  Caused by: tcp connect error: No connection could be made because the target "
        "machine actively refused it. (os error 10061)",
        "  Caused by: Connection reset by peer (os error 104)",
        "  Caused by: HTTP status server error (503 Service Unavailable) for url "
        "(https://pypi.org/simple/numpy/)",
        "error: Failed to download `numpy==2.1.0`\n  Caused by: operation timed out",
        "error: Failed to fetch: `https://files.pythonhosted.org/x.whl`",
        "Temporary failure in name resolution",
        # pak / curl / R
        "✖ Failed to download jsonlite 2.0.0 (i386+x86_64-w64-mingw32)",
        "! Could not resolve host: packagemanager.posit.co",
        "Timeout was reached: [cloud.r-project.org] Operation timed out after 10002 ms",
        "Failed to connect to packagemanager.posit.co port 443: Couldn't connect to server",
        "curl: (35) OpenSSL SSL_connect: Connection was reset",
        "Recv failure: Connection was reset",
        "HTTP error 502 Bad Gateway",
        "Warning: unable to access index for repository https://r-lib.github.io/p/pak/x:\n"
        "  cannot open URL 'https://r-lib.github.io/p/pak/x/PACKAGES'",
        "InternetOpenUrl failed: 'The server name or address could not be resolved'",
        "urllib.error.URLError: <urlopen error [Errno 11001] getaddrinfo failed>",
    ],
)
def test_network_failures_are_infra(log):
    assert common.is_network_failure(log)
    exc = common.install_failure("install failed", log)
    assert isinstance(exc, InfraError)


@pytest.mark.parametrize(
    "log",
    [
        "  × No solution found when resolving dependencies:\n  ╰─▶ Because nosuchpkg-xyz was "
        "not found in the package registry and you require nosuchpkg-xyz, we can conclude "
        "that your requirements are unsatisfiable.",
        "Because timeout-decorator==99 was not found in the package registry",
        "error: Failed to build `foo==1.0`\n  Caused by: The build backend returned an error",
        "error: Failed to fetch: `https://example.com/foo.whl`\n  Caused by: HTTP status "
        "client error (404 Not Found) for url (https://example.com/foo.whl)",
        "! Could not solve package dependencies:\n* nosuchpkg: Can't find package called "
        "nosuchpkg.",
        "fatal error: Rcpp.h: No such file or directory\ncompilation terminated.",
        "",
        # uv 0.13.6, git refs that don't exist ("Failed to download" must not win)
        _UV_GIT_FAILURE.format(
            repo="zz-no-such-owner-0x/zz-no-such-repo",
            stderr="remote: Repository not found.\n         fatal: repository "
            "'https://github.com/zz-no-such-owner-0x/zz-no-such-repo/' not found",
        ),
        _UV_GIT_FAILURE.format(
            repo="astanin/python-tabulate",
            stderr="fatal: remote error: upload-pack: not our ref "
            + "0123456789abcdef" * 2
            + "01234567",
        ),
        # configure output mentioning getaddrinfo, then a compiler error
        "checking for getaddrinfo... yes\nchecking for inet_pton... yes\n"
        "src/net.c:12:10: fatal error: openssl/ssl.h: No such file or directory\n"
        "compilation terminated.\nERROR: compilation failed for package 'foo'",
        # pak / curl: the server answered 404
        "✖ Failed to download foo 1.0 (source): HTTP error 404.",
        "curl: (22) The requested URL returned error: 404",
    ],
)
def test_other_failures_are_install_errors(log):
    assert not common.is_network_failure(log)
    exc = common.install_failure("install failed", log)
    assert isinstance(exc, InstallError) and not isinstance(exc, InfraError)
    assert exc.log == log


def test_a_long_log_keeps_the_message_in_the_record(monkeypatch):
    # a record keeps the end of an error, and the first line says what failed
    log = "\n".join(f"line {i}" for i in range(2000))
    exc = common.install_failure("installing numpy failed (uv exit 1)", log)
    assert (truncate(str(exc)) or "").startswith("installing numpy failed (uv exit 1)\n")

    def crash(*args, **kwargs):
        raise WorkerCrashed(f"describe failed (exit 1)\n{log[-4096:]}", log[-4096:])

    monkeypatch.setattr(common, "describe", crash)
    with pytest.raises(InstallError) as ei:
        common.describe_env(Launch("python", Path("python"), {}))
    assert (truncate(str(ei.value)) or "").startswith("the environment at python does not start:\n")


def test_an_r_that_does_not_run_shows_its_output(monkeypatch, tmp_path):
    out = "error while loading shared libraries: libR.so"
    monkeypatch.setattr(r_env, "_run_r", lambda *args, **kwargs: (127, out))
    with pytest.raises(InfraError, match=r"does not run \(exit 127\)\nerror while loading"):
        r_env._probe(Path("Rscript"), tmp_path, tmp_path / "log")


# ---------------------------------------------------------------- logged subprocesses


def test_run_logged_captures_output(tmp_path):
    log = tmp_path / "logs" / "build.log"
    code, out = common.run_logged(
        [sys.executable, "-c", "import sys; print('hello'); sys.exit(3)"], log=log, timeout_s=60
    )
    assert code == 3 and "hello" in out
    code, out = common.run_logged([sys.executable, "-c", "print('again')"], log=log, timeout_s=60)
    assert "hello" not in out  # only this command's output
    text = log.read_text(encoding="utf-8")
    assert "hello" in text and "again" in text


def test_run_logged_kills_leftover_children(tmp_path):
    # pak leaves a helper R session holding files for a while after Rscript exits.
    held = tmp_path / "held.txt"
    child = "import os, sys, time; f = open(sys.argv[1], 'w'); f.write(str(os.getpid())); "
    child += "f.flush(); time.sleep(60)"
    parent = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}, sys.argv[1]])\n"
        "while not (os.path.exists(sys.argv[1]) and open(sys.argv[1]).read()):\n"
        "    time.sleep(0.05)\n"
    )
    code, _ = common.run_logged(
        [sys.executable, "-c", parent, held], log=tmp_path / "log", timeout_s=60
    )
    assert code == 0
    pid = int(held.read_text())
    deadline = time.monotonic() + 10
    while True:
        try:
            if sys.platform == "win32":
                held.unlink()  # fails while the child still holds it open
            else:
                os.kill(pid, 0)  # raises once the child is gone
        except (PermissionError, ProcessLookupError):
            if sys.platform != "win32":
                break
        else:
            if sys.platform == "win32":
                break
        assert time.monotonic() < deadline, "the leftover child is still running"
        time.sleep(0.1)


def test_run_logged_timeout_kills(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        common.run_logged(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            log=tmp_path / "log",
            timeout_s=0.2,
        )
    assert "killed after 0.2 s" in (tmp_path / "log").read_text(encoding="utf-8")


# ---------------------------------------------------------------- manifest hash


def test_env_hash_follows_the_manifest():
    m = {k: None for k in MANIFEST_KEYS} | {
        "language": "python",
        "packages": [{"name": "numpy", "version": "2.0.0", "source": "pypi", "sha": None}],
    }
    h = common.env_hash(m)
    assert h.startswith("sha256:") and len(h) == len("sha256:") + 64
    assert common.env_hash(dict(reversed(m.items()))) == h
    other = m | {"packages": [{"name": "numpy", "version": "2.0.1", "source": "pypi", "sha": None}]}
    assert common.env_hash(other) != h


def test_python_requirements():
    side = _py_side(packages=("tabulate==0.9.0",), inferred=("scipy",))
    assert python_env.requirements(side) == ["numpy", "pandas", "scipy", "tabulate==0.9.0"]
    side = _py_side(packages=("NumPy==2.0.0",), frame="polars")
    assert python_env.requirements(side) == ["NumPy==2.0.0", "polars"]


def test_dated_install_bounds():
    # uv's --exclude-newer is exclusive, so D's own releases need the next midnight.
    assert python_env.exclude_newer(date(2024, 6, 16)) == "2024-06-17T00:00:00Z"
    # PPM snapshots trail CRAN by a day or two; a snapshot in the future means latest.
    today = date(2026, 12, 15)
    assert r_env.ppm_snapshot(None, today) == "latest"
    assert r_env.ppm_snapshot(date(2023, 12, 4), today) == "2023-12-07"
    assert r_env.ppm_snapshot(date(2026, 12, 13), today) == "latest"


# ---------------------------------------------------------------- the cache


def test_build_cached_discards_loser(tmp_path):
    target = tmp_path / "envs" / "py-abc"
    log = tmp_path / "build.log"

    def build(tag):
        def run(tmp: Path) -> dict:
            assert tmp.is_dir() and not any(tmp.iterdir())  # build_cached made it, empty
            (tmp / "f.txt").write_text(tag)
            return {"tag": tag}

        return run

    assert common.build_cached(target, build("a"), refresh=False, log=log) == {"tag": "a"}
    # A second builder that finds the target already published keeps the first one.
    tmp = target.with_name(target.name + ".tmp-x")
    tmp.mkdir()
    build("b")(tmp)
    assert common.publish(tmp, target, {"tag": "b"}) == {"tag": "a"}
    assert not tmp.exists()
    assert (target / "f.txt").read_text() == "a"
    # Cache hit: the builder is not called.
    assert common.build_cached(target, build("c"), refresh=False, log=log) == {"tag": "a"}
    assert "cache hit" in log.read_text(encoding="utf-8")
    # Refresh replaces it.
    assert common.build_cached(target, build("d"), refresh=True, log=log) == {"tag": "d"}
    assert (target / "f.txt").read_text() == "d"
    assert sorted(p.name for p in target.parent.iterdir()) == ["py-abc"]


def test_build_dir_allows_execution(tmp_path):
    # The build directory is renamed into the cache and keeps its permissions, so it must
    # have the parent's (inherited ACL / umask mode), not mkdtemp's owner-only ones, so
    # programs inside still start.
    target = tmp_path / "envs" / "py-key"
    target.parent.mkdir()
    build_dir = common.make_build_dir(target)
    assert build_dir.parent == target.parent
    assert re.fullmatch(r"py-key\.t[0-9a-f]{8}", build_dir.name)  # short: Windows MAX_PATH
    assert build_dir.is_dir() and not any(build_dir.iterdir())
    assert common.make_build_dir(target) != build_dir  # unique per build
    if sys.platform == "win32":

        def aces(path: Path) -> list[str]:
            out = subprocess.run(["icacls", str(path)], capture_output=True, text=True).stdout
            return sorted(x.replace(str(path), "").strip() for x in out.splitlines() if ":(" in x)

        # The same ACL as a directory made the ordinary way beside it. Not simply "all
        # inherited": under a parent that is itself owner-only (pytest's tmp_path on some
        # machines), both carry that parent's explicit entries.
        plain = target.parent / "plain"
        plain.mkdir()
        assert aces(build_dir) and aces(build_dir) == aces(plain)
        # A program that runs from any directory (a venv's python.exe is a launcher that
        # needs its pyvenv.cfg).
        exe = build_dir / "cmd.exe"
        shutil.copy2(os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"), exe)
    else:
        exe = build_dir / "hello.sh"
        exe.write_text("#!/bin/sh\necho 1\n")
        exe.chmod(0o755)
        umask = os.umask(0)
        os.umask(umask)
        assert stat.S_IMODE(build_dir.stat().st_mode) == 0o777 & ~umask
    args = [str(exe)] + (["/d", "/c", "echo 1"] if sys.platform == "win32" else [])
    assert subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip() == "1"


def test_stale_build_dirs_are_cleaned(tmp_path):
    target = tmp_path / "envs" / "py-key"
    target.parent.mkdir()
    stale, fresh = common.make_build_dir(target), common.make_build_dir(target)
    other = target.parent / "py-other.t0123abcd"  # another key's build: not ours to clean
    other.mkdir()
    day_ago = time.time() - common.STALE_S - 60
    for d in (stale, other):
        os.utime(d, (day_ago, day_ago))

    def build(tmp: Path) -> dict:
        return {}

    common.build_cached(target, build, refresh=False, log=tmp_path / "log")
    left = sorted(p.name for p in target.parent.iterdir())
    assert stale.name not in left
    assert {fresh.name, other.name, "py-key"} <= set(left)


def test_venv_that_cannot_start_is_an_infra_error(monkeypatch, tmp_path):
    # the machine's setup, not the submitter's fault (see ``check_runs``)
    def refuse(*args, **kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(python_env.subprocess, "run", refuse)
    with pytest.raises(InfraError, match="PYQ_CACHE"):
        python_env.check_runs(tmp_path / "Scripts" / "python.exe", tmp_path)


def test_side_packages_are_copied_from_the_uv_cache(monkeypatch, tmp_path):
    # A hardlink into uv's cache can fail the install (see ``python_env``'s docstring).
    calls: list[list[str]] = []

    class Done(Exception):
        pass

    def fake_build_and_describe(target, install, **kwargs):
        install(tmp_path / "build")
        raise Done

    monkeypatch.setattr(python_env, "find_uv", lambda: Path("uv"))
    monkeypatch.setattr(python_env, "_uv", lambda uv, args, **kw: calls.append(list(args)))
    monkeypatch.setattr(python_env, "check_runs", lambda exe, cache: None)
    monkeypatch.setattr(python_env, "build_and_describe", fake_build_and_describe)
    with pytest.raises(Done):
        python_env.build(
            _py_side(packages=("pyfixest",), python="3.13"),
            cache=tmp_path / "cache",
            as_of=None,
            threads=1,
            log=tmp_path / "log",
        )
    install = next(c for c in calls if c[:2] == ["pip", "install"])
    assert "--link-mode=copy" in install[: install.index("--")]


def test_build_cached_failure_leaves_nothing(tmp_path):
    target = tmp_path / "envs" / "py-abc"

    def build(tmp: Path) -> dict:
        (tmp / "partial").write_text("x")
        raise InstallError("boom", "log")

    with pytest.raises(InstallError):
        common.build_cached(target, build, refresh=False, log=tmp_path / "log")
    assert list(target.parent.iterdir()) == []


def test_broken_cache_hit_is_rebuilt_once(tmp_path, monkeypatch):
    target = tmp_path / "envs" / "py-abc"
    log = tmp_path / "log"
    builds: list[Path] = []

    def build(tmp: Path) -> dict:
        builds.append(tmp)
        (tmp / "f.txt").write_text("x")
        return {"n": len(builds)}

    common.build_cached(target, build, refresh=False, log=log)
    launch = Launch("python", Path(sys.executable), {})
    calls: list[Launch] = []

    def describe(target_launch, timeout_s=300):
        calls.append(target_launch)
        if len(calls) == 1:
            raise InstallError("the environment does not start", "boom")
        return {"lang_version": "3.13.0"}

    monkeypatch.setattr(common, "describe_env", describe)
    info, got, desc = common.build_and_describe(target, build, log=log, make_launch=lambda: launch)
    assert info == {"n": 2} and got is launch and desc == {"lang_version": "3.13.0"}
    assert len(builds) == 2 and len(calls) == 2
    assert "rebuilding" in log.read_text(encoding="utf-8")

    # A fresh build that doesn't start is not retried.
    def broken(target_launch, timeout_s=300):
        raise InstallError("the environment does not start", "boom")

    monkeypatch.setattr(common, "describe_env", broken)
    with pytest.raises(InstallError):
        common.build_and_describe(
            tmp_path / "envs" / "py-new", build, log=log, make_launch=lambda: launch
        )
    assert len(builds) == 3


def test_r_script_fill_is_one_pass():
    out = r_env._fill("a <- @TOOLS@\nb <- @LIB@\ncat('@@PYQ-REPO@@')\n", tools="@LIB@", lib="x")
    assert out == 'a <- "@LIB@"\nb <- "x"\ncat(\'@@PYQ-REPO@@\')\n'


def test_uv_is_isolated_from_user_config(monkeypatch):
    for key in list(os.environ):
        if key.startswith("UV_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("UV_EXCLUDE_NEWER", "2020-01-01")
    monkeypatch.setenv("UV_PYTHON", "3.9")
    monkeypatch.setenv("UV_CACHE_DIR", "C:/uv-cache")
    monkeypatch.setenv("UV_INDEX_URL", "https://user:secret@mirror.example/simple")
    monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://extra.example/simple")
    env = python_env._uv_env()
    assert "UV_EXCLUDE_NEWER" not in env and "UV_PYTHON" not in env
    assert env["UV_CACHE_DIR"] == "C:/uv-cache"
    assert env["UV_INDEX_URL"].startswith("https://user:secret@")  # uv still needs it
    assert env["GIT_TERMINAL_PROMPT"] == "0"  # never wait for a credential prompt
    repos = python_env.repos()
    assert repos == "https://***@mirror.example/simple + https://extra.example/simple"
    assert "secret" not in repos
    monkeypatch.delenv("UV_INDEX_URL")
    monkeypatch.delenv("UV_EXTRA_INDEX_URL")
    assert python_env.repos() == "https://pypi.org/simple"


def test_unmanaged_python_env(tmp_path):
    side = _py_side(environment="current")
    env = build_environment(
        side, cache=tmp_path / "cache", as_of=None, threads=2, log=tmp_path / "logs" / "a.log"
    )
    assert isinstance(env, Environment)
    assert env.launch.language == "python" and env.as_of is None
    m = env.manifest
    assert set(m) >= MANIFEST_KEYS
    assert m["language_version"] == platform.python_version()
    assert m["implementation"] == platform.python_implementation()
    assert env.launch.env["OMP_NUM_THREADS"] == "2"
    assert "numpy" in {p["name"] for p in m["packages"]}
    # a package installed from a local directory (this project, editable) is "local"
    home = str(Path.home()).casefold()
    for p in m["packages"]:
        assert home not in str(p["source"]).casefold() and home not in str(p).casefold()
    pk = {p["name"]: p for p in m["packages"]}
    if "pyquivalent" in pk and pk["pyquivalent"]["source"] != "pypi":
        assert pk["pyquivalent"]["source"] == "local" and pk["pyquivalent"]["basename"]
    launch = env.launch
    assert launch.executable == Path(sys.executable)
    assert launch.env["OMP_NUM_THREADS"] == "2" and launch.env["PYTHONUTF8"] == "1"
    assert launch.env["PATH"] == os.environ["PATH"]  # a full copy of the environment
    assert not (tmp_path / "cache").exists()  # nothing installed


def test_unmanaged_python_path(tmp_path):
    assert python_env._python_at(sys.executable) == Path(sys.executable)
    venv = Path(sys.prefix)
    if venv != Path(sys.base_prefix):  # running in a venv: its directory works too
        assert _norm(python_env._python_at(str(venv))) == _norm(sys.executable)
    with pytest.raises(InstallError, match="no Python"):
        python_env._python_at(str(tmp_path / "nope"))


@pytest.mark.r
def test_unmanaged_r_env(rscript, tmp_path):
    env = build_environment(
        _r_side(environment="current"), cache=tmp_path, as_of=None, threads=1, log=tmp_path / "l"
    )
    m = env.manifest
    assert set(m) >= MANIFEST_KEYS
    assert m["language_version"][0].isdigit()
    assert m["implementation"] == "R"
    assert isinstance(m["packages"], list)
    assert env.launch.env["R_DATATABLE_NUM_THREADS"] == "1"
    assert env.launch.executable == rscript
    assert env.launch.language == "r"
    # unmanaged R lists the packages of every library on .libPaths(), with its index:
    # base packages come from R's own library, the last one
    pk = {(p["name"], p["library"]) for p in m["packages"]}
    assert all(isinstance(lib, int) and lib >= 1 for _, lib in pk)
    stats = [lib for name, lib in pk if name == "stats"]
    assert stats and stats[0] == max(lib for _, lib in pk)
    # the BLAS and LAPACK are named, never "" (R's internal ones on Windows)
    assert m["blas"]["library"] and m["lapack"]["library"]
    if sys.platform == "win32":
        assert m["blas"]["library"] in ("R internal BLAS (reference)", "unknown")


# ---------------------------------------------------------------- managed (network)


@pytest.mark.network
def test_managed_python_env(tmp_path):
    cache, log = tmp_path / "cache", tmp_path / "logs" / "build.log"
    git = "git+https://github.com/pytest-dev/iniconfig"
    side = _py_side(packages=("tabulate==0.9.0", f"iniconfig @ {git}@v2.3.1"), python="3.13")
    t0 = time.monotonic()
    env = build_environment(side, cache=cache, as_of=None, threads=1, log=log)
    first = time.monotonic() - t0
    m = env.manifest
    assert set(m) >= MANIFEST_KEYS
    assert m["resolved_python"] == "3.13" and m["language_version"].startswith("3.13")
    assert m["requested"] == [f"iniconfig @ {git}@v2.3.1", "numpy", "pandas", "tabulate==0.9.0"]
    pk = {p["name"]: p for p in m["packages"]}
    assert pk["tabulate"]["version"] == "0.9.0" and pk["tabulate"]["source"] == "pypi"
    sha = "316fbfaf2752d89326e1e75b45cd070f5b5ace9a"
    assert pk["iniconfig"] == {"name": "iniconfig", "version": "2.3.1", "source": f"{git}@{sha}",
                               "sha": sha}  # fmt: skip
    assert {"numpy", "pandas"} <= set(pk)
    exe = env.launch.executable
    assert _norm(cache / "envs") in _norm(exe)
    assert env.launch.env["PYTHONUTF8"] == "1"

    t0 = time.monotonic()
    again = build_environment(side, cache=cache, as_of=None, threads=1, log=log)
    second = time.monotonic() - t0
    assert common.env_hash(again.manifest) == common.env_hash(env.manifest)
    assert again.launch.executable == exe
    assert "cache hit" in log.read_text(encoding="utf-8")
    assert second < first / 2
    assert sorted(p.name for p in (cache / "envs").iterdir()) == [exe.parent.parent.name]


@pytest.fixture(scope="module")
def r_cache(tmp_path_factory) -> Path:
    """One cache for the managed R tests, so pak is bootstrapped once."""
    return tmp_path_factory.mktemp("r cache")


@pytest.mark.r
@pytest.mark.network
def test_managed_r_env(rscript, r_cache, tmp_path):
    cache, log = r_cache, tmp_path / "logs" / "build.log"
    env = build_environment(
        _r_side(packages=("jsonlite", "github::r-lib/R6@v2.5.1")),
        cache=cache, as_of=None, threads=1, log=log,
    )  # fmt: skip
    m = env.manifest
    assert set(m) >= MANIFEST_KEYS
    assert m["requested"] == ["github::r-lib/R6@v2.5.1", "jsonlite"]
    assert m["repos"].startswith("https://")
    pk = {p["name"]: p for p in m["packages"] if p["library"] == 1}
    assert "jsonlite" in pk
    sha = "f00e6b10e5500b3186a9c8983ab44f73594a661c"
    assert pk["R6"] == {"name": "R6", "version": "2.5.1", "source": "github::r-lib/R6",
                        "sha": sha, "library": 1}  # fmt: skip
    sidelib = Path(env.launch.env["R_LIBS_USER"])
    assert _norm(cache / "envs") in _norm(sidelib)

    probe = tmp_path / "probe.R"
    probe.write_text(
        'writeLines(c(.libPaths(), "--", normalizePath(.Library, "/"), "--", '
        'find.package("jsonlite")))\n',
        encoding="utf-8",
    )
    out = subprocess.run(
        [str(env.launch.executable), str(probe)],
        env=dict(env.launch.env),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    libpaths, system_lib, found = out[: out.index("--")], out[out.index("--") + 1], out[-1]
    assert [_norm(p) for p in libpaths] == [_norm(sidelib.resolve()), _norm(system_lib)]
    assert not any("win-library" in p for p in libpaths)
    assert _norm(found).startswith(_norm(sidelib.resolve()))


@pytest.mark.r
@pytest.mark.network
def test_managed_r_env_as_of(rscript, r_cache, tmp_path):
    # R6 has no compiled code, so an old version installs on any R even without a binary.
    # It reached CRAN on 2021-08-19; the snapshot trails by PPM_LAG.
    side = _r_side(packages=("R6@2.5.1",))
    env = build_environment(
        side, cache=r_cache, as_of=date(2021, 8, 19), threads=1, log=tmp_path / "build.log"
    )
    assert env.as_of == "2021-08-19" == env.manifest["as_of"]
    assert env.manifest["repos"].endswith("/2021-08-22")
    # The side's own library (library 1, which R searches first): R's system library may
    # hold another R6 (a newer one, say), listed after it as library 2.
    pk = {p["name"]: p for p in env.manifest["packages"] if p["library"] == 1}
    assert pk["R6"]["version"] == "2.5.1"


# ---------------------------------------------------------------- in the sandbox


class _Units(Sandbox):
    """An isolated sandbox that runs every unit plainly, as the current user, in side areas
    under ``root``, and records each unit."""

    isolated = True
    name = "test-units"

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.units: list[dict] = []
        for side in "ab":
            for sub in ("envs", "uv-cache", "home", "numba"):
                (root / "side" / side / sub).mkdir(parents=True, exist_ok=True)
        (root / "handoff").mkdir(parents=True, exist_ok=True)

    def command(self, side, argv, env, *, unit, cwd, writable=(), network=False):
        argv = [str(a) for a in argv]
        self.units.append({"side": side, "argv": argv, "unit": unit, "network": network,
                           "writable": list(writable)})  # fmt: skip
        return super().command(side, argv, env, unit=unit, cwd=cwd)

    def area(self, side: str) -> Path:
        return self.root / "side" / side

    def handoff(self) -> Path:
        return self.root / "handoff"


def test_unmanaged_side_is_refused_in_the_sandbox(tmp_path):
    with pytest.raises(InstallError, match="sandbox"):
        build_environment(
            _py_side(environment="current"), cache=tmp_path / "cache", as_of=None, threads=1,
            log=tmp_path / "a.log", sandbox=_Units(tmp_path / "srv"),
        )  # fmt: skip


@pytest.mark.network
def test_python_install_runs_inside_the_side_units(tmp_path, monkeypatch):
    units = _Units(tmp_path / "srv")
    started: list[list[str]] = []
    real_popen = subprocess.Popen

    class Spy(real_popen):  # every process this one starts
        def __init__(self, args, *a, **kw):
            started.append([str(x) for x in args])
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    env = build_environment(
        _py_side(python="3.13"), cache=tmp_path / "cache", as_of=None, threads=1,
        log=tmp_path / "logs" / "a.log", sandbox=units, side_name="a", run_id="r1",
    )  # fmt: skip
    target = Path(env.launch.env["VIRTUAL_ENV"])
    assert target.parent == tmp_path / "srv" / "side" / "a" / "envs"
    kinds = {}
    for u in units.units:
        assert u["side"] == "a"
        kind = next(k for k in ("venv", "install", "describe", "list", "freeze") if k in u["argv"])
        kinds[kind] = u["network"]
    assert kinds == {"venv": True, "install": True, "describe": False, "list": False,
                     "freeze": False}  # fmt: skip
    # the runner itself never starts a program that touches the side's environment
    in_units = [u["argv"] for u in units.units]
    for argv in started:
        if any(str(target) in a for a in argv):
            assert argv in in_units, argv
    assert {"numpy", "pandas"} <= {p["name"] for p in env.manifest["packages"]}


@pytest.mark.r
@pytest.mark.network
def test_r_install_runs_in_a_unit_from_the_handoff_directory(rscript, r_cache, tmp_path):
    units = _Units(tmp_path / "srv")
    env = build_environment(
        _r_side(packages=("jsonlite",)), cache=r_cache, as_of=None, threads=1,
        log=tmp_path / "b.log", sandbox=units, side_name="b", run_id="r1",
    )  # fmt: skip
    handoff = str(units.handoff())
    installs = [u for u in units.units if any(a.startswith(handoff) for a in u["argv"])]
    assert len(installs) == 1 and installs[0]["network"] is True
    assert all(u["side"] == "b" for u in units.units)
    assert list(units.handoff().iterdir()) == []  # the script is gone after use
    lib = Path(env.launch.env["R_LIBS_USER"])
    assert lib.parent == tmp_path / "srv" / "side" / "b" / "envs"
    assert "jsonlite" in {p["name"] for p in env.manifest["packages"]}
    describes = [u for u in units.units if "describe" in u["argv"]]
    assert len(describes) == 1 and describes[0]["network"] is False


# ---------------------------------------------------------------- package sources


def test_python_package_sources_are_reduced(monkeypatch, tmp_path):
    home = tmp_path / "home" / "alice"
    listing = [
        {"name": "mine", "version": "0.1", "editable_project_location": str(home / "src" / "mine")},
        {"name": "wheel-pkg", "version": "1.0"},
        {"name": "gitpkg", "version": "2.0"},
        {"name": "numpy", "version": "2.2.0"},
    ]
    sha = "c" * 40
    wheel = home / "w" / "wheel_pkg-1.0-py3-none-any.whl"
    freeze = "\n".join([
        "-e file:///" + (home / "src" / "mine").as_posix().lstrip("/"),
        "wheel-pkg @ file:///" + wheel.as_posix().lstrip("/"),
        f"gitpkg @ git+https://github.com/o/gitpkg@{sha}",
        "numpy==2.2.0",
    ])  # fmt: skip

    def query(uv, args, confine=None):
        return json.dumps(listing) if args[1] == "list" else freeze

    monkeypatch.setattr(python_env, "_uv_query", query)
    pk = {p["name"]: p for p in python_env.packages(Path("uv"), Path("python"))}
    assert pk["mine"] == {"name": "mine", "version": "0.1", "source": "local", "basename": "mine",
                          "sha": None}  # fmt: skip
    assert pk["wheel-pkg"]["source"] == "local"
    assert pk["wheel-pkg"]["basename"] == "wheel_pkg-1.0-py3-none-any.whl"
    assert pk["gitpkg"]["source"] == f"git+https://github.com/o/gitpkg@{sha}"
    assert pk["gitpkg"]["sha"] == sha and "basename" not in pk["gitpkg"]
    assert pk["numpy"]["source"] == "pypi"
    assert str(home) not in json.dumps(pk)


def test_a_failed_r_install_names_the_package_that_broke():
    log = "✔ Installed Formula 1.2-5  (37ms)\n✖ Failed to build zoo 1.8-12 (780ms)\nError:\n"
    first = str(r_env._pak_failure(["fixest@0.12.1"], log)).splitlines()[0]
    assert first == "pak could not install fixest@0.12.1: zoo 1.8-12 did not build"
    first = str(r_env._pak_failure(["nope"], "! Can't find package called nope.")).splitlines()[0]
    assert first == "pak could not install nope"
    log = ("! Could not solve package dependencies:\n* mirt: Can't install dependency Deriv\n"
           "* Deriv: Needs R >= 4.5\n---\nBacktrace:\n1. pak::pkg_install(refs)\n")  # fmt: skip
    first = str(r_env._pak_failure(["mirt"], log)).splitlines()[0]
    assert first == "pak could not install mirt: Deriv: Needs R >= 4.5"


def test_r_package_sources_and_libraries():
    desc = {"packages": [
        {"name": "fixest", "version": "0.14", "repository": "RSPM", "remote_sha": "NA",
         "remote_url": "NA", "remote_type": "NA", "library": 1},
        {"name": "mine", "version": "0.1", "repository": "NA", "remote_sha": "NA",
         "remote_url": "/home/alice/src/mine", "remote_type": "local", "library": 1},
        {"name": "stats", "version": "4.4.3", "repository": "NA", "remote_sha": "NA",
         "remote_url": "NA", "remote_type": "NA", "library": 2},
        {"name": "fixest", "version": "0.13", "repository": "CRAN", "remote_sha": "NA",
         "remote_url": "NA", "remote_type": "NA", "library": 2},
        {"name": "zoo", "version": "1.0", "repository": "NA", "remote_sha": "c" * 40,
         "remote_url": "NA", "remote_type": "github", "remote_username": "own",
         "remote_repo": "repo", "library": 1},
    ]}  # fmt: skip
    every = r_env._packages(desc)
    assert [(p["name"], p["library"]) for p in every] == [
        ("fixest", 1), ("fixest", 2), ("mine", 1), ("stats", 2), ("zoo", 1),
    ]  # fmt: skip
    assert every[4]["source"] == "github::own/repo" and every[4]["sha"] == "c" * 40
    assert every[2]["source"] == "local" and every[2]["basename"] == "mine"
    assert every[0]["source"] == "RSPM" and every[3]["source"] == "unknown"
    assert "/home/alice" not in json.dumps(every)
