"""R versions through rig: which R a side wants, and finding (or adding) it."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from pyquivalent.envs import rig
from pyquivalent.envs.rig import Installed
from pyquivalent.submission import Side


def r_side(r: str | None = None) -> Side:
    return Side(language="r", code="function(data) 1", packages=(), inferred=(), r=r)


INSTALLED = [
    Installed("4.3.1", Path("/opt/R/4.3.1/bin/Rscript")),
    Installed("4.3.3", Path("/opt/R/4.3.3/bin/Rscript")),
    Installed("4.4.2", Path("/opt/R/4.4.2/bin/Rscript")),
]


@pytest.mark.parametrize(
    ("wanted", "version", "ok"),
    [
        ("4.4", "4.4.2", True),
        ("4.4", "4.4.0", True),
        ("4.4.2", "4.4.2", True),
        ("4.4.1", "4.4.2", False),
        ("4.4", "4.5.0", False),
        ("4.1", "4.10.0", False),
    ],
)
def test_matches(wanted, version, ok):
    assert rig.matches(wanted, version) is ok


def test_pick_takes_the_newest_match():
    assert rig.pick("4.3", INSTALLED) == INSTALLED[1]
    assert rig.pick("4.3.1", INSTALLED) == INSTALLED[0]
    assert rig.pick("4.2", INSTALLED) is None


def test_wanted_version_is_the_side_pin_first(monkeypatch):
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    assert rig.wanted_version(r_side("4.3"), date(2020, 1, 1)) == "4.3"
    assert rig.wanted_version(r_side(), None) is None


# The shape of https://api.r-hub.io/rversions/r-versions (dates of real releases).
R_VERSIONS = [
    {"version": "0.0", "date": "1995-06-20T00:00:00.000000Z", "semver": "0.0.0"},
    {"version": "3.5.3", "date": "2019-03-11T08:04:49.379300Z", "semver": "3.5.3"},
    {"version": "3.6.0", "date": "2019-04-26T07:05:03.899340Z", "semver": "3.6.0"},
    {"version": "4.3.0", "date": "2023-04-21T07:06:14.217164Z", "semver": "4.3.0"},
    {"version": "4.3.1", "date": "2023-06-16T07:06:07.136907Z", "semver": "4.3.1"},
    {"version": "4.3.2", "date": "2023-10-31T08:09:40.000000Z", "semver": "4.3.2"},
]


@pytest.fixture
def r_versions(monkeypatch):
    from pyquivalent.envs import asof

    urls: list[str] = []

    def fetch(url, headers=None):
        urls.append(url)
        return R_VERSIONS

    monkeypatch.setattr(asof, "_fetch_json", fetch)
    return urls


@pytest.mark.parametrize(
    ("day", "version"),
    [
        (date(2023, 6, 15), "4.3.0"),
        (date(2023, 6, 16), "4.3.1"),  # released that day
        (date(2026, 1, 1), "4.3.2"),
        (date(2018, 1, 1), "3.6.0"),  # before the oldest R the harness runs: that one
    ],
)
def test_r_release_on(r_versions, day, version):
    from pyquivalent.envs import asof

    assert asof.r_release_on(day) == version
    assert r_versions == ["https://api.r-hub.io/rversions/r-versions"]


def test_r_release_on_unreachable_is_an_infra_error(monkeypatch):
    from pyquivalent.envs import asof
    from pyquivalent.envs.common import InfraError

    def down(url, headers=None):
        raise InfraError(f"cannot reach {url}")

    monkeypatch.setattr(asof, "_fetch_json", down)
    with pytest.raises(InfraError):
        asof.r_release_on(date(2023, 6, 16))
    monkeypatch.setattr(asof, "_fetch_json", lambda url, headers=None: {"error": "?"})
    with pytest.raises(InfraError, match="no R releases"):
        asof.r_release_on(date(2023, 6, 16))


def test_as_of_release_is_wanted_only_where_r_may_be_installed(r_versions, monkeypatch):
    # Without PYQ_RIG_ADD a pinned side runs on the installed R.
    monkeypatch.delenv("PYQ_RIG_ADD", raising=False)
    assert rig.wanted_version(r_side(), date(2023, 7, 1)) is None
    assert r_versions == []
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    assert rig.wanted_version(r_side(), date(2023, 7, 1)) == "4.3.1"
    assert rig.wanted_version(r_side(), None) is None


# What `rig list --json` prints (rig 0.12.0, src/main.rs sc_list), with paths as on Linux and
# macOS, and a Windows path written with forward slashes (rig writes backslashes there; see
# test_parse_list_reads_windows_backslash_paths).
RIG_LIST = """[
  {"name": "4.3.2", "default": false, "version": "4.3.2", "aliases": ["oldrel"],
   "path": "/opt/R/4.3.2", "binary": "/opt/R/4.3.2/bin/R"},
  {"name": "4.4.2", "default": true, "version": "4.4.2", "aliases": ["release"],
   "path": "C:/Program Files/R/R-4.4.2", "binary": "C:/Program Files/R/R-4.4.2/bin/R.exe"},
  {"name": "4.3-arm64", "default": false, "version": "4.3.3", "aliases": [],
   "path": "/Library/Frameworks/R.framework/Versions/4.3-arm64",
   "binary": "/Library/Frameworks/R.framework/Versions/4.3-arm64/Resources/bin/R"},
  {"name": "devel", "default": false, "version": "4.7.0", "aliases": [],
   "path": "/opt/R/devel", "binary": "/opt/R/devel/bin/R"},
  {"name": "broken", "default": false, "version": null, "aliases": [],
   "path": null, "binary": null}
]"""


def test_parse_list_finds_rscript_next_to_r(monkeypatch):
    monkeypatch.setattr(rig.platform, "machine", lambda: "arm64")  # the macOS entry is native
    assert rig.parse_list(RIG_LIST) == [
        Installed("4.3.2", Path("/opt/R/4.3.2/bin/Rscript")),
        Installed("4.4.2", Path("C:/Program Files/R/R-4.4.2/bin/Rscript.exe")),
        Installed(
            "4.3.3",
            Path("/Library/Frameworks/R.framework/Versions/4.3-arm64/Resources/bin/Rscript"),
        ),
    ]  # devel (a pre-release) and a broken install are left out


@pytest.mark.parametrize("text", ["not json", "{}", '[{"version": 4}]'])
def test_parse_list_tolerates_odd_output(text):
    if text == "not json":
        with pytest.raises(rig.RigError):
            rig.parse_list(text)
    else:
        assert rig.parse_list(text) == []


def test_installed_keeps_versions_whose_rscript_exists(monkeypatch, tmp_path):
    there = tmp_path / "4.4.2" / "bin"
    there.mkdir(parents=True)
    (there / "Rscript").write_text("")
    listing = [
        {"name": "4.4.2", "version": "4.4.2", "binary": (there / "R").as_posix()},
        {"name": "4.3.2", "version": "4.3.2", "binary": (tmp_path / "4.3.2/bin/R").as_posix()},
    ]
    import json

    monkeypatch.setattr(rig, "_rig", lambda exe, *args, log=None: json.dumps(listing))
    assert rig.installed(Path("rig")) == [Installed("4.4.2", there / "Rscript")]


def test_add_keeps_the_default_r_pak_and_repositories_alone(monkeypatch, tmp_path):
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(rig, "_rig", lambda exe, *args, log=None: calls.append(args) or "")
    monkeypatch.setattr(rig.sys, "platform", "linux")
    rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")
    assert calls == [("add", "4.3.1", "--no-default", "--without-pak", "--without-repos")]


def test_add_on_windows_also_adds_rtools(monkeypatch, tmp_path):
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(rig, "_rig", lambda exe, *args, log=None: calls.append(args) or "")
    monkeypatch.setattr(rig.sys, "platform", "win32")
    rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")
    assert calls[1:] == [("add", "rtools")]


def test_add_on_windows_goes_on_without_rtools(monkeypatch, tmp_path):
    def rig_(exe, *args, log=None):
        if args == ("add", "rtools"):
            raise rig.RigError("`rig add rtools` failed (exit 1): download failed")
        return ""

    monkeypatch.setattr(rig, "_rig", rig_)
    monkeypatch.setattr(rig.sys, "platform", "win32")
    rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")  # R itself was added: no error
    assert "download failed" in (tmp_path / "log").read_text(encoding="utf-8")


def test_rig_failures_are_rig_errors(tmp_path):
    import sys

    fake = tmp_path / "fake_rig.py"
    fake.write_text("import sys\nprint('no such version: ' + sys.argv[2])\nsys.exit(3)\n")
    with pytest.raises(rig.RigError, match=r"exit 3.*no such version: 9\.9"):
        rig._rig(Path(sys.executable), str(fake), "add", "9.9", log=tmp_path / "log")
    assert "no such version: 9.9" in (tmp_path / "log").read_text(encoding="utf-8")


def test_locate_reports_an_unreadable_rig_list(monkeypatch, tmp_path):
    def unreadable(exe):
        raise rig.RigError("`rig list --json` printed something that is not JSON")

    monkeypatch.setattr(rig, "find_rig", lambda: Path("rig"))
    monkeypatch.setattr(rig, "installed", unreadable)
    rscript, note = rig.locate("4.4", log=tmp_path / "log")
    assert rscript is None and note is not None and "not JSON" in note


@pytest.fixture
def fake_rig(monkeypatch, tmp_path):
    """rig with INSTALLED, recording every ``rig add``."""
    have = list(INSTALLED)
    added: list[str] = []

    def add(exe, version, *, log):
        added.append(version)
        have.append(Installed(version + ".0", Path(f"/opt/R/{version}.0/bin/Rscript")))

    monkeypatch.setattr(rig, "find_rig", lambda: Path("rig"))
    monkeypatch.setattr(rig, "installed", lambda exe: list(have))
    monkeypatch.setattr(rig, "add", add)
    monkeypatch.delenv("PYQ_RIG_ADD", raising=False)
    # Linux unless a test says otherwise: on macOS rig never adds a version.
    monkeypatch.setattr(rig.sys, "platform", "linux")
    return added


def test_locate_finds_an_installed_version(fake_rig, tmp_path):
    assert rig.locate("4.4", log=tmp_path / "log") == (INSTALLED[2].rscript, None)
    assert fake_rig == []


def test_locate_without_rig_explains(monkeypatch, tmp_path):
    monkeypatch.setattr(rig, "find_rig", lambda: None)
    rscript, note = rig.locate("4.4", log=tmp_path / "log")
    assert rscript is None
    assert note is not None and "rig" in note and "https://github.com/r-lib/rig" in note


def test_locate_does_not_install_unless_asked(fake_rig, tmp_path):
    rscript, note = rig.locate("4.1", log=tmp_path / "log")
    assert rscript is None
    assert note is not None and "rig add 4.1" in note and "PYQ_RIG_ADD" in note
    assert fake_rig == []


def test_locate_installs_when_asked(fake_rig, monkeypatch, tmp_path):
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    rscript, note = rig.locate("4.1", log=tmp_path / "log")
    assert fake_rig == ["4.1"]
    assert (rscript, note) == (Path("/opt/R/4.1.0/bin/Rscript"), None)


def test_locate_reports_a_failed_install(fake_rig, monkeypatch, tmp_path):
    def broken(exe, version, *, log):
        raise rig.RigError("rig add 4.1 failed (exit 1): no such version")

    monkeypatch.setattr(rig, "add", broken)
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    rscript, note = rig.locate("4.1", log=tmp_path / "log")
    assert rscript is None
    assert note is not None and "no such version" in note


# ---------------------------------------------------------------- r_env.build


@pytest.fixture
def fake_r(monkeypatch, tmp_path):
    """A managed R build that installs nothing. Each Rscript reports ``versions[path]``
    (the default, /usr/bin/Rscript, is 4.4.2); "fail" means it does not start."""
    from pyquivalent.envs import r_env
    from pyquivalent.envs.common import InfraError

    default = Path("/usr/bin/Rscript")
    versions = {default: "4.4.2"}
    probed: list[Path] = []

    def probe(rscript, cache, log):
        probed.append(rscript)
        full = versions.get(rscript, "4.4.2")
        if full == "fail":
            raise InfraError(f"Rscript at {rscript} does not run (exit 1)")
        if full == "timeout":
            raise r_env.RTimeout("starting R timed out after 120 s")
        return r_env._R(
            rscript=rscript, version=".".join(full.split(".")[:2]), full=full, arch="x86_64",
            platform="x86_64-pc-linux-gnu", library="/lib", profile=tmp_path / "Rprofile",
            environ=tmp_path / "Renviron", rhome=None,
        )  # fmt: skip

    def build_and_describe(target, install, **kw):
        return {"repos": None}, kw["make_launch"](), {"lang_version": "R"}

    monkeypatch.setattr(r_env, "_probe", probe)
    monkeypatch.setattr(r_env, "find_rscript", lambda: default)
    monkeypatch.setattr(r_env, "build_and_describe", build_and_describe)

    def build(side, as_of=None):
        return r_env.build(side, cache=tmp_path / "cache", as_of=as_of, threads=1,
                           log=tmp_path / "log")  # fmt: skip

    return build, probed, versions


def _never(*args, **kwargs):
    raise AssertionError("rig was asked")


RIG_R = Path("/opt/R/4.3.3/bin/Rscript")


def test_build_runs_the_wanted_version_from_rig(fake_r, monkeypatch):
    build, probed, versions = fake_r
    versions[RIG_R] = "4.3.3"
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    env = build(r_side("4.3"))
    assert probed == [Path("/usr/bin/Rscript"), RIG_R]  # the default first: it may match
    assert env.launch.executable == RIG_R
    assert env.manifest["resolved_r"] == "4.3"
    assert env.manifest["resolved_r_fallback"] is False


def test_build_falls_back_to_the_default_r_and_says_so(fake_r, monkeypatch):
    build, probed, _ = fake_r
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (None, "rig is not installed"))
    with pytest.warns(RuntimeWarning, match=r"R 4\.3 was wanted, but R 4\.4\.2 runs: rig is not"):
        env = build(r_side("4.3"))
    assert probed == [Path("/usr/bin/Rscript")]
    assert env.launch.executable == Path("/usr/bin/Rscript")
    assert env.manifest["resolved_r"] == "4.3"
    assert env.manifest["resolved_r_fallback"] is True


def test_build_needs_no_rig_when_the_default_r_is_the_wanted_one(fake_r, monkeypatch, recwarn):
    build, _, _ = fake_r
    monkeypatch.setattr(rig, "locate", _never)
    env = build(r_side("4.4"))
    assert env.manifest["resolved_r"] == "4.4"
    assert env.manifest["resolved_r_fallback"] is False
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_build_without_a_wanted_version_never_asks_rig(fake_r, monkeypatch):
    build, probed, _ = fake_r
    monkeypatch.setattr(rig, "locate", _never)
    env = build(r_side())
    assert probed == [Path("/usr/bin/Rscript")]
    assert env.manifest["resolved_r"] is None
    assert env.manifest["resolved_r_fallback"] is False


def test_build_falls_back_when_rigs_r_does_not_start(fake_r, monkeypatch):
    build, _, versions = fake_r
    versions[RIG_R] = "fail"
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    with pytest.warns(RuntimeWarning, match="does not run"):
        env = build(r_side("4.3"))
    assert env.launch.executable == Path("/usr/bin/Rscript")
    assert env.manifest["resolved_r_fallback"] is True


def test_build_falls_back_when_rigs_r_is_another_version(fake_r, monkeypatch):
    # e.g. a macOS Rscript that starts the framework's current R instead of its own
    build, _, versions = fake_r
    versions[RIG_R] = "4.6.2"
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    with pytest.warns(RuntimeWarning, match=r"reports R 4\.6\.2"):
        env = build(r_side("4.3"))
    assert env.launch.executable == Path("/usr/bin/Rscript")
    assert env.manifest["resolved_r_fallback"] is True


def test_build_lets_an_unreachable_release_list_fail_the_install(fake_r, monkeypatch):
    # an InfraError (exit 75 on CI: requeued, never published), not a fallback
    from pyquivalent.envs import asof
    from pyquivalent.envs.common import InfraError

    build, _, _ = fake_r

    def down(url, headers=None):
        raise InfraError(f"cannot reach {url}")

    monkeypatch.setattr(asof, "_fetch_json", down)
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    with pytest.raises(InfraError, match="rversions"):
        build(r_side(), as_of=date(2023, 7, 1))


def test_build_uses_rig_when_there_is_no_default_r(fake_r, monkeypatch):
    from pyquivalent.envs import r_env

    build, probed, versions = fake_r
    versions[RIG_R] = "4.3.3"

    def missing():
        raise FileNotFoundError("Rscript not found")

    monkeypatch.setattr(r_env, "find_rscript", missing)
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    env = build(r_side("4.3"))
    assert probed == [RIG_R] and env.manifest["resolved_r_fallback"] is False
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (None, "rig is not installed"))
    with pytest.raises(FileNotFoundError, match="rig is not installed"):
        build(r_side("4.3"))
    with pytest.raises(FileNotFoundError):
        build(r_side())


@pytest.mark.parametrize(
    ("rscript", "rhome"),
    [
        ("/Library/Frameworks/R.framework/Versions/4.5-arm64/Resources/bin/Rscript",
         "/Library/Frameworks/R.framework/Versions/4.5-arm64/Resources"),
        ("/Library/Frameworks/R.framework/Versions/Current/Resources/bin/Rscript", None),
        ("/Library/Frameworks/R.framework/Resources/bin/Rscript", None),
        ("/opt/homebrew/bin/Rscript", None),
    ],
)  # fmt: skip
def test_rhome_points_a_macos_rscript_at_its_own_r(monkeypatch, rscript, rhome):
    # On Unix Rscript starts <RHOME>/bin/R, RHOME defaulting to the R home compiled into
    # it; for CRAN's macOS framework that is Versions/Current, whichever version it holds
    from pyquivalent.envs import r_env

    monkeypatch.setattr(r_env.sys, "platform", "darwin")
    assert r_env.rhome_for(Path(rscript)) == (rhome and str(Path(rhome)))
    monkeypatch.setattr(r_env.sys, "platform", "linux")
    assert r_env.rhome_for(Path(rscript)) is None


def test_side_env_sets_rhome_only_when_needed(monkeypatch, tmp_path):
    from pyquivalent.envs import r_env

    monkeypatch.setenv("RHOME", "/somewhere/else")  # never inherited
    base = dict(rscript=Path("Rscript"), version="4.5", full="4.5.1", arch="arm64",
                platform="aarch64-apple-darwin20", library="/lib", profile=tmp_path / "p",
                environ=tmp_path / "e")  # fmt: skip
    for threads in (None, 1):
        with_home = r_env._isolated_env(r_env._R(**base, rhome="/R/4.5"), tmp_path, threads)
        assert with_home["RHOME"] == "/R/4.5"
        assert "RHOME" not in r_env._isolated_env(r_env._R(**base, rhome=None), tmp_path, threads)


# ---------------------------------------------------------------- what rig prints, and failed adds


def _fake_exe(tmp_path, body: str) -> tuple[Path, str]:
    """A stand-in for rig: (python, script) to pass as rig._rig(python, script, ...)."""
    import sys

    script = tmp_path / "fake_rig.py"
    script.write_text("import sys\n" + body, encoding="utf-8")
    return Path(sys.executable), str(script)


def test_rig_output_is_stdout_only(tmp_path):
    # rig warns on stderr (e.g. "R installation 'X' looks broken"); that must not reach the
    # JSON parser
    listing = '[{"name": "4.4.2", "version": "4.4.2", "binary": "/opt/R/4.4.2/bin/R"}]'
    exe, script = _fake_exe(
        tmp_path,
        f"sys.stderr.write('Warning: R installation 4.1.0 looks broken\\n')\nprint({listing!r})\n",
    )
    out = rig._rig(exe, script, "list", "--json")
    assert rig.parse_list(out) == [Installed("4.4.2", Path("/opt/R/4.4.2/bin/Rscript"))]


def test_rig_failure_message_includes_stderr(tmp_path):
    exe, script = _fake_exe(tmp_path, "sys.stderr.write('Error: no such thing\\n')\nsys.exit(2)\n")
    with pytest.raises(rig.RigError, match="no such thing"):
        rig._rig(exe, script, "list", "--json")


def test_add_network_failure_is_an_infra_error(monkeypatch, tmp_path):
    from pyquivalent.envs.common import InfraError

    def offline(exe, *args, log=None):
        raise rig.RigError("`rig add 4.3.1` failed (exit 1)", "error: Could not resolve host")

    monkeypatch.setattr(rig, "_rig", offline)
    with pytest.raises(InfraError, match="4.3.1"):
        rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")


def test_add_timeout_is_an_infra_error(monkeypatch, tmp_path):
    from pyquivalent.envs.common import InfraError

    def slow(exe, *args, log=None):
        raise rig.RigError("`rig add 4.3.1` timed out", "", timed_out=True)

    monkeypatch.setattr(rig, "_rig", slow)
    with pytest.raises(InfraError):
        rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")


def test_add_of_a_version_with_no_build_still_falls_back(fake_rig, monkeypatch, tmp_path):
    def missing(exe, version, *, log):
        raise rig.RigError("`rig add 3.6.3` failed (exit 1): Cannot find a download url")

    monkeypatch.setattr(rig, "add", missing)
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    rscript, note = rig.locate("3.6.3", log=tmp_path / "log")
    assert rscript is None and note is not None and "download url" in note


def test_asking_to_add_without_rig_is_an_infra_error(monkeypatch, tmp_path):
    # PYQ_RIG_ADD=1 says this machine installs R versions (CI): no rig means it is broken
    from pyquivalent.envs.common import InfraError

    monkeypatch.setattr(rig, "find_rig", lambda: None)
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    with pytest.raises(InfraError, match="PYQ_RIG_ADD"):
        rig.locate("4.4", log=tmp_path / "log")


def test_no_add_on_macos(fake_rig, monkeypatch, tmp_path):
    # rig's admin mode on macOS keeps one R per minor version: adding 4.3.1 would replace
    # an installed 4.3.x, perhaps the one the other side runs
    monkeypatch.setenv("PYQ_RIG_ADD", "1")
    monkeypatch.setattr(rig.sys, "platform", "darwin")
    rscript, note = rig.locate("4.1", log=tmp_path / "log")
    assert rscript is None and fake_rig == []
    assert note is not None and "macOS" in note and "rig add 4.1" in note
    assert rig.locate("4.3", log=tmp_path / "log")[0] == INSTALLED[1].rscript  # installed: fine


@pytest.mark.parametrize(
    ("machine", "kept"),
    [("arm64", ["4.4-arm64", "4.4.1"]), ("x86_64", ["4.4-x86_64", "4.4.1"])],
)
def test_parse_list_keeps_native_builds(monkeypatch, machine, kept):
    monkeypatch.setattr(rig.platform, "machine", lambda: machine)
    listing = [
        {"name": n, "version": "4.4.1", "binary": f"/R/{n}/bin/R"}
        for n in ("4.4-arm64", "4.4-x86_64", "4.4.1")
    ]
    import json

    names = [i.rscript.parent.parent.name for i in rig.parse_list(json.dumps(listing))]
    assert names == kept


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows paths")
def test_parse_list_reads_windows_backslash_paths():
    binary = r"C:\\Program Files\\R\\R-4.4.2\\bin\\R.exe"  # as JSON escapes it
    text = '[{"name": "4.4.2", "version": "4.4.2", "binary": "' + binary + '"}]'
    assert rig.parse_list(text) == [
        Installed("4.4.2", Path(r"C:\Program Files\R\R-4.4.2\bin\Rscript.exe"))
    ]


# ---------------------------------------------------------------- apt noise, a broken R, macOS


def test_add_ignores_apt_warnings_when_classifying(monkeypatch, tmp_path):
    # `apt-get update` may warn about an unrelated source and go on; the real failure is
    # not a network one, so it falls back (RigError) instead of being retried for ever
    def held(exe, *args, log=None):
        out = "> W: Failed to fetch http://example.invalid/dists/x  Temporary failure\n"
        out += "> E: Unable to correct problems, you have held broken packages.\n"
        raise rig.RigError("`rig add 4.3.1` failed (exit 1)", out)

    monkeypatch.setattr(rig, "_rig", held)
    with pytest.raises(rig.RigError):
        rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")


def test_add_ignores_apt_errors_about_other_sources(monkeypatch, tmp_path):
    # `apt-get update` reports a source it can't reach as "Err:" with indented details,
    # and goes on; that says nothing about why `rig add` failed
    def held(exe, *args, log=None):
        out = "> Err:5 http://example.invalid/ubuntu noble InRelease\n"
        out += ">   Could not connect to example.invalid:80, connection timed out\n"
        out += "> Ign:6 http://example.invalid/ubuntu noble-updates InRelease\n"
        out += "> E: Unable to correct problems, you have held broken packages.\n"
        raise rig.RigError("`rig add 4.3.1` failed (exit 1)", out)

    monkeypatch.setattr(rig, "_rig", held)
    with pytest.raises(rig.RigError):
        rig.add(Path("rig"), "4.3.1", log=tmp_path / "log")


def test_build_retries_when_rigs_r_times_out(fake_r, monkeypatch):
    from pyquivalent.envs.common import InfraError

    build, _, versions = fake_r
    versions[RIG_R] = "timeout"
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    with pytest.raises(InfraError, match="timed out"):
        build(r_side("4.3"))


def test_build_uses_rig_when_the_default_r_does_not_run(fake_r, monkeypatch):
    build, _, versions = fake_r
    versions[Path("/usr/bin/Rscript")] = "fail"
    versions[RIG_R] = "4.3.3"
    monkeypatch.setattr(rig, "locate", lambda wanted, log: (RIG_R, None))
    env = build(r_side("4.3"))
    assert env.launch.executable == RIG_R and env.manifest["resolved_r_fallback"] is False


def test_build_still_retries_when_the_default_r_times_out(fake_r, monkeypatch):
    from pyquivalent.envs.common import InfraError

    build, _, versions = fake_r
    versions[Path("/usr/bin/Rscript")] = "timeout"
    monkeypatch.setattr(rig, "locate", _never)
    with pytest.raises(InfraError, match="timed out"):
        build(r_side("4.3"))


def test_macos_message_does_not_offer_pyq_rig_add(fake_rig, monkeypatch, tmp_path):
    monkeypatch.setattr(rig.sys, "platform", "darwin")
    _, note = rig.locate("4.1", log=tmp_path / "log")
    assert note is not None and "rig add 4.1" in note and "PYQ_RIG_ADD" not in note


def test_native_arch_sees_through_rosetta(monkeypatch):
    import subprocess

    monkeypatch.setattr(rig.sys, "platform", "darwin")
    monkeypatch.setattr(rig.platform, "machine", lambda: "x86_64")

    def sysctl(cmd, **kw):
        assert cmd == ["sysctl", "-n", "sysctl.proc_translated"]
        return subprocess.CompletedProcess(cmd, 0, stdout="1\n", stderr="")

    monkeypatch.setattr(rig.subprocess, "run", sysctl)
    assert rig.native_arch() == "arm64"
    monkeypatch.setattr(rig.sys, "platform", "linux")
    assert rig.native_arch() == "x86_64"
