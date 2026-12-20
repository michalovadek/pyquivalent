"""As-of dates: release dates, pinned sides and the Python version for a date."""

from __future__ import annotations

import warnings
from datetime import date

import pytest

from pyquivalent.envs import InfraError, InstallError, asof
from pyquivalent.submission import Side


def _side(language: str, packages=(), inferred=()) -> Side:
    return Side(
        language=language,  # type: ignore[arg-type]
        code="x",
        packages=tuple(packages),
        inferred=tuple(inferred),
    )


@pytest.fixture
def offline(monkeypatch):
    """Fail loudly if anything tries the network."""

    def boom(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(asof, "_fetch_json", boom)


# ---------------------------------------------------------------- side_as_of


def test_side_as_of_unpinned_is_none(offline):
    assert asof.side_as_of(_side("python", ["numpy"])) is None
    assert asof.side_as_of(_side("python", ["numpy>=2"])) is None
    assert asof.side_as_of(_side("python", ["numpy==2.0.0"], inferred=["scipy"])) is None
    assert asof.side_as_of(_side("r", ["fixest"])) is None
    assert asof.side_as_of(_side("r", ["fixest@0.11.2"], inferred=["data.table"])) is None


def test_side_as_of_no_packages_is_none(offline):
    assert asof.side_as_of(_side("python")) is None


def test_side_as_of_python_newest(monkeypatch):
    dates = {("numpy", "2.0.0"): date(2024, 6, 16), ("tabulate", "0.9.0"): date(2022, 10, 6)}
    monkeypatch.setattr(asof, "pypi_release_date", lambda n, v: dates[(n, v)])
    sha = "a" * 40
    monkeypatch.setattr(
        asof,
        "github_commit_date",
        lambda o, r, s: date(2024, 7, 1) if (o, r, s) == ("own", "repo", sha) else None,
    )
    side = _side("python", ["numpy==2.0.0", "tabulate[widechars] == 0.9.0"])
    assert asof.side_as_of(side) == date(2024, 6, 16)
    side = _side("python", ["numpy==2.0.0", f"pkg @ git+https://github.com/own/repo.git@{sha}"])
    assert asof.side_as_of(side) == date(2024, 7, 1)
    side = _side("python", [f"pkg @ https://codeload.github.com/own/repo/tar.gz/{sha}"])
    assert asof.side_as_of(side) == date(2024, 7, 1)


def test_side_as_of_r_refs(monkeypatch):
    cran = {("jsonlite", "1.8.8"): date(2023, 12, 4), ("cli", "3.6.1"): date(2023, 3, 23)}
    monkeypatch.setattr(asof, "cran_release_date", lambda n, v: cran[(n, v)])
    sha = "b" * 40
    gh = {("r-lib", "rlang", sha): date(2024, 1, 2)}
    monkeypatch.setattr(asof, "github_commit_date", lambda o, r, s: gh[(o, r, s)])
    side = _side("r", ["jsonlite@1.8.8", "cran::cli@3.6.1"])
    assert asof.side_as_of(side) == date(2023, 12, 4)
    side = _side("r", ["jsonlite@1.8.8", f"r-lib/rlang@{sha}"])
    assert asof.side_as_of(side) == date(2024, 1, 2)
    side = _side("r", [f"github::r-lib/rlang/sub@{sha}"])
    assert asof.side_as_of(side) == date(2024, 1, 2)
    side = _side("r", [f"git::https://github.com/r-lib/rlang.git@{sha}"])
    assert asof.side_as_of(side) == date(2024, 1, 2)
    side = _side("r", [f"url::https://codeload.github.com/r-lib/rlang/tar.gz/{sha}"])
    assert asof.side_as_of(side) == date(2024, 1, 2)
    # Other hosts: the date is unknown, so the ref doesn't count (no GitHub lookup).
    with pytest.warns(RuntimeWarning, match="gitlab"):
        side = _side("r", ["jsonlite@1.8.8", f"gitlab::own/repo@{sha}"])
        assert asof.side_as_of(side) == date(2023, 12, 4)
    with pytest.warns(RuntimeWarning, match="gitlab.com"):
        assert asof.side_as_of(_side("r", [f"git::https://gitlab.com/own/repo@{sha}"])) is None


def test_codeload_refs_are_pinned():
    from pyquivalent.submission import ref_pinned, side_is_pinned

    sha = "c" * 40
    url = f"https://codeload.github.com/own/repo/tar.gz/{sha}"
    assert ref_pinned(f"url::{url}", "r")
    assert ref_pinned(f"pkg @ {url}", "python")
    assert side_is_pinned(_side("r", [f"url::{url}"]))
    assert not ref_pinned("url::https://codeload.github.com/own/repo/tar.gz/main", "r")


def test_github_commit_date_request(monkeypatch):
    sha = "d" * 40
    seen: list[tuple[str, dict]] = []

    def fetch(url, headers=None):
        seen.append((url, dict(headers or {})))
        return {"commit": {"committer": {"date": "2024-01-02T23:30:00-05:00"}}}

    monkeypatch.setattr(asof, "_fetch_json", fetch)
    for var in ("GITHUB_TOKEN", "GH_TOKEN"):
        monkeypatch.setenv(var, "personal-token")
    monkeypatch.delenv("PYQ_GITHUB_TOKEN", raising=False)
    side = _side("r", [f"git::https://github.com/r-lib/rlang.git@{sha}"])
    assert asof.side_as_of(side) == date(2024, 1, 3)  # the committer date in UTC
    url, headers = seen[-1]
    assert url == f"https://api.github.com/repos/r-lib/rlang/commits/{sha}"
    assert "Authorization" not in headers  # a personal token is never sent implicitly
    monkeypatch.setenv("PYQ_GITHUB_TOKEN", "opt-in")
    asof.github_commit_date("r-lib", "rlang", sha)
    assert seen[-1][1]["Authorization"] == "Bearer opt-in"


# ---------------------------------------------------------------- python_choice (offline rules)


def python_for_date(requirements, d):
    return asof.python_choice(requirements, d)[0]


def _release(*files: tuple[str, str]) -> dict:
    return {"urls": [{"filename": f, "upload_time_iso_8601": t} for f, t in files]}


_T = "2024-06-16T13:00:00Z"
_RELEASES = {
    "binary": _release(
        ("binary-1.0-cp311-cp311-win_amd64.whl", _T),
        ("binary-1.0-cp312-cp312-manylinux_2_17_x86_64.whl", _T),
        ("binary-1.0.tar.gz", _T),
    ),
    "pure": _release(("pure-1.0-py3-none-any.whl", _T)),
    "sdist": _release(("sdist-1.0.tar.gz", _T)),
    "abi3": _release(("abi3-1.0-cp310-abi3-win_amd64.whl", _T)),
    "late": _release(
        ("late-1.0-cp312-cp312-win_amd64.whl", _T),
        ("late-1.0-cp313-cp313-win_amd64.whl", "2025-01-10T00:00:00Z"),
    ),
    "old": _release(("old-1.0-cp39-cp39-win_amd64.whl", _T)),
    "threaded": _release(
        ("threaded-1.0-cp312-cp312-win_amd64.whl", _T),
        ("threaded-1.0-cp313-cp313t-win_amd64.whl", _T),
    ),
}


@pytest.fixture
def fake_pypi(monkeypatch):
    def fetch(url, headers=None):
        # https://pypi.org/pypi/<name>/<version>/json
        name = url.split("/")[4]
        if name not in _RELEASES:
            raise asof._NotFound(url)
        return _RELEASES[name]

    monkeypatch.setattr(asof, "_fetch_json", fetch)


def test_python_for_date_rules(fake_pypi):
    assert python_for_date([], None) == "3.13"
    assert python_for_date(["numpy", "pandas>=2"], None) == "3.13"  # no == pins
    assert python_for_date(["binary==1.0"], None) == "3.12"
    assert python_for_date(["pure==1.0"], None) == "3.15"
    assert python_for_date(["sdist==1.0"], None) == "3.15"
    assert python_for_date(["abi3==1.0"], None) == "3.15"
    assert python_for_date(["binary==1.0", "pure==1.0"], None) == "3.12"
    assert python_for_date(["late==1.0"], None) == "3.13"
    assert python_for_date(["threaded==1.0"], None) == "3.12"  # cp313t is free-threaded


def test_python_for_date_respects_the_date(fake_pypi):
    # Only Python versions released by D are candidates, and only files uploaded by D count.
    assert python_for_date(["late==1.0"], date(2024, 12, 1)) == "3.12"
    assert python_for_date(["late==1.0"], date(2025, 2, 1)) == "3.13"
    assert python_for_date(["pure==1.0"], date(2024, 6, 16)) == "3.12"
    assert python_for_date(["pure==1.0"], date(2026, 10, 8)) == "3.14"
    assert python_for_date(["pure==1.0"], date(2026, 10, 9)) == "3.15"
    assert python_for_date([], date(2022, 1, 1)) == "3.10"
    assert python_for_date([], date(2019, 1, 1)) == "3.9"


def test_python_choice_reports_fallbacks(fake_pypi, monkeypatch):
    assert asof.python_choice([], None) == ("3.13", False)
    assert asof.python_choice(["binary==1.0"], None) == ("3.12", False)
    with pytest.warns(RuntimeWarning, match="no Python"):
        assert asof.python_choice(["binary==1.0", "old==1.0"], None) == ("3.13", True)

    def down(url, headers=None):
        raise InfraError("cannot reach pypi.org")

    monkeypatch.setattr(asof, "_fetch_json", down)
    asof._pypi_release.cache_clear()  # a fresh process, with PyPI out of reach
    with pytest.warns(RuntimeWarning, match="3.13"):
        assert asof.python_choice(["binary==1.0"], None) == ("3.13", True)


def test_python_for_date_unknown_release_is_skipped(fake_pypi):
    with pytest.warns(RuntimeWarning, match="nosuch"):
        assert python_for_date(["nosuch==9.9", "binary==1.0"], None) == "3.12"


def test_a_release_is_fetched_from_pypi_once(monkeypatch):
    # the as-of date and the Python choice read the same release: one request
    urls = []

    def fetch(url, headers=None):
        urls.append(url)
        wheel = {
            "filename": "pkg-1.0-py3-none-any.whl",
            "upload_time_iso_8601": "2024-01-02T00:00:00Z",
        }
        return {"urls": [wheel]}

    monkeypatch.setattr(asof, "_fetch_json", fetch)
    assert asof.pypi_release_date("pkg", "1.0") == date(2024, 1, 2)
    asof.python_choice(["pkg==1.0"], None)
    assert len(urls) == 1


def test_fetch_json_classifies_errors(monkeypatch):
    import urllib.error

    def raiser(exc):
        def urlopen(*args, **kwargs):
            raise exc

        return urlopen

    url = "https://pypi.org/pypi/x/1/json"
    monkeypatch.setattr(
        asof.urllib.request, "urlopen", raiser(urllib.error.HTTPError(url, 404, "nf", {}, None))
    )
    with pytest.raises(asof._NotFound):
        asof._fetch_json(url)
    monkeypatch.setattr(
        asof.urllib.request, "urlopen", raiser(urllib.error.HTTPError(url, 503, "down", {}, None))
    )
    with pytest.raises(InfraError):
        asof._fetch_json(url)
    monkeypatch.setattr(
        asof.urllib.request, "urlopen", raiser(urllib.error.URLError("getaddrinfo failed"))
    )
    with pytest.raises(InfraError):
        asof._fetch_json(url)
    monkeypatch.setattr(asof.urllib.request, "urlopen", raiser(TimeoutError("timed out")))
    with pytest.raises(InfraError):
        asof._fetch_json(url)


def test_release_date_not_found_is_install_error(monkeypatch):
    def nf(url, headers=None):
        raise asof._NotFound(url)

    monkeypatch.setattr(asof, "_fetch_json", nf)
    with pytest.raises(InstallError, match="numpy 9.9.9"):
        asof.pypi_release_date("numpy", "9.9.9")
    with pytest.raises(InstallError, match="nosuchpkg"):
        asof.cran_release_date("nosuchpkg", "1.0")


# ---------------------------------------------------------------- network


@pytest.mark.network
def test_pypi_release_date():
    assert asof.pypi_release_date("numpy", "2.0.0") == date(2024, 6, 16)


@pytest.mark.network
def test_cran_release_date():
    assert asof.cran_release_date("jsonlite", "1.8.8") == date(2023, 12, 4)
    assert asof.cran_release_date("jsonlite", "1.8-8") == date(2023, 12, 4)
    with pytest.raises(InstallError, match="jsonlite 0.0.1"):
        asof.cran_release_date("jsonlite", "0.0.1")


@pytest.mark.network
def test_github_commit_date():
    sha = "77e13d81be5fe371d1f1543c2eee9a88d599b7ed"
    try:
        got = asof.github_commit_date("jeroen", "jsonlite", sha)
    except InfraError as exc:  # unauthenticated rate limit
        pytest.skip(f"GitHub API unavailable: {exc}")
    assert got == date(2019, 12, 27)


@pytest.mark.network
def test_python_for_date():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a network fallback would hide a wrong answer
        assert python_for_date(["numpy==2.0.0"], None) == "3.12"
        assert python_for_date(["numpy==2.0.0", "pandas"], date(2024, 6, 16)) == "3.12"
        assert python_for_date(["tabulate==0.9.0"], date(2022, 10, 6)) == "3.10"
