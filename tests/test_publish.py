"""What a run publishes: local paths reduced to names and scrubbed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyquivalent.envs import common
from pyquivalent.publish import public_submission, publish_manifest, published_source
from pyquivalent.raw import Scrubber


@pytest.mark.parametrize(
    ("source", "want"),
    [
        ("pypi", ("pypi", None)),
        ("unknown", ("unknown", None)),
        ("CRAN", ("CRAN", None)),
        ("file:///C:/Users/alice/src/pkg", ("local", "pkg")),
        ("file:///home/alice/src/my%20pkg/", ("local", "my pkg")),
        ("C:\\Users\\alice\\src\\pkg", ("local", "pkg")),
        ("/home/alice/pkg/", ("local", "pkg")),
        ("~/src/pkg", ("local", "pkg")),
        ("\\\\server\\share\\pkg", ("local", "pkg")),
        ("git+file:///home/alice/repo@" + "a" * 40, ("local", "repo")),
        (
            "git+https://github.com/o/r@" + "b" * 40,
            ("git+https://github.com/o/r@" + "b" * 40, None),
        ),
        ("https://al:tok@example.org/x.whl", ("https://***@example.org/x.whl", None)),
    ],
)
def test_published_source(source: str, want: tuple) -> None:
    assert published_source(source) == want


def test_publish_manifest_reduces_and_scrubs(tmp_path: Path) -> None:
    home = tmp_path / "home" / "alice"
    scrub = Scrubber([(home, "~")])
    manifest = {
        "language": "python",
        "executable": str(home / "venv" / "python.exe"),
        "env_dir": None,
        "managed": False,
        "cache_key": None,
        "packages": [
            {"name": "mine", "version": "1", "source": str(home / "src" / "mine"), "sha": None},
            {"name": "numpy", "version": "2", "source": "pypi", "sha": None},
        ],
        "threadpool_info": [{"filepath": str(home / "lib" / "libopenblas.dll"), "num_threads": 4}],
        "blas": {"lib directory": str(home / "lib")},
    }
    out = publish_manifest(manifest, scrub, drop=common.VOLATILE_KEYS)
    assert "executable" not in out and "managed" not in out
    assert out["packages"][0] == {
        "name": "mine", "version": "1", "source": "local", "basename": "mine", "sha": None,
    }  # fmt: skip
    assert out["packages"][1]["source"] == "pypi" and "basename" not in out["packages"][1]
    assert out["threadpool_info"] == [{"filepath": "libopenblas.dll", "num_threads": 4}]
    assert out["blas"] == {"lib directory": str(Path("~") / "lib")}
    assert manifest["packages"][0]["source"] == str(home / "src" / "mine")  # not modified
    assert str(home) not in json.dumps(out)


def test_public_submission_keeps_basenames(tmp_path: Path) -> None:
    sub = {
        "a": {"environment": str(tmp_path / "envs" / "py39")},
        "b": {"environment": "current"},
        "data": {"csv": str(tmp_path / "data" / "x.csv")},
    }
    out = public_submission(sub)
    assert out["a"]["environment"] == "py39" and out["b"]["environment"] == "current"
    assert out["data"]["csv"] == "x.csv"
    assert sub["data"]["csv"] == str(tmp_path / "data" / "x.csv")  # not modified
    url = {"a": {}, "b": {}, "data": {"csv": "https://u:p@example.org/d.csv?x=1"}}
    assert public_submission(url)["data"]["csv"] == "https://***@example.org/d.csv?x=1"


@pytest.mark.parametrize(
    ("url", "want"),
    [
        ("https://al:tok@example.org/x.whl", "https://***@example.org/x.whl"),
        ("https://al@example.org:8443/x?y=1", "https://***@example.org:8443/x?y=1"),
        # only the user information is touched, never the query or the fragment
        ("https://example.org/d.csv?email=a@b.org", "https://example.org/d.csv?email=a@b.org"),
        ("https://example.org?to=x@y", "https://example.org?to=x@y"),
        ("https://u:p@example.org/d?to=x@y#a@b", "https://***@example.org/d?to=x@y#a@b"),
        ("git+https://github.com/o/r@" + "b" * 40, "git+https://github.com/o/r@" + "b" * 40),
        ("pypi", "pypi"),
    ],
)
def test_redact_touches_only_the_user_information(url: str, want: str) -> None:
    from pyquivalent.publish import redact

    assert redact(url) == want


@pytest.mark.parametrize(
    ("ref", "language", "want"),
    [
        ("fixest", "r", "fixest"),
        ("fixest@0.14.2", "r", "fixest@0.14.2"),
        ("github::lrberge/fixest", "r", "github::lrberge/fixest"),
        ("local::C:\\Users\\al\\src\\rpkg", "r", "rpkg (local)"),
        ("local::/home/al/src/rpkg/", "r", "rpkg (local)"),
        ("/home/al/src/rpkg", "r", "rpkg (local)"),
        ("url::https://u:p@example.org/rpkg.tar.gz", "r", "url::https://***@example.org/rpkg.tar.gz"),
        ("pyfixest==0.70.1", "python", "pyfixest==0.70.1"),
        ("mypkg @ file:///C:/Users/al/src/mypkg", "python", "mypkg (local)"),
        ("my-pkg[extra] @ file:///home/al/src/mypkg", "python", "my-pkg[extra] (local)"),
        ("C:\\Users\\al\\src\\mypkg", "python", "mypkg (local)"),
        ("file:///home/al/wheels/mypkg-1.0-py3-none-any.whl", "python",
         "mypkg-1.0-py3-none-any.whl (local)"),
        ("pkg @ https://u:p@example.org/pkg.whl", "python", "pkg @ https://***@example.org/pkg.whl"),
    ],
)  # fmt: skip
def test_public_ref(ref: str, language: str, want: str) -> None:
    from pyquivalent.publish import public_ref

    assert public_ref(ref, language) == want


def test_public_submission_reduces_requested_local_refs() -> None:
    sub = {
        "a": {"language": "python", "environment": None,
              "packages": ["mypkg @ file:///C:/Users/al/src/mypkg", "numpy==2.2"]},
        "b": {"language": "r", "environment": None, "packages": ["local::/home/al/rpkg"]},
        "data": {"generator": "panel/v1"},
    }  # fmt: skip
    out = public_submission(sub)
    assert out["a"]["packages"] == ["mypkg (local)", "numpy==2.2"]
    assert out["b"]["packages"] == ["rpkg (local)"]
    assert "/home/al" in sub["b"]["packages"][0]  # not modified


def test_publish_manifest_reduces_requested_refs() -> None:
    scrub = Scrubber([])
    py = {"language": "python", "packages": [],
          "requested": ["numpy", "D:\\work\\pkg", "mine @ file:///opt/src/mine"]}  # fmt: skip
    assert publish_manifest(py, scrub)["requested"] == ["numpy", "pkg (local)", "mine (local)"]
    r = {"language": "r", "packages": [], "requested": ["fixest", "local::/opt/x/rpkg"]}
    assert publish_manifest(r, scrub)["requested"] == ["fixest", "rpkg (local)"]
    assert py["requested"][1] == "D:\\work\\pkg"  # not modified


def test_redact_never_returns_an_unparseable_url() -> None:
    from pyquivalent.publish import public_ref, redact

    bad = "http://user:secret@[::1/x"  # urlsplit raises: an unterminated IPv6 address
    assert redact(bad) == "<unparseable url>"
    assert "secret" not in public_ref(f"pkg @ {bad}", "python")
