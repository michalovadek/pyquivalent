import json
from pathlib import Path

import pytest

from pyquivalent.submission import Submission, SubmissionError, load_submission, parse_submission

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def raw(**over):
    base = {
        "title": "t",
        "description": "d",
        "a": {"language": "r", "code": "library(fixest)\nfunction(data) 1", "packages": ["fixest"]},
        "b": {"language": "python", "code": "def run(data):\n    return 1", "packages": []},
        "data": {"generator": "panel/v1", "sizes": [1000]},
        "compare": {},
    }
    base.update(over)
    return base


@pytest.mark.parametrize("p", sorted(EXAMPLES.rglob("*.toml")), ids=lambda p: p.name)
def test_load_examples(p):
    s = load_submission(p)
    assert isinstance(s, Submission)


def test_example_details():
    s = load_submission(EXAMPLES / "fixest_vs_pyfixest.toml")
    assert s.data.sizes == (10000, 100000) and s.b.frame == "pandas"
    # estimation in the timed function, the table from the package's own accessors in
    # extract(): no wrapper package on either side
    assert s.a.packages == ("fixest",) and s.a.inferred == () and "extract <-" in s.a.code
    assert s.b.packages == ("pyfixest",) and "def extract(" in s.b.code
    m = load_submission(EXAMPLES / "marginaleffects_logit.toml")
    assert m.compare.keys == ("term",) and m.data.params["outcome"]["model"] == "logit"
    t = load_submission(EXAMPLES / "fixest_threads.toml")
    assert (t.a.threads, t.b.threads) == (1, 4)


def test_all_problems_reported():
    r = raw(
        a={"language": "fortran", "code": "x"},
        b={"language": "python"},
        data={"generator": "panel/v1", "sizes": [123]},
    )
    with pytest.raises(SubmissionError) as e:
        parse_submission(r)
    assert len(e.value.problems) == 3


def test_content_hash_ignores_title():
    a = parse_submission(raw())
    b = parse_submission(raw(title="other", description="else"))
    assert a.content_hash() == b.content_hash()
    assert a.content_hash().startswith("sha256:")
    c = parse_submission(raw(data={"generator": "panel/v1", "sizes": [10000]}))
    assert c.content_hash() != a.content_hash()


def test_is_pinned():
    pinned = parse_submission(
        raw(
            a={"language": "r", "code": "library(fixest)", "packages": ["fixest@0.14.2"]},
            b={"language": "python", "code": "import pyfixest", "packages": ["pyfixest==0.33.0"]},
        )
    )
    assert pinned.is_pinned("a") and pinned.is_pinned("b")
    loose = parse_submission(
        raw(a={"language": "r", "code": "library(fixest)", "packages": ["fixest"]})
    )
    assert not loose.is_pinned("a")
    unlisted = parse_submission(
        raw(
            a={"language": "r", "code": "library(fixest)", "packages": ["fixest@0.14.2"]},
            b={"language": "python", "code": "import pyfixest", "packages": []},
        )
    )
    assert not unlisted.is_pinned("b")


def test_a_side_with_no_package_is_not_pinned() -> None:
    # nothing dates its environment: it takes R's or numpy's latest release
    bare = parse_submission(
        raw(
            a={"language": "r", "code": "function(data) coef(lm(y ~ x1, data))"},
            b={"language": "python", "code": "def run(data):\n    return data.mean()\n"},
        )
    )
    assert not bare.is_pinned("a") and not bare.is_pinned("b")


def test_frame_rejected_for_r():
    with pytest.raises(SubmissionError) as e:
        parse_submission(raw(a={"language": "r", "code": "x", "frame": "polars"}))
    assert any("frame" in p for p in e.value.problems)


def test_inferred_excludes_requested():
    s = parse_submission(raw())
    assert s.a.inferred == ()
    s2 = parse_submission(
        raw(
            b={
                "language": "python",
                "code": "import numpy\nimport pyfixest",
                "packages": ["pyfixest==1"],
            }
        )
    )
    assert s2.b.inferred == ("numpy",)
    named = "rlang=url::https://example.org/archive.tar.gz"  # pak's name=ref form
    s3 = parse_submission(raw(a={"language": "r", "code": "rlang::abort", "packages": [named]}))
    assert s3.a.inferred == ()


def test_data_source_exactly_one():
    for d in ({}, {"generator": "panel/v1", "csv": "x.csv"}):
        with pytest.raises(SubmissionError):
            parse_submission(raw(data=d))


def test_bad_generator_params_reported():
    with pytest.raises(SubmissionError) as e:
        parse_submission(raw(data={"generator": "panel/v1", "params": {"bogus": 1}}))
    assert any("bogus" in p for p in e.value.problems)


def test_json_roundtrip_keeps_the_hash(tmp_path):
    s = parse_submission(raw())
    assert s.a.subject is None and "subject" not in s.a.to_json()  # no subject, no key
    f = tmp_path / "s.json"
    f.write_text(json.dumps(s.to_json()), encoding="utf-8")
    assert load_submission(f).content_hash() == s.content_hash()


def test_data_seed_is_not_negative():
    with pytest.raises(SubmissionError) as e:
        parse_submission(raw(data={"generator": "panel/v1", "seed": -1}))
    assert any("[data].seed" in p for p in e.value.problems)


def test_defaults_and_misc_problems():
    s = parse_submission(raw())
    assert s.os == ("linux",) and s.b.frame == "pandas" and s.data.seed == 1
    with pytest.raises(SubmissionError) as e:
        parse_submission(raw(compare={"preset": "x"}, os="linux", a="nope"))
    assert len(e.value.problems) >= 3


def test_relative_paths_resolve_against_the_submission_file(tmp_path, monkeypatch):
    home = tmp_path / "project"
    (home / "data").mkdir(parents=True)
    (home / "data" / "x.csv").write_text("a\n1\n", encoding="utf-8")
    sub_file = home / "sub.toml"
    sub_file.write_text(
        'title = "t"\n[a]\nlanguage = "python"\ncode = "def run(data):\\n    return data"\n'
        'environment = "envs/py39"\n'
        '[b]\nlanguage = "python"\ncode = "def run(data):\\n    return data"\n'
        'environment = "current"\n'
        '[data]\ncsv = "data/x.csv"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)  # the working directory is elsewhere
    sub = load_submission(Path("project") / "sub.toml")
    assert Path(sub.data.source) == (home / "data" / "x.csv").resolve()
    assert Path(sub.a.environment) == (home / "envs" / "py39").resolve()
    assert sub.b.environment == "current"
    # the published form keeps only basenames, and the content hash is computed on it
    pub = sub.public_json()
    assert pub["data"]["csv"] == "x.csv" and pub["a"]["environment"] == "py39"
    assert str(tmp_path) not in json.dumps(pub)
    monkeypatch.chdir(home)
    again = load_submission(Path("sub.toml"))
    assert again.content_hash() == sub.content_hash()


@pytest.mark.parametrize("version", ["4.4", "4.4.1", "3.6.3"])
def test_r_version_is_a_version_number(version):
    side = {"language": "r", "code": "function(data) 1", "r": version}
    assert parse_submission(raw(a=side)).a.r == version


@pytest.mark.parametrize("version", ["4", "release", "--version", "4.4 ", "4.4.1.2", "C:/R"])
def test_r_version_rejects_anything_else(version):
    # the version is handed to rig as an argument: only a plain version number is accepted
    side = {"language": "r", "code": "function(data) 1", "r": version}
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(a=side))
    assert any("[a].r" in p and "4.4.1" in p for p in ei.value.problems)


@pytest.mark.parametrize("version", ["3", "--python-downloads-json-url=x", "3.12 "])
def test_python_version_rejects_anything_else(version):
    # uv python install gets the version as an argument: only a plain version number
    side = {"language": "python", "code": "def run(data): return 1", "python": version}
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(a=side))
    assert any("[a].python" in p and "3.12" in p for p in ei.value.problems)


@pytest.mark.parametrize(("key", "version"), [("r", "4.4"), ("python", "3.12")])
def test_a_version_needs_a_managed_side(key, version):
    # an existing interpreter runs as is: it can't be given another version
    side = {"language": key, "code": "x", key: version, "environment": "current"}
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(a=side))
    assert any(f"[a].{key}" in p and "environment" in p for p in ei.value.problems)


@pytest.mark.parametrize(
    ("language", "key", "version"), [("python", "r", "4.4"), ("r", "python", "3.12")]
)
def test_a_version_applies_to_its_own_language_only(language, key, version):
    side = {"language": language, "code": "x", key: version}
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(b=side))
    assert any(f"[b].{key} applies to" in p for p in ei.value.problems)


@pytest.mark.parametrize("seed", [-1, 2**31])
def test_side_seed_range_is_checked_at_parse(seed):
    side = {"language": "python", "code": "def run(data):\n    return 1", "seed": seed}
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(b=side))
    assert any("[b].seed" in p and "2147483647" in p for p in ei.value.problems)
    ok = {**side, "seed": 2**31 - 1}
    assert parse_submission(raw(b=ok)).b.seed == 2**31 - 1


def test_subject_names_the_package_under_test():
    a = {"language": "r", "code": "library(fixest)\nfunction(data) 1",
         "packages": ["broom", "fixest@0.14.2"], "subject": "fixest"}  # fmt: skip
    s = parse_submission(raw(a=a))
    assert s.a.subject == "fixest" and s.a.to_json()["subject"] == "fixest"
    inferred = {"language": "r", "code": "library(broom)\nlibrary(fixest)\nfunction(data) 1",
                "subject": "fixest"}  # fmt: skip
    assert parse_submission(raw(a=inferred)).a.subject == "fixest"


def test_python_subject_is_stored_as_the_package_is_named():
    # the registry files results by subject: "PYFIXEST" must not start a pair of its own
    b = {"language": "python", "code": "def run(data):\n    return 1",
         "packages": ["pandas", "PyFixest==0.30.0"], "subject": "PYFIXEST"}  # fmt: skip
    assert parse_submission(raw(b=b)).b.subject == "pyfixest"


def test_a_subject_that_is_the_default_is_dropped():
    # the first package is the subject anyway: naming it must not make a new submission
    plain = {"language": "r", "code": "function(data) 1", "packages": ["fixest", "broom"]}
    named = {**plain, "subject": "fixest"}
    a, b = parse_submission(raw(a=plain)), parse_submission(raw(a=named))
    assert b.a.subject is None and a.content_hash() == b.content_hash()


@pytest.mark.parametrize("subject", ["fixest2", "", 3])
def test_subject_must_be_one_of_the_sides_packages(subject):
    a = {"language": "r", "code": "function(data) 1", "packages": ["broom", "fixest"],
         "subject": subject}  # fmt: skip
    with pytest.raises(SubmissionError) as ei:
        parse_submission(raw(a=a))
    assert any("[a].subject" in p and "broom, fixest" in p for p in ei.value.problems)
