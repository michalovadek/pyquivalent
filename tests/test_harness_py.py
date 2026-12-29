"""The standalone Python harness (harness.py) and its JSON-lines protocol."""

from __future__ import annotations

import ast
import json
import os
import platform
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from protocol import Proc, start

from pyquivalent.frame import (
    Column,
    Frame,
    fingerprint,
    read_frame,
    read_tables,
    value_fingerprint,
    write_frame,
)
from pyquivalent.generators import generate
from pyquivalent.harness import harness_path

HARNESS = harness_path("python")


@pytest.fixture
def work(tmp_path: Path) -> Path:
    d = tmp_path / "dir with space"
    d.mkdir()
    return d


@pytest.fixture
def procs():
    started: list[Proc] = []
    yield started
    for p in started:
        p.close()


def _launch(
    procs: list[Proc],
    work: Path,
    code: str,
    frame: Frame | None = None,
    *,
    lib: str = "pandas",
    stochastic: bool = False,
    seed: int = 1,
    env: dict | None = None,
) -> tuple[Proc, Path]:
    job_file, echo = _write_job(work, code, frame, lib=lib, stochastic=stochastic, seed=seed)
    p = start([sys.executable, str(HARNESS), "run", str(job_file)], env)
    procs.append(p)
    return p, echo


def _write_job(
    work: Path,
    code: str,
    frame: Frame | None = None,
    *,
    lib: str = "pandas",
    stochastic: bool = False,
    seed: int = 1,
) -> tuple[Path, Path]:
    if frame is None:
        frame = generate("cross_section/v1", {}, 100, 1).frame
    data_dir = work / "data"
    write_frame(frame, data_dir)
    code_file = work / "code.py"
    code_file.write_text(textwrap.dedent(code), encoding="utf-8")
    echo = work / "side" / "echo"
    job = {
        "code_file": str(code_file),
        "data_dir": str(data_dir),
        "echo_dir": str(echo),
        "frame": lib,
        "stochastic": stochastic,
        "seed": seed,
    }
    job_file = work / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    return job_file, echo


def _ready(p: Proc) -> dict:
    ev = p.read_event()
    assert ev["event"] == "ready", ev
    return ev


def _call(p: Proc, n: int = 1, save: Path | None = None) -> dict:
    p.send({"cmd": "call", "n": n, "save": str(save) if save else ""})
    return p.read_event()


def _strings(col: Column) -> list[str | None]:
    assert col.labels is not None
    mask = col.mask if col.mask is not None else np.zeros(len(col.values), bool)
    return [None if m else col.labels[c] for c, m in zip(col.values, mask, strict=True)]


def _exit(p: Proc) -> None:
    p.send({"cmd": "exit"})
    assert p.read_event() == {"event": "bye"}
    assert p.wait() == 0


# ---------------------------------------------------------------- packaging


def test_harness_is_standalone_and_py39() -> None:
    tree = ast.parse(HARNESS.read_text(encoding="utf-8"), feature_version=(3, 9))
    allowed = set(sys.stdlib_module_names) | {"numpy", "pandas", "polars", "threadpoolctl"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in allowed, name


# ---------------------------------------------------------------- run protocol


def test_ready_and_call_roundtrip(procs, work) -> None:
    gen = generate("cross_section/v1", {}, 100, 1)
    code = """
        from os.path import basename as extract  # imported, not defined: not an extractor
        import numpy as np

        def run(data):
            X = np.column_stack([np.ones(len(data)), data["x1"].to_numpy(), data["x2"].to_numpy()])
            coef, *_ = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)
            return {"coef": coef}
    """
    p, echo = _launch(procs, work, code, gen.frame)
    ready = _ready(p)
    assert set(ready) == {"event", "timer_resolution_ns", "data_load_ns", "code_load_ns"}
    assert isinstance(ready["timer_resolution_ns"], int) and ready["timer_resolution_ns"] > 0
    assert isinstance(ready["data_load_ns"], int) and ready["data_load_ns"] > 0
    assert isinstance(ready["code_load_ns"], int) and ready["code_load_ns"] > 0
    assert (echo / "manifest.json").is_file()

    save = work / "out"
    ev = _call(p, 3, save)
    assert ev["event"] == "result", ev
    assert isinstance(ev["wall_ns"], int) and ev["wall_ns"] > 0
    assert ev["same_as_first"] is True
    assert ev["variant_dir"] is None
    assert ev["modified_input"] is False
    assert ev["extract_ns"] is None  # no extractor, no extract time

    tables = read_tables(save)
    assert list(tables) == ["coef"]
    (col,) = tables["coef"].columns
    assert (col.name, col.type, col.mask) == ("value", "float64", None)
    f = gen.frame
    X = np.column_stack([np.ones(100), f.column("x1").values, f.column("x2").values])
    expected = np.linalg.lstsq(X, f.column("y").values, rcond=None)[0]
    np.testing.assert_allclose(col.values, expected, rtol=0, atol=1e-12)

    ev = _call(p, 2)
    assert ev["event"] == "result"
    assert ev["same_as_first"] is True
    assert ev["modified_input"] is None
    _exit(p)


def _rich_frame(ordered: bool) -> Frame:
    m = np.array([False, True, False, False, True, False])
    return Frame(
        "data",
        (
            Column("x", "float64", np.array([1.5, 0.0, -2.25, 1e300, 0.0, 5e-324]), m),
            Column("k", "int32", np.array([1, 7, -3, 2**31 - 1, 9, -(2**31)], np.int32), m),
            Column("n", "int32", np.arange(6, dtype=np.int32)),
            Column("flag", "bool", np.array([1, 0, 1, 1, 0, 0], np.uint8)),
            Column("flag_na", "bool", np.array([1, 1, 0, 1, 1, 0], np.uint8), m),
            Column(
                "grp",
                "category",
                np.array([0, 1, 1, 0, 0, 2], np.int32),
                m,
                labels=("b", "a", "café", "unused"),
            ),
            Column(
                "lvl",
                "category",
                np.array([2, 1, 0, 0, 1, 2], np.int32),
                labels=("lo", "mid", "hi"),
                ordered=ordered,
            ),
            Column(
                "naïve", "string", np.array([0, 1, 1, 2, 0, 1], np.int32), m, labels=("x", "y", "z")
            ),
            Column("d", "date", np.array([0, 5, -1, 19000, 3, 50000], np.int32), m),
            Column("t", "datetime", np.array([0.0, 9.0, 1.7e9 + 0.5, -86400.0, 2.0, 1.25]), m),
        ),
    )


@pytest.mark.parametrize(("lib", "ordered"), [("pandas", True), ("polars", False)])
def test_input_echo_matches_source(procs, work, lib, ordered) -> None:
    src = _rich_frame(ordered)
    p, echo = _launch(procs, work, "def run(data):\n    return data\n", src, lib=lib)
    _ready(p)
    got = read_frame(echo)
    assert [c.name for c in got.columns] == [c.name for c in src.columns]
    assert value_fingerprint(got) == value_fingerprint(src)
    types = {c.name: c.type for c in got.columns}
    if lib == "pandas":
        # documented: a pandas integer column with missing values arrives as float64
        assert types["k"] == "float64"
        assert {n: t for n, t in types.items() if n != "k"} == {
            c.name: c.type for c in src.columns if c.name != "k"
        }
    else:
        assert fingerprint(got) == fingerprint(src)
    assert got.column("grp").labels == ("b", "a", "café", "unused")
    assert got.column("lvl").ordered is ordered
    # the function's own return of the frame converts identically
    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    assert ev["modified_input"] is False
    result = read_tables(save)["result"]
    assert value_fingerprint(result) == value_fingerprint(src)
    if lib == "polars":
        assert fingerprint(result) == fingerprint(src)
    _exit(p)


def test_protocol_is_ascii_survives_user_printing_and_ends_at_eof(work) -> None:
    """User output never reaches the protocol channel, even from C or as a fake protocol
    line; every protocol line is ASCII (a non-ASCII message travels escaped); EOF on stdin
    exits 0 without a bye."""
    code = """
        import os
        import sys

        for i in range(10000):  # more than a pipe buffer
            print("import noise", i)
        print('@@PYQ@@ {"event": "bye"}')
        sys.stderr.write("import stderr\\n")
        os.write(1, b"raw fd 1 at import\\n")
        calls = []

        def run(data):
            calls.append(1)
            if len(calls) > 1:
                raise ValueError("naïve 東京")
            for i in range(10000):
                print("call noise", i)
            print('@@PYQ@@ {"event": "fake"}', flush=True)
            sys.stderr.write("call stderr\\n")
            os.write(1, b"raw fd 1 in call\\n")
            return 1.0
    """
    job_file, _ = _write_job(work, code)
    proc = subprocess.run(
        [sys.executable, str(HARNESS), "run", str(job_file)],
        input=b'{"cmd": "call", "n": 1, "save": ""}\n{"cmd": "call", "n": 1, "save": ""}\n',
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.isascii()
    lines = proc.stdout.decode("ascii").split("\n")
    assert lines[-1] == "" and all(line.startswith("@@PYQ@@ ") for line in lines[:-1])
    events = [json.loads(line[len("@@PYQ@@ ") :]) for line in lines[:-1]]
    assert [e["event"] for e in events] == ["ready", "result", "error"]  # no bye at EOF
    assert "naïve 東京" in events[2]["message"]
    err = proc.stderr.decode("utf-8", "replace")
    for text in (
        "import noise 9999",
        "call noise 9999",
        '@@PYQ@@ {"event": "bye"}',
        '@@PYQ@@ {"event": "fake"}',
        "import stderr",
        "call stderr",
        "raw fd 1 at import",
        "raw fd 1 in call",
    ):
        assert text in err, text


def test_unsupported_returns(procs, work) -> None:
    code = """
        import pandas as pd

        class Foo:
            pass

        CASES = [
            lambda: None,
            lambda: {},
            lambda: object(),
            lambda: Foo(),
            lambda: {"a": 1.0, "b": Foo()},
            lambda: 1 / 0,
            lambda: pd.DataFrame({"a": pd.Series([], dtype="float64")}),
        ]
        state = {"i": 0}

        def run(data):
            i = state["i"]
            state["i"] += 1
            return CASES[i]()
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    messages = []
    for _ in range(5):
        ev = _call(p)
        assert ev["event"] == "error", ev
        assert (ev["phase"], ev["kind"]) == ("call", "unsupported")
        messages.append(ev["message"])
    hint = (
        "return a table (a DataFrame, Series or array, or a dict of these), "
        "or define extract(result) to make one"
    )
    assert messages[2] == f"returned an object of type 'object'; {hint}"
    assert messages[3] == f"returned an object of type 'Foo'; {hint}"
    assert "'b'" in messages[4] and "'Foo'" in messages[4]

    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "call", "exception")
    assert "ZeroDivisionError" in ev["message"]
    assert "ZeroDivisionError" in ev["traceback"]

    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    assert ev["same_as_first"] is True
    t = read_tables(save)["result"]
    assert t.nrows == 0
    assert [(c.name, c.type) for c in t.columns] == [("a", "float64")]
    _exit(p)


def test_index_becomes_key_column(procs, work) -> None:
    code = """
        import pandas as pd

        def run(data):
            coef = pd.DataFrame(
                {"Estimate": [0.5, 1.0], "SE": [0.1, 0.2]},
                index=pd.Index(["(Intercept)", "x1"], name="Coefficient"),
            )
            ser = pd.Series([3.0, 4.0], index=["u", "v"])
            multi = pd.DataFrame(
                {"v": [1, 2]},
                index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=[None, "g"]),
            )
            plain = pd.DataFrame({"v": [1.0, 2.0]})
            return {"coef": coef, "ser": ser, "multi": multi, "plain": plain}
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    tables = read_tables(save)
    coef = tables["coef"]
    assert [c.name for c in coef.columns] == ["Coefficient", "Estimate", "SE"]
    assert coef.columns[0].type == "string"
    assert _strings(coef.columns[0]) == ["(Intercept)", "x1"]
    ser = tables["ser"]
    assert [(c.name, c.type) for c in ser.columns] == [("index", "string"), ("value", "float64")]
    multi = tables["multi"]
    assert [(c.name, c.type) for c in multi.columns] == [
        ("index_0", "string"),
        ("g", "int32"),
        ("v", "int32"),
    ]
    assert multi.column("g").values.tolist() == [1, 2]
    assert [c.name for c in tables["plain"].columns] == ["v"]
    _exit(p)


def test_unnamed_integer_index_dropped(procs, work) -> None:
    code = """
        import pandas as pd

        def run(data):
            df = pd.DataFrame({"x": [5, 1, 6, 2, 7], "y": [0.5, 1.5, 2.5, 3.5, 4.5]})
            return {
                "rows_024": df.iloc[[0, 2, 4]],
                "rows_0124": df.iloc[[0, 1, 2, 4]],
                "all_rows": df[df.x > 0],
                "some_rows": df[df.x > 4],
                "relabelled": df.set_axis([10, 20, 30, 40, 50]),
                "series": df.x[df.x > 4],
            }
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    tables = read_tables(save)
    for name in ("rows_024", "rows_0124", "all_rows", "some_rows", "relabelled"):
        assert [c.name for c in tables[name].columns] == ["x", "y"], name
    assert [c.name for c in tables["series"].columns] == ["value"]
    _exit(p)


def test_named_integer_index_kept(procs, work) -> None:
    code = """
        import pandas as pd

        def run(data):
            named = pd.DataFrame({"id": [3, 1, 2], "v": [0.1, 0.2, 0.3]}).set_index("id")
            return {
                "named": named,
                "series": named["v"],
                "named_range": pd.DataFrame({"v": [1.0, 2.0]}).rename_axis("pos"),
            }
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    tables = read_tables(save)
    named = tables["named"]
    assert [(c.name, c.type) for c in named.columns] == [("id", "int32"), ("v", "float64")]
    assert named.column("id").values.tolist() == [3, 1, 2]
    assert [c.name for c in tables["series"].columns] == ["id", "value"]
    assert [c.name for c in tables["named_range"].columns] == ["pos", "v"]
    assert tables["named_range"].column("pos").values.tolist() == [0, 1]
    _exit(p)


def test_duplicate_names_unsupported(procs, work) -> None:
    code = """
        import pandas as pd

        CASES = [
            lambda: pd.DataFrame([[1.0, 2.0]], columns=["a", "a"]),
            lambda: pd.DataFrame({"k": [1.0]}, index=pd.Index(["r"], name="k")),
            lambda: {1: 1.0, "1": 2.0},
        ]
        state = {"i": 0}

        def run(data):
            state["i"] += 1
            return CASES[state["i"] - 1]()
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    for needle in ("'a'", "'k'", "'1'"):
        ev = _call(p)
        assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "call", "unsupported"), ev
        assert needle in ev["message"] and "unique" in ev["message"]
    _exit(p)


def test_matrix_long_format(procs, work) -> None:
    code = """
        import numpy as np

        def run(data):
            return np.array([[1, 2, 3], [4, 5, 6]])
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    t = read_tables(save)["result"]
    assert [(c.name, c.type) for c in t.columns] == [
        ("row", "int32"),
        ("col", "int32"),
        ("value", "float64"),
    ]
    # row-major, 1-based positions (the R harness uses the same convention)
    assert t.column("row").values.tolist() == [1, 1, 1, 2, 2, 2]
    assert t.column("col").values.tolist() == [1, 2, 3, 1, 2, 3]
    assert t.column("value").values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    _exit(p)


def test_scalars_and_polars_returns(procs, work) -> None:
    code = """
        import numpy as np
        import polars as pl

        def run(data):
            return {
                "f": 2.5,
                "i": np.int64(7),
                "b": True,
                "s": "hé",
                "pls": pl.Series("whatever", [1, None, 3]),
                "pldf": data.select(["y", "x1"]).head(3),
            }
    """
    p, _ = _launch(procs, work, code, lib="polars")
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    t = read_tables(save)
    assert [(c.name, c.type, c.values.tolist()) for c in t["f"].columns] == [
        ("value", "float64", [2.5])
    ]
    assert [(c.name, c.type, c.values.tolist()) for c in t["i"].columns] == [
        ("value", "int32", [7])
    ]
    assert [(c.name, c.type, c.values.tolist()) for c in t["b"].columns] == [("value", "bool", [1])]
    assert _strings(t["s"].column("value")) == ["hé"]
    pls = t["pls"].column("value")
    assert pls.type == "int32" and pls.mask is not None and pls.mask.tolist() == [0, 1, 0]
    assert [c.name for c in t["pldf"].columns] == ["y", "x1"] and t["pldf"].nrows == 3
    _exit(p)


def test_modified_input_detected(procs, work) -> None:
    code = """
        def run(data):
            total = float(data["x1"].sum())
            data["x1"] = 0
            return {"total": total}
    """
    p, _ = _launch(procs, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    assert ev["modified_input"] is True
    ev = _call(p, 2)
    assert ev["modified_input"] is None
    assert ev["same_as_first"] is True  # each call got a fresh, unmodified copy
    _exit(p)


def test_stochastic_seeded(procs, work) -> None:
    code = """
        import random

        import numpy as np

        def run(data):
            return {"np": np.random.normal(size=3), "py": random.random()}
    """
    p, echo = _launch(procs, work, code, stochastic=True, seed=42)
    _ready(p)
    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    tables = read_tables(save)
    expected = np.random.RandomState(42).normal(size=3)
    assert tables["np"].column("value").values.tolist() == expected.tolist()
    assert tables["py"].column("value").values.tolist() == [random.Random(42).random()]
    for n in (1, 3):
        ev = _call(p, n)
        assert ev["same_as_first"] is True
        assert ev["variant_dir"] is None
    _exit(p)


def test_variants_written_when_results_differ(procs, work) -> None:
    code = """
        import numpy as np

        def run(data):
            return np.random.normal(size=3)
    """
    p, echo = _launch(procs, work, code, stochastic=False)
    _ready(p)
    first = _call(p)
    assert first["same_as_first"] is True and first["variant_dir"] is None
    blocker = echo.parent / "variant_1"
    blocker.write_text("a file where the variant directory should go", encoding="utf-8")
    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "call", "harness"), ev
    blocker.unlink()
    for i in (1, 2, 3):  # the failed write did not use up variant_1
        ev = _call(p)
        assert ev["same_as_first"] is False
        assert Path(ev["variant_dir"]) == echo.parent / f"variant_{i}"
        assert list(read_tables(Path(ev["variant_dir"]))) == ["result"]
    ev = _call(p)
    assert ev["same_as_first"] is False
    assert ev["variant_dir"] is None  # at most 3 variants are kept
    assert not (echo.parent / "variant_4").exists()
    _exit(p)


@pytest.mark.parametrize(
    ("code", "needle"),
    [
        ("x = 1\n", "run"),
        ("raise RuntimeError('boom at import')\n", "boom at import"),
    ],
    ids=["no_run", "raises"],
)
def test_load_error_reported(procs, work, code, needle) -> None:
    p, _ = _launch(procs, work, code)
    ev = p.read_event()
    assert ev["event"] == "error", ev
    assert ev["phase"] == "load"
    assert needle in ev["message"]
    assert isinstance(ev["traceback"], str)
    assert p.wait() == 3


def test_missing_numpy_is_a_load_error(procs, work) -> None:
    shim = work / "shim"
    (shim / "numpy").mkdir(parents=True)
    (shim / "numpy" / "__init__.py").write_text(
        'raise ImportError("simulated broken numpy")\n', encoding="utf-8"
    )
    path = os.pathsep.join(p for p in (str(shim), os.environ.get("PYTHONPATH", "")) if p)
    env = {**os.environ, "PYTHONPATH": path}
    p, _ = _launch(procs, work, "def run(data):\n    return 1.0\n", env=env)
    ev = p.read_event()
    assert (ev["event"], ev["phase"]) == ("error", "load"), ev
    assert "simulated broken numpy" in ev["message"]
    assert p.wait() == 3


def test_bad_command_keeps_serving(procs, work) -> None:
    p, _ = _launch(procs, work, "def run(data):\n    return 1.0\n")
    _ready(p)
    assert p.popen.stdin is not None
    p.popen.stdin.write("this is not json\n")
    p.popen.stdin.flush()
    ev = p.read_event()
    assert (ev["event"], ev["phase"]) == ("error", "protocol")
    p.send({"cmd": "dance"})
    assert p.read_event()["phase"] == "protocol"
    assert _call(p)["event"] == "result"
    _exit(p)


# ---------------------------------------------------------------- describe


def test_describe(work) -> None:
    out = work / "describe.json"
    proc = subprocess.run(
        [sys.executable, str(HARNESS), "describe", str(out)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(out.read_text(encoding="utf-8"))
    assert set(info) == {
        "lang_version",
        "implementation",
        "platform",
        "numpy_version",
        "blas",
        "threadpool_info",
        "locale",
    }
    assert info["lang_version"] == platform.python_version()
    assert info["implementation"] == platform.python_implementation()
    assert info["numpy_version"] == np.__version__
    assert info["blas"] is None or isinstance(info["blas"], dict)
    assert info["threadpool_info"] is None or isinstance(info["threadpool_info"], list)
    assert isinstance(info["locale"], str)


# ---------------------------------------------------------------- extract

# run() returns a model-like object; extract() turns it into tables, after the timing.
EXTRACT = """
import time
import pandas as pd

class Fit:
    def __init__(self, coef):
        self.coef = coef

def run(data):
    return Fit(pd.Series([1.5, -0.5], index=pd.Index(["x1", "x2"], name="term")))

def extract(fit):
    time.sleep(%s)
    return {"estimate": fit.coef}
"""


def test_extract_makes_the_tables_timed_apart(procs, work):
    p, _ = _launch(procs, work, EXTRACT % "0.2")
    _ready(p)
    save = work / "out"
    ev = _call(p, n=3, save=save)
    assert ev["event"] == "result", ev
    tables = read_tables(save)
    assert list(tables) == ["estimate"]
    assert [c.name for c in tables["estimate"].columns] == ["term", "value"]
    assert ev["wall_ns"] < 0.15e9  # the sleep in extract is not part of the call's time
    assert 0.2e9 <= ev["extract_ns"] < 0.4e9  # once per call event, on the last result


def test_extract_errors_unsupported_returns_and_warnings(procs, work):
    code = (
        "import warnings\nstate = {'n': 0}\n\ndef run(data):\n    return 1\n\n"
        "def extract(x):\n    state['n'] += 1\n"
        "    if state['n'] == 1:\n        raise ValueError('bad fit')\n"
        "    if state['n'] == 2:\n        return object()\n"
        "    warnings.warn('tidy')\n    return {'v': 1.0}\n"
    )
    p, _ = _launch(procs, work, code)
    _ready(p)
    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "extract", "exception"), ev
    assert "bad fit" in ev["message"] and "bad fit" in ev["traceback"]
    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "extract", "unsupported"), ev
    assert ev["message"].startswith("extract(result) returned an object of type 'object'")
    assert "define extract" not in ev["message"]  # it is defined: the hint must not say so
    ev = _call(p)
    assert ev["event"] == "result" and ev["warnings"] == ["UserWarning: tidy"], ev


def test_extract_output_is_compared_and_runs_after_the_input_check(procs, work):
    # extract changing the data through the result is not the function modifying its
    # input; what extract returns is what self-agreement compares
    code = (
        "import pandas as pd\nstate = {'n': 0}\n\ndef run(data):\n    return data\n\n"
        "def extract(d):\n    d['x1'] = 0.0\n    state['n'] += 1\n"
        "    return pd.DataFrame({'v': [float(state['n'])]})\n"
    )
    p, _ = _launch(procs, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result" and ev["modified_input"] is False, ev
    assert ev["same_as_first"] is True
    ev = _call(p)
    assert ev["same_as_first"] is False and ev["variant_dir"], ev


# ---------------------------------------------------------------- warnings

WARNS = """
import warnings

warnings.warn("at load")  # raised while loading: in the log only, not in an event

class Name:
    def __str__(self):  # called when the harness makes the tables: in the log only
        warnings.warn("converting")
        return "x1"

def run(data):
    warnings.warn("careful:   x")
    warnings.warn("careful: x")  # the same text once whitespace is collapsed: listed once
    warnings.warn("overflow", RuntimeWarning)
    with warnings.catch_warnings():  # what the side's own filters hide is not reported
        warnings.simplefilter("ignore")
        warnings.warn("hidden")
    return {Name(): data["x1"]}
"""


def test_call_warnings_are_reported_once_each(procs, work):
    p, _ = _launch(procs, work, WARNS)
    _ready(p)
    ev = _call(p, n=2)
    assert ev["event"] == "result", ev
    assert ev["warnings"] == ["UserWarning: careful: x", "RuntimeWarning: overflow"]
    assert ev["warnings_capped"] is False
    # an event carries only warnings no earlier event reported
    ev = _call(p)
    assert ev["event"] == "result" and ev["warnings"] == [], ev
    _exit(p)
    assert "UserWarning: converting" in p.stderr


def test_warnings_are_capped_and_cut(procs, work):
    code = (
        "import warnings\n\ndef run(data):\n"
        "    warnings.warn('long ' + 'a' * 600)\n"
        "    for i in range(30):\n"
        "        warnings.warn('w%d' % i)\n"
        "    return data[['x1']]\n"
    )
    p, _ = _launch(procs, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    assert len(ev["warnings"]) == 20 and ev["warnings_capped"] is True
    first = ev["warnings"][0]
    assert len(first) == 500 and first.startswith("UserWarning: long a") and first.endswith("...")
