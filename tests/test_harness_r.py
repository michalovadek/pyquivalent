"""The standalone R harness (harness.R) and its JSON-lines protocol (mirrors test_harness_py)."""

from __future__ import annotations

import json
import re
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
    r_literal,
    read_frame,
    read_tables,
    value_fingerprint,
    write_frame,
)
from pyquivalent.generators import generate
from pyquivalent.harness import harness_path

pytestmark = pytest.mark.r

HARNESS = harness_path("r")
PY_HARNESS = harness_path("python")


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


def _write_job(
    work: Path,
    code: str,
    frame: Frame | None = None,
    *,
    stochastic: bool = False,
    seed: int = 1,
    code_encoding: str = "utf-8",
) -> tuple[Path, Path]:
    if frame is None:
        frame = generate("cross_section/v1", {}, 100, 1).frame
    data_dir = work / "data"
    write_frame(frame, data_dir)
    code_file = work / "code.R"
    code_file.write_text(textwrap.dedent(code), encoding=code_encoding)
    echo = work / "side" / "echo"
    job = {
        "code_file": str(code_file),
        "data_dir": str(data_dir),
        "echo_dir": str(echo),
        "stochastic": stochastic,
        "seed": seed,
    }
    job_file = work / "job.R"
    job_file.write_text(r_literal(job), encoding="ascii")
    return job_file, echo


def _launch(
    procs: list[Proc],
    rscript: Path,
    work: Path,
    code: str,
    frame: Frame | None = None,
    *,
    stochastic: bool = False,
    seed: int = 1,
    code_encoding: str = "utf-8",
) -> tuple[Proc, Path]:
    job_file, echo = _write_job(
        work, code, frame, stochastic=stochastic, seed=seed, code_encoding=code_encoding
    )
    p = start([str(rscript), str(HARNESS), "run", str(job_file)])
    procs.append(p)
    return p, echo


def _launch_py(
    procs: list[Proc], work: Path, code: str, frame: Frame, lib: str
) -> tuple[Proc, Path]:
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
        "stochastic": False,
        "seed": 1,
    }
    job_file = work / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    p = start([sys.executable, str(PY_HARNESS), "run", str(job_file)])
    procs.append(p)
    return p, echo


def _ready(p: Proc) -> dict:
    ev = p.read_event()
    assert ev["event"] == "ready", ev
    return ev


def _call(p: Proc, n: int = 1, save: Path | None = None) -> dict:
    p.send({"cmd": "call", "n": n, "save": str(save) if save else ""})
    return p.read_event()


def _exit(p: Proc) -> None:
    p.send({"cmd": "exit"})
    assert p.read_event() == {"event": "bye"}
    assert p.wait() == 0


def _strings(col: Column) -> list[str | None]:
    assert col.labels is not None
    mask = col.mask if col.mask is not None else np.zeros(len(col.values), bool)
    return [None if m else col.labels[c] for c, m in zip(col.values, mask, strict=True)]


def _cols(frame: Frame) -> list[tuple[str, str]]:
    return [(c.name, c.type) for c in frame.columns]


def _r_eval(rscript: Path, expr: str) -> str:
    proc = subprocess.run(
        [str(rscript), "-e", expr],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _rich_frame(ordered: bool) -> Frame:
    """Every column type, with masks. No int32 value is -2**31 (R's NA_integer_)."""
    m = np.array([False, True, False, False, True, False])
    return Frame(
        "data",
        (
            Column("x", "float64", np.array([1.5, 0.0, -2.25, 1e300, 0.0, 5e-324]), m),
            Column("k", "int32", np.array([1, 7, -3, 2**31 - 1, 9, -(2**31 - 1)], np.int32), m),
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


# ---------------------------------------------------------------- the script itself


def _r_code_only(src: str) -> str:
    """R source with string literals emptied and comments removed (line by line)."""
    out = []
    for line in src.splitlines():
        line = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '""', line)
        out.append(line.split("#", 1)[0])
    return "\n".join(out)


def test_r_harness_is_base_r_and_r36() -> None:
    raw = HARNESS.read_bytes()
    assert raw.isascii(), "harness.R must be pure ASCII (non-ASCII only via escapes)"
    src = raw.decode("ascii")
    assert not re.search(r"\b[rR][\"'][-]*[(\[{]", src), "raw strings need R 4.0"
    code = _r_code_only(src)
    assert "|>" not in code, "native pipe needs R 4.1"
    assert not re.search(r"\\\s*\(", code), "lambda shorthand needs R 4.1"
    for fn in ("library", "require", "requireNamespace", "loadNamespace", "deparse1"):
        assert not re.search(rf"\b{fn}\s*\(", code), fn
    for pkg in set(re.findall(r"\b([A-Za-z][A-Za-z0-9.]*):::?", code)):
        assert pkg in {"base", "utils", "tools"}, pkg


# ---------------------------------------------------------------- run protocol


def test_r_ready_and_call_roundtrip(procs, rscript, work) -> None:
    gen = generate("cross_section/v1", {}, 100, 1)
    # an `extract` that is not a function is no extractor (as in Python: only a function)
    code = "extract <- 3\nfunction(data) coef(lm(y ~ x1 + x2, data))\n"
    p, echo = _launch(procs, rscript, work, code, gen.frame)
    ready = _ready(p)
    assert set(ready) == {
        "event",
        "lang",
        "lang_version",
        "timer_resolution_ns",
        "data_load_ns",
        "code_load_ns",
    }
    assert ready["lang"] == "r"
    assert re.fullmatch(r"\d+\.\d+\.\d+", ready["lang_version"])
    res = ready["timer_resolution_ns"]
    assert set(res) == {"wall", "cpu"}
    assert isinstance(res["wall"], int) and res["wall"] > 0
    assert isinstance(res["cpu"], int) and res["cpu"] > 0
    assert isinstance(ready["data_load_ns"], int) and ready["data_load_ns"] > 0
    assert isinstance(ready["code_load_ns"], int) and ready["code_load_ns"] > 0
    assert fingerprint(read_frame(echo)) == fingerprint(gen.frame)

    save = work / "out"
    ev = _call(p, 3, save)
    assert ev["event"] == "result", ev
    assert set(ev) == {
        "event",
        "n",
        "wall_ns",
        "cpu_ns",
        "extract_ns",
        "same_as_first",
        "variant_dir",
        "modified_input",
        "warnings",
        "warnings_capped",
    }
    assert ev["n"] == 3
    assert ev["extract_ns"] is None  # the code defines no extract()
    assert isinstance(ev["wall_ns"], int) and ev["wall_ns"] > 0
    assert isinstance(ev["cpu_ns"], int) and ev["cpu_ns"] >= 0
    assert ev["same_as_first"] is True
    assert ev["variant_dir"] is None
    assert ev["modified_input"] is False

    tables = read_tables(save)
    assert list(tables) == ["result"]
    t = tables["result"]
    assert _cols(t) == [("name", "string"), ("value", "float64")]
    assert _strings(t.column("name")) == ["(Intercept)", "x1", "x2"]
    assert t.column("value").mask is None
    f = gen.frame
    X = np.column_stack([np.ones(100), f.column("x1").values, f.column("x2").values])
    expected = np.linalg.lstsq(X, f.column("y").values, rcond=None)[0]
    np.testing.assert_allclose(t.column("value").values, expected, rtol=0, atol=1e-10)

    ev = _call(p, 2)
    assert ev["event"] == "result", ev
    assert ev["same_as_first"] is True
    assert ev["modified_input"] is None
    _exit(p)


def test_r_input_echo_matches_source(procs, rscript, work) -> None:
    src = _rich_frame(ordered=True)
    code = """
        function(data) list(
          data = data,
          classes = vapply(data, function(col) class(col)[1L], ""),
          missing = vapply(data, function(col) sum(is.na(col)), 0L),
          tz = attr(data$t, "tzone"),
          levels = levels(data$grp),
          rownames = .row_names_info(data)
        )
    """
    p, echo = _launch(procs, rscript, work, code, src)
    _ready(p)
    got = read_frame(echo)
    assert got.name == "data"
    assert _cols(got) == _cols(src)
    assert fingerprint(got) == fingerprint(src)
    assert got.column("grp").labels == ("b", "a", "café", "unused")
    assert got.column("lvl").ordered is True

    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    assert ev["modified_input"] is False
    tables = read_tables(save)
    assert fingerprint(tables["data"]) == fingerprint(src)
    classes = tables["classes"]
    names, values = _strings(classes.column("name")), _strings(classes.column("value"))
    assert dict(zip(names, values, strict=True)) == {
        "x": "numeric",
        "k": "integer",
        "n": "integer",
        "flag": "logical",
        "flag_na": "logical",
        "grp": "factor",
        "lvl": "ordered",
        "naïve": "character",
        "d": "Date",
        "t": "POSIXct",
    }
    missing = tables["missing"]
    assert missing.column("value").values.tolist() == [2, 2, 0, 0, 2, 2, 0, 2, 2, 2]
    assert _strings(tables["tz"].column("value")) == ["UTC"]
    assert _strings(tables["levels"].column("value")) == ["b", "a", "café", "unused"]
    assert tables["rownames"].column("value").values.tolist() == [-6]  # automatic row names
    _exit(p)


def test_r_unicode_roundtrip(procs, rscript, work) -> None:
    labels = ("Zürich", "東京", 'quote"q', "back\\slash", "tab\tx", "😀")
    codes = np.array([0, 1, 2, 3, 4, 5, 5, 0], np.int32)
    src = Frame(
        "data",
        (
            Column("größe", "category", codes, labels=labels),
            Column("straße", "string", codes, labels=labels),
        ),
    )
    code = """
        function(data) {
          g <- data[["größe"]]
          list(
            echo = data,
            levels = levels(g),
            chars = nchar(levels(g)),
            names = names(data),
            literal = "Zürich" %in% levels(g) && "東京" %in% data[["straße"]]
          )
        }
    """
    # utf-8-sig: the code file starts with a byte-order mark, as Windows editors may write it
    p, echo = _launch(procs, rscript, work, code, src, code_encoding="utf-8-sig")
    _ready(p)
    got = read_frame(echo)
    assert [c.name for c in got.columns] == ["größe", "straße"]
    assert got.column("größe").labels == labels
    assert _strings(got.column("straße")) == _strings(src.column("straße"))
    assert fingerprint(got) == fingerprint(src)

    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    t = read_tables(save)
    assert fingerprint(t["echo"]) == fingerprint(src)
    assert _strings(t["levels"].column("value")) == list(labels)
    assert t["chars"].column("value").values.tolist() == [len(s) for s in labels]
    assert _strings(t["names"].column("value")) == ["größe", "straße"]
    assert t["literal"].column("value").values.tolist() == [1]
    _exit(p)


def test_protocol_survives_user_printing_and_ends_at_eof(rscript, work) -> None:
    """User output never reaches the protocol channel; every protocol line is ASCII (a
    non-ASCII message travels escaped); CRLF commands are read; EOF exits 0, no bye."""
    code = """
        for (i in 1:10000) cat("load cat", i, "\\n")
        print("load print")
        message("load message")
        writeLines("load writeLines")
        cat("load cat to stdout()\\n", file = stdout())
        cat('@@PYQ@@ {"event": "bye"}\\n')
        writeLines('@@PYQ@@ {"event": "fake load"}')
        calls <- 0L
        function(data) {
          calls <<- calls + 1L
          if (calls > 1L) stop("naïve 東京 😀 \\"q\\" \\\\ tab\\t")
          for (i in 1:10000) cat("call cat", i, "\\n")
          print("call print")
          print(summary(data$y))
          message("call message")
          writeLines("call writeLines")
          writeLines("call writeLines to stdout()", con = stdout())
          cat("call cat to stderr\\n", file = stderr())
          cat('@@PYQ@@ {"event": "fake call"}\\n')
          invisible(1.5)
        }
    """
    job_file, _ = _write_job(work, code)
    call = b'list(cmd = "call", n = 1L, save = "")\r\n'  # CRLF, as a Windows writer sends
    proc = subprocess.run(
        [str(rscript), str(HARNESS), "run", str(job_file)],
        input=call + call,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.isascii()
    # R writes stdout in text mode, so Windows line ends are CRLF; readers use universal newlines
    lines = proc.stdout.decode("ascii").replace("\r\n", "\n").split("\n")
    assert lines[-1] == "" and all(line.startswith("@@PYQ@@ ") for line in lines[:-1])
    events = [json.loads(line[len("@@PYQ@@ ") :]) for line in lines[:-1]]
    assert [e["event"] for e in events] == ["ready", "result", "error"]
    assert 'naïve 東京 😀 "q" \\ tab\t' in events[2]["message"]
    err = proc.stderr.decode("utf-8", "replace")
    for text in (
        "load cat 10000",
        "load print",
        "load message",
        "load writeLines",
        "load cat to stdout()",
        '@@PYQ@@ {"event": "bye"}',
        '@@PYQ@@ {"event": "fake load"}',
        "call cat 10000",
        "call print",
        "Median",
        "call message",
        "call writeLines",
        "call writeLines to stdout()",
        "call cat to stderr",
        '@@PYQ@@ {"event": "fake call"}',
    ):
        assert text in err, text


def test_child_process_output_is_skipped_not_fatal(procs, rscript, work) -> None:
    """Documented limitation: a child process inherits the real stdout, so its lines reach
    the protocol channel. They carry no prefix, so readers skip them and the protocol holds."""
    code = r"""
        function(data) {
          exe <- file.path(R.home("bin"), "Rscript")
          if (.Platform$OS.type == "windows") exe <- paste0(exe, ".exe")
          system(paste(shQuote(exe), "-e", shQuote("cat('child line\\n')")))
          2.5
        }
    """
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    _exit(p)
    assert "child line" in "".join(p.stdout_other)


def test_unsupported_returns(procs, rscript, work) -> None:
    code = """
        cases <- list(
          function(d) lm(y ~ x1, d),
          function(d) NULL,
          function(d) list(1, 2),
          function(d) list(),
          function(d) list(a = 1, b = lm(y ~ x1, d)),
          function(d) array(1:8, c(2, 2, 2)),
          function(d) data.frame(t = as.difftime(1:2, units = "secs")),
          function(d) list(a = 1, a = 2),
          function(d) data.frame(rownames = 1:2, x = 3:4, row.names = c("r1", "r2")),
          function(d) structure(list(1, 2), names = c("a", "")),
          function(d) {
            m <- as.Date("2020-01-01") + 0:3
            dim(m) <- c(2L, 2L)
            m
          },
          function(d) list(ok = 1, lag = structure(matrix(c(1, 2, 3, 4), 2),
                                                   class = "difftime", units = "days")),
          function(d) stop("boom in call"),
          function(d) data.frame(a = numeric(0))
        )
        state <- new.env()
        state$i <- 0L
        function(data) {
          state$i <- state$i + 1L
          cases[[state$i]](data)
        }
    """
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    messages = []
    for _ in range(12):
        ev = _call(p)
        assert ev["event"] == "error", ev
        assert (ev["phase"], ev["kind"]) == ("call", "unsupported"), ev
        assert ev["traceback"] is None
        messages.append(ev["message"])
    hint = (
        "return a table (a data.frame or named vector, or a named list of these, e.g. "
        "list(estimate = coef(model))), or define extract(result) to make one"
    )
    assert messages[0] == f"returned an object of class 'lm'; {hint}"
    assert messages[1] == f"returned an object of class 'NULL'; {hint}"
    assert "'list'" in messages[2] and "name" in messages[2]
    assert "empty list" in messages[3]
    assert "'b'" in messages[4] and "'lm'" in messages[4]
    assert "3-dimensional" in messages[5]
    assert "'t'" in messages[6] and "'difftime'" in messages[6]
    assert "'a'" in messages[7] and "unique" in messages[7]
    assert "'rownames'" in messages[8] and "unique" in messages[8]
    assert "'list'" in messages[9] and "name" in messages[9]
    # a classed matrix is not silently unclassed into numbers
    assert "matrix" in messages[10] and "'Date'" in messages[10]
    assert "matrix" in messages[11] and "'difftime'" in messages[11] and "'lag'" in messages[11]

    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "call", "exception"), ev
    assert "boom in call" in ev["message"]
    assert isinstance(ev["traceback"], str) and "boom in call" in ev["traceback"]

    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    assert ev["same_as_first"] is True
    t = read_tables(save)["result"]
    assert t.nrows == 0
    assert _cols(t) == [("a", "float64")]
    _exit(p)


def test_r_rownames_and_matrix(procs, rscript, work) -> None:
    gen = generate("cross_section/v1", {}, 100, 1)
    code = """
        function(data) {
          fit <- lm(y ~ x1 + x2, data)
          df <- data.frame(v = c(5, 1, 6, 2, 7), w = letters[1:5])
          list(
            vcov = vcov(fit),
            subset = df[df$v > 4, ],
            subset_all = df[df$v > 0, ],
            by_index = df[c(1, 3, 5), ],
            named = data.frame(est = c(0.5, 1), row.names = c("(Intercept)", "x1")),
            mat = matrix(1:6, nrow = 2, byrow = TRUE),
            lgl = matrix(c(TRUE, FALSE, NA, TRUE), 2, dimnames = list(NULL, c("a", "b"))),
            counts = table(c("x", "y", "x")),
            unnamed = c(3.5, NaN, NA),
            scalar = 7L,
            flag = TRUE,
            text = "hé",
            when = as.Date("2020-01-02"),
            stamp = as.POSIXct("2020-01-01 00:00:01", tz = "UTC"),
            fct = factor(c("lo", "hi", NA), levels = c("lo", "hi"))
          )
        }
    """
    p, _ = _launch(procs, rscript, work, code, gen.frame)
    _ready(p)
    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    t = read_tables(save)

    vcov = t["vcov"]
    assert _cols(vcov) == [("row", "string"), ("col", "string"), ("value", "float64")]
    terms = ["(Intercept)", "x1", "x2"]
    assert _strings(vcov.column("row")) == [r for r in terms for _ in terms]
    assert _strings(vcov.column("col")) == terms * 3
    f = gen.frame
    X = np.column_stack([np.ones(100), f.column("x1").values, f.column("x2").values])
    y = f.column("y").values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    V = resid @ resid / (100 - 3) * np.linalg.inv(X.T @ X)
    np.testing.assert_allclose(vcov.column("value").values, V.reshape(-1), rtol=1e-8)

    for name in ("subset", "subset_all", "by_index"):
        assert _cols(t[name]) == [("v", "float64"), ("w", "string")], name
    assert t["subset"].column("v").values.tolist() == [5.0, 6.0, 7.0]
    named = t["named"]
    assert _cols(named) == [("rownames", "string"), ("est", "float64")]
    assert _strings(named.column("rownames")) == ["(Intercept)", "x1"]

    mat = t["mat"]  # row-major, 1-based positions: the Python harness's convention
    assert _cols(mat) == [("row", "int32"), ("col", "int32"), ("value", "float64")]
    assert mat.column("row").values.tolist() == [1, 1, 1, 2, 2, 2]
    assert mat.column("col").values.tolist() == [1, 2, 3, 1, 2, 3]
    assert mat.column("value").values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    lgl = t["lgl"]
    assert _cols(lgl) == [("row", "int32"), ("col", "string"), ("value", "float64")]
    assert lgl.column("row").values.tolist() == [1, 1, 2, 2]
    assert _strings(lgl.column("col")) == ["a", "b", "a", "b"]
    assert lgl.column("value").values.tolist() == [1.0, 0.0, 0.0, 1.0]
    assert lgl.column("value").mask.tolist() == [False, True, False, False]

    counts = t["counts"]
    assert _cols(counts) == [("name", "string"), ("value", "int32")]
    assert _strings(counts.column("name")) == ["x", "y"]
    assert counts.column("value").values.tolist() == [2, 1]
    unnamed = t["unnamed"].column("value")
    assert unnamed.type == "float64" and unnamed.mask.tolist() == [False, True, True]
    assert unnamed.values.tolist() == [3.5, 0.0, 0.0]  # NaN and NA are both missing
    assert [(c.name, c.type, c.values.tolist()) for c in t["scalar"].columns] == [
        ("value", "int32", [7])
    ]
    assert [(c.name, c.type, c.values.tolist()) for c in t["flag"].columns] == [
        ("value", "bool", [1])
    ]
    assert _strings(t["text"].column("value")) == ["hé"]
    assert [(c.type, c.values.tolist()) for c in t["when"].columns] == [("date", [18263])]
    assert [(c.type, c.values.tolist()) for c in t["stamp"].columns] == [
        ("datetime", [1577836801.0])
    ]
    fct = t["fct"].column("value")
    assert (fct.type, fct.labels, fct.ordered) == ("category", ("lo", "hi"), False)
    assert fct.values.tolist() == [0, 1, 0] and fct.mask.tolist() == [False, False, True]
    _exit(p)


def test_r_modified_input_detected(procs, rscript, work) -> None:
    # Base R has no in-place modification, so this function reaches up the call stack and
    # replaces the harness's copy (white-box: the harness keeps them in `copies`), standing
    # in for by-reference changes such as data.table::set().
    code = """
        function(data) {
          for (env in sys.frames()) if (exists("copies", envir = env, inherits = FALSE)) {
            v <- get("copies", envir = env)
            v[[1L]]$x1 <- 0
            assign("copies", v, envir = env)
          }
          1
        }
    """
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    assert ev["modified_input"] is True
    _exit(p)


def test_r_stochastic_seeded(procs, rscript, work) -> None:
    # what the call drew, against the same draws after set.seed(42) in the same R
    code = (
        "function(data) { got <- c(rnorm(3), runif(2)); set.seed(42)\n"
        "  list(got = got, want = c(rnorm(3), runif(2))) }\n"
    )
    p, _ = _launch(procs, rscript, work, code, stochastic=True, seed=42)
    _ready(p)
    save = work / "out"
    ev = _call(p, 1, save)
    assert ev["event"] == "result", ev
    t = read_tables(save)
    got = t["got"].column("value").values.tolist()
    assert got == t["want"].column("value").values.tolist() and len(set(got)) == 5
    for n in (1, 3):
        ev = _call(p, n)
        assert ev["same_as_first"] is True
        assert ev["variant_dir"] is None
    _exit(p)


def test_r_variants_written_when_results_differ(procs, rscript, work) -> None:
    p, echo = _launch(procs, rscript, work, "function(data) rnorm(3)\n")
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
        ("f <- function(data)\n  1 +\n  y y\n", "unexpected"),
        ("x <- 1\n", "function"),
        ('stop("boom at load")\n', "boom at load"),
    ],
    ids=["syntax", "not_function", "raises"],
)
def test_r_load_error_reported(procs, rscript, work, code, needle) -> None:
    p, _ = _launch(procs, rscript, work, code)
    ev = p.read_event()
    assert set(ev) == {"event", "phase", "message", "traceback"}, ev  # no "kind"
    assert (ev["event"], ev["phase"]) == ("error", "load")
    assert needle in ev["message"]
    assert isinstance(ev["traceback"], str)
    assert p.wait() == 3


def test_r_missing_data_is_a_load_error(procs, rscript, work) -> None:
    job_file, _ = _write_job(work, "function(data) 1\n")
    job = {
        "code_file": str(work / "code.R"),
        "data_dir": str(work / "no such dir"),
        "echo_dir": str(work / "side" / "echo"),
        "stochastic": False,
        "seed": 1,
    }
    job_file.write_text(r_literal(job), encoding="ascii")
    p = start([str(rscript), str(HARNESS), "run", str(job_file)])
    procs.append(p)
    ev = p.read_event()
    assert (ev["event"], ev["phase"]) == ("error", "load"), ev
    assert "manifest.R" in ev["message"]
    assert p.wait() == 3


def test_r_bad_command_keeps_serving(procs, rscript, work) -> None:
    p, _ = _launch(procs, rscript, work, "function(data) 1.0\n")
    _ready(p)
    assert p.popen.stdin is not None
    for line in ("this is not R (\n\n", 'list(cmd = "call", n = system("echo x"))\n'):
        p.popen.stdin.write(line)  # not a list literal; an argument that is a call
        p.popen.stdin.flush()
        ev = p.read_event()
        assert (ev["event"], ev["phase"]) == ("error", "protocol"), ev
        assert ev["traceback"] is None
    for bad in (
        {"cmd": "dance"},
        [1, 2],
        {"cmd": "call", "n": 0},
        {"cmd": "call", "n": 1.5},
        {"cmd": "call", "n": True},
        {"cmd": "call", "n": 1, "save": 3},
    ):
        p.send(bad)
        ev = p.read_event()
        assert (ev["event"], ev["phase"]) == ("error", "protocol"), (bad, ev)
    p.send({"cmd": "call", "n": 1})  # save has a default
    assert p.read_event()["event"] == "result"
    _exit(p)


# ---------------------------------------------------------------- bit-exactness and parity


def test_float_bits_exact_through_r(procs, rscript, work) -> None:
    x = np.array([0.0, -0.0, 1e-310, np.inf, -np.inf, 1 / 3, 5e-324, np.finfo(float).max, -2.5])
    t = np.array([0.0, -0.0, 1.7e9 + 0.123456789, -1e-9, 1e12 + 0.5, 1 / 3, 5e-324, -1.25, 86400])
    src = Frame("data", (Column("x", "float64", x), Column("t", "datetime", t.astype(float))))
    p, echo = _launch(procs, rscript, work, "function(data) data\n", src)
    _ready(p)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    for got in (read_frame(echo), read_tables(save)["result"]):
        assert _cols(got) == [("x", "float64"), ("t", "datetime")]
        for name, arr in (("x", x), ("t", t.astype(float))):
            col = got.column(name)
            assert col.mask is None
            assert col.values.view(np.uint64).tolist() == arr.view(np.uint64).tolist(), name
    _exit(p)


def test_r_int32_min_arrives_as_double(procs, rscript, work) -> None:
    # -2**31 is R's NA_integer_, so such a column is loaded as double (values kept)
    k = Column("k", "int32", np.array([-(2**31), 0, 5], np.int32), np.array([False, True, False]))
    src = Frame("data", (k, Column("j", "int32", np.array([1, 2, 3], np.int32))))
    code = "function(data) vapply(data, function(col) class(col), '')\n"
    p, echo = _launch(procs, rscript, work, code, src)
    _ready(p)
    got = read_frame(echo)
    assert _cols(got) == [("k", "float64"), ("j", "int32")]
    assert value_fingerprint(got) == value_fingerprint(src)
    save = work / "out"
    assert _call(p, 1, save)["event"] == "result"
    t = read_tables(save)["result"]
    assert _strings(t.column("value")) == ["numeric", "integer"]
    _exit(p)


def test_r_empty_labels_match_python(procs, rscript, work) -> None:
    # Empty label vectors must be written as [] (not [""]): an all-missing category with no
    # labels, a zero-row factor and a zero-row character column, echoed and returned.
    src = Frame(
        "data",
        (
            Column("cat", "category", np.zeros(3, np.int32), np.ones(3, bool), labels=()),
            Column("txt", "string", np.zeros(3, np.int32), np.ones(3, bool), labels=()),
        ),
    )
    r_code = """
        function(data) list(
          echo = data,
          allna = data.frame(f = factor(c(NA, NA, NA))),
          zero = data.frame(f = factor(character(0)), s = character(0))
        )
    """
    py_code = """
        import pandas as pd

        def run(data):
            return {
                "echo": data,
                "allna": pd.DataFrame({"f": pd.Categorical([None, None, None])}),
                "zero": pd.DataFrame(
                    {"f": pd.Categorical([]), "s": pd.Series([], dtype=object)}
                ),
            }
    """
    (work / "r").mkdir()
    (work / "py").mkdir()
    pr, r_echo = _launch(procs, rscript, work / "r", r_code, src)
    pp, py_echo = _launch_py(procs, work / "py", py_code, src, "pandas")
    outs = {}
    for key, p in (("r", pr), ("py", pp)):
        _ready(p)
        outs[key] = work / key / "out"
        ev = _call(p, 1, outs[key])
        assert ev["event"] == "result", (key, ev)
        _exit(p)

    def labels(manifest: Path) -> list:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        return [c["labels"] for c in doc["columns"]]

    assert labels(r_echo / "manifest.json") == [[], []]
    assert labels(outs["r"] / "t1" / "manifest.json") == [[]]  # allna
    assert labels(outs["r"] / "t2" / "manifest.json") == [[], []]  # zero
    r, py = read_tables(outs["r"]), read_tables(outs["py"])
    assert list(r) == list(py) == ["echo", "allna", "zero"]
    for name in r:
        assert _cols(r[name]) == _cols(py[name]), name
        assert value_fingerprint(r[name]) == value_fingerprint(py[name]), name
        assert fingerprint(r[name]) == fingerprint(py[name]), name
    assert value_fingerprint(read_frame(r_echo)) == value_fingerprint(read_frame(py_echo))
    assert fingerprint(read_frame(r_echo)) == fingerprint(src)


def test_r_deferred_strings_timed(procs, rscript, work) -> None:
    # R 4.x as.character() on doubles returns a deferred-string ALTREP: the formatting runs
    # when the strings are first used. The harness forces results inside the timed loop, so
    # that work counts. Calibration on the dev machine (Windows, R 4.4.3): forcing 2e5 strings
    # takes about 170 ms, while the deferred call alone takes about 0.5 ms. 20 ms sits far
    # from both.
    code = "function(data) as.character(seq_len(2e5) + 0.5)\n"
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    assert ev["wall_ns"] >= 20_000_000, ev
    _exit(p)


# ---------------------------------------------------------------- describe


def test_r_describe(rscript, work) -> None:
    out = work / "describe.json"
    proc = subprocess.run(
        [str(rscript), str(HARNESS), "describe", str(out)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.read_bytes().isascii()
    info = json.loads(out.read_text(encoding="utf-8"))
    assert set(info) == {"lang_version", "platform", "blas", "lapack", "locale", "packages"}
    version, *lib_paths = (
        _r_eval(
            rscript,
            "cat(paste(R.version$major, R.version$minor, sep = '.'), .libPaths(), sep = '\\n')",
        )
        .strip()
        .splitlines()
    )
    assert info["lang_version"] == version
    assert isinstance(info["platform"], str) and info["platform"]
    assert set(info["blas"]) == {"library", "version"}
    assert set(info["lapack"]) == {"library", "version"}
    assert isinstance(info["lapack"]["version"], str) and info["lapack"]["version"]
    assert isinstance(info["locale"], str) and info["locale"]
    # R's own BLAS and LAPACK are named, never "" (Windows reports "")
    assert isinstance(info["blas"]["library"], str) and info["blas"]["library"]
    assert isinstance(info["lapack"]["library"], str) and info["lapack"]["library"]
    assert isinstance(info["packages"], list)
    libraries = set()
    for pkg in info["packages"]:
        assert set(pkg) == {
            "name", "version", "repository", "remote_sha", "remote_url", "remote_type", "library",
        }  # fmt: skip
        libraries.add(pkg["library"])
        assert isinstance(pkg["name"], str) and isinstance(pkg["version"], str)
    # packages name their library on .libPaths() by its 1-based index; R's own comes last
    # and always holds packages, while a user library may be empty
    assert libraries <= set(range(1, len(lib_paths) + 1))
    assert max(libraries) == len(lib_paths)


# ---------------------------------------------------------------- extract

# The function returns a model-like object; extract() turns it into tables, after the timing.
R_EXTRACT = """
fit <- function(coef) structure(list(coef = coef), class = "pyq_fit")
extract <- function(f) {
  Sys.sleep(%s)
  list(estimate = f$coef)
}
function(data) fit(c(x1 = 1.5, x2 = -0.5))
"""


def test_r_extract_makes_the_tables_timed_apart(procs, rscript, work):
    p, _ = _launch(procs, rscript, work, R_EXTRACT % "0.2")
    _ready(p)
    save = work / "out"
    ev = _call(p, n=3, save=save)
    assert ev["event"] == "result", ev
    tables = read_tables(save)
    assert list(tables) == ["estimate"]
    assert [c.name for c in tables["estimate"].columns] == ["name", "value"]
    assert ev["wall_ns"] < 0.15e9  # the sleep in extract is not part of the call's time
    assert 0.2e9 <= ev["extract_ns"] < 0.4e9  # once per call event, on the last result


def test_r_without_extract_there_is_no_extract_time(procs, rscript, work):
    # an attached package's extract() (tidyr, magrittr) is not the code's own: not used
    code = 'attach(list(extract = function(x) stop("attached")), name = "fake")\n'
    code += "function(data) data\n"
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result" and ev["extract_ns"] is None, ev


def test_r_extract_errors_unsupported_returns_and_warnings(procs, rscript, work):
    code = (
        "n <- 0L\n"
        "extract <- function(x) {\n"
        "  n <<- n + 1L\n"
        "  if (n == 1L) stop('bad fit')\n"
        "  if (n == 2L) return(lm(y ~ x, data.frame(x = 1:3, y = c(1, 3, 2))))\n"
        "  warning('tidy'); c(v = 1)\n"
        "}\n"
        "function(data) 1\n"
    )
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "extract", "exception"), ev
    assert ev["message"] == "Error in extract(result): bad fit"  # no harness names
    ev = _call(p)
    assert (ev["event"], ev["phase"], ev["kind"]) == ("error", "extract", "unsupported"), ev
    assert ev["message"].startswith("extract(result) returned an object of class 'lm'")
    assert "define extract" not in ev["message"]  # it is defined: the hint must not say so
    ev = _call(p)
    assert ev["event"] == "result" and ev["warnings"] == ["tidy"], ev


def test_r_a_package_function_assigned_to_extract_is_not_an_extractor(procs, rscript, work):
    code = "extract <- utils::head\nfunction(data) data\n"  # as in Python: imported ≠ own
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result" and ev["extract_ns"] is None, ev


def test_r_identical_text_is_not_mistaken_for_extract_last(procs, rscript, work):
    code = "extract <- function(data) data\nfunction(data) data\n"
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result" and isinstance(ev["extract_ns"], int), ev


def test_r_extract_must_come_before_the_function(procs, rscript, work):
    # the code's last value is the timed function: an `extract <-` last would time extract
    code = "function(data) 1\nextract <- function(fit) data.frame(v = 1)\n"
    p, _ = _launch(procs, rscript, work, code)
    ev = p.read_event()
    assert (ev["event"], ev["phase"]) == ("error", "load"), ev
    assert "extract" in ev["message"] and "before" in ev["message"]


# ---------------------------------------------------------------- warnings


def test_r_call_warnings_are_reported_once_each(procs, rscript, work):
    code = (
        'warning("at load")\n'  # in the log only, not in an event
        "f <- function(data) {\n"
        '  warning("careful:   x")\n'
        '  warning("careful: x")\n'  # the same text once whitespace is collapsed
        '  suppressWarnings(warning("hidden"))\n'  # what the code suppresses is not reported
        "  as.numeric(log(-1))\n"  # R's own warning: NaNs produced
        "}\n"
        "f\n"
    )
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p, n=2)
    assert ev["event"] == "result", ev
    assert ev["warnings"] == ["careful: x", "NaNs produced"]
    assert ev["warnings_capped"] is False
    ev = _call(p)
    assert ev["event"] == "result" and ev["warnings"] == [], ev


def test_r_warnings_are_capped_and_cut(procs, rscript, work):
    code = (
        "function(data) {\n"
        '  warning(paste0("long ", strrep("a", 600)))\n'
        '  for (i in 1:30) warning(paste0("w", i))\n'
        "  1\n"
        "}\n"
    )
    p, _ = _launch(procs, rscript, work, code)
    _ready(p)
    ev = _call(p)
    assert ev["event"] == "result", ev
    assert len(ev["warnings"]) == 20 and ev["warnings_capped"] is True
    first = ev["warnings"][0]
    assert len(first) == 500 and first.startswith("long a") and first.endswith("...")
