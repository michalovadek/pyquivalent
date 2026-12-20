import json
import math

import numpy as np
import pytest

from pyquivalent.frame import (
    Column,
    Frame,
    FrameError,
    FrameTooLarge,
    fingerprint,
    r_literal,
    read_frame,
    read_tables,
    value_fingerprint,
    write_frame,
    write_tables,
)

UNICODE_LABELS = ("Zürich", "東京", 'quote"q', "back\\slash", "tab\tx", "😀")


def _all_types_frame() -> Frame:
    mask = np.array([False, True, False])
    return Frame(
        "data",
        (
            Column("f", "float64", np.array([1.5, 0.0, np.nan]), mask),
            Column("i", "int32", np.array([1, 2, -3], dtype=np.int32), mask),
            Column("b", "bool", np.array([1, 0, 1], dtype=np.uint8), mask),
            Column(
                "c",
                "category",
                np.array([0, 1, 0], dtype=np.int32),
                mask,
                labels=("lo", "hi"),
                ordered=True,
            ),
            Column(
                "s",
                "string",
                np.array([0, 0, 1], dtype=np.int32),
                mask,
                labels=("x", "y"),
            ),
            Column("d", "date", np.array([0, 19000, -5], dtype=np.int32), mask),
            Column("t", "datetime", np.array([0.5, 1.7e9, np.nan]), mask),
            Column("nm", "float64", np.array([1.0, 2.0, 3.0])),
        ),
    )


def test_roundtrip_all_types(tmp_path):
    frame = _all_types_frame()
    write_frame(frame, tmp_path)
    back = read_frame(tmp_path)
    assert back.name == "data"
    assert back.nrows == 3
    assert [c.name for c in back.columns] == [c.name for c in frame.columns]
    for a, b in zip(frame.columns, back.columns, strict=True):
        assert a.type == b.type
        assert a.values.dtype == b.values.dtype
        assert np.array_equal(a.values, b.values, equal_nan=a.values.dtype.kind == "f")
        assert (a.mask is None) == (b.mask is None)
        if a.mask is not None:
            assert np.array_equal(a.mask, b.mask)
        assert a.labels == b.labels
        assert a.ordered == b.ordered


def test_manifest_json_schema(tmp_path):
    write_frame(_all_types_frame(), tmp_path)
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert list(m) == ["format", "version", "name", "nrows", "columns"]
    assert m["format"] == "pyq-frame" and m["version"] == 1
    assert m["columns"][0] == {
        "name": "f",
        "type": "float64",
        "file": "c0.bin",
        "mask": "c0.na",
        "labels": None,
        "ordered": False,
    }
    assert m["columns"][-1]["mask"] is None
    assert not (tmp_path / "c7.na").exists()


def test_float_bits_exact(tmp_path):
    vals = np.array([0.0, -0.0, 1e-310, np.inf, -np.inf, np.nan, 1 / 3])
    write_frame(Frame("d", (Column("x", "float64", vals),)), tmp_path)
    back = read_frame(tmp_path).column("x").values
    assert np.array_equal(back.view(np.uint64), vals.view(np.uint64))


def test_unicode_labels_roundtrip(tmp_path):
    col = Column(
        "größe",
        "category",
        np.arange(len(UNICODE_LABELS), dtype=np.int32),
        labels=UNICODE_LABELS,
    )
    write_frame(Frame("d", (col,)), tmp_path)
    back = read_frame(tmp_path)
    assert back.columns[0].name == "größe"
    assert back.columns[0].labels == UNICODE_LABELS
    assert (tmp_path / "manifest.R").read_bytes().isascii()


def _fp_frame(values, mask, name="data"):
    return Frame(name, (Column("x", "float64", np.array(values), np.array(mask)),))


def test_fingerprint_ignores_masked_values_and_nan_payload():
    a = _fp_frame([1.0, 5.0, np.nan], [False, True, False])
    b = _fp_frame([1.0, 99.0, np.nan], [False, True, False])
    assert fingerprint(a) == fingerprint(b)
    other_nan = np.array([0x7FF8000000000123], dtype=np.uint64).view(np.float64)[0]
    assert math.isnan(other_nan)
    c = _fp_frame([1.0, 5.0, other_nan], [False, True, False])
    assert fingerprint(a) == fingerprint(c)
    assert fingerprint(a).startswith("sha256:")
    d = _fp_frame([1.0, 5.0, 2.0], [False, True, False])
    assert fingerprint(a) != fingerprint(d)


def test_fingerprint_ignores_table_name_and_paths(tmp_path):
    a = _fp_frame([1.0, 2.0], [False, False], name="one")
    b = _fp_frame([1.0, 2.0], [False, False], name="two")
    assert fingerprint(a) == fingerprint(b)
    write_frame(a, tmp_path / "p")
    assert fingerprint(read_frame(tmp_path / "p")) == fingerprint(a)


def test_fingerprint_all_false_mask_equals_no_mask():
    vals = np.array([1.0, 2.0])
    ints = np.array([3, 4], dtype=np.int32)
    plain = Frame("d", (Column("x", "float64", vals), Column("k", "int32", ints)))
    no_missing = np.array([False, False])
    masked = Frame(
        "d", (Column("x", "float64", vals, no_missing), Column("k", "int32", ints, no_missing))
    )
    assert fingerprint(plain) == fingerprint(masked)
    assert value_fingerprint(plain) == value_fingerprint(masked)
    real = Frame("d", (Column("x", "float64", vals, np.array([False, True])), plain.columns[1]))
    assert fingerprint(plain) != fingerprint(real)


def test_fingerprint_string_label_order_irrelevant():
    mask = np.array([False, True, False, False])
    # every variant holds the values x, <missing>, y, x
    base = Column("s", "string", np.array([0, 0, 1, 0], np.int32), mask, labels=("x", "y"))
    variants = [
        Column("s", "string", np.array([1, 2, 0, 1], np.int32), mask, labels=("y", "x", "z")),
        Column("s", "string", np.array([0, 7, 1, 0], np.int32), mask, labels=("x", "y", "z")),
        Column("s", "string", np.array([2, 0, 1, 0], np.int32), mask, labels=("x", "y", "x")),
    ]
    ref = Frame("d", (base,))
    for col in variants:
        assert fingerprint(Frame("d", (col,))) == fingerprint(ref)
        assert value_fingerprint(Frame("d", (col,))) == value_fingerprint(ref)
    other = Column("s", "string", np.array([1, 0, 0, 1], np.int32), mask, labels=("x", "y"))
    assert fingerprint(Frame("d", (other,))) != fingerprint(ref)  # y, -, x, y


def test_category_label_order_still_matters():
    a = Frame("d", (Column("c", "category", np.array([0, 1], np.int32), labels=("a", "b")),))
    swapped = Frame("d", (Column("c", "category", np.array([1, 0], np.int32), labels=("b", "a")),))
    unused = Frame(
        "d", (Column("c", "category", np.array([0, 1], np.int32), labels=("a", "b", "z")),)
    )
    for other in (swapped, unused):
        assert fingerprint(a) != fingerprint(other)
        assert value_fingerprint(a) != value_fingerprint(other)


def test_value_fingerprint_nan_equals_missing():
    mask = np.array([False, True, False])
    with_nan = Frame(
        "d",
        (
            Column("x", "float64", np.array([1.0, np.nan, 3.0])),
            Column("t", "datetime", np.array([0.0, np.nan, 1.0])),
        ),
    )
    with_mask = Frame(
        "d",
        (
            Column("x", "float64", np.array([1.0, 0.0, 3.0]), mask),
            Column("t", "datetime", np.array([0.0, 5.0, 1.0]), mask),
        ),
    )
    assert value_fingerprint(with_nan) == value_fingerprint(with_mask)
    assert fingerprint(with_nan) != fingerprint(with_mask)  # strict: NaN is not missing
    # a pandas-style echo: masked int32 arrives as float64 with NaN
    as_int = Frame("d", (Column("x", "int32", np.array([1, 0, 3], np.int32), mask),))
    as_float = Frame("d", (Column("x", "float64", np.array([1.0, np.nan, 3.0])),))
    assert value_fingerprint(as_int) == value_fingerprint(as_float)


def test_value_fingerprint_int_vs_float():
    i = Frame("d", (Column("x", "int32", np.array([1, 2], dtype=np.int32)),))
    f = Frame("d", (Column("x", "float64", np.array([1.0, 2.0])),))
    assert fingerprint(i) != fingerprint(f)
    assert value_fingerprint(i) == value_fingerprint(f)
    assert value_fingerprint(i).startswith("sha256:")


def test_read_rejects_truncated_file(tmp_path):
    write_frame(_all_types_frame(), tmp_path)
    p = tmp_path / "c0.bin"
    p.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(FrameError):
        read_frame(tmp_path)


def test_read_rejects_malformed_manifest(tmp_path):
    write_frame(_all_types_frame(), tmp_path)
    (tmp_path / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(FrameError):
        read_frame(tmp_path)
    with pytest.raises(FrameError):
        read_frame(tmp_path / "missing")


def test_read_respects_max_bytes(tmp_path):
    write_frame(_all_types_frame(), tmp_path)
    assert read_frame(tmp_path, max_bytes=10_000).nrows == 3
    with pytest.raises(FrameTooLarge):  # a FrameError, told apart from a malformed frame
        read_frame(tmp_path, max_bytes=10)
    (tmp_path / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(FrameError) as exc:
        read_frame(tmp_path, max_bytes=10)
    assert not isinstance(exc.value, FrameTooLarge)


def test_tables_roundtrip(tmp_path):
    t1 = Frame.from_dict("zeta", {"a": np.array([1.0, 2.0])})
    t2 = Frame.from_dict("alpha", {"s": ["u", None, "u", "v"]})
    write_tables({"zeta": t1, "alpha": t2}, tmp_path)
    assert json.loads((tmp_path / "outputs.json").read_text(encoding="utf-8")) == {
        "tables": ["zeta", "alpha"]
    }
    assert (tmp_path / "t0" / "manifest.json").exists()
    assert (tmp_path / "t1" / "manifest.json").exists()
    back = read_tables(tmp_path)
    assert list(back) == ["zeta", "alpha"]
    assert fingerprint(back["zeta"]) == fingerprint(t1)
    assert fingerprint(back["alpha"]) == fingerprint(t2)
    with pytest.raises(FrameTooLarge):
        read_tables(tmp_path, max_bytes=5)


def test_from_dict():
    f = Frame.from_dict(
        "d",
        {
            "f": np.array([1.0, np.nan]),
            "i": np.array([1, 2]),
            "big": np.array([1, 2**40]),
            "b": np.array([True, False]),
            "s": ["q", None],
        },
    )
    assert f.column("f").type == "float64"
    assert f.column("i").type == "int32" and f.column("i").values.dtype == np.int32
    assert f.column("big").type == "float64"
    assert f.column("b").type == "bool" and f.column("b").values.dtype == np.uint8
    s = f.column("s")
    assert s.type == "string" and s.labels == ("q",)
    assert s.mask is not None and s.mask.tolist() == [False, True]
    with pytest.raises(KeyError):
        f.column("nope")


def test_r_literal():
    assert r_literal("a") == '"a"'
    assert r_literal('q"\\\n\r\t') == r'"q\"\\\n\r\t"'
    assert r_literal("\x01é東😀") == r'"\u{0001}\u{00e9}\u{6771}\U{0001f600}"'
    assert r_literal(True) == "TRUE" and r_literal(False) == "FALSE"
    assert r_literal(5) == "5L" and r_literal(-2) == "-2L"
    assert r_literal(0.1) == "0.1"
    assert r_literal(float("nan")) == "NaN"
    assert r_literal(float("inf")) == "Inf"
    assert r_literal(float("-inf")) == "-Inf"
    assert r_literal(None) == "NULL"
    assert r_literal(["a", "b"]) == 'c("a", "b")'
    assert r_literal(("a",)) == 'c("a")'
    assert r_literal([]) == "character(0)"
    assert r_literal([1, "a"]) == 'list(1L, "a")'
    assert r_literal({"a": 1, "b c": [True], "if": None}) == (
        "list(a = 1L, `b c` = list(TRUE), `if` = NULL)"
    )
    assert r_literal({}) == "list()"
    assert r_literal({"é": 1}) == r"list(`\u{00e9}` = 1L)"
    assert r_literal(True) != r_literal(1)
    assert r_literal(("é",)).isascii()


def test_nbytes_counts_the_column_files(tmp_path):
    f = Frame("data", (
        Column("x", "float64", np.arange(10, dtype=np.float64)),
        Column("k", "int32", np.arange(10, dtype=np.int32), mask=np.arange(10) % 2 == 0),
    ))  # fmt: skip
    write_frame(f, tmp_path / "f")
    on_disk = sum(p.stat().st_size for p in (tmp_path / "f").glob("c*.*"))
    assert f.nbytes == on_disk == 10 * 8 + 10 * 4 + 10  # values and the mask
