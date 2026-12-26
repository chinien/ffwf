"""Regression tests for reader logic errors.

1. Final line without a trailing newline was silently dropped.
2. Short/long lines silently misaligned every following row.
3. A digit padding byte (e.g. '0') was trimmed from numbers: "00000" -> null,
   "12300" -> 123.
4. chunk_size=0 made scan_fwf_pl return no rows.
5. read_fwf_arrow returned an empty table for a missing file.
6. Empty-file Arrow tables used `string` instead of `string_view`.
"""

import pyarrow as pa
import pytest

import ffwf as fw

pl = pytest.importorskip("polars")

INT = [fw.FieldSpec("a", 0, 5, "i32")]
STR = [fw.FieldSpec("t", 0, 5, "str")]


def _write(tmp_path, name, data: bytes) -> str:
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def _readers(path, specs, **kw):
    """Values of column 0 from every read path."""
    name = specs[0].name
    return {
        "arrow": fw.read_fwf_arrow(path, specs, **kw).column(name).to_pylist(),
        "polars": fw.read_fwf_pl(path, specs, **kw)[name].to_list(),
        "scan": fw.scan_fwf_pl(path, specs, **kw).collect()[name].to_list(),
        "scan_small_chunks": fw.scan_fwf_pl(path, specs, chunk_size=1, **kw)
        .collect()[name]
        .to_list(),
    }


# 1. Missing trailing newline -------------------------------------------------


@pytest.mark.parametrize("parallel", [True, False])
def test_final_line_without_newline_is_read(tmp_path, parallel):
    path = _write(tmp_path, "nt.fwf", b"    1\n    2\n    3")
    for got in _readers(path, INT, parallel=parallel).values():
        assert got == [1, 2, 3]


def test_final_line_without_crlf_is_read(tmp_path):
    path = _write(tmp_path, "nt.fwf", b"    1\r\n    2\r\n    3")
    for got in _readers(path, INT, newline="\r\n").values():
        assert got == [1, 2, 3]


def test_final_line_with_partial_crlf_is_read(tmp_path):
    path = _write(tmp_path, "nt.fwf", b"    1\r\n    2\r")
    for got in _readers(path, INT, newline="\r\n").values():
        assert got == [1, 2]


def test_single_line_without_newline(tmp_path):
    path = _write(tmp_path, "one.fwf", b"   42")
    # Cannot auto-detect a line length without any newline, so pass it.
    for got in _readers(path, INT, line_length=6).values():
        assert got == [42]


def test_trailing_blank_line_is_ignored(tmp_path):
    path = _write(tmp_path, "bl.fwf", b"    1\n    2\n\n")
    for got in _readers(path, INT).values():
        assert got == [1, 2]


def test_truncated_final_line_raises(tmp_path):
    path = _write(tmp_path, "tr.fwf", b"    1\n    2\n  3")
    with pytest.raises(ValueError, match="Line 3 is incomplete"):
        fw.read_fwf_pl(path, INT)
    with pytest.raises(ValueError, match="Line 3 is incomplete"):
        fw.scan_fwf_pl(path, INT).collect()


def test_n_rows_limit_ignores_bad_tail(tmp_path):
    path = _write(tmp_path, "tr.fwf", b"    1\n    2\n  3")
    assert fw.scan_fwf_pl(path, INT).head(2).collect()["a"].to_list() == [1, 2]


# 2. Ragged lines -------------------------------------------------------------


@pytest.mark.parametrize("line", [b"   2\n", b"     2\n"])
def test_ragged_line_raises_with_line_number(tmp_path, line):
    path = _write(tmp_path, "r.fwf", b"    1\n" + line + b"    3\n    4\n")
    with pytest.raises(ValueError, match="Line [23] does not end with the newline"):
        fw.read_fwf_arrow(path, INT)
    with pytest.raises(ValueError, match="Line [23] does not end with the newline"):
        fw.read_fwf_pl(path, INT, parallel=False)
    with pytest.raises(ValueError, match="Line [23] does not end with the newline"):
        fw.scan_fwf_pl(path, INT).collect()


def test_ragged_line_number_in_later_burst(tmp_path):
    rows = [b"    1\n"] * 50 + [b"   2\n"] + [b"    3\n"] * 5
    path = _write(tmp_path, "r.fwf", b"".join(rows))
    with pytest.raises(ValueError, match="Line 51 does not end"):
        fw.scan_fwf_pl(path, INT, chunk_size=7).collect()


def test_no_separator_records(tmp_path):
    path = _write(tmp_path, "ns.fwf", b"    1    2    3")
    got = fw.read_fwf_pl(path, INT, line_length=5, newline="")
    assert got["a"].to_list() == [1, 2, 3]


# 3. Digit padding ------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["i32", "u32", "i64", "f64"])
@pytest.mark.parametrize("strategy", [None, "fill"])
def test_zero_padding_keeps_zeros(tmp_path, dtype, strategy):
    path = _write(tmp_path, "z.fwf", b"00012\n00000\n12300\n10000\n")
    kw = {}
    if strategy == "fill":
        kw["error_strategy"] = fw.ErrorStrategy.Fill(b"9")
    specs = [fw.FieldSpec("a", 0, 5, dtype, padding=ord("0"), **kw)]
    for got in _readers(path, specs).values():
        assert got == [12, 0, 12300, 10000]


def test_zero_padding_negative(tmp_path):
    path = _write(tmp_path, "z.fwf", b"-0012\n")
    specs = [fw.FieldSpec("a", 0, 5, "i32", padding=ord("0"))]
    assert fw.read_fwf_pl(path, specs)["a"].to_list() == [-12]


def test_non_digit_padding_still_trimmed(tmp_path):
    path = _write(tmp_path, "s.fwf", b"***12\n")
    specs = [fw.FieldSpec("a", 0, 5, "i32", padding=ord("*"))]
    assert fw.read_fwf_pl(path, specs)["a"].to_list() == [12]


# 4. chunk_size validation ----------------------------------------------------


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_chunk_size_below_one_rejected(tmp_path, chunk_size):
    path = _write(tmp_path, "c.fwf", b"    1\n" * 10)
    for fn in (fw.read_fwf_arrow, fw.read_fwf_pl, fw.scan_fwf_pl):
        with pytest.raises(ValueError, match="chunk_size"):
            fn(path, INT, chunk_size=chunk_size)
    with pytest.raises(ValueError, match="chunk_size"):
        fw.FwfReader(path, INT, 6, chunk_size=0)


# 5. Missing file -------------------------------------------------------------


def test_missing_file_raises(tmp_path):
    missing = str(tmp_path / "nope.fwf")
    for fn in (fw.read_fwf_arrow, fw.read_fwf_pl, fw.scan_fwf_pl, fw.read_fwf_pd):
        with pytest.raises(FileNotFoundError):
            fn(missing, INT)
    with pytest.raises(FileNotFoundError):
        fw.read_fwf_pl(missing, INT, line_length=6)


# 6. Empty-file schema --------------------------------------------------------


def test_empty_file_arrow_schema_matches_non_empty(tmp_path):
    specs = [
        fw.FieldSpec("t", 0, 5, "str"),
        fw.FieldSpec("long", 5, 20, "str"),
        fw.FieldSpec("a", 25, 5, "i32"),
        fw.FieldSpec("f", 30, 5, "f64"),
    ]
    empty = _write(tmp_path, "e.fwf", b"")
    full = _write(tmp_path, "f.fwf", b"ab   " + b"x" * 20 + b"    1  1.5\n")
    t_empty = fw.read_fwf_arrow(empty, specs)
    t_full = fw.read_fwf_arrow(full, specs)
    assert t_empty.num_rows == 0
    assert t_empty.schema == t_full.schema
    assert t_empty.schema.field("t").type == pa.string_view()
    pa.concat_tables([t_empty, t_full])


def test_whitespace_only_file_arrow_schema(tmp_path):
    path = _write(tmp_path, "w.fwf", b"\n\n")
    t = fw.read_fwf_arrow(path, STR, line_length=6)
    assert t.num_rows == 0
    assert t.schema.field("t").type == pa.string_view()
