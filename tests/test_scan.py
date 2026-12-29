"""Test scan functionality."""

from datetime import time
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from uuid import UUID

import fastavro
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polars_fastavro import read_avro, scan_avro, write_avro


def test_scan_avro() -> None:
    """Test generic scan of files."""
    frame = scan_avro("resources/food.avro").with_row_index("row_index").collect()
    assert frame["row_index"].to_list() == [*range(27)]

    frame = (
        scan_avro("resources/food.avro")
        .with_row_index("row_index")
        .filter(pl.col("category") == pl.lit("vegetables"))  # type: ignore
        .collect()
    )
    assert frame["row_index"].to_list() == [0, 6, 11, 13, 14, 20, 25]

    frame = (
        scan_avro("resources/food.avro")
        .with_row_index("foo", 10)
        .filter(pl.col("category") == pl.lit("vegetables"))  # type: ignore
        .collect()
    )
    assert frame["foo"].to_list() == [10, 16, 21, 23, 24, 30, 35]


def test_projection_pushdown_avro() -> None:
    """Test that projection is pushed down to scan."""
    file_path = "resources/food.avro"
    lazy = scan_avro(file_path).select(pl.col.calories)  # pyright: ignore[reportUnknownMemberType]

    explain = lazy.explain()

    assert "simple π" not in explain
    assert "PROJECT 1/4 COLUMNS" in explain

    normal = lazy.collect()
    unoptimized = lazy.collect(optimizations=pl.QueryOptFlags.none())
    assert_frame_equal(normal, unoptimized)


def test_predicate_pushdown_avro() -> None:
    """Test that predicate is pushed down to scan."""
    file_path = "resources/food.avro"
    thresh = 80
    lazy = scan_avro(file_path).filter(pl.col("calories") > thresh)  # type: ignore

    explain = lazy.explain()

    assert "FILTER" not in explain
    assert """SELECTION: col("calories") > 80""" in explain

    normal = lazy.collect()
    unoptimized = lazy.collect(optimizations=pl.QueryOptFlags.none())
    assert_frame_equal(normal, unoptimized)


def test_glob_n_rows() -> None:
    """Test that globbing and n_rows work."""
    file_path = "resources/*.avro"
    frame = scan_avro(file_path).limit(28).collect()

    # 27 rows from food.avro and 1 from grains.avro
    assert frame.shape == (28, 4)

    # take first and last rows
    assert frame[[0, 27]].to_dict(as_series=False) == {
        "category": ["vegetables", "rice"],
        "calories": [45, 9],
        "fats_g": [0.5, 0.0],
        "sugars_g": [2, 0.3],
    }


def test_many_files() -> None:
    """Test that scan works with many files."""
    buff = BytesIO()
    frame = pl.from_dict({"x": [5, 12, 14]})
    write_avro(frame, buff)

    buffs = [BytesIO(buff.getvalue()) for _ in range(1023)]
    res = scan_avro(buffs).collect()
    reference = pl.from_dict({"x": [5, 12, 14] * 1023})
    assert_frame_equal(res, reference)


def test_scan_nrows_empty() -> None:
    """Test that scan doesn't panic with n_rows set to 0."""
    file_path = "resources/food.avro"
    frame = scan_avro(file_path).head(0).collect()
    reference = read_avro(file_path).head(0)
    assert_frame_equal(frame, reference)


def test_scan_filter_empty() -> None:
    """Test that scan doesn't panic when filter removes all rows."""
    file_path = "resources/food.avro"
    frame = scan_avro(file_path).filter(pl.col("category") == "empty").collect()  # type: ignore
    reference = read_avro(file_path).filter(pl.col("category") == "empty")  # type: ignore
    assert_frame_equal(frame, reference)


def test_avro_list_arg() -> None:
    """Test that scan works when passing a list."""
    first = "resources/food.avro"
    second = "resources/grains.avro"

    frame = scan_avro([first, second]).collect()
    assert frame.shape == (30, 4)
    assert frame.row(-1) == ("corn", 99, 0.1, 10.4)
    assert frame.row(0) == ("vegetables", 45, 0.5, 2)


def test_glob_single_scan() -> None:
    """Test that globbing works with a single file."""
    file_path = "resources/food*.avro"
    frame = scan_avro(file_path)

    explain = frame.explain()

    assert explain.count("SCAN") == 1
    assert "UNION" not in explain


def test_scan_in_memory() -> None:
    """Test that scan works for in memory buffers."""
    frame = pl.from_dict({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    buff = BytesIO()
    write_avro(frame, buff)

    buff.seek(0)
    scanned = scan_avro(buff).collect()
    assert_frame_equal(frame, scanned)

    buff.seek(0)
    scanned = scan_avro(buff).slice(1, 2).collect()
    assert_frame_equal(frame.slice(1, 2), scanned)

    buff.seek(0)
    scanned = scan_avro(buff).slice(-1, 1).collect()
    assert_frame_equal(frame.slice(-1, 1), scanned)

    other = BytesIO(buff.getvalue())

    buff.seek(0)
    scanned = scan_avro([buff, other]).collect()
    assert_frame_equal(pl.concat([frame, frame]), scanned)

    buff.seek(0)
    other.seek(0)
    scanned = scan_avro([buff, other]).slice(1, 3).collect()
    assert_frame_equal(pl.concat([frame, frame]).slice(1, 3), scanned)

    buff.seek(0)
    other.seek(0)
    scanned = scan_avro([buff, other]).slice(-4, 3).collect()
    assert_frame_equal(pl.concat([frame, frame]).slice(-4, 3), scanned)


def test_large_scan(num: int = 200_000) -> None:
    """Test that scan works on large files over multiple chunks."""
    base_frame = pl.from_dict({"col": [*range(num)], "other": [*range(num)]})
    buff = BytesIO()
    write_avro(base_frame, buff)
    buff.seek(0)
    limit = 5
    result = (
        scan_avro(buff, batch_size=1024)
        .filter(pl.col("col") < limit)  # type:ignore
        .limit(limit + 1)
        .collect()
    )
    expected = pl.from_dict({"col": [*range(limit)], "other": [*range(limit)]})
    assert_frame_equal(result, expected)


def test_read_options() -> None:
    """Test read works with options."""
    frame = read_avro(
        "resources/food.avro", row_index_name="row_index", columns=[1], n_rows=11
    )
    assert frame.shape == (11, 2)
    assert frame["row_index"].to_list() == [*range(11)]


def test_logical_types() -> None:
    """Test that logical types are read as their native polars types."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {
                    "name": "decimal_bytes",
                    "type": {
                        "type": "bytes",
                        "logicalType": "decimal",
                        "precision": 6,
                        "scale": 2,
                    },
                },
                {
                    "name": "decimal_fixed",
                    "type": {
                        "type": "fixed",
                        "name": "decimal_fixed",
                        "size": 8,
                        "logicalType": "decimal",
                        "precision": 6,
                        "scale": 2,
                    },
                },
                {
                    # scale omitted; avro defaults it to 0
                    "name": "decimal_noscale",
                    "type": {
                        "type": "bytes",
                        "logicalType": "decimal",
                        "precision": 4,
                    },
                },
                {
                    "name": "time-ms",
                    "type": {
                        "type": "int",
                        "logicalType": "time-millis",
                    },
                },
                {
                    "name": "time-us",
                    "type": {
                        "type": "long",
                        "logicalType": "time-micros",
                    },
                },
            ],
        },
        [
            {
                "decimal_bytes": Decimal("12.34"),
                "decimal_fixed": Decimal("-5.60"),
                "decimal_noscale": Decimal(42),
                "time-ms": time(1, 2, 3),
                "time-us": time(4, 5, 6),
            }
        ],
    )
    buff.seek(0)
    result = read_avro(buff)
    expected = pl.from_dict(
        {
            "decimal_bytes": [Decimal("12.34")],
            "decimal_fixed": [Decimal("-5.60")],
            "decimal_noscale": [Decimal(42)],
            "time-ms": [time(1, 2, 3)],
            "time-us": [time(4, 5, 6)],
        },
        schema={
            "decimal_bytes": pl.Decimal(6, 2),
            "decimal_fixed": pl.Decimal(6, 2),
            "decimal_noscale": pl.Decimal(4, 0),
            "time-ms": pl.Time,
            "time-us": pl.Time,
        },
    )
    assert_frame_equal(result, expected)


def test_uuid_unsupported() -> None:
    """Test that the uuid logical type raises rather than being converted."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {
                    "name": "uuid",
                    "type": {"type": "string", "logicalType": "uuid"},
                },
            ],
        },
        [{"uuid": UUID("12345678-1234-5678-1234-567812345678")}],
    )
    buff.seek(0)
    with pytest.raises(Exception, match="uuid logical type is not supported"):
        read_avro(buff)

    buff.seek(0)
    with pytest.raises(Exception, match="uuid logical type is not supported"):
        read_avro(buff, convert_logical_types=True)


def test_unsupported_logical_type() -> None:
    """Test physical fallback for logical types with no polars equivalent."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {
                    "name": "custom",
                    "type": {
                        "type": "bytes",
                        "logicalType": "not-a-real-logical-type",
                    },
                },
            ],
        },
        [{"custom": b"raw"}],
    )
    buff.seek(0)
    with pytest.raises(Exception, match="without logical-type parsing"):
        read_avro(buff)

    buff.seek(0)
    result = read_avro(buff, convert_logical_types=True)
    expected = pl.from_dict({"custom": [b"raw"]}, schema={"custom": pl.Binary})
    assert_frame_equal(result, expected)


def test_timestamp_nanos() -> None:
    """Test that we can read timestamps with nanos."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {
                    "name": "local",
                    "type": {
                        "type": "long",
                        "logicalType": "local-timestamp-nanos",
                    },
                },
                {
                    "name": "absolute",
                    "type": {
                        "type": "long",
                        "logicalType": "timestamp-nanos",
                    },
                },
            ],
        },
        [{"local": 0, "absolute": 1}],
    )
    buff.seek(0)
    result = read_avro(buff, convert_logical_types=True)
    expected = pl.Schema(
        [("local", pl.Datetime("ns", None)), ("absolute", pl.Datetime("ns", "UTC"))]
    )
    assert result.schema == expected


def test_field_logical_type_ignored() -> None:
    """Test that a logical type on the field, not its type, is ignored as avro does."""
    fields = {
        "timestamp": ("long", "timestamp-millis", 1000),
        "time": ("int", "time-millis", 5000),
        "decimal": ("bytes", "decimal", b"\x01\x00"),
        "custom": ("string", "custom", "value"),
    }
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {"name": name, "type": dtype, "logicalType": logical, "precision": 6}
                for name, (dtype, logical, _) in fields.items()
            ],
        },
        [{name: value for name, (_, _, value) in fields.items()}],
    )
    buff.seek(0)

    result = read_avro(buff)
    expected = pl.from_dict(
        {name: [value] for name, (_, _, value) in fields.items()},
        schema={
            "timestamp": pl.Int64,
            "time": pl.Int32,
            "decimal": pl.Binary,
            "custom": pl.String,
        },
    )
    assert_frame_equal(result, expected)


def test_fixed() -> None:
    """Test that we can read reference types."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "namespace": "namespace",
            "name": "schema",
            "fields": [
                {
                    "name": "local",
                    "type": {
                        "name": "local",
                        "type": "fixed",
                        "size": 4,
                    },
                },
            ],
        },
        [{"local": b"0000"}, {"local": b"1234"}],
    )

    buff.seek(0)
    result = read_avro(buff)
    expected = pl.from_dict({"local": [b"0000", b"1234"]})
    assert_frame_equal(result, expected)


def test_references() -> None:
    """Test that we can read reference types."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "namespace": "namespace",
            "name": "schema",
            "fields": [
                {
                    "name": "local",
                    "type": {
                        "name": "local",
                        "type": "enum",
                        "symbols": ["a", "b", "c"],
                    },
                },
                {"name": "duplicate", "type": "namespace.local"},
            ],
        },
        [{"local": "a", "duplicate": "b"}],
    )

    buff.seek(0)
    result = read_avro(buff)
    expected = pl.from_dict(
        {
            "local": ["a"],
            "duplicate": ["b"],
        },
        schema={
            "local": pl.Enum(["a", "b", "c"]),
            "duplicate": pl.Enum(["a", "b", "c"]),
        },
    )
    assert_frame_equal(result, expected)


def test_singleton_unions() -> None:
    """Test that we can read timestamps with nanos."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [
                {
                    "name": "long",
                    "type": ["long"],
                },
                {
                    "name": "null",
                    "type": ["null"],
                },
            ],
        },
        [{"long": 0, "null": None}],
    )
    buff.seek(0)
    result = read_avro(buff, convert_logical_types=True)
    expected = pl.Schema([("long", pl.Int64), ("null", pl.Null)])
    assert result.schema == expected


def test_mixed_schema_err() -> None:
    """Test that mixing schemas raises."""
    one = pl.from_dict({"x": [2, 2]})
    buff_one = BytesIO()
    write_avro(one, buff_one)
    buff_one.seek(0)
    two = pl.from_dict({"y": ["a", "b"]})
    buff_two = BytesIO()
    write_avro(two, buff_two)
    buff_two.seek(0)
    lazy = scan_avro([buff_one, buff_two])
    with pytest.raises(
        Exception, match="schema of source 1 didn't match schema of source 0"
    ):
        lazy.collect()


def test_filename_in_err() -> None:
    """Test that invalid filename is reported in error."""
    lazy = scan_avro("does not exist", glob=False)
    with pytest.raises(Exception, match="does not exist"):
        lazy.collect()


@pytest.mark.parametrize(
    "sources",
    ["resources/*.missing", ["resources/food.avro", "resources/*.missing"]],
)
def test_glob_no_match_errors(sources: str | list[str]) -> None:
    """A glob matching no files raises instead of silently dropping data."""
    with pytest.raises(FileNotFoundError, match="no files matched glob pattern"):
        scan_avro(sources)


def test_glob_prefers_exact_file(tmp_path: Path) -> None:
    """A file whose name looks like a pattern is read instead of expanded."""
    bracketed = pl.from_dict({"x": [1]})
    plain = pl.from_dict({"x": [2]})
    write_avro(bracketed, tmp_path / "data[1].avro")
    write_avro(plain, tmp_path / "data1.avro")

    assert_frame_equal(read_avro(tmp_path / "data[1].avro"), bracketed)
    assert_frame_equal(read_avro(tmp_path / "data[12].avro"), plain)


def test_missing_file_in_list_errors() -> None:
    """A missing file raises instead of silently dropping data."""
    lazy = scan_avro(["resources/food.avro", "resources/missing.avro"])
    with pytest.raises(Exception, match="No such file"):
        lazy.collect()


def test_empty_sources() -> None:
    """Test that empty sources raises an error."""
    lazy = scan_avro([])
    with pytest.raises(Exception, match="sources were empty"):
        lazy.collect()


def test_invalid_dtype() -> None:
    """Test that error is thrown on records that can't be handled."""
    buff = BytesIO()
    fastavro.writer(  # type: ignore
        buff,
        {
            "type": "record",
            "name": "schema",
            "fields": [{"name": "field", "type": {"type": "map", "values": "long"}}],
        },
        [],
    )
    buff.seek(0)
    with pytest.raises(Exception, match="unhandled datatype"):
        read_avro(buff)


def test_non_record_schema() -> None:
    """Test that error is thrown on non-record schema."""
    buff = BytesIO()
    fastavro.writer(buff, "int", [3, 7, 4])  # type: ignore
    buff.seek(0)
    with pytest.raises(Exception, match="top-level schema must be a record schema"):
        read_avro(buff)

    buff.seek(0)
    frame = read_avro(buff, single_col_name="col")
    expected = pl.from_dict({"col": [3, 7, 4]}, schema={"col": pl.Int32})
    assert_frame_equal(frame, expected)


def test_scan_limit_then_filter() -> None:
    """Test that a row limit ahead of a filter is applied first."""
    buff = BytesIO()
    frame = pl.from_dict({"x": [*range(10)]})
    write_avro(frame, buff)
    buff.seek(0)

    thresh = 4
    lazy = scan_avro(buff, batch_size=3).head(6).filter(pl.col("x") > thresh)  # pyright: ignore[reportUnknownMemberType]
    reference = frame.head(6).filter(pl.col("x") > thresh)  # pyright: ignore[reportUnknownMemberType]
    assert_frame_equal(lazy.collect(), reference)


def test_scan_only_row_index() -> None:
    """Test that rows are still counted when no file column is needed."""
    buff = BytesIO()
    write_avro(pl.from_dict({"x": [*range(10)]}), buff)
    buff.seek(0)

    lazy = scan_avro(buff, batch_size=3).with_row_index().select("index")  # pyright: ignore[reportUnknownMemberType]
    assert lazy.collect()["index"].to_list() == [*range(10)]


def test_scan_stream_twice() -> None:
    """Test that a scanned stream can be collected more than once."""
    buff = BytesIO()
    frame = pl.from_dict({"x": [5, 12, 14]})
    write_avro(frame, buff)
    buff.seek(0)

    lazy = scan_avro(buff)
    assert_frame_equal(lazy.collect(), frame)
    assert_frame_equal(lazy.collect(), frame)


class Unseekable(BytesIO):
    """A stream that can't be rewound."""

    def seekable(self) -> bool:
        """Report that this can't seek."""
        return False


def test_scan_unseekable() -> None:
    """Test that a stream that can't seek can still be read."""
    buff = BytesIO()
    frame = pl.from_dict({"x": [5, 12, 14]})
    write_avro(frame, buff)
    assert_frame_equal(read_avro(Unseekable(buff.getvalue())), frame)


def test_scan_stream_position() -> None:
    """Test that a stream is read from, and left at, its current position."""
    frame = pl.from_dict({"x": [5, 12, 14]})
    written = BytesIO()
    write_avro(frame, written)
    prefix = b"junk"
    start = len(prefix)
    buff = BytesIO(prefix + written.getvalue())
    buff.seek(start)

    assert_frame_equal(read_avro(buff), frame)
    assert buff.tell() == start
    assert_frame_equal(read_avro(buff, n_rows=1), frame.head(1))
    assert buff.tell() == start
