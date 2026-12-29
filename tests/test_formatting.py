import datetime as dt
import json
from decimal import Decimal
from enum import Enum

import numpy as np
import polars as pl
import pytest

from datatui import formatting as fmt
from datatui.core.serialize import to_jsonable


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "–"),
        (float("nan"), "–"),
        (0, "0"),
        (1234567, "1,234,567"),
        (1234.567, "1,234.6"),
        (205707.4, "205,707"),
        (12.345, "12.35"),
        (0.12345, "0.123"),
        (0.0000123, "1.23e-05"),
        (-3.5, "-3.50"),
        (1.5e300, "1.50e+300"),
    ],
)
def test_number(value, expected):
    assert fmt.number(value) == expected


def test_percent_never_hides_a_small_share():
    assert [fmt.percent(v) for v in (0, 0.03, 4.25, 99.97, 100)] == [
        "0%", "<0.1%", "4.2%", ">99.9%", "100%",
    ]  # fmt: skip


def test_axis_labels_are_short():
    assert [fmt.axis(v) for v in (0, 950, 12_500, 3.2e6, 7.5e9)] == [
        "0", "950", "12.5k", "3.2M", "7.5B",
    ]  # fmt: skip


def test_sizes_and_words():
    assert fmt.megabytes(0.0001) == "105 B"
    assert fmt.megabytes(1.5) == "1.5 MB"
    assert fmt.megabytes(2048) == "2.0 GB"
    assert fmt.plural(1, "row") == "1 row"
    assert fmt.plural(2000, "row") == "2,000 rows"
    assert fmt.label("log_normal") == "log normal"
    assert fmt.name("log_normal") == "log_normal"
    assert fmt.name(" ") == "(unnamed)"


def test_truncate_counts_cells_not_characters():
    assert fmt.truncate("short", 10) == "short"
    assert fmt.truncate("a long name", 6) == "a lon…"
    assert fmt.truncate("数据分析工具", 7) == "数据分…"
    assert fmt.truncate("two\nlines", 20) == "two lines"
    assert fmt.truncate("x", 0) == ""


def test_jsonable_covers_awkward_values():
    class Colour(Enum):
        RED = "red"

    data = {
        ("a", "b"): Colour.RED,
        "nan": float("nan"),
        "np": np.float64(1.5),
        "flag": np.bool_(True),
        "array": np.arange(2),
        "day": dt.date(2024, 1, 2),
        "money": Decimal("1.50"),
    }
    assert json.loads(json.dumps(to_jsonable(data), allow_nan=False)) == {
        "a | b": "red", "nan": None, "np": 1.5, "flag": True,
        "array": [0, 1], "day": "2024-01-02", "money": 1.5,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (4.9, "4.9"),
        (7.0, "7.0"),
        (205707.41, "205,707.41"),
        (0.0000012, "1.20e-06"),
        (float("nan"), "nan"),
        (dt.datetime(2024, 1, 3, 15, 50), "2024-01-03 15:50"),
        (dt.datetime(2024, 1, 3, 15, 50, 9), "2024-01-03 15:50:09"),
        ("text", "text"),
    ],
)
def test_verbatim(value, expected):
    assert fmt.verbatim(value) == expected


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (pl.Datetime("us"), "Datetime"),
        (pl.Datetime("ms", "UTC"), "Datetime (UTC)"),
        (pl.Duration("us"), "Duration"),
        (pl.Decimal(10, 2), "Decimal(10, 2)"),
        (pl.Enum(["a", "b"]), "Enum"),
        (pl.List(pl.Datetime("us")), "List(Datetime)"),
        (pl.Int64, "Int64"),
    ],
)
def test_dtype(dtype, expected):
    assert fmt.dtype(str(dtype)) == expected


def test_span_hides_rounding_errors():
    assert fmt.span(8.88e-16, 7.76) == "0 to 7.76"
    assert fmt.span(-2.5, 1e-15) == "-2.50 to 0"
    assert fmt.span(1e-9, 3e-9) == "1.00e-09 to 3.00e-09"
