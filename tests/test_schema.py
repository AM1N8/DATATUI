import datetime as dt

import polars as pl
import pytest

from datatui.core.kinds import DataType, classify, count_unique, numeric_values
from datatui.core.schema import (
    Cardinality,
    SchemaDetector,
    SemanticType,
    detect_schema,
    get_schema_summary,
    name_tokens,
)


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pl.Series([1, 2, 3]), DataType.NUMERIC),
        (pl.Series([1.5, None]), DataType.NUMERIC),
        (pl.Series([1, 2]).cast(pl.Decimal(10, 2)), DataType.NUMERIC),
        (pl.Series([True, False]), DataType.BOOLEAN),
        (pl.Series([dt.date(2024, 1, 1)]), DataType.DATETIME),
        (pl.Series([dt.time(8, 30)]), DataType.DATETIME),
        (pl.Series([dt.timedelta(days=1)]), DataType.DATETIME),
        (pl.Series(["a", "b"]).cast(pl.Categorical), DataType.CATEGORICAL),
        (pl.Series(["red", "blue"] * 10), DataType.CATEGORICAL),
        (pl.Series([f"name {i}" for i in range(50)]), DataType.TEXT),
        (pl.Series([[1, 2], [3]]), DataType.UNKNOWN),
        (pl.Series([{"a": 1}]), DataType.UNKNOWN),
        (pl.Series([None, None]), DataType.UNKNOWN),
    ],
)
def test_classify(series, expected):
    assert classify(series) is expected


def test_few_repeating_levels_are_categorical_in_small_files():
    cities = pl.Series(["NYC", "LA", "SF", "NYC", "LA", "SF", "NYC", "LA"])
    assert classify(cities) is DataType.CATEGORICAL


def test_numeric_values_drops_everything_that_is_not_finite():
    series = pl.Series([1.0, None, float("nan"), float("inf"), float("-inf"), 2.0])
    assert numeric_values(series).to_list() == [1.0, 2.0]


def test_count_unique_handles_nested_values():
    assert count_unique(pl.Series([{"a": 1}, {"a": 1}, {"a": 2}])) == 2


def test_name_tokens_split_snake_and_camel_case():
    assert name_tokens("Loan_ID") == {"loan", "id"}
    assert name_tokens("userId") == {"user", "id"}
    assert name_tokens("HTTPServer") == {"http", "server"}


def semantic_of(name, values):
    return detect_schema(pl.DataFrame({name: values}))[name].semantic_type


@pytest.mark.parametrize("name", ["width", "paid", "latency", "plate", "generated", "corporate"])
def test_numeric_names_that_merely_contain_a_keyword_are_ignored(name):
    assert semantic_of(name, [1, 2, 3]) is SemanticType.NONE


@pytest.mark.parametrize("name", ["description", "hotel", "trip", "recipe"])
def test_text_names_that_merely_contain_a_keyword_are_ignored(name):
    assert semantic_of(name, ["alpha", "beta", "gamma"]) is SemanticType.NONE


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("user_id", [1, 2, 3], SemanticType.ID),
        ("User_ID", ["U1", "U2", "U3"], SemanticType.ID),
        ("contact", ["a@b.com", "c@d.org"], SemanticType.EMAIL),
        ("homepage", ["https://a.io", "http://b.io"], SemanticType.URL),
        ("host", ["10.0.0.1", "192.168.1.20"], SemanticType.IP_ADDRESS),
        ("code", ["90210", "10001-1234"], SemanticType.ZIPCODE),
        ("line", ["+1 (555) 123-4567", "267-243-9490x035"], SemanticType.PHONE),
        ("unit_price", [9.99, 1200.0], SemanticType.CURRENCY),
        ("latitude", [33.5, -7.6], SemanticType.COORDINATE),
        ("battery_pct", [0, 55, 100], SemanticType.PERCENTAGE),
        ("lat", [3000.0, 4000.0], SemanticType.NONE),
        ("when", ["2024-01-02", "2024-01-03"], SemanticType.NONE),
        ("host", ["999.1.1.1", "300.2.2.2"], SemanticType.NONE),
    ],
)
def test_semantic_type(name, values, expected):
    assert semantic_of(name, values) is expected


def test_cardinality_levels():
    detect = SchemaDetector(pl.DataFrame({"a": [1]}))._detect_cardinality
    assert detect(0, 0) is Cardinality.CONSTANT
    assert detect(1, 1) is Cardinality.CONSTANT
    assert detect(10, 10) is Cardinality.UNIQUE
    assert detect(6, 10) is Cardinality.HIGH
    assert detect(2, 10) is Cardinality.MEDIUM
    assert detect(1, 100) is Cardinality.CONSTANT
    assert detect(5, 100) is Cardinality.LOW


def test_summary_counts_and_flags_constant_columns():
    df = pl.DataFrame({"n": [1, None, 3], "k": [7, 7, 7], "flag": [True, False, True]})
    summary = get_schema_summary(df)
    assert summary["type_distribution"] == {"numeric": 2, "boolean": 1}
    assert summary["columns_with_nulls"] == 1
    assert summary["constant_columns"] == ["k"]
    assert summary["columns"]["n"].null_percentage == pytest.approx(100 / 3)


def test_empty_frame():
    summary = get_schema_summary(pl.DataFrame({"a": [], "b": []}))
    assert summary["total_rows"] == 0
    assert summary["columns"]["a"].null_percentage == 0.0
