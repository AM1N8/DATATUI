"""Column classification shared by every analyser.

Each analyser needs to know whether a column is numeric, categorical and so on.
Answering that in one place keeps the views consistent: a column listed as
categorical in the schema is also summarised and correlated as categorical.
"""

from __future__ import annotations

from enum import Enum

import polars as pl

__all__ = [
    "DataType",
    "classify",
    "classify_frame",
    "columns_of_kind",
    "count_unique",
    "numeric_values",
]


class DataType(Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    TEXT = "text"
    BOOLEAN = "boolean"
    UNKNOWN = "unknown"


# A string column is categorical when its values repeat heavily, or when it has
# only a handful of levels that each recur. The second rule matters for small
# files, where four cities over twenty rows is a 20% unique ratio.
MAX_UNIQUE_RATIO = 0.05
SMALL_LEVEL_COUNT = 20
SMALL_LEVEL_RATIO = 0.5


def count_unique(series: pl.Series) -> int:
    """Count distinct non-null values, including for dtypes Polars cannot hash."""
    values = series.drop_nulls()
    try:
        return values.n_unique()
    except (pl.exceptions.PolarsError, TypeError):
        return len({repr(value) for value in values.to_list()})


def _repeats_like_a_category(series: pl.Series) -> bool:
    count = len(series) - series.null_count()
    if count == 0:
        return False
    levels = count_unique(series)
    ratio = levels / count
    return ratio <= MAX_UNIQUE_RATIO or (levels <= SMALL_LEVEL_COUNT and ratio <= SMALL_LEVEL_RATIO)


def classify(series: pl.Series) -> DataType:
    dtype = series.dtype
    if dtype.is_numeric():
        return DataType.NUMERIC
    if dtype == pl.Boolean:
        return DataType.BOOLEAN
    if dtype.is_temporal():
        return DataType.DATETIME
    if isinstance(dtype, (pl.Categorical, pl.Enum)):
        return DataType.CATEGORICAL
    if dtype == pl.String:
        return DataType.CATEGORICAL if _repeats_like_a_category(series) else DataType.TEXT
    return DataType.UNKNOWN


def classify_frame(df: pl.DataFrame) -> dict[str, DataType]:
    return {name: classify(df[name]) for name in df.columns}


def columns_of_kind(kinds: dict[str, DataType], *wanted: DataType) -> list[str]:
    return [name for name, kind in kinds.items() if kind in wanted]


def numeric_values(series: pl.Series) -> pl.Series:
    """Return the finite values as floats, dropping nulls, NaN and infinities."""
    values = series.cast(pl.Float64).drop_nulls()
    return values.filter(values.is_finite())
