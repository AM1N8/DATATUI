"""Descriptive statistics, with a summary shaped to each kind of column."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from .kinds import DataType, classify, classify_frame, count_unique, numeric_values

__all__ = [
    "CategoricalStats",
    "DatetimeStats",
    "NumericStats",
    "OtherStats",
    "StatisticsAnalyzer",
    "TextStats",
    "analyze_statistics",
    "get_statistics_summary",
]

TOP_VALUES = 10


@dataclass
class NumericStats:
    count: int
    null_count: int
    mean: float = 0.0
    median: float = 0.0
    mode: float | None = None
    std: float = 0.0
    variance: float = 0.0
    min: float = 0.0
    max: float = 0.0
    range: float = 0.0
    q25: float = 0.0
    q50: float = 0.0
    q75: float = 0.0
    iqr: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    cv: float = 0.0
    sum: float = 0.0
    zero_count: int = 0
    negative_count: int = 0
    positive_count: int = 0


@dataclass
class CategoricalStats:
    count: int
    null_count: int
    unique_count: int = 0
    mode: str | None = None
    mode_frequency: int = 0
    mode_percentage: float = 0.0
    top_values: list[tuple[str, int, float]] = field(default_factory=list)
    entropy: float = 0.0
    is_unique: bool = False


@dataclass
class DatetimeStats:
    count: int
    null_count: int
    min: Any = None
    max: Any = None
    range_days: float | None = None
    mode: Any = None
    unique_count: int = 0


@dataclass
class TextStats:
    count: int
    null_count: int
    unique_count: int = 0
    mode: str | None = None
    avg_length: float = 0.0
    min_length: int = 0
    max_length: int = 0
    empty_count: int = 0
    top_values: list[tuple[str, int, float]] = field(default_factory=list)


@dataclass
class OtherStats:
    """Lists, structs and other types that have no meaningful summary."""

    count: int
    null_count: int
    unique_count: int
    dtype: str


ColumnStats = NumericStats | CategoricalStats | DatetimeStats | TextStats | OtherStats


class StatisticsAnalyzer:
    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.df = df
        self.total_rows = len(df)
        self.kinds = kinds if kinds is not None else classify_frame(df)

    def analyze_all(self) -> dict[str, ColumnStats]:
        return {name: self.analyze_column(name) for name in self.df.columns}

    def analyze_column(self, column: str) -> ColumnStats:
        series = self.df[column]
        match self.kinds.get(column) or classify(series):
            case DataType.NUMERIC:
                return self._analyze_numeric(series)
            case DataType.DATETIME:
                return self._analyze_datetime(series)
            case DataType.CATEGORICAL | DataType.BOOLEAN:
                return self._analyze_categorical(series)
            case DataType.TEXT:
                return self._analyze_text(series)
            case _:
                return OtherStats(
                    count=len(series) - series.null_count(),
                    null_count=series.null_count(),
                    unique_count=count_unique(series),
                    dtype=str(series.dtype),
                )

    def _analyze_numeric(self, series: pl.Series) -> NumericStats:
        values = numeric_values(series)
        count = len(values)
        if count == 0:
            return NumericStats(count=0, null_count=len(series))

        mean = float(values.mean())
        # A single observation has no spread; Polars returns None for it.
        std = float(values.std() or 0.0)
        low, high = float(values.min()), float(values.max())
        q25, q50, q75 = (float(q) for q in values.quantile([0.25, 0.5, 0.75], "linear"))
        return NumericStats(
            count=count,
            null_count=len(series) - count,
            mean=mean,
            median=q50,
            mode=_mode(values),
            std=std,
            variance=std**2,
            min=low,
            max=high,
            range=high - low,
            q25=q25,
            q50=q50,
            q75=q75,
            iqr=q75 - q25,
            skewness=_finite(values.skew()) if count > 2 else 0.0,
            kurtosis=_finite(values.kurtosis()) if count > 3 else 0.0,
            cv=std / abs(mean) if mean else 0.0,
            sum=float(values.sum()),
            zero_count=int((values == 0).sum()),
            negative_count=int((values < 0).sum()),
            positive_count=int((values > 0).sum()),
        )

    def _analyze_categorical(self, series: pl.Series) -> CategoricalStats:
        values = series.drop_nulls().cast(pl.String)
        count, null_count = len(values), series.null_count()
        if count == 0:
            return CategoricalStats(count=0, null_count=null_count)

        frequencies = _frequencies(values)
        shares = frequencies["count"] / count
        top = _top_values(frequencies, count)
        mode, mode_frequency, mode_percentage = top[0]
        return CategoricalStats(
            count=count,
            null_count=null_count,
            unique_count=len(frequencies),
            mode=mode,
            mode_frequency=mode_frequency,
            mode_percentage=mode_percentage,
            top_values=top,
            entropy=abs(float(-(shares * shares.log(2)).sum())),
            is_unique=len(frequencies) == count,
        )

    def _analyze_datetime(self, series: pl.Series) -> DatetimeStats:
        values = series.drop_nulls()
        count, null_count = len(values), series.null_count()
        if count == 0:
            return DatetimeStats(count=0, null_count=null_count)

        low, high = values.min(), values.max()
        try:
            range_days = (high - low).total_seconds() / 86_400
        except TypeError:  # times of day cannot be subtracted
            range_days = None
        return DatetimeStats(
            count=count,
            null_count=null_count,
            min=low,
            max=high,
            range_days=range_days,
            mode=_mode(values),
            unique_count=values.n_unique(),
        )

    def _analyze_text(self, series: pl.Series) -> TextStats:
        values = series.drop_nulls()
        count, null_count = len(values), series.null_count()
        if count == 0:
            return TextStats(count=0, null_count=null_count)

        lengths = values.str.len_chars()
        frequencies = _frequencies(values)
        top = _top_values(frequencies, count)
        return TextStats(
            count=count,
            null_count=null_count,
            unique_count=len(frequencies),
            mode=top[0][0],
            avg_length=float(lengths.mean()),
            min_length=int(lengths.min()),
            max_length=int(lengths.max()),
            empty_count=int((lengths == 0).sum()),
            top_values=top,
        )

    def get_summary(self) -> dict[str, Any]:
        statistics = self.analyze_all()

        def names(kind: type) -> list[str]:
            return [name for name, stats in statistics.items() if isinstance(stats, kind)]

        return {
            "total_columns": len(statistics),
            "numeric_columns": names(NumericStats),
            "categorical_columns": names(CategoricalStats),
            "datetime_columns": names(DatetimeStats),
            "text_columns": names(TextStats),
            "other_columns": names(OtherStats),
            "statistics": statistics,
        }


def _finite(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(value) else 0.0


def _frequencies(values: pl.Series) -> pl.DataFrame:
    """Count values, most common first; ties break by value so output is stable."""
    return (
        values.alias("value")
        .value_counts(name="count")
        .sort(["count", "value"], descending=[True, False])
    )


def _top_values(frequencies: pl.DataFrame, total: int) -> list[tuple[str, int, float]]:
    return [
        (str(value), int(count), count / total * 100)
        for value, count in frequencies.head(TOP_VALUES).iter_rows()
    ]


def _mode(values: pl.Series) -> Any:
    """The most common value, or None when nothing repeats."""
    value, count = _frequencies(values).row(0)
    return value if count > 1 or len(values) == 1 else None


def analyze_statistics(df: pl.DataFrame) -> dict[str, ColumnStats]:
    return StatisticsAnalyzer(df).analyze_all()


def get_statistics_summary(df: pl.DataFrame) -> dict[str, Any]:
    return StatisticsAnalyzer(df).get_summary()
