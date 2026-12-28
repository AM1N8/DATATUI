"""Outlier detection, one column at a time and across columns together."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

from .kinds import DataType, classify_frame, columns_of_kind

__all__ = [
    "MultivariateOutlierInfo",
    "OutlierDetector",
    "OutlierInfo",
    "detect_multivariate_outliers",
    "detect_outliers",
    "get_outlier_summary",
]

ZSCORE_THRESHOLD = 3.0
MAD_THRESHOLD = 3.5
IQR_FACTOR = 1.5
MAX_INDICES = 1000
MAX_EXAMPLES = 100
MAX_MULTIVARIATE_ROWS = 100_000


@dataclass
class OutlierInfo:
    """Outliers in one column. Indices are row numbers in the original data."""

    column_name: str
    total_count: int
    iqr_outliers: list[int] = field(default_factory=list)
    iqr_outlier_count: int = 0
    iqr_lower_bound: float = 0.0
    iqr_upper_bound: float = 0.0
    zscore_outliers: list[int] = field(default_factory=list)
    zscore_outlier_count: int = 0
    zscore_threshold: float = ZSCORE_THRESHOLD
    mad_outliers: list[int] = field(default_factory=list)
    mad_outlier_count: int = 0
    mad_threshold: float = MAD_THRESHOLD
    outlier_count: int = 0
    outlier_percentage: float = 0.0
    outlier_values: list[float] = field(default_factory=list)
    outlier_rows: list[int] = field(default_factory=list)


@dataclass
class MultivariateOutlierInfo:
    """Rows whose combination of values is unusual, most unusual first."""

    columns: list[str]
    total_count: int
    outlier_indices: list[int] = field(default_factory=list)
    outlier_scores: list[float] = field(default_factory=list)
    outlier_count: int = 0
    outlier_percentage: float = 0.0


class OutlierDetector:
    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.df = df
        self.total_rows = len(df)
        kinds = kinds if kinds is not None else classify_frame(df)
        self.numeric_columns = columns_of_kind(kinds, DataType.NUMERIC)

    def detect_all(
        self,
        zscore_threshold: float = ZSCORE_THRESHOLD,
        mad_threshold: float = MAD_THRESHOLD,
    ) -> dict[str, OutlierInfo]:
        return {
            name: self.detect_column(name, zscore_threshold, mad_threshold)
            for name in self.numeric_columns
        }

    def detect_column(
        self,
        column: str,
        zscore_threshold: float = ZSCORE_THRESHOLD,
        mad_threshold: float = MAD_THRESHOLD,
    ) -> OutlierInfo:
        # Nulls stay in place so that positions still match the original rows.
        values = self.df[column].cast(pl.Float64)
        values = pl.select(pl.when(values.is_finite()).then(values)).to_series()
        count = len(values) - values.null_count()
        info = OutlierInfo(
            column_name=column,
            total_count=count,
            zscore_threshold=zscore_threshold,
            mad_threshold=mad_threshold,
        )
        if count == 0:
            return info

        q1, q3 = values.quantile(0.25, "linear"), values.quantile(0.75, "linear")
        margin = IQR_FACTOR * (q3 - q1)
        info.iqr_lower_bound, info.iqr_upper_bound = float(q1 - margin), float(q3 + margin)
        # A yes/no flag stored as 0 and 1 has no outliers, however rare one side is.
        if values.drop_nulls().n_unique() <= 2:
            return info

        median = values.median()
        distance = (values - median).abs()
        iqr = (values < info.iqr_lower_bound) | (values > info.iqr_upper_bound)
        std = values.std() or 0.0
        zscore = _above((values - values.mean()).abs(), zscore_threshold * std)
        mad = _above(distance, mad_threshold * distance.median() / 0.6745)
        combined = (iqr | zscore | mad).fill_null(False)

        info.iqr_outliers, info.iqr_outlier_count = _positions(iqr)
        info.zscore_outliers, info.zscore_outlier_count = _positions(zscore)
        info.mad_outliers, info.mad_outlier_count = _positions(mad)
        info.outlier_count = int(combined.sum())
        info.outlier_percentage = info.outlier_count / count * 100

        extremes = (
            pl.DataFrame({"value": values, "distance": distance})
            .with_row_index("row")
            .filter(combined)
            .top_k(MAX_EXAMPLES, by="distance")
        )
        info.outlier_rows = extremes["row"].to_list()
        info.outlier_values = extremes["value"].to_list()
        return info

    def detect_multivariate_outliers(
        self,
        columns: list[str] | None = None,
        contamination: float | str = "auto",
        random_state: int = 42,
    ) -> MultivariateOutlierInfo:
        """Score rows with an isolation forest over several numeric columns.

        ``contamination="auto"`` lets the forest decide how many rows stand out.
        A fixed share would always flag that share, even in clean data.
        """
        columns = columns if columns is not None else self.numeric_columns
        rows = (
            self.df.select(pl.col(name).cast(pl.Float64) for name in columns)
            .with_row_index("__row")
            .filter(pl.all_horizontal(pl.col(name).is_finite() for name in columns))
            if columns
            else pl.DataFrame()
        )
        info = MultivariateOutlierInfo(columns=columns, total_count=len(rows))
        if len(rows) < 2:
            return info

        from sklearn.ensemble import IsolationForest

        forest = IsolationForest(contamination=contamination, random_state=random_state)
        scores = -forest.fit(rows.select(columns).to_numpy()).decision_function(
            rows.select(columns).to_numpy()
        )
        flagged = (
            pl.DataFrame({"row": rows["__row"], "score": scores})
            .filter(pl.col("score") > 0)
            .sort("score", descending=True)
        )
        info.outlier_count = len(flagged)
        info.outlier_percentage = len(flagged) / len(rows) * 100
        info.outlier_indices = flagged["row"].head(MAX_INDICES).to_list()
        info.outlier_scores = flagged["score"].head(MAX_INDICES).to_list()
        return info

    def get_outlier_summary(self, outliers: dict[str, OutlierInfo] | None = None) -> dict[str, Any]:
        outliers = outliers if outliers is not None else self.detect_all()
        affected = [name for name, info in outliers.items() if info.outlier_count]
        return {
            "total_numeric_columns": len(outliers),
            "columns_with_outliers": affected,
            "columns_with_outliers_count": len(affected),
            "total_outlier_detections": sum(info.outlier_count for info in outliers.values()),
            "high_outlier_columns": sorted(
                (
                    (name, info.outlier_percentage)
                    for name, info in outliers.items()
                    if info.outlier_percentage > 5
                ),
                key=lambda item: -item[1],
            ),
            "outliers_by_column": outliers,
        }


def _above(distance: pl.Series, limit: float) -> pl.Series:
    """Flag distances over a limit; a zero limit means no spread, so no outliers."""
    return distance > (limit if limit > 0 else float("inf"))


def _positions(mask: pl.Series) -> tuple[list[int], int]:
    positions = mask.fill_null(False).arg_true()
    return positions.head(MAX_INDICES).to_list(), len(positions)


def detect_outliers(df: pl.DataFrame) -> dict[str, OutlierInfo]:
    return OutlierDetector(df).detect_all()


def detect_multivariate_outliers(
    df: pl.DataFrame,
    columns: list[str] | None = None,
    contamination: float | str = "auto",
) -> MultivariateOutlierInfo:
    return OutlierDetector(df).detect_multivariate_outliers(columns, contamination)


def get_outlier_summary(df: pl.DataFrame) -> dict[str, Any]:
    return OutlierDetector(df).get_outlier_summary()
