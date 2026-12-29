"""One entry point to every analysis, computing each result at most once."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, TypeVar

import polars as pl

from .correlations import METHODS, CorrelationAnalyzer
from .distributions import DistributionAnalyzer
from .insights import Finding, find_insights
from .kinds import classify_frame
from .loader import is_duplicate_name, is_unnamed
from .missing import GapCause, MissingAnalyzer
from .outliers import MAX_MULTIVARIATE_ROWS, OutlierDetector
from .schema import Cardinality, SchemaDetector, SemanticType
from .statistics import StatisticsAnalyzer

__all__ = ["DEFAULT_BINS", "AnalysisResult", "DataAnalyzer", "analyze_dataset"]

DEFAULT_BINS = 30

T = TypeVar("T")


@dataclass
class AnalysisResult:
    dataset_name: str
    total_rows: int
    total_columns: int
    memory_mb: float
    analysis_time_seconds: float
    quality: dict[str, Any]
    insights: list[Finding]
    schema: dict[str, Any]
    statistics: dict[str, Any]
    missing: dict[str, Any]
    outliers: dict[str, Any]
    correlations: dict[str, Any]
    distributions: dict[str, Any]


class DataAnalyzer:
    """Analyse a frame, caching each result.

    The TUI asks for results from several worker threads at once. Each result has
    its own lock, so a second request waits for the first instead of repeating it.
    """

    def __init__(self, df: pl.DataFrame, dataset_name: str = "Dataset"):
        self.df = df
        self.dataset_name = dataset_name
        self.total_rows = len(df)
        self.total_columns = df.width
        self._cache: dict[Any, Any] = {}
        self._guard = threading.Lock()
        self._locks: dict[Any, Any] = defaultdict(threading.RLock)

    def _once(self, key: Any, compute: Callable[[], T]) -> T:
        with self._guard:
            lock = self._locks[key]
        with lock:
            if key not in self._cache:
                self._cache[key] = compute()
            return self._cache[key]

    @property
    def kinds(self):
        return self._once("kinds", lambda: classify_frame(self.df))

    def analyze_all(
        self, skip_multivariate_outliers: bool = False, bins: int = DEFAULT_BINS
    ) -> AnalysisResult:
        started = time.perf_counter()
        results = {
            "schema": self.analyze_schema(),
            "statistics": self.analyze_statistics(),
            "missing": self.analyze_missing(),
            "outliers": self.analyze_outliers(skip_multivariate=skip_multivariate_outliers),
            "correlations": self.analyze_correlations(),
            "distributions": self.analyze_distributions(bins),
            "quality": self.get_data_quality_score(),
            "insights": self.get_insights(),
        }
        return AnalysisResult(
            dataset_name=self.dataset_name,
            total_rows=self.total_rows,
            total_columns=self.total_columns,
            memory_mb=results["schema"]["total_memory_mb"],
            analysis_time_seconds=time.perf_counter() - started,
            **results,
        )

    def analyze_schema(self) -> dict[str, Any]:
        return self._once(
            "schema", lambda: SchemaDetector(self.df, self.kinds).get_schema_summary()
        )

    def analyze_statistics(self) -> dict[str, Any]:
        return self._once(
            "statistics", lambda: StatisticsAnalyzer(self.df, self.kinds).get_summary()
        )

    def analyze_missing(self) -> dict[str, Any]:
        return self._once("missing", self._missing.analyze_missing)

    def missing_matrix(self, buckets: int = 100) -> dict[str, list[float]]:
        return self._once(
            ("missing_matrix", buckets), lambda: self._missing.missing_matrix(buckets)
        )

    @cached_property
    def _missing(self) -> MissingAnalyzer:
        return MissingAnalyzer(self.df, self.kinds)

    def missing_type(self, column: str) -> str:
        """Whether the gaps in a column look random (mcar) or follow another (mar)."""
        info = self.analyze_missing()["columns"][column]
        if info.missing_count in (0, info.total_count):
            return "all_missing" if info.missing_count else "no_missing"
        return "mar" if self.gap_cause(column) else "mcar"

    def gap_cause(self, column: str) -> GapCause | None:
        """The column that best predicts where this one is empty, if any does."""
        return self._once(("gap_cause", column), lambda: self._missing.gap_cause(column))

    def analyze_outliers(self, skip_multivariate: bool = False) -> dict[str, Any]:
        """Return outliers per column and, unless skipped, across columns.

        ``multivariate`` is None when it was skipped, when fewer than two columns
        qualify, or when the file is too long to score interactively.
        """
        detector = OutlierDetector(self.df, self.kinds)
        univariate = self._once("outliers", detector.detect_all)
        multivariate = None
        if not skip_multivariate and self.total_rows <= MAX_MULTIVARIATE_ROWS:
            multivariate = self._once("multivariate", self._multivariate_outliers)
        return {
            "univariate": univariate,
            "multivariate": multivariate,
            "summary": detector.get_outlier_summary(univariate),
        }

    def _multivariate_outliers(self):
        """Compare rows on real measurements, leaving out ids, constants and sparse columns."""
        columns = [
            name
            for name, column in self.analyze_schema()["columns"].items()
            if name in self.analyze_outliers(skip_multivariate=True)["univariate"]
            and column.semantic_type is not SemanticType.ID
            and column.cardinality is not Cardinality.CONSTANT
            and column.null_percentage < 50
        ]
        if len(columns) < 2:
            return None
        return OutlierDetector(self.df, self.kinds).detect_multivariate_outliers(columns)

    def analyze_correlations(self) -> dict[str, Any]:
        def compute() -> dict[str, Any]:
            analyzer = CorrelationAnalyzer(self.df, self.kinds)
            return {
                **{method: list(analyzer.pairs(method).values()) for method in METHODS},
                "top_correlations": analyzer.get_top_correlations(n=None),
                "correlation_matrix": analyzer.get_correlation_matrix("pearson"),
                "spearman_matrix": analyzer.get_correlation_matrix("spearman"),
                "cramers_v_matrix": analyzer.get_correlation_matrix("cramers_v"),
                "numeric_columns": analyzer.numeric_columns,
                "categorical_columns": analyzer.categorical_columns,
            }

        return self._once("correlations", compute)

    def analyze_distributions(self, bins: int = DEFAULT_BINS) -> dict[str, Any]:
        def compute() -> dict[str, Any]:
            analyzer = DistributionAnalyzer(self.df, self.kinds)
            distributions = analyzer.analyze_all(bins)
            return {
                "distributions": distributions,
                "summary": analyzer.get_distribution_summary(distributions),
            }

        return self._once(("distributions", bins), compute)

    def count_duplicate_rows(self) -> int | None:
        """Count rows that repeat an earlier one, or None for unhashable dtypes."""

        def compute() -> int | None:
            if self.total_rows == 0 or self.total_columns == 0:
                return 0
            try:
                return self.total_rows - self.df.n_unique()
            except (pl.exceptions.PolarsError, TypeError):
                return None

        return self._once("duplicates", compute)

    def get_insights(self) -> list[Finding]:
        return self._once(
            "insights",
            lambda: find_insights(
                self.analyze_schema(),
                self.analyze_missing(),
                self.analyze_outliers(skip_multivariate=True),
                self.analyze_correlations(),
                self.analyze_distributions(),
                self.count_duplicate_rows(),
                self.gap_cause,
            ),
        )

    def get_column_analysis(self, column: str) -> dict[str, Any]:
        """Gather everything known about one column."""
        if column not in self.df.columns:
            raise KeyError(column)
        correlations = self.analyze_correlations()["top_correlations"]
        return {
            "column_name": column,
            "schema": self.analyze_schema()["columns"][column],
            "statistics": self.analyze_statistics()["statistics"][column],
            "missing": self.analyze_missing()["columns"][column],
            "missing_type": self.missing_type(column),
            "outliers": self.analyze_outliers(skip_multivariate=True)["univariate"].get(column),
            "distribution": self.analyze_distributions()["distributions"].get(column),
            "correlations": [
                pair for pair in correlations if column in (pair.column1, pair.column2)
            ],
        }

    def get_data_quality_score(self) -> dict[str, Any]:
        """Grade the data from 0 to 100 on four aspects.

        ============  ======  ===============================================
        completeness  40%     mean of filled cells and fully filled rows
        uniqueness    20%     share of rows that are not duplicates
        outliers      20%     share of numeric values within normal bounds
        schema        20%     minus 10 per unnamed, repeated or constant column
        ============  ======  ===============================================
        """
        missing = self.analyze_missing()
        outliers = self.analyze_outliers(skip_multivariate=True)["univariate"]
        duplicates = self.count_duplicate_rows() or 0
        constant = self.analyze_schema()["constant_columns"] if self.total_rows > 1 else []

        filled = 100 - missing["overall_missing_percentage"]
        completeness = (filled + missing["complete_rows_percentage"]) / 2
        uniqueness = 100 - (duplicates / self.total_rows * 100 if self.total_rows else 0)
        outlier_share = (
            sum(info.outlier_percentage for info in outliers.values()) / len(outliers)
            if outliers
            else 0.0
        )
        unnamed = sum(1 for name in self.df.columns if is_unnamed(name))
        repeated = sum(1 for name in self.df.columns if is_duplicate_name(name))
        schema = max(0, 100 - 10 * (unnamed + repeated + len(constant)))

        overall = (
            0.4 * completeness + 0.2 * uniqueness + 0.2 * (100 - outlier_share) + 0.2 * schema
            if self.total_rows and self.total_columns
            else 0.0
        )
        return {
            "overall_score": round(overall, 2),
            "quality_rating": _rating(overall),
            "completeness_score": round(completeness, 2),
            "uniqueness_score": round(uniqueness, 2),
            "outlier_score": round(100 - outlier_share, 2),
            "schema_score": round(schema, 2),
            "issues": {
                "missing_percentage": missing["overall_missing_percentage"],
                "duplicate_rows": duplicates,
                "average_outlier_percentage": round(outlier_share, 2),
                "duplicate_columns": repeated,
                "unnamed_columns": unnamed,
                "constant_columns": len(constant),
            },
        }


def _rating(score: float) -> str:
    if score >= 90:
        return "excellent"
    if score >= 75:
        return "good"
    if score >= 60:
        return "fair"
    return "poor"


def analyze_dataset(
    df: pl.DataFrame, dataset_name: str = "Dataset", skip_multivariate_outliers: bool = False
) -> AnalysisResult:
    return DataAnalyzer(df, dataset_name).analyze_all(skip_multivariate_outliers)
