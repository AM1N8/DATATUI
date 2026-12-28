"""Association between columns, using a measure suited to each pair of types.

=====================  =====================================
numeric and numeric    Pearson (linear), Spearman (monotonic)
category and category  Cramér's V
numeric and yes/no     point-biserial
numeric and category   correlation ratio
=====================  =====================================
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from datatui.formatting import signed

from .kinds import DataType, classify_frame, columns_of_kind, count_unique

__all__ = [
    "METHODS",
    "METHOD_LABELS",
    "CorrelationAnalyzer",
    "CorrelationPair",
    "analyze_correlations",
    "get_correlation_matrix",
    "get_top_correlations",
    "strength_label",
    "strength_text",
    "trend_line",
]

METHODS = ("pearson", "spearman", "cramers_v", "mixed")

METHOD_LABELS = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "cramers_v": "Cramér's V",
    "point_biserial": "point-biserial",
    "correlation_ratio": "correlation ratio",
}

# Beyond this, a contingency table is mostly empty cells and says nothing useful.
MAX_LEVELS = 100


@dataclass
class CorrelationPair:
    column1: str
    column2: str
    correlation: float
    #: One of the keys of METHOD_LABELS.
    method: str
    p_value: float | None = None


Pairs = dict[tuple[str, str], CorrelationPair]


def strength_text(pair: CorrelationPair) -> str:
    """Show a sign only for measures that have a direction."""
    if pair.method in ("cramers_v", "correlation_ratio"):
        return f"{pair.correlation:.2f}"
    return signed(pair.correlation)


def strength_label(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 0.8:
        return "very strong"
    if magnitude >= 0.6:
        return "strong"
    if magnitude >= 0.4:
        return "moderate"
    if magnitude >= 0.2:
        return "weak"
    return "negligible"


class CorrelationAnalyzer:
    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.total_rows = len(df)
        kinds = kinds if kinds is not None else classify_frame(df)
        self.numeric_columns = columns_of_kind(kinds, DataType.NUMERIC)
        self.categorical_columns = [
            name
            for name in columns_of_kind(kinds, DataType.CATEGORICAL, DataType.BOOLEAN)
            if 2 <= count_unique(df[name]) <= MAX_LEVELS
        ]
        # Non-finite values become null, which every pairwise measure skips.
        numeric = (pl.col(name).cast(pl.Float64) for name in self.numeric_columns)
        self.df = df.select(
            *(pl.when(column.is_finite()).then(column) for column in numeric),
            *(pl.col(name).cast(pl.String) for name in self.categorical_columns),
        )
        self._cache: dict[str, Pairs] = {}

    def pairs(self, method: str) -> Pairs:
        """Return every pair for one of :data:`METHODS`, computed once."""
        if method not in self._cache:
            match method:
                case "pearson" | "spearman":
                    self._cache[method] = self._numeric_pairs(method)
                case "cramers_v":
                    found = (self._cramers_v(a, b) for a, b in self._category_pairs())
                    self._cache[method] = _by_columns(found)
                case "mixed":
                    found = (
                        self._numeric_by_category(number, category)
                        for number in self.numeric_columns
                        for category in self.categorical_columns
                    )
                    self._cache[method] = _by_columns(found)
                case _:
                    raise ValueError(f"Unknown correlation method: {method}")
        return self._cache[method]

    def _category_pairs(self) -> Iterable[tuple[str, str]]:
        return combinations(self.categorical_columns, 2)

    def analyze_all(self) -> dict[str, Any]:
        return {
            **{method: self.pairs(method) for method in METHODS},
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
        }

    def _numeric_pairs(self, method: str) -> Pairs:
        names = list(combinations(self.numeric_columns, 2))
        if not names:
            return {}
        # One query lets Polars run every pair in parallel.
        row = self.df.select(
            expression
            for index, (a, b) in enumerate(names)
            for expression in (
                pl.corr(a, b, method=method).alias(f"r{index}"),
                (pl.col(a).is_not_null() & pl.col(b).is_not_null()).sum().alias(f"n{index}"),
            )
        ).row(0)

        found = []
        for (a, b), value, count in zip(names, row[::2], row[1::2], strict=True):
            if value is None or not math.isfinite(value):
                continue
            value = max(-1.0, min(1.0, float(value)))
            found.append(CorrelationPair(a, b, value, method, _correlation_p_value(value, count)))
        return _by_columns(found)

    def _cramers_v(self, first: str, second: str) -> CorrelationPair | None:
        observed = self._contingency(first, second)
        smallest = min(observed.shape) - 1
        if smallest < 1:
            return None
        total = observed.sum()
        expected = observed.sum(axis=1, keepdims=True) @ observed.sum(axis=0, keepdims=True) / total
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        freedom = (observed.shape[0] - 1) * (observed.shape[1] - 1)
        value = min(1.0, math.sqrt(chi2 / (total * smallest)))
        return CorrelationPair(
            first, second, value, "cramers_v", float(stats.chi2.sf(chi2, freedom))
        )

    def _contingency(self, first: str, second: str) -> np.ndarray:
        counts = self.df.select(first, second).drop_nulls().group_by(first, second).len("__n")
        if len(counts) == 0:
            return np.zeros((0, 0))
        table = counts.pivot(on=second, index=first, values="__n").fill_null(0)
        return table.drop(first).to_numpy().astype(float)

    def _numeric_by_category(self, number: str, category: str) -> CorrelationPair | None:
        groups = (
            self.df.select(number, category)
            .drop_nulls()
            .group_by(category)
            .agg(
                pl.len().alias("__n"),
                pl.col(number).mean().alias("__mean"),
                pl.col(number).var(ddof=0).alias("__var"),
            )
            .sort(category)
        )
        count, levels = int(groups["__n"].sum()), len(groups)
        if levels < 2 or count <= levels:
            return None
        sizes, means = groups["__n"].to_numpy(), groups["__mean"].to_numpy()
        between = float((sizes * (means - np.average(means, weights=sizes)) ** 2).sum())
        within = float((sizes * groups["__var"].to_numpy()).sum())
        if between + within <= 0:
            return None
        eta = math.sqrt(between / (between + within))

        if levels == 2:
            # With two groups the correlation ratio is |r|. The sign says which
            # group is higher, taking the levels in alphabetical order.
            value = math.copysign(eta, means[1] - means[0])
            return CorrelationPair(
                number, category, value, "point_biserial", _correlation_p_value(value, count)
            )
        if within == 0:
            p_value = 0.0
        else:
            f_value = (between / (levels - 1)) / (within / (count - levels))
            p_value = float(stats.f.sf(f_value, levels - 1, count - levels))
        return CorrelationPair(number, category, eta, "correlation_ratio", p_value)

    def get_correlation_matrix(self, method: str = "pearson") -> dict[str, Any]:
        """Square matrix of a method; undefined cells, as for constants, are None."""
        columns = self.categorical_columns if method == "cramers_v" else self.numeric_columns
        pairs = self.pairs(method)

        def cell(a: str, b: str) -> float | None:
            if a == b:
                return 1.0
            pair = pairs.get((a, b)) or pairs.get((b, a))
            return pair.correlation if pair else None

        return {"columns": columns, "matrix": [[cell(a, b) for b in columns] for a in columns]}

    def get_top_correlations(
        self,
        n: int | None = 10,
        min_correlation: float = 0.0,
        methods: Iterable[str] = METHODS,
    ) -> list[CorrelationPair]:
        """Strongest pairs, listing each pair once under its strongest measure."""
        best: Pairs = {}
        for method in methods:
            for key, pair in self.pairs(method).items():
                current = best.get(key)
                if current is None or abs(pair.correlation) > abs(current.correlation):
                    best[key] = pair
        strong = [pair for pair in best.values() if abs(pair.correlation) >= min_correlation]
        strong.sort(key=lambda pair: (-abs(pair.correlation), pair.column1, pair.column2))
        return strong[:n]


def _by_columns(pairs: Iterable[CorrelationPair | None]) -> Pairs:
    return {(pair.column1, pair.column2): pair for pair in pairs if pair is not None}


def _correlation_p_value(value: float, count: int) -> float | None:
    """Two-sided p-value for r = 0, from the t distribution."""
    if count < 3:
        return None
    if abs(value) >= 1.0:
        return 0.0
    statistic = value * math.sqrt((count - 2) / (1 - value**2))
    return float(2 * stats.t.sf(abs(statistic), count - 2))


def trend_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
    """Least-squares slope, intercept and r, or None when no line can be fitted."""
    x_scale, y_scale = float(np.abs(x).max(initial=0)), float(np.abs(y).max(initial=0))
    if len(x) < 3 or x.min() == x.max() or not y_scale:
        return None
    # Scaling to [-1, 1] first keeps the squares of huge values from overflowing.
    result = stats.linregress(x / x_scale, y / y_scale)
    slope, intercept = result.slope * y_scale / x_scale, result.intercept * y_scale
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    return slope, intercept, float(np.nan_to_num(result.rvalue))


def analyze_correlations(df: pl.DataFrame) -> dict[str, Any]:
    return CorrelationAnalyzer(df).analyze_all()


def get_correlation_matrix(df: pl.DataFrame, method: str = "pearson") -> dict[str, Any]:
    return CorrelationAnalyzer(df).get_correlation_matrix(method)


def get_top_correlations(
    df: pl.DataFrame, n: int = 10, min_correlation: float = 0.5
) -> list[CorrelationPair]:
    return CorrelationAnalyzer(df).get_top_correlations(n, min_correlation)
