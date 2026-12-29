"""Missing values: how many, where, and which columns go missing together."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import polars as pl

from .kinds import DataType, classify_frame

__all__ = [
    "ColumnMissingInfo",
    "GapCause",
    "MissingAnalyzer",
    "MissingPattern",
    "analyze_missing",
    "detect_missing_type",
    "get_missing_summary",
]

# Correlation between two missingness masks above which one explains the other.
RELATED_THRESHOLD = 0.5
# The same for values, which predict gaps less sharply than other gaps do.
CAUSE_THRESHOLD = 0.2
# Standard errors a cause must clear, so that small files do not invent one.
CAUSE_CERTAINTY = 4.0
CAUSE_SAMPLE = 50_000


@dataclass
class ColumnMissingInfo:
    column_name: str
    missing_count: int
    present_count: int
    missing_percentage: float
    total_count: int


@dataclass
class MissingPattern:
    columns: list[str]
    count: int
    percentage: float


@dataclass
class GapCause:
    """The column that best predicts where another one is empty."""

    column: str
    #: From 0 to 1, where 1 means the gaps are fully determined.
    strength: float
    #: "values" when what the column holds matters, "gaps" when both are empty together.
    through: str


class MissingAnalyzer:
    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.df = df
        self.kinds = kinds if kinds is not None else classify_frame(df)
        self.total_rows = len(df)

    def analyze_missing(self) -> dict[str, Any]:
        columns = self._analyze_columns()
        incomplete = [name for name, info in columns.items() if info.missing_count]
        total_missing = sum(info.missing_count for info in columns.values())
        total_cells = self.total_rows * self.df.width
        complete_rows = self._count_complete_rows(incomplete)
        return {
            "columns": columns,
            "total_missing_values": total_missing,
            "total_cells": total_cells,
            "overall_missing_percentage": _percent(total_missing, total_cells),
            "columns_with_missing": incomplete,
            "columns_count": self.df.width,
            "complete_rows": complete_rows,
            "complete_rows_percentage": _percent(complete_rows, self.total_rows, empty=100.0),
            "incomplete_rows": self.total_rows - complete_rows,
            "patterns": self._detect_patterns(incomplete),
            "related": self.related_columns(incomplete),
        }

    def _analyze_columns(self) -> dict[str, ColumnMissingInfo]:
        return {
            name: ColumnMissingInfo(
                column_name=name,
                missing_count=missing,
                present_count=self.total_rows - missing,
                missing_percentage=_percent(missing, self.total_rows),
                total_count=self.total_rows,
            )
            for name in self.df.columns
            for missing in (self.df[name].null_count(),)
        }

    def _null_mask(self, columns: list[str]) -> pl.DataFrame:
        return self.df.select(pl.col(name).is_null() for name in columns)

    def _detect_patterns(self, columns: list[str], limit: int = 20) -> list[MissingPattern]:
        if not columns:
            return []
        groups = (
            self._null_mask(columns)
            .group_by(columns)
            .len("__rows")
            .filter(pl.any_horizontal(columns))
            .sort(["__rows", *columns], descending=True)
            .head(limit)
        )
        return [
            MissingPattern(
                columns=[name for name, missing in zip(columns, flags, strict=True) if missing],
                count=count,
                percentage=_percent(count, self.total_rows),
            )
            for *flags, count in groups.iter_rows()
        ]

    def _count_complete_rows(self, incomplete: list[str]) -> int:
        if not incomplete:
            return self.total_rows
        return int(
            self.df.select(
                pl.all_horizontal(pl.col(name).is_not_null() for name in incomplete).sum()
            ).item()
        )

    def missing_matrix(self, buckets: int = 100) -> dict[str, list[float]]:
        """Share of missing values per column in consecutive slices of the file.

        Unlike a sample of the first rows, this shows gaps wherever they occur.
        """
        if self.total_rows == 0 or self.df.width == 0:
            return {name: [] for name in self.df.columns}
        buckets = max(1, min(buckets, self.total_rows))
        position = pl.int_range(pl.len()) * buckets // self.total_rows
        shares = (
            self._null_mask(self.df.columns)
            .group_by(position.alias("__bucket"), maintain_order=True)
            .agg(pl.col(name).mean() for name in self.df.columns)
        )
        return {name: shares[name].to_list() for name in self.df.columns}

    def get_correlation_with_missing(self, target_column: str) -> dict[str, float]:
        """Correlate where the target is missing with where other columns are."""
        if target_column not in self.df.columns:
            return {}
        others = [
            name for name in self.df.columns if name != target_column and self.df[name].null_count()
        ]
        return self._mask_correlations(target_column, others)

    def _mask_correlations(self, target: str, others: list[str]) -> dict[str, float]:
        if not others:
            return {}
        mask = self._null_mask([target, *others]).cast(pl.Float64)
        row = mask.select(pl.corr(target, name).alias(name) for name in others).row(0)
        return {
            name: float(value)
            for name, value in zip(others, row, strict=True)
            if value is not None and value == value
        }

    def related_columns(self, columns: list[str]) -> list[tuple[str, str, float]]:
        """Pairs of columns whose gaps coincide, strongest first."""
        pairs = []
        for index, name in enumerate(columns):
            for other, value in self._mask_correlations(name, columns[index + 1 :]).items():
                if abs(value) > RELATED_THRESHOLD:
                    pairs.append((name, other, value))
        return sorted(pairs, key=lambda pair: -abs(pair[2]))

    def gap_cause(self, column: str) -> GapCause | None:
        """Find the column that best predicts where this one is empty.

        Numbers are compared by rank, categories by how much the share of gaps
        differs between them, and gaps with gaps. Large files are sampled.
        """
        if not 0 < self.df[column].null_count() < self.total_rows:
            return None
        sample, ranks = self._evidence
        gaps = sample[column].is_null().cast(pl.Float64)
        strengths = _by_rank(gaps, ranks) | {
            name: _by_group(gaps, sample[name])
            for name, kind in self.kinds.items()
            if kind in (DataType.CATEGORICAL, DataType.BOOLEAN)
        }
        causes = [
            GapCause(name, strength, "values")
            for name, strength in strengths.items()
            if name != column
            and strength >= CAUSE_THRESHOLD
            and strength * (len(sample) - sample[name].null_count()) ** 0.5 > CAUSE_CERTAINTY
        ]
        causes += [
            GapCause(name, abs(value), "gaps")
            for name, value in self.get_correlation_with_missing(column).items()
            if abs(value) > RELATED_THRESHOLD
        ]
        # On a tie, values explain more than a second column with the same gaps.
        return max(
            causes, key=lambda c: (round(c.strength, 2), c.through == "values"), default=None
        )

    @cached_property
    def _evidence(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Rows to compare gaps against, and the ranks of their numbers."""
        sample = self.df
        if len(sample) > CAUSE_SAMPLE:
            sample = sample.sample(CAUSE_SAMPLE, seed=0)
        numeric = [name for name, kind in self.kinds.items() if kind is DataType.NUMERIC]
        return sample, sample.select(pl.col(name).rank() for name in numeric)

    def missing_type(self, column: str) -> str:
        """Suggest why a column has gaps: ``mar`` when other columns predict them.

        This is a hint, not a proof. MNAR cannot be told apart from the data alone.
        """
        missing = self.df[column].null_count()
        if missing == 0:
            return "no_missing"
        if missing == self.total_rows:
            return "all_missing"
        return "mar" if self.gap_cause(column) else "mcar"

    def get_missing_summary(self) -> dict[str, Any]:
        analysis = self.analyze_missing()
        ranked = sorted(
            ((name, info.missing_percentage) for name, info in analysis["columns"].items()),
            key=lambda item: -item[1],
        )
        return {
            "overall_missing_percentage": analysis["overall_missing_percentage"],
            "complete_rows_percentage": analysis["complete_rows_percentage"],
            "columns_with_missing_count": len(analysis["columns_with_missing"]),
            "high_missing_columns": [item for item in ranked if item[1] > 50],
            "medium_missing_columns": [item for item in ranked if 10 < item[1] <= 50],
            "low_missing_columns": [item for item in ranked if 0 < item[1] <= 10],
            "top_patterns": analysis["patterns"][:5],
        }


def _by_rank(gaps: pl.Series, ranks: pl.DataFrame) -> dict[str, float]:
    """How far a number rises or falls where the gaps are, from 0 to 1."""
    if not ranks.width:
        return {}
    row = ranks.with_columns(gaps.alias("\0gap")).select(
        pl.corr("\0gap", name).abs().alias(name) for name in ranks.columns
    )
    return {
        name: value for name, value in row.row(0, named=True).items() if value == value and value
    }


def _by_group(gaps: pl.Series, values: pl.Series) -> float:
    """How much the share of gaps differs between groups, less what chance would give."""
    pairs = pl.DataFrame({"gap": gaps, "value": values}).drop_nulls()
    groups = pairs.group_by("value").agg(pl.len(), pl.col("gap").mean())
    spare = len(pairs) - len(groups)
    spread = pairs["gap"].var(ddof=0)
    if not spread or spare <= 0:
        return 0.0
    between = (groups["len"] * (groups["gap"] - pairs["gap"].mean()) ** 2).sum()
    explained = between / len(pairs) / spread
    return max(0.0, 1 - (1 - explained) * (len(pairs) - 1) / spare) ** 0.5


def _percent(part: int, whole: int, empty: float = 0.0) -> float:
    return part / whole * 100 if whole else empty


def analyze_missing(df: pl.DataFrame) -> dict[str, Any]:
    return MissingAnalyzer(df).analyze_missing()


def get_missing_summary(df: pl.DataFrame) -> dict[str, Any]:
    return MissingAnalyzer(df).get_missing_summary()


def detect_missing_type(df: pl.DataFrame, column: str) -> str:
    return MissingAnalyzer(df).missing_type(column) if column in df.columns else "unknown"
