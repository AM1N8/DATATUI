"""Results as Rich tables and text, for the command line and the TUI alike."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from rich import box
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.measure import Measurement
from rich.style import Style
from rich.table import Table
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.correlations import (
    METHOD_LABELS,
    CorrelationPair,
    strength_label,
    strength_text,
)
from datatui.core.distributions import NORMALITY_TESTS, DistributionInfo
from datatui.core.insights import Finding, Severity
from datatui.core.kinds import DataType
from datatui.core.missing import GapCause, MissingPattern
from datatui.core.outliers import MultivariateOutlierInfo, OutlierInfo
from datatui.core.schema import ColumnSchema, SemanticType
from datatui.core.statistics import (
    CategoricalStats,
    DatetimeStats,
    NumericStats,
    OtherStats,
    TextStats,
)
from datatui.palette import KIND_GLYPHS, Palette
from datatui.visualizers import terminal

METER = 16
ROWS_SHOWN = 10

OUTLIER_METHODS = {
    "iqr": ("IQR", "iqr_outlier_count"),
    "zscore": ("Z-score", "zscore_outlier_count"),
    "mad": ("MAD", "mad_outlier_count"),
}


def _name(name: str) -> str:
    return fmt.truncate(name, 28) if name.strip() else "(unnamed)"


def _numbers(values: Iterable[float | None], count: int) -> list[str]:
    """Without any values the figures are placeholders, not measurements."""
    return [fmt.number(value) if count else fmt.MISSING for value in values]


@dataclass(frozen=True)
class _Gauge:
    """A gauge that is drawn at the width its column gets, never cut short."""

    share: float
    color: str
    track: str

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        return Measurement(1, METER)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        width = min(METER, options.max_width)
        yield terminal.meter(self.share, width, self.color, self.track)


class Renderer:
    def __init__(self, palette: Palette):
        self.palette = palette

    def severity(self, severity: Severity) -> tuple[str, str]:
        """The mark and colour that go with a finding."""
        return {
            Severity.CRITICAL: ("✗", self.palette.error),
            Severity.WARNING: ("!", self.palette.warning),
            Severity.NOTICE: ("·", self.palette.primary),
        }[severity]

    def table(self, *headings: str) -> Table:
        """A borderless table.

        A heading that starts with ``>`` is right-aligned. One that starts with
        ``~`` gives way first when space is short, so that the rest stay whole.
        """
        grid = Table(
            box=box.SIMPLE_HEAD, border_style=self.palette.line, header_style=self.palette.muted,
            show_edge=False, pad_edge=False, padding=(0, 2, 0, 0),
        )  # fmt: skip
        for heading in headings:
            right = heading.startswith(">")
            grid.add_column(
                heading.lstrip(">~"),
                justify="right" if right else "left",
                no_wrap=not heading.startswith("~"),
                overflow="ellipsis",
            )
        return grid

    def facts(self, rows: Iterable[tuple[str, object]]) -> Table:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style=self.palette.muted, no_wrap=True)
        grid.add_column()
        for name, value in rows:
            grid.add_row(name, value if isinstance(value, Text) else Text(str(value)))
        return grid

    def name_cell(self, name: str, kind: DataType) -> Text:
        return Text.assemble((KIND_GLYPHS[kind], self.palette.kind(kind)), " ", _name(name))

    def value(self, value: object, width: int = 28, right: bool = False) -> Text:
        """A value from the data, shortened to fit a cell."""
        justify = "right" if right else "left"
        if value is None:
            return Text(fmt.MISSING, self.palette.muted, justify=justify)
        if isinstance(value, Text):
            return value
        text = fmt.number(value) if isinstance(value, float) else fmt.verbatim(value)
        return Text(fmt.truncate(text, width), justify=justify)

    def stored(self, value: object, width: int = 28, right: bool = False) -> Text:
        """A single cell of the data, with every decimal it has."""
        shown = fmt.verbatim(value) if isinstance(value, float) else value
        return self.value(shown, width, right)

    def heading(self, text: str) -> Text:
        return Text(text, "bold")

    def _share(self, percentage: float, color: str) -> _Gauge:
        return _Gauge(percentage / 100, color, self.palette.neutral)

    # -- overview ----------------------------------------------------------------------

    def quality(self, result: dict[str, Any]) -> RenderableType:
        score = result["overall_score"]
        head = Text.assemble(
            "Quality ",
            (f"{score:.0f}", f"bold {self.palette.rating(score)}"),
            ("/100 ", self.palette.muted),
            (result["quality_rating"], self.palette.rating(score)),
        )  # fmt: skip
        grid = Table.grid(padding=(0, 2))
        for name in ("completeness", "uniqueness", "outlier", "schema"):
            part = result[f"{name}_score"]
            label = "within normal range" if name == "outlier" else name
            grid.add_row(
                Text(label, self.palette.muted),
                self._share(part, self.palette.rating(part)),
                f"{part:.0f}",
            )
        return Group(head, grid)

    def insights(self, findings: Sequence[Finding]) -> RenderableType:
        if not findings:
            return Text.assemble(("✓ ", self.palette.success), "Nothing unusual stands out")
        grid = Table.grid(padding=(0, 1))
        for finding in findings:
            mark, color = self.severity(finding.severity)
            body = Text.assemble(
                (finding.title, "bold"), "\n", (finding.detail, self.palette.muted)
            )
            grid.add_row(Text(mark, f"bold {color}"), body)
        return grid

    def sample(self, frame: Any, kinds: dict[str, DataType], width: int) -> RenderableType:
        """The first rows, with as many columns as fit."""
        names, used = [], 0
        for name in frame.columns:
            cells = [self.stored(value, 24).cell_len for value in frame[name].to_list()]
            used += max([cell_len(_name(name)) + 2, *cells]) + 3
            if used > width and names:
                break
            names.append(name)
        grid = self.table()
        for name in names:
            numeric = kinds[name] is DataType.NUMERIC
            grid.add_column(
                self.name_cell(name, kinds[name]),
                justify="right" if numeric else "left",
                no_wrap=True,
            )
        for row in frame.select(names).iter_rows():
            grid.add_row(*(self.stored(value, 24) for value in row))
        if hidden := len(frame.columns) - len(names):
            return Group(
                grid, Text(f"… and {fmt.plural(hidden, 'more column')}", self.palette.muted)
            )
        return grid

    # -- schema ------------------------------------------------------------------------

    def schema(self, columns: Iterable[ColumnSchema]) -> Table:
        grid = self.table(
            "Column", "Type", "Looks like", ">Unique", ">Missing", ">Memory", "~Example"
        )
        for column in columns:
            semantic = column.semantic_type
            example = self.stored(next(iter(column.sample_values), None), 24)
            example.no_wrap, example.overflow = True, "ellipsis"
            missing = column.null_percentage
            grid.add_row(
                self.name_cell(column.column_name, column.data_type),
                Text(fmt.dtype(column.dtype), self.palette.muted),
                "" if semantic is SemanticType.NONE else fmt.label(semantic.value),
                f"{column.unique_count:,}",
                Text(
                    fmt.percent(missing), self.palette.severity(missing, 5, 30) if missing else ""
                ),
                fmt.megabytes(column.memory_mb),
                example,
            )
        return grid

    def column_schema(self, column: ColumnSchema) -> Table:
        return self.facts(
            [
                ("Kind", column.data_type.value),
                ("Stored as", fmt.dtype(column.dtype)),
                ("Looks like", fmt.label(column.semantic_type.value)),
                ("Unique values", f"{column.unique_count:,} ({column.cardinality.value})"),
                ("Missing", f"{column.null_count:,} ({fmt.percent(column.null_percentage)})"),
                ("Memory", fmt.megabytes(column.memory_mb)),
                (
                    "Examples",
                    ", ".join(self.stored(value, 24).plain for value in column.sample_values),
                ),
            ]
        )

    # -- statistics --------------------------------------------------------------------

    def statistics(self, stats: dict[str, Any], kinds: dict[str, DataType]) -> list[RenderableType]:
        """One table per group of columns, leaving out groups that are empty."""
        groups: dict[type, list[tuple[str, Any]]] = {}
        for name, item in stats.items():
            groups.setdefault(type(item), []).append((name, item))
        blocks: list[RenderableType] = []
        if items := groups.get(NumericStats):
            grid = self.table("Numeric", ">Mean", ">Std", ">Min", ">25%", ">Median", ">75%", ">Max")
            for name, item in items:
                figures = (item.mean, item.std, item.min, item.q25, item.median, item.q75, item.max)
                grid.add_row(self.name_cell(name, kinds[name]), *_numbers(figures, item.count))
            blocks.append(grid)
        if items := groups.get(CategoricalStats):
            grid = self.table("Categorical", ">Values", "Most common", "~", ">Share")
            for name, item in items:
                share = item.mode_percentage
                grid.add_row(
                    self.name_cell(name, kinds[name]),
                    f"{item.unique_count:,}",
                    self.value(item.mode),
                    self._share(share, self.palette.mark),
                    fmt.percent(share) if item.count else fmt.MISSING,
                )
            blocks.append(grid)
        if items := groups.get(DatetimeStats):
            grid = self.table("Date and time", "First", "Last", ">Days", ">Unique")
            for name, item in items:
                grid.add_row(
                    self.name_cell(name, kinds[name]),
                    self.value(item.min),
                    self.value(item.max),
                    fmt.number(item.range_days),
                    f"{item.unique_count:,}",
                )
            blocks.append(grid)
        if items := groups.get(TextStats):
            grid = self.table("Text", ">Unique", ">Shortest", ">Average", ">Longest", ">Empty")
            for name, item in items:
                lengths = (item.min_length, item.avg_length, item.max_length)
                grid.add_row(self.name_cell(name, kinds[name]), f"{item.unique_count:,}",
                             *_numbers(lengths, item.count), f"{item.empty_count:,}")  # fmt: skip
            blocks.append(grid)
        if items := groups.get(OtherStats):
            grid = self.table("Other", "Type", ">Unique")
            for name, item in items:
                grid.add_row(
                    self.name_cell(name, kinds[name]),
                    fmt.dtype(item.dtype),
                    f"{item.unique_count:,}",
                )
            blocks.append(grid)
        return blocks

    def column_statistics(self, item: Any) -> Table:
        rows: list[tuple[str, object]] = [
            ("Values", f"{item.count:,}"),
            ("Missing", f"{item.null_count:,}"),
        ]
        if isinstance(item, NumericStats):
            rows += zip(
                (
                    "Mean", "Median", "Mode", "Std", "Min",
                    "25%", "75%", "Max", "Skewness", "Kurtosis",
                ),
                _numbers(
                    (item.mean, item.median, item.mode, item.std, item.min,
                     item.q25, item.q75, item.max, item.skewness, item.kurtosis),
                    item.count,
                ),
                strict=True,
            )  # fmt: skip
            rows += [("Zeros", f"{item.zero_count:,}"), ("Negative", f"{item.negative_count:,}")]
        elif isinstance(item, DatetimeStats):
            rows += [
                ("First", self.value(item.min)),
                ("Last", self.value(item.max)),
                ("Days", fmt.number(item.range_days)),
            ]
        if hasattr(item, "unique_count"):
            rows.append(("Unique", f"{item.unique_count:,}"))
        if isinstance(item, TextStats):
            lengths = f"{item.min_length} to {item.max_length}, {item.avg_length:.1f} on average"
            rows.append(("Length", lengths if item.count else fmt.MISSING))
        if isinstance(item, CategoricalStats):
            rows.append(("Entropy", f"{item.entropy:.2f} bits"))
        return self.facts(rows)

    def top_values(self, values: Sequence[tuple[str, int, float]], width: int) -> Text:
        items = [
            (str(value), count, f"{count:,} ({fmt.percent(share)})")
            for value, count, share in values
        ]
        return terminal.bar_chart(items[:ROWS_SHOWN], width, self.palette)

    def column_chart(self, analyzer: DataAnalyzer, name: str, width: int) -> RenderableType:
        """The picture that suits a column: its histogram, or its common values."""
        shape = analyzer.analyze_distributions()["distributions"].get(name)
        if shape and shape.histogram["counts"]:
            bins, median = shape.histogram, shape.quartiles["median"]
            return terminal.histogram(
                bins["counts"], bins["edges"], width, 13, self.palette, median
            )
        item = analyzer.analyze_statistics()["statistics"][name]
        if values := getattr(item, "top_values", None):
            if item.unique_count == item.count and item.count > 1:
                return Text("Every value is different", self.palette.muted)
            return Group(self.heading("Most common"), self.top_values(values, width))
        if isinstance(item, DatetimeStats) and item.count:
            return self._dates(analyzer.df[name], width)
        return Text("There are no values to draw", self.palette.muted)

    def _dates(self, values: pl.Series, width: int) -> RenderableType:
        """Rows over time, in equal slices from the first date to the last."""
        if values.dtype not in (pl.Date, pl.Datetime):
            return Text("Times of day are not drawn", self.palette.muted)
        days = values.drop_nulls().cast(pl.Datetime("us")).cast(pl.Int64)
        counts, _ = np.histogram(days.to_numpy(), bins=max(10, min(60, width // 2)))
        first, last = str(values.min())[:10], str(values.max())[:10]
        return Group(
            self.heading("Rows over time"),
            terminal.time_histogram(counts.tolist(), (first, last), width, 8, self.palette),
        )

    def cross_table(self, frame: pl.DataFrame, rows: str, columns: str) -> RenderableType:
        """How the common values of two categories combine, as shares of each row."""
        pairs = frame.select(
            pl.col(rows).cast(pl.String).alias("a"), pl.col(columns).cast(pl.String).alias("b")
        ).drop_nulls()
        down = pairs["a"].value_counts(sort=True)["a"].head(8).to_list()
        across = pairs["b"].value_counts(sort=True)["b"].head(5).to_list()
        grid = Table.grid(padding=(0, 1))
        grid.add_column(no_wrap=True)
        for _ in across:
            grid.add_column(justify="right", width=9, no_wrap=True)
        grid.add_row("", *(Text(fmt.truncate(name, 9), self.palette.muted) for name in across))
        for name in down:
            row = pairs.filter(pl.col("a") == name)["b"]
            cells = []
            for other in across:
                share = (row == other).sum() / len(row)
                shade = Style(color="#ffffff" if share > 0.5 else self.palette.ink,
                              bgcolor=self.palette.sequential(share))  # fmt: skip
                cells.append(Text(f"{share * 100:.0f}%".rjust(8) + " ", shade))
            grid.add_row(fmt.truncate(name, 20), *cells)
        caption = f"{fmt.name(columns)} across, as a share of each {fmt.name(rows)}"
        return Group(Text(caption, self.palette.muted), grid)

    # -- missing values ----------------------------------------------------------------

    def missing(
        self, columns: Iterable[Any], kinds: dict[str, DataType], causes: dict[str, GapCause | None]
    ) -> Table:
        grid = self.table("Column", ">Missing", ">Share", "~", "Gaps follow")
        for column in columns:
            share = column.missing_percentage
            grid.add_row(
                self.name_cell(column.column_name, kinds[column.column_name]),
                f"{column.missing_count:,}",
                fmt.percent(share),
                self._share(share, self.palette.severity(share, 5, 30)),
                self.gap_cause(causes.get(column.column_name)),
            )
        return grid

    def gap_cause(self, cause: GapCause | None) -> Text:
        if cause is None:
            return Text(fmt.MISSING, self.palette.muted)
        return Text.assemble(
            _name(cause.column),
            (f" {'gaps ' if cause.through == 'gaps' else ''}", self.palette.muted),
            (f"{cause.strength:.2f}", self.palette.muted),
        )

    def missing_patterns(self, patterns: Sequence[MissingPattern]) -> Table:
        grid = self.table(">Rows", ">Share", "~Missing together")
        for pattern in patterns[:ROWS_SHOWN]:
            names = ", ".join(map(_name, pattern.columns)) or "nothing missing"
            grid.add_row(
                f"{pattern.count:,}", fmt.percent(pattern.percentage), self.value(names, 160)
            )
        return grid

    # -- outliers ----------------------------------------------------------------------

    def outliers(self, items: Iterable[OutlierInfo], methods: Sequence[str]) -> Table:
        several = len(methods) > 1
        heads = [f">{OUTLIER_METHODS[method][0]}" for method in methods]
        grid = self.table(
            "Column", *heads, *([">Any"] if several else []), ">Share", "~", "Normal range"
        )
        for item in items:
            counts = [getattr(item, OUTLIER_METHODS[method][1]) for method in methods]
            total = item.outlier_count if several else counts[0]
            share = total / item.total_count * 100 if item.total_count else 0.0
            grid.add_row(
                self.name_cell(item.column_name, DataType.NUMERIC),
                *(f"{count:,}" for count in counts),
                *([f"{total:,}"] if several else []),
                fmt.percent(share),
                self._share(share, self.palette.severity(share, 1, 5)),
                Text(
                    fmt.span(item.iqr_lower_bound, item.iqr_upper_bound),
                    self.palette.muted,
                ),
            )
        return grid

    def extreme_values(self, item: OutlierInfo) -> Table:
        grid = self.table(">Row", ">Value")
        pairs = zip(item.outlier_rows, item.outlier_values, strict=True)
        for row, value in list(pairs)[:ROWS_SHOWN]:
            grid.add_row(f"{row + 1:,}", fmt.number(value))
        return grid

    def unusual_rows(self, info: MultivariateOutlierInfo) -> RenderableType:
        rows = ", ".join(f"{index + 1:,}" for index in info.outlier_indices[:ROWS_SHOWN])
        more = " …" if info.outlier_count > ROWS_SHOWN else ""
        share = fmt.percent(info.outlier_percentage)
        return Text.assemble(
            f"{fmt.plural(info.outlier_count, 'row')} ({share}) "
            f"{'looks' if info.outlier_count == 1 else 'look'} unusual across "
            f"{fmt.plural(len(info.columns), 'numeric column')} taken together.",
            (f"\nMost unusual rows: {rows}{more}" if rows else "", self.palette.muted),
        )

    # -- correlations ------------------------------------------------------------------

    def correlations(self, pairs: Iterable[CorrelationPair]) -> Table:
        grid = self.table("Columns", "", ">Strength", "~", "", "Measure", ">p")
        for pair in pairs:
            value = pair.correlation
            color = self.palette.series[0 if value >= 0 else 1]
            grid.add_row(
                _name(pair.column1),
                _name(pair.column2),
                strength_text(pair),
                self._share(abs(value) * 100, color),
                Text(strength_label(value), self.palette.muted),
                Text(METHOD_LABELS[pair.method], self.palette.muted),
                Text(fmt.p_value(pair.p_value), self.palette.muted),
            )
        return grid

    # -- distributions -----------------------------------------------------------------

    def distributions(self, items: Iterable[DistributionInfo]) -> Table:
        grid = self.table("Column", "Histogram", "Shape", ">Skewness", "Best fit")
        for item in items:
            grid.add_row(
                self.name_cell(item.column_name, DataType.NUMERIC),
                terminal.sparkline(item.histogram["counts"], METER, self.palette.mark),
                fmt.label(item.distribution_type),
                fmt.number(item.skewness),
                Text(item.fit_label, self.palette.muted),
            )
        return grid

    def normality(self, item: DistributionInfo) -> RenderableType:
        results = [
            (label, item.normality_tests[key])
            for key, label in NORMALITY_TESTS.items()
            if key in item.normality_tests
        ]
        if not results:
            return Text("Too few distinct values to test for normality", self.palette.muted)
        grid = self.table("Normality test", ">p", "Normal?")
        for label, result in results:
            # Passing a test does not prove normality, so it never says "yes".
            verdict = "maybe" if result["is_normal"] else "no"
            grid.add_row(
                label,
                fmt.p_value(result["p_value"]),
                Text(verdict, self.palette.success if result["is_normal"] else ""),
            )
        return grid
