"""Tables and text blocks for command output."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from rich import box
from rich.cells import cell_len
from rich.console import Group, RenderableType
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.correlations import (
    METHOD_LABELS,
    CorrelationPair,
    strength_label,
    strength_text,
)
from datatui.core.distributions import NORMALITY_TESTS, DistributionInfo
from datatui.core.insights import Finding, Severity
from datatui.core.kinds import DataType
from datatui.core.missing import MissingPattern
from datatui.core.outliers import MultivariateOutlierInfo, OutlierInfo
from datatui.core.schema import ColumnSchema, SemanticType
from datatui.core.statistics import (
    CategoricalStats,
    DatetimeStats,
    NumericStats,
    OtherStats,
    TextStats,
)
from datatui.palette import KIND_GLYPHS, TERMINAL
from datatui.visualizers import terminal

METER = 16
ROWS_SHOWN = 10

_MARKS = {
    Severity.CRITICAL: ("✗", TERMINAL.error),
    Severity.WARNING: ("!", TERMINAL.warning),
    Severity.NOTICE: ("·", TERMINAL.primary),
}


def table(*headings: str) -> Table:
    """A borderless table. A heading that starts with ``>`` is right-aligned."""
    grid = Table(
        box=box.SIMPLE_HEAD, border_style=TERMINAL.line, header_style=TERMINAL.muted,
        show_edge=False, pad_edge=False, padding=(0, 2, 0, 0),
    )  # fmt: skip
    for heading in headings:
        right = heading.startswith(">")
        grid.add_column(
            heading.removeprefix(">"),
            justify="right" if right else "left",
            no_wrap=True,
            overflow="ellipsis",
        )
    return grid


def facts(rows: Iterable[tuple[str, object]]) -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=TERMINAL.muted, no_wrap=True)
    grid.add_column()
    for name, value in rows:
        grid.add_row(name, value if isinstance(value, Text) else Text(str(value)))
    return grid


def name_cell(name: str, kind: DataType) -> Text:
    return Text.assemble((KIND_GLYPHS[kind], TERMINAL.kind(kind)), " ", _name(name))


def _name(name: str) -> str:
    return fmt.truncate(name, 32) if name.strip() else "(unnamed)"


def _value(value: object, width: int = 28) -> Text:
    if value is None:
        return Text(fmt.MISSING, TERMINAL.muted)
    return Text(fmt.number(value) if isinstance(value, float) else fmt.truncate(value, width))


def _share(percentage: float, color: str) -> Text:
    return terminal.meter(percentage / 100, METER, color, TERMINAL.neutral)


# -- overview ----------------------------------------------------------------------


def quality(result: dict[str, Any]) -> RenderableType:
    score = result["overall_score"]
    head = Text.assemble(
        "Quality ", (f"{score:.0f}", f"bold {TERMINAL.rating(score)}"), ("/100 ", TERMINAL.muted),
        (result["quality_rating"], TERMINAL.rating(score)),
    )  # fmt: skip
    grid = Table.grid(padding=(0, 2))
    for name in ("completeness", "uniqueness", "outlier", "schema"):
        part = result[f"{name}_score"]
        label = "within normal range" if name == "outlier" else name
        grid.add_row(
            Text(label, TERMINAL.muted), _share(part, TERMINAL.rating(part)), f"{part:.0f}"
        )
    return Group(head, grid)


def insights(findings: Sequence[Finding]) -> RenderableType:
    if not findings:
        return Text.assemble(("✓ ", TERMINAL.success), "Nothing unusual stands out")
    grid = Table.grid(padding=(0, 1))
    for finding in findings:
        mark, color = _MARKS[finding.severity]
        body = Text.assemble((finding.title, "bold"), "\n", (finding.detail, TERMINAL.muted))
        grid.add_row(Text(mark, f"bold {color}"), body)
    return grid


def sample(frame: Any, kinds: dict[str, DataType], width: int) -> RenderableType:
    """The first rows, with as many columns as fit."""
    names, used = [], 0
    for name in frame.columns:
        cells = [_value(value, 24).cell_len for value in frame[name].to_list()]
        used += max([cell_len(_name(name)) + 2, *cells]) + 3
        if used > width and names:
            break
        names.append(name)
    grid = table()
    for name in names:
        numeric = kinds[name] is DataType.NUMERIC
        grid.add_column(
            name_cell(name, kinds[name]), justify="right" if numeric else "left", no_wrap=True
        )
    for row in frame.select(names).iter_rows():
        grid.add_row(*(_value(value, 24) for value in row))
    if hidden := len(frame.columns) - len(names):
        return Group(grid, Text(f"… and {fmt.plural(hidden, 'more column')}", TERMINAL.muted))
    return grid


# -- schema ------------------------------------------------------------------------


def schema(columns: Iterable[ColumnSchema]) -> Table:
    grid = table("Column", "Type", "Looks like", ">Unique", ">Missing", ">Memory", "Example")
    for column in columns:
        semantic = column.semantic_type
        example = next(iter(column.sample_values), None)
        missing = column.null_percentage
        grid.add_row(
            name_cell(column.column_name, column.data_type),
            Text(column.dtype, TERMINAL.muted),
            "" if semantic is SemanticType.NONE else fmt.label(semantic.value),
            f"{column.unique_count:,}",
            Text(fmt.percent(missing), TERMINAL.severity(missing, 5, 30) if missing else ""),
            fmt.megabytes(column.memory_mb),
            _value(example, 24),
        )
    return grid


def column_schema(column: ColumnSchema) -> Table:
    return facts(
        [
            ("Kind", column.data_type.value),
            ("Stored as", column.dtype),
            ("Looks like", fmt.label(column.semantic_type.value)),
            ("Unique values", f"{column.unique_count:,} ({column.cardinality.value})"),
            ("Missing", f"{column.null_count:,} ({fmt.percent(column.null_percentage)})"),
            ("Memory", fmt.megabytes(column.memory_mb)),
            ("Examples", ", ".join(fmt.truncate(value, 24) for value in column.sample_values)),
        ]
    )


# -- statistics --------------------------------------------------------------------


def statistics(stats: dict[str, Any], kinds: dict[str, DataType]) -> list[RenderableType]:
    """One table per group of columns, leaving out groups that are empty."""
    groups: dict[type, list[tuple[str, Any]]] = {}
    for name, item in stats.items():
        groups.setdefault(type(item), []).append((name, item))
    blocks: list[RenderableType] = []
    if items := groups.get(NumericStats):
        grid = table(
            "Numeric", ">Mean", ">Std", ">Min", ">25%", ">Median", ">75%", ">Max", ">Zeros"
        )
        for name, item in items:
            figures = (item.mean, item.std, item.min, item.q25, item.median, item.q75, item.max)
            grid.add_row(name_cell(name, kinds[name]), *_numbers(figures, item.count),
                         f"{item.zero_count:,}")  # fmt: skip
        blocks.append(grid)
    if items := groups.get(CategoricalStats):
        grid = table("Categorical", ">Values", "Most common", "", ">Share")
        for name, item in items:
            share = item.mode_percentage
            grid.add_row(
                name_cell(name, kinds[name]),
                f"{item.unique_count:,}",
                _value(item.mode),
                _share(share, TERMINAL.mark),
                fmt.percent(share) if item.count else fmt.MISSING,
            )
        blocks.append(grid)
    if items := groups.get(DatetimeStats):
        grid = table("Date and time", "First", "Last", ">Days", ">Unique")
        for name, item in items:
            grid.add_row(
                name_cell(name, kinds[name]),
                _value(item.min),
                _value(item.max),
                fmt.number(item.range_days),
                f"{item.unique_count:,}",
            )
        blocks.append(grid)
    if items := groups.get(TextStats):
        grid = table("Text", ">Unique", ">Shortest", ">Average", ">Longest", ">Empty")
        for name, item in items:
            lengths = (item.min_length, item.avg_length, item.max_length)
            grid.add_row(name_cell(name, kinds[name]), f"{item.unique_count:,}",
                         *_numbers(lengths, item.count), f"{item.empty_count:,}")  # fmt: skip
        blocks.append(grid)
    if items := groups.get(OtherStats):
        grid = table("Other", "Type", ">Unique")
        for name, item in items:
            grid.add_row(name_cell(name, kinds[name]), item.dtype, f"{item.unique_count:,}")
        blocks.append(grid)
    return blocks


def _numbers(values: Iterable[float | None], count: int) -> list[str]:
    """Without any values the figures are placeholders, not measurements."""
    return [fmt.number(value) if count else fmt.MISSING for value in values]


def column_statistics(item: Any) -> Table:
    rows: list[tuple[str, object]] = [
        ("Values", f"{item.count:,}"),
        ("Missing", f"{item.null_count:,}"),
    ]
    if isinstance(item, NumericStats):
        rows += zip(
            ("Mean", "Median", "Mode", "Std", "Min", "25%", "75%", "Max", "Skewness", "Kurtosis"),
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
            ("First", _value(item.min)),
            ("Last", _value(item.max)),
            ("Days", fmt.number(item.range_days)),
        ]
    if hasattr(item, "unique_count"):
        rows.append(("Unique", f"{item.unique_count:,}"))
    if isinstance(item, TextStats):
        lengths = f"{item.min_length} to {item.max_length}, {item.avg_length:.1f} on average"
        rows.append(("Length", lengths if item.count else fmt.MISSING))
    if isinstance(item, CategoricalStats):
        rows.append(("Entropy", f"{item.entropy:.2f} bits"))
    return facts(rows)


def top_values(values: Sequence[tuple[str, int, float]], width: int) -> Text:
    items = [
        (str(value), count, f"{count:,} ({fmt.percent(share)})") for value, count, share in values
    ]
    return terminal.bar_chart(items[:ROWS_SHOWN], width, TERMINAL)


# -- missing values ----------------------------------------------------------------


def missing(columns: Iterable[Any], kinds: dict[str, DataType]) -> Table:
    grid = table("Column", ">Missing", ">Share", "")
    for column in columns:
        share = column.missing_percentage
        grid.add_row(
            name_cell(column.column_name, kinds[column.column_name]),
            f"{column.missing_count:,}",
            fmt.percent(share),
            _share(share, TERMINAL.severity(share, 5, 30)),
        )
    return grid


def missing_patterns(patterns: Sequence[MissingPattern]) -> Table:
    grid = table(">Rows", ">Share", "Missing together")
    for pattern in patterns[:ROWS_SHOWN]:
        names = ", ".join(map(_name, pattern.columns)) or "nothing missing"
        grid.add_row(f"{pattern.count:,}", fmt.percent(pattern.percentage), _value(names, 70))
    return grid


# -- outliers ----------------------------------------------------------------------

OUTLIER_METHODS = {
    "iqr": ("IQR", "iqr_outlier_count"),
    "zscore": ("Z-score", "zscore_outlier_count"),
    "mad": ("MAD", "mad_outlier_count"),
}


def outliers(items: Iterable[OutlierInfo], methods: Sequence[str]) -> Table:
    several = len(methods) > 1
    heads = [f">{OUTLIER_METHODS[method][0]}" for method in methods]
    grid = table(
        "Column", *heads, *([">Any method"] if several else []), ">Share", "", "Normal range"
    )
    for item in items:
        counts = [getattr(item, OUTLIER_METHODS[method][1]) for method in methods]
        total = item.outlier_count if several else counts[0]
        share = total / item.total_count * 100 if item.total_count else 0.0
        grid.add_row(
            name_cell(item.column_name, DataType.NUMERIC),
            *(f"{count:,}" for count in counts),
            *([f"{total:,}"] if several else []),
            fmt.percent(share),
            _share(share, TERMINAL.severity(share, 1, 5)),
            Text(
                f"{fmt.number(item.iqr_lower_bound)} to {fmt.number(item.iqr_upper_bound)}",
                TERMINAL.muted,
            ),
        )
    return grid


def extreme_values(item: OutlierInfo) -> Table:
    grid = table(">Row", ">Value")
    pairs = zip(item.outlier_rows, item.outlier_values, strict=True)
    for row, value in list(pairs)[:ROWS_SHOWN]:
        grid.add_row(f"{row + 1:,}", fmt.number(value))
    return grid


def unusual_rows(info: MultivariateOutlierInfo) -> RenderableType:
    rows = ", ".join(f"{index + 1:,}" for index in info.outlier_indices[:ROWS_SHOWN])
    more = " …" if info.outlier_count > ROWS_SHOWN else ""
    share = fmt.percent(info.outlier_percentage)
    return Text.assemble(
        f"{fmt.plural(info.outlier_count, 'row')} ({share}) "
        f"{'looks' if info.outlier_count == 1 else 'look'} unusual across "
        f"{fmt.plural(len(info.columns), 'numeric column')} taken together.",
        (f"\nMost unusual rows: {rows}{more}" if rows else "", TERMINAL.muted),
    )


# -- correlations ------------------------------------------------------------------


def correlations(pairs: Iterable[CorrelationPair]) -> Table:
    grid = table("Columns", "", ">Strength", "", "", "Measure", ">p")
    for pair in pairs:
        value = pair.correlation
        color = TERMINAL.series[0 if value >= 0 else 1]
        grid.add_row(
            _name(pair.column1),
            _name(pair.column2),
            strength_text(pair),
            _share(abs(value) * 100, color),
            Text(strength_label(value), TERMINAL.muted),
            Text(METHOD_LABELS[pair.method], TERMINAL.muted),
            Text(fmt.p_value(pair.p_value), TERMINAL.muted),
        )
    return grid


# -- distributions -----------------------------------------------------------------


def distributions(items: Iterable[DistributionInfo]) -> Table:
    grid = table("Column", "Histogram", "Shape", ">Skewness", ">Kurtosis", "Best fit")
    for item in items:
        grid.add_row(
            name_cell(item.column_name, DataType.NUMERIC),
            terminal.sparkline(item.histogram["counts"], METER, TERMINAL.mark),
            fmt.label(item.distribution_type),
            fmt.number(item.skewness),
            fmt.number(item.kurtosis),
            Text(item.fit_label, TERMINAL.muted),
        )
    return grid


def normality(item: DistributionInfo) -> RenderableType:
    results = [
        (label, item.normality_tests[key])
        for key, label in NORMALITY_TESTS.items()
        if key in item.normality_tests
    ]
    if not results:
        return Text("Too few distinct values to test for normality", TERMINAL.muted)
    grid = table("Normality test", ">Statistic", ">p", "")
    for label, result in results:
        verdict = "consistent with normal" if result["is_normal"] else "not normal"
        grid.add_row(
            label,
            fmt.number(result["statistic"]),
            fmt.p_value(result["p_value"]),
            Text(verdict, TERMINAL.success if result["is_normal"] else ""),
        )
    return grid


def indent(renderable: RenderableType) -> Padding:
    return Padding(renderable, (0, 0, 0, 2))
