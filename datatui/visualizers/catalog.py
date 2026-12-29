"""Every plot type, described once and used by both the CLI and the TUI."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.correlations import CorrelationAnalyzer
from datatui.core.distributions import histogram
from datatui.core.kinds import DataType, classify_frame, columns_of_kind, numeric_values
from datatui.core.missing import MissingAnalyzer
from datatui.core.schema import Cardinality, SemanticType
from datatui.palette import DARK, Palette
from datatui.visualizers import terminal

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from datatui.core.analyzer import DataAnalyzer

__all__ = [
    "PLOTS",
    "Field",
    "PlotData",
    "PlotError",
    "PlotType",
    "default_filename",
    "prepare",
    "suggest",
]

MAX_POINTS = 20_000
MAX_GROUPS = 3


class PlotError(Exception):
    """The request cannot be plotted; the message says what to change."""


@dataclass(frozen=True)
class Field:
    """An input of a plot: which columns it accepts, and how many."""

    name: str
    label: str
    kinds: tuple[DataType, ...]
    minimum: int = 1
    #: Above one, the field takes several columns.
    maximum: int = 1

    @property
    def many(self) -> bool:
        return self.maximum > 1

    @property
    def optional(self) -> bool:
        return self.minimum == 0


class PlotData:
    """The data behind one plot, with the inputs already checked."""

    def __init__(
        self,
        df: pl.DataFrame,
        kinds: dict[str, DataType],
        values: dict[str, Any],
        bins: int,
        top_n: int,
    ):
        self.df, self.kinds, self.values = df, kinds, values
        self.bins, self.top_n = bins, top_n

    def series(self, name: str) -> pl.Series:
        values = numeric_values(self.df[name])
        if len(values) == 0:
            raise PlotError(f"'{name}' has no values to plot")
        return values

    def array(self, name: str) -> np.ndarray:
        return self.series(name).to_numpy()

    def sample(self, name: str, size: int = 5_000) -> np.ndarray:
        values = self.series(name)
        return (values.sample(size, seed=42) if len(values) > size else values).to_numpy()

    @cached_property
    def _complete(self) -> pl.DataFrame:
        """Rows where every numeric input has a value, sampled when there are many."""
        names = self.values.get("columns") or [self.values["x"], self.values["y"]]
        names = list(dict.fromkeys(names))
        hue = self.values.get("hue")
        frame = self.df.select(
            *(pl.col(name).cast(pl.Float64) for name in names),
            *([pl.col(hue).cast(pl.String).fill_null("(missing)").alias("__hue")] if hue else []),
        ).filter(pl.all_horizontal(pl.col(name).is_finite() for name in names))
        if len(frame) == 0:
            raise PlotError("No row has a value in every chosen column")
        return frame.sample(MAX_POINTS, seed=42) if len(frame) > MAX_POINTS else frame

    def groups(self, palette: Palette) -> list[tuple[str, np.ndarray, str]]:
        """Split rows by the hue column; levels past the third are pooled."""
        if not self.values.get("hue"):
            return []
        hue = self._complete["__hue"]
        ranked = hue.value_counts(sort=True).sort(
            ["count", "__hue"], descending=[True, False]
        )["__hue"].to_list()  # fmt: skip
        groups = [
            (level, (hue == level).to_numpy(), color)
            for level, color in zip(ranked[:MAX_GROUPS], palette.series, strict=False)
        ]
        if len(ranked) > MAX_GROUPS:
            pooled = ~hue.is_in(ranked[:MAX_GROUPS])
            groups.append((f"{len(ranked) - MAX_GROUPS} others", pooled.to_numpy(), palette.muted))
        return groups

    def points(self, palette: Palette) -> tuple[np.ndarray, np.ndarray, list]:
        frame = self._complete
        x, y = (frame[self.values[axis]].to_numpy() for axis in ("x", "y"))
        return x, y, self.groups(palette)

    def pair_columns(self, palette: Palette) -> tuple[dict[str, np.ndarray], list]:
        frame = self._complete
        columns = {name: frame[name].to_numpy() for name in self.values["columns"]}
        return columns, self.groups(palette)

    def correlations(self) -> tuple[list[list[float | None]], list[str]]:
        names = self.values.get("columns") or columns_of_kind(self.kinds, DataType.NUMERIC)
        if len(names) < 2:
            raise PlotError("A heatmap needs at least two numeric columns")
        kinds = {name: self.kinds[name] for name in names}
        result = CorrelationAnalyzer(self.df.select(names), kinds).get_correlation_matrix()
        return result["matrix"], result["columns"]

    def frequencies(self) -> tuple[list[tuple[str, int]], int, int]:
        """Return the most common values, the total, and how many were left out."""
        name = self.values["column"]
        values = self.df[name].drop_nulls().cast(pl.String).alias("value")
        if len(values) == 0:
            raise PlotError(f"'{name}' has no values to plot")
        counts = values.value_counts().sort(["count", "value"], descending=[True, False])
        shown = counts.head(self.top_n)
        return list(shown.iter_rows()), len(values), len(counts) - len(shown)

    def missing(self, buckets: int) -> dict[str, list[float]]:
        if len(self.df) == 0:
            raise PlotError("The dataset has no rows")
        return MissingAnalyzer(self.df).missing_matrix(buckets)

    def timeline(self, points: int) -> tuple[np.ndarray, np.ndarray, bool]:
        """Values in date order, averaged into slots when there are too many."""
        x, y = self.values["x"], self.values["y"]
        if self.df[x].dtype not in (pl.Date, pl.Datetime):
            raise PlotError(f"'{x}' holds {self.df[x].dtype} values, not dates")
        frame = (
            self.df.select(
                pl.col(x).cast(pl.Datetime).alias("x"), pl.col(y).cast(pl.Float64).alias("y")
            )
            .filter(pl.col("x").is_not_null() & pl.col("y").is_finite())
            .group_by("x")
            .agg(pl.col("y").mean())
            .sort("x")
        )
        if len(frame) == 0:
            raise PlotError("No row has both a date and a value")
        averaged = len(frame) > points
        if averaged:
            slot = (pl.int_range(pl.len()) * points // len(frame)).alias("slot")
            frame = frame.group_by(slot, maintain_order=True).agg(
                pl.col("x").first(), pl.col("y").mean()
            )
        return frame["x"].to_numpy(), frame["y"].to_numpy(), averaged


Preview = Callable[[PlotData, int, int, Palette], Text]


@dataclass(frozen=True)
class PlotType:
    key: str
    label: str
    summary: str
    fields: tuple[Field, ...]
    preview: Preview
    #: Name of the function in :mod:`datatui.visualizers.plots`, which is only
    #: imported on export because Matplotlib is slow to load.
    exporter: str

    def draw(self, data: PlotData, palette: Palette = DARK) -> Figure:
        from datatui.visualizers import plots

        with plots.styled(palette):
            return getattr(plots, self.exporter)(data, palette)

    def save(
        self,
        data: PlotData,
        path: Path,
        format: str = "png",
        dpi: int = 200,
        palette: Palette = DARK,
    ) -> Path:
        from datatui.visualizers import plots

        path.parent.mkdir(parents=True, exist_ok=True)
        with plots.styled(palette):
            figure = getattr(plots, self.exporter)(data, palette)
            figure.savefig(path, format=format, dpi=dpi)
        return path


# -- terminal previews -----------------------------------------------------------


def _preview_histogram(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    values = data.series(data.values["column"])
    bins = histogram(values, data.bins)
    return terminal.histogram(
        bins["counts"], bins["edges"], width, height, palette, median=float(values.median())
    )


def _preview_box(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    names = data.values["columns"][: max(1, (height + 1) // 4)]
    return terminal.box_plot(
        [terminal.BoxStats.from_values(name, data.array(name)) for name in names], width, palette
    )


def _preview_violin(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    names = data.values["columns"]
    rows = 3 if height < 7 * len(names) else 4
    names = names[: max(1, (height + 1) // (rows + 3))]
    return terminal.violin_plot([(name, data.sample(name)) for name in names], width, palette, rows)


def _preview_distribution(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    name = data.values["column"]
    box = terminal.box_plot([terminal.BoxStats.from_values(name, data.array(name))], width, palette)
    top = _preview_histogram(data, width, max(5, height - 4), palette)
    return Text("\n\n").join([top, box])


def _preview_heatmap(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    matrix, names = data.correlations()
    return terminal.heatmap(matrix, names, width, palette, height)


def _preview_scatter(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    x, y, groups = data.points(palette)
    return terminal.scatter_plot(x, y, width, height, palette, groups)


def _preview_pair(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    columns, _ = data.pair_columns(palette)
    return terminal.pair_grid(columns, width, height, palette)


def _preview_categorical(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    rows, total, _ = data.frequencies()
    items = [(value, n, f"{n:,} ({fmt.percent(n / total * 100)})") for value, n in rows]
    return terminal.bar_chart(items, width, palette, height=height)


def _preview_missing(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    return terminal.missing_matrix(data.missing(width), width, palette, height)


def _preview_timeseries(data: PlotData, width: int, height: int, palette: Palette) -> Text:
    dates, values, _ = data.timeline(max(20, width))
    ticks = [str(date)[:10] for date in (dates[0], dates[len(dates) // 2], dates[-1])]
    return terminal.line_chart(values.tolist(), ticks, width, height, palette)


# -- catalog ---------------------------------------------------------------------

_NUMERIC = (DataType.NUMERIC,)
_GROUPS = (DataType.CATEGORICAL, DataType.BOOLEAN)
_LABELS = (*_GROUPS, DataType.TEXT)
_COLUMN = Field("column", "Column", _NUMERIC)
_COLUMNS = Field("columns", "Columns", _NUMERIC, maximum=8)
_HUE = Field("hue", "Colour by", _GROUPS, minimum=0)

PLOTS: dict[str, PlotType] = {
    plot.key: plot
    for plot in (
        PlotType(
            "histogram",
            "Histogram",
            "How one column is distributed",
            (_COLUMN,),
            _preview_histogram,
            "draw_histogram",
        ),
        PlotType(
            "box",
            "Box plot",
            "Spread and outliers, column by column",
            (_COLUMNS,),
            _preview_box,
            "draw_box",
        ),
        PlotType(
            "violin",
            "Violin plot",
            "The full shape of each column",
            (_COLUMNS,),
            _preview_violin,
            "draw_violin",
        ),
        PlotType(
            "dist",
            "Distribution detail",
            "Four views of a single column",
            (_COLUMN,),
            _preview_distribution,
            "draw_distribution",
        ),
        PlotType(
            "scatter",
            "Scatter plot",
            "How two columns move together",
            (Field("x", "X axis", _NUMERIC), Field("y", "Y axis", _NUMERIC), _HUE),
            _preview_scatter,
            "draw_scatter",
        ),
        PlotType(
            "pair",
            "Pair plot",
            "Every pair among a few columns",
            (Field("columns", "Columns", _NUMERIC, minimum=2, maximum=6), _HUE),
            _preview_pair,
            "draw_pair",
        ),
        PlotType(
            "heatmap",
            "Correlation heatmap",
            "Linear correlation between numeric columns",
            (Field("columns", "Columns", _NUMERIC, minimum=0, maximum=40),),
            _preview_heatmap,
            "draw_heatmap",
        ),
        PlotType(
            "categorical",
            "Category counts",
            "The most common values",
            (Field("column", "Column", _LABELS),),
            _preview_categorical,
            "draw_categorical",
        ),
        PlotType(
            "timeseries",
            "Time series",
            "A value over time",
            (Field("x", "Date", (DataType.DATETIME,)), Field("y", "Value", _NUMERIC)),
            _preview_timeseries,
            "draw_timeseries",
        ),
        PlotType(
            "missing",
            "Missing values",
            "Where the gaps are in the file",
            (),
            _preview_missing,
            "draw_missing",
        ),
    )
}


def prepare(
    plot: PlotType,
    df: pl.DataFrame,
    values: dict[str, Any],
    kinds: dict[str, DataType] | None = None,
    bins: int = 30,
    top_n: int = 20,
) -> PlotData:
    """Check the chosen columns against what the plot needs."""
    kinds = kinds if kinds is not None else classify_frame(df)
    checked: dict[str, Any] = {}
    for field in plot.fields:
        value = values.get(field.name)
        names = [value] if isinstance(value, str) else [name for name in value or [] if name]
        names = list(dict.fromkeys(names))
        for name in names:
            if name not in kinds:
                raise PlotError(f"There is no column named '{name}'")
            if kinds[name] not in field.kinds:
                wanted = " or ".join(kind.value for kind in field.kinds)
                raise PlotError(f"'{name}' is {kinds[name].value}; {plot.label} needs {wanted}")
        if len(names) < field.minimum:
            need = f"at least {field.minimum} columns" if field.minimum > 1 else "a column"
            raise PlotError(f"{plot.label}: choose {need} for {field.label}")
        if len(names) > field.maximum:
            raise PlotError(f"{plot.label} takes at most {field.maximum} columns")
        checked[field.name] = names if field.many else next(iter(names), None)
    return PlotData(df, kinds, checked, bins, top_n)


def suggest(plot: PlotType, analyzer: DataAnalyzer) -> dict[str, Any]:
    """Pick columns worth plotting: no identifiers, and related pairs first."""
    schema = analyzer.analyze_schema()["columns"]

    def useful(name: str) -> bool:
        column = schema[name]
        return (
            column.semantic_type is not SemanticType.ID
            and column.cardinality is not Cardinality.CONSTANT
        )

    def candidates(kinds: tuple[DataType, ...]) -> list[str]:
        names = [name for kind in kinds for name in columns_of_kind(analyzer.kinds, kind)]
        return list(filter(useful, names)) or names

    values: dict[str, Any] = {}
    for field in plot.fields:
        names = candidates(field.kinds)
        if field.optional:
            values[field.name] = [] if field.many else None
        elif field.many:
            values[field.name] = names[: min(4, field.maximum)]
        else:
            values[field.name] = names[0] if names else None

    if plot.key == "scatter":
        numeric = candidates(_NUMERIC)
        pairs = analyzer.analyze_correlations()["pearson"]
        related = [p for p in pairs if p.column1 in numeric and p.column2 in numeric]
        if related:
            strongest = max(related, key=lambda pair: abs(pair.correlation))
            values["x"], values["y"] = strongest.column1, strongest.column2
        elif len(numeric) > 1:
            values["y"] = numeric[1]
    return values


def default_filename(plot: PlotType, data: PlotData, format: str) -> str:
    """Name a file after the plot and its columns, using only portable characters."""
    parts = [plot.key]
    for value in data.values.values():
        parts += value[:3] if isinstance(value, list) else [value] if value else []
    slug = "_".join(re.sub(r"[^\w-]+", "-", str(part)).strip("-") or "column" for part in parts)
    return f"{slug[:80]}.{format}"
