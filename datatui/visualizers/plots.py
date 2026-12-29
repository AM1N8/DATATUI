"""Publication-ready figures, drawn with Matplotlib.

Figures are built directly rather than through ``pyplot``, which keeps global
state and may only be used from the main thread. The TUI draws in a worker.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy import stats

from datatui import formatting as fmt
from datatui.core.correlations import trend_line
from datatui.core.distributions import density, histogram
from datatui.palette import Palette

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from datatui.visualizers.catalog import PlotData

__all__ = [
    "draw_box",
    "draw_categorical",
    "draw_distribution",
    "draw_heatmap",
    "draw_histogram",
    "draw_missing",
    "draw_pair",
    "draw_scatter",
    "draw_timeseries",
    "draw_violin",
    "styled",
]

_STYLE_LOCK = threading.Lock()


@contextmanager
def styled(palette: Palette) -> Iterator[None]:
    """Apply the palette. Matplotlib settings are global, so only one at a time."""
    settings = {
        "figure.facecolor": palette.surface,
        "savefig.facecolor": palette.surface,
        "axes.facecolor": palette.surface,
        "axes.edgecolor": palette.line,
        "axes.labelcolor": palette.muted,
        "axes.titlecolor": palette.text,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": palette.line,
        "grid.alpha": 0.5,
        "grid.linewidth": 0.6,
        "text.color": palette.text,
        "xtick.color": palette.muted,
        "ytick.color": palette.muted,
        "legend.frameon": False,
        "legend.labelcolor": palette.muted,
        "font.size": 10.5,
        "text.parse_math": False,  # a column may be called "$a$"
    }
    with _STYLE_LOCK, matplotlib.rc_context(settings):
        yield


def _figure(width: float, height: float) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(width, height), layout="constrained")
    return figure, figure.add_subplot()


def _legend(name: str) -> str:
    """Matplotlib leaves out entries that start with an underscore."""
    return f" {name}" if name.startswith("_") else fmt.name(name)


def _compact(axis: Any) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _: fmt.axis(value)))


def _draw_columns(axes: Axes, data: PlotData, name: str, palette: Palette) -> None:
    values = data.series(name)
    bins = histogram(values, data.bins)
    edges = np.array(bins["edges"])
    # A thin line in the background colour separates touching columns.
    axes.bar(
        edges[:-1],
        bins["counts"],
        width=np.diff(edges),
        align="edge",
        color=palette.mark,
        edgecolor=palette.surface,
        linewidth=1,
    )
    curve = density(data.sample(name))
    if curve:
        heights = np.array(curve["y"]) * bins["total_count"] * bins["bin_width"]
        # With long tails a bin can be far wider than the peak, and the curve
        # would tower over the columns it is meant to summarise.
        if heights.max() <= 1.4 * max(bins["counts"]):
            axes.plot(curve["x"], heights, color=palette.text, linewidth=1.6)
    axes.grid(axis="x", visible=False)
    axes.set_ylabel("Rows")
    _compact(axes.xaxis)
    _compact(axes.yaxis)


def draw_histogram(data: PlotData, palette: Palette) -> Figure:
    name = data.values["column"]
    figure, axes = _figure(10, 5.6)
    _draw_columns(axes, data, name, palette)
    values = data.series(name)
    for value, label, style in (
        (values.median(), "median", "-"),
        (values.mean(), "mean", "--"),
    ):
        axes.axvline(
            value,
            color=palette.series[1],
            linestyle=style,
            linewidth=1.5,
            label=f"{label} {fmt.number(value)}",
        )
    axes.legend(loc="upper right")
    axes.set_title(f"Distribution of {fmt.name(name)}")
    axes.set_xlabel(fmt.name(name))
    return figure


def _small_multiples(
    names: Sequence[str],
    values: Callable[[str], np.ndarray],
    title: str,
    draw: Callable[[Axes, np.ndarray], None],
    palette: Palette,
) -> Figure:
    """One panel per column, since columns rarely share a unit."""
    figure = Figure(figsize=(max(5.0, 2.3 * len(names) + 1), 5.6), layout="constrained")
    for index, name in enumerate(names):
        axes = figure.add_subplot(1, len(names), index + 1)
        draw(axes, values(name))
        axes.set_xticks([])
        axes.grid(axis="x", visible=False)
        axes.spines["bottom"].set_visible(False)
        axes.set_title(fmt.truncate(fmt.name(name), 22), fontsize=11)
        _compact(axes.yaxis)
    note = "" if len(names) == 1 else "  ·  each panel has its own scale"
    figure.suptitle(title + note, x=0.01, ha="left", color=palette.muted, fontsize=11)
    return figure


def _draw_box(axes: Axes, values: np.ndarray, palette: Palette, vertical: bool = True) -> None:
    line = {"color": palette.muted, "linewidth": 1.2}
    axes.boxplot(
        values,
        orientation="vertical" if vertical else "horizontal",
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": palette.mark, "edgecolor": palette.mark},
        medianprops={"color": palette.surface, "linewidth": 2},
        whiskerprops=line,
        capprops=line,
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": palette.series[1],
            "markeredgecolor": "none",
            "alpha": 0.6,
        },
    )


def draw_box(data: PlotData, palette: Palette) -> Figure:
    return _small_multiples(
        data.values["columns"],
        data.array,
        "Box plots",
        lambda axes, values: _draw_box(axes, values, palette),
        palette,
    )


def _draw_violin(axes: Axes, values: np.ndarray, palette: Palette) -> None:
    if density(values) is None:  # too few values, or all the same
        axes.scatter(np.ones(len(values)), values, color=palette.mark, s=28)
        return
    body = axes.violinplot(values, showextrema=False, widths=0.8)["bodies"][0]
    body.set(facecolor=palette.mark, edgecolor="none", alpha=0.9)
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    axes.vlines(1, q25, q75, color=palette.surface, linewidth=6)
    axes.scatter([1], [median], color=palette.text, s=28, zorder=3)


def draw_violin(data: PlotData, palette: Palette) -> Figure:
    return _small_multiples(
        data.values["columns"],
        data.sample,
        "Violin plots",
        lambda axes, values: _draw_violin(axes, values, palette),
        palette,
    )


def draw_distribution(data: PlotData, palette: Palette) -> Figure:
    name = data.values["column"]
    values = data.sample(name)
    figure = Figure(figsize=(12, 8), layout="constrained")
    grid = figure.subplots(2, 2)
    _draw_columns(grid[0, 0], data, name, palette)
    grid[0, 0].set_title("Histogram and density")

    ordered = np.sort(values)
    share = np.arange(1, len(ordered) + 1) / len(ordered) * 100
    grid[0, 1].step(ordered, share, where="post", color=palette.mark, linewidth=2)
    grid[0, 1].set(title="Cumulative share", ylabel="% of rows at or below")
    _compact(grid[0, 1].xaxis)

    _draw_box(grid[1, 0], data.array(name), palette, vertical=False)
    grid[1, 0].set_title("Spread and outliers")
    grid[1, 0].set_yticks([])
    grid[1, 0].grid(axis="y", visible=False)
    _compact(grid[1, 0].xaxis)

    axes = grid[1, 1]
    axes.set(title="Against a normal distribution", xlabel="Expected", ylabel="Observed")
    if len(values) > 2 and values.min() < values.max():
        with np.errstate(over="ignore", invalid="ignore"):
            (expected, observed), (slope, intercept, _) = stats.probplot(values)
        axes.scatter(expected, observed, s=10, color=palette.mark, alpha=0.7, linewidths=0)
        ends = np.array([expected[0], expected[-1]])
        axes.plot(ends, slope * ends + intercept, color=palette.series[1], linewidth=1.5)
    _compact(axes.yaxis)
    figure.suptitle(fmt.name(name), x=0.01, ha="left", fontsize=16, fontweight="bold")
    return figure


def draw_heatmap(data: PlotData, palette: Palette) -> Figure:
    matrix, names = data.correlations()
    size = len(names)
    side = max(5.0, min(16.0, 0.62 * size + 3))
    figure, axes = _figure(side + 1.2, side * 0.86)
    colors = LinearSegmentedColormap.from_list(
        "datatui", [palette.series[1], palette.neutral, palette.series[0]]
    )
    cells = np.array([[np.nan if v is None else v for v in row] for row in matrix], dtype=float)
    hidden = np.triu(np.ones_like(cells, dtype=bool))
    image = axes.imshow(np.ma.array(cells, mask=hidden | np.isnan(cells)), colors, vmin=-1, vmax=1)
    if size <= 16:
        for row in range(size):
            for column in range(row):
                value = cells[row, column]
                text = fmt.signed(float(value))
                strong = not palette.dark and abs(value) > 0.6
                axes.text(
                    column,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=palette.surface if strong else palette.text,
                )
    labels = [fmt.truncate(fmt.name(name), 24) for name in names]
    axes.set_xticks(range(size - 1), labels[:-1], rotation=40, ha="right")
    axes.set_yticks(range(1, size), labels[1:])
    axes.set_ylim(size - 0.5, 0.5)
    axes.set_xlim(-0.5, size - 1.5)
    axes.set_xticks(np.arange(-0.5, size), minor=True)
    axes.set_yticks(np.arange(-0.5, size), minor=True)
    axes.grid(visible=False)
    axes.grid(which="minor", color=palette.surface, linewidth=2, alpha=1)
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    bar = figure.colorbar(image, shrink=0.6, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)
    axes.set_title("Pearson correlation")
    return figure


def draw_scatter(data: PlotData, palette: Palette) -> Figure:
    x_name, y_name = data.values["x"], data.values["y"]
    x, y, groups = data.points(palette)
    figure, axes = _figure(10, 6)
    size = 14 if len(x) > 2_000 else 26
    if groups:
        for name, mask, color in groups:
            style = {"s": size, "color": color, "alpha": 0.65, "linewidths": 0}
            # Pooled groups go underneath, or they would bury the named ones.
            order = 1 if color == palette.muted else 2
            axes.scatter(x[mask], y[mask], label=_legend(name), zorder=order, **style)
        axes.legend(title=fmt.name(data.values["hue"]), loc="best")
    else:
        axes.scatter(x, y, s=size, color=palette.mark, alpha=0.55, linewidths=0)
        if trend := trend_line(x, y):
            slope, intercept, r = trend
            ends = np.array([x.min(), x.max()])
            axes.plot(
                ends,
                slope * ends + intercept,
                color=palette.series[1],
                linewidth=2,
                label=f"trend, R² = {r**2:.2f}",
            )
            axes.legend(loc="best")
    axes.set(
        title=f"{fmt.name(y_name)} by {fmt.name(x_name)}",
        xlabel=fmt.name(x_name),
        ylabel=fmt.name(y_name),
    )
    _compact(axes.xaxis)
    _compact(axes.yaxis)
    return figure


def draw_pair(data: PlotData, palette: Palette) -> Figure:
    columns, groups = data.pair_columns(palette)
    names = list(columns)
    size = len(names)
    figure = Figure(figsize=(2.6 * size, 2.4 * size), layout="constrained")
    grid = figure.subplots(size, size, squeeze=False)
    everything: Sequence[tuple[str, Any, str]] = [("", slice(None), palette.mark)]
    for row, vertical in enumerate(names):
        for column, horizontal in enumerate(names):
            axes = grid[row, column]
            if column > row:
                axes.set_axis_off()
                continue
            for _, mask, color in groups or everything:
                order = 1 if color == palette.muted else 2
                if row == column:
                    # Shares rather than counts, so groups of any size compare.
                    axes.hist(
                        columns[vertical][mask],
                        bins=np.histogram_bin_edges(columns[vertical], 20),
                        density=True,
                        histtype="step" if groups else "stepfilled",
                        color=color,
                        linewidth=1.4,
                        zorder=order,
                    )
                    axes.set_yticks([])
                else:
                    x, y = columns[horizontal][mask], columns[vertical][mask]
                    axes.scatter(x, y, s=7, color=color, alpha=0.5, linewidths=0, zorder=order)
            axes.grid(visible=False)
            axes.xaxis.set_major_locator(MaxNLocator(3))
            _compact(axes.xaxis)
            if row != column:
                axes.yaxis.set_major_locator(MaxNLocator(3))
                _compact(axes.yaxis)
            if row == size - 1:
                axes.set_xlabel(fmt.truncate(fmt.name(horizontal), 20))
            if column == 0:
                axes.set_ylabel(fmt.truncate(fmt.name(vertical), 20))
    if groups:
        marks = [Line2D([], [], marker="o", linestyle="", color=color) for *_, color in groups]
        labels = [_legend(name) for name, *_ in groups]
        figure.legend(marks, labels, title=fmt.name(data.values["hue"]), loc="upper right")
    figure.suptitle("Pairwise relationships", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return figure


def draw_categorical(data: PlotData, palette: Palette) -> Figure:
    name = data.values["column"]
    rows, total, hidden = data.frequencies()
    figure, axes = _figure(10, max(2.6, 0.38 * len(rows) + 1.4))
    labels = [fmt.truncate(fmt.name(value), 32) for value, _ in rows]
    counts = [count for _, count in rows]
    positions = range(len(rows))
    axes.barh(positions, counts, height=0.68, color=palette.mark)
    axes.set_yticks(positions, labels)
    axes.invert_yaxis()
    for position, count in zip(positions, counts, strict=True):
        note = f" {count:,} ({count / total * 100:.1f}%)"
        axes.text(count, position, note, va="center", color=palette.muted, fontsize=9.5)
    # Every bar carries its count, so an axis would only repeat them.
    axes.set_xlim(0, max(counts) * 1.16)
    axes.set_xticks([])
    axes.grid(visible=False)
    axes.tick_params(axis="y", length=0)
    axes.spines["bottom"].set_visible(False)
    suffix = f" (top {len(rows)} of {len(rows) + hidden})" if hidden else ""
    axes.set_title(f"{fmt.name(name)}{suffix}")
    return figure


def draw_missing(data: PlotData, palette: Palette) -> Figure:
    shares = data.missing(300)
    names = list(shares)
    figure, axes = _figure(11, max(2.4, 0.32 * len(names) + 1.6))
    colors = LinearSegmentedColormap.from_list("gaps", [palette.neutral, palette.series[1]])
    colors = ListedColormap(
        [palette.neutral, *(colors(0.25 + 0.75 * step / 255) for step in range(1, 256))]
    )
    axes.imshow(
        np.array([shares[name] for name in names]),
        colors,
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    rows = max(1, len(data.df))
    empty = [fmt.percent(data.df[name].null_count() / rows * 100) for name in names]
    labels = [fmt.truncate(fmt.name(name), 26) for name in names]
    axes.set_yticks(range(len(names)), [f"{a}  {b}" for a, b in zip(labels, empty, strict=True)])
    axes.set_yticks(np.arange(-0.5, len(names)), minor=True)
    axes.set_xticks([0, len(shares[names[0]]) - 1], ["first row", "last row"])
    axes.grid(visible=False)
    axes.grid(which="minor", axis="y", color=palette.surface, linewidth=3, alpha=1)
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    axes.set_title("Missing values through the file")
    return figure


def draw_timeseries(data: PlotData, palette: Palette) -> Figure:
    x_name, y_name = data.values["x"], data.values["y"]
    dates, values, averaged = data.timeline(1_500)
    figure, axes = _figure(12, 5.4)
    axes.plot(dates, values, color=palette.mark, linewidth=1, alpha=0.45, label="values")
    window = max(2, len(values) // 25)
    if len(values) >= 10:
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        offset = (window - 1) // 2
        axes.plot(
            dates[offset : offset + len(smooth)],
            smooth,
            color=palette.series[1],
            linewidth=2,
            label=f"moving average, {window} points",
        )
        axes.legend(loc="best")
    note = " (averaged)" if averaged else ""
    axes.set_title(f"{fmt.name(y_name)} over {fmt.name(x_name)}{note}")
    axes.set_ylabel(fmt.name(y_name))
    _compact(axes.yaxis)
    return figure
