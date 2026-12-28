"""Charts drawn with text, sized to the space they are given.

Each function returns a Rich ``Text`` that fits ``width`` by ``height`` cells,
so the same charts serve the TUI and the command line.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from rich.cells import cell_len, set_cell_size
from rich.style import Style
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.correlations import trend_line
from datatui.core.distributions import density
from datatui.palette import DARK, Palette
from datatui.visualizers.canvas import Canvas

__all__ = [
    "BoxStats",
    "bar_chart",
    "box_plot",
    "group_plot",
    "heatmap",
    "histogram",
    "line_chart",
    "meter",
    "missing_matrix",
    "pair_grid",
    "scatter_plot",
    "sparkline",
    "time_histogram",
    "violin_plot",
]

_COLUMN_BLOCKS = " ▁▂▃▄▅▆▇█"
_MIN_PLOT = 8


def _stack(lines: Iterable[Text]) -> Text:
    return Text("\n", no_wrap=True, overflow="crop").join(lines)


def _pad(text: str, width: int, right: bool = False) -> str:
    text = fmt.truncate(text, width)
    gap = " " * (width - cell_len(text))
    return gap + text if right else text + gap


def _message(text: str, palette: Palette) -> Text:
    return Text(text, style=palette.muted)


def _scale_line(labels: Sequence[str], width: int) -> str:
    """Spread labels over ``width``: first flush left, last flush right."""
    line = " " * width
    last = len(labels) - 1
    # The ends matter most, so they are placed first and the rest where they fit.
    for index in sorted(range(len(labels)), key=lambda index: index not in (0, last)):
        label = labels[index]
        start = {0: 0, last: width - len(label)}.get(
            index, round(width * index / max(1, last)) - len(label) // 2
        )
        end = start + len(label)
        if start >= 0 and end <= width and not line[max(0, start - 1) : end + 1].strip():
            line = line[:start] + label + line[end:]
    return line


# -- inline marks ----------------------------------------------------------------


def sparkline(values: Sequence[float], width: int, color: str = "") -> Text:
    """Tiny columns for a table cell. Any non-zero value stays visible."""
    if not len(values) or width < 1:
        return Text(" " * width)
    values = _merge_bins(values, width)
    top = max(values) or 1
    marks = (_COLUMN_BLOCKS[max(1, round(v / top * 8)) if v > 0 else 0] for v in values)
    return Text("".join(marks).ljust(width), style=color, no_wrap=True)


def meter(share: float, width: int, color: str, track: str) -> Text:
    """A horizontal gauge for a share from 0 to 1, precise to half a cell.

    The filled part is heavier as well as coloured, so it reads without colour.
    """
    halves = round(max(0.0, min(1.0, share)) * width * 2)
    if share > 0:
        halves = max(1, halves)
    full, half = divmod(halves, 2)
    text = Text("━" * full + "╸" * half, color, no_wrap=True)
    return text.append("─" * (width - full - half), track)


def _merge_bins(values: Sequence[float], limit: int) -> list[float]:
    if len(values) <= limit:
        return list(values)
    return [float(chunk.sum()) for chunk in np.array_split(np.asarray(values, dtype=float), limit)]


# -- charts ----------------------------------------------------------------------


def histogram(
    counts: Sequence[int],
    edges: Sequence[float],
    width: int,
    height: int,
    palette: Palette = DARK,
    median: float | None = None,
) -> Text:
    if not len(counts) or sum(counts) == 0:
        return _message("No values to plot", palette)
    rows = max(2, height - (3 if median is not None else 2))

    # Merging bins to fit raises the tallest one, whose label may need more room.
    gutter, needed = 0, 6
    while needed > gutter:
        gutter = needed
        plot_width = max(_MIN_PLOT, width - gutter)
        values = _merge_bins(counts, plot_width)
        top = max(values)
        top_label, half_label = fmt.axis(top), fmt.axis(top / 2)
        needed = max(len(top_label), len(half_label)) + 2
    column = max(1, plot_width // len(values))
    # Leave a gap between columns once they are wide enough to spare it.
    bar = column - 1 if column > 2 else column
    used = column * len(values)

    lines = []
    for row in range(rows):
        base = (rows - 1 - row) * 8
        label = top_label if row == 0 else half_label if row == rows // 2 and rows > 4 else ""
        line = Text(f"{label:>{gutter - 2}} ", style=palette.muted, no_wrap=True)
        line.append("┤" if label else "│", palette.line)
        cells = []
        for value in values:
            level = round(value / top * rows * 8)
            if value > 0:
                level = max(1, level)
            block = _COLUMN_BLOCKS[max(0, min(8, level - base))]
            cells.append(block * bar + " " * (column - bar))
        line.append("".join(cells), palette.mark)
        lines.append(line)

    indent = " " * (gutter - 1)
    lines.append(Text(indent + "└" + "─" * used, style=palette.line))
    low, high = edges[0], edges[-1]
    if median is not None and high > low:
        position = min(used - 1, max(0, int((median - low) / (high - low) * used)))
        note = f"▲ median {fmt.number(median)}"
        if position + len(note) > used:
            note = f"median {fmt.number(median)} ▲"
            position = max(0, position - len(note) + 1)
        lines.append(Text(" " * (gutter + position) + note, style=palette.text))
    ticks = [fmt.axis(low + (high - low) * share) for share in np.linspace(0, 1, 5)]
    lines.append(Text(" " * gutter + _scale_line(ticks, used), style=palette.muted))
    return _stack(lines)


def time_histogram(
    counts: Sequence[int], ends: tuple[str, str], width: int, height: int, palette: Palette = DARK
) -> Text:
    """A histogram over time, labelled with its first and last date."""
    chart = histogram(counts, list(range(len(counts) + 1)), width, height, palette)
    *body, scale = chart.split("\n")
    gutter = len(scale.plain) - len(scale.plain.lstrip())
    room = max(_MIN_PLOT, body[-1].cell_len - gutter)
    return _stack([*body, Text(" " * gutter + _scale_line(ends, room), style=palette.muted)])


def bar_chart(
    items: Sequence[tuple[str, float, str]],
    width: int,
    palette: Palette = DARK,
    color: str | None = None,
    height: int | None = None,
) -> Text:
    """Rows of ``(label, value, note)`` where the note is printed at the bar's tip."""
    if not items:
        return _message("No values to plot", palette)
    hidden = 0
    if height is not None and len(items) > height:
        hidden = len(items) - max(1, height - 1)
        items = items[: len(items) - hidden]
    label_width = min(max(cell_len(fmt.label(label)) for label, _, _ in items), max(6, width // 3))
    note_width = max(cell_len(note) for _, _, note in items)
    room = max(4, width - label_width - note_width - 2)
    top = max(value for _, value, _ in items) or 1
    lines = []
    for label, value, note in items:
        length = max(1 if value > 0 else 0, round(value / top * room))
        line = Text(_pad(fmt.label(label), label_width) + " ", style=palette.text, no_wrap=True)
        # Three-quarter blocks leave a gap between one bar and the next.
        line.append("▆" * length, color or palette.mark)
        line.append(f" {note}", palette.muted)
        lines.append(line)
    if hidden:
        lines.append(Text(f"… {hidden} more", style=palette.muted))
    return _stack(lines)


@dataclass(frozen=True)
class BoxStats:
    label: str
    low: float
    q25: float
    median: float
    q75: float
    high: float
    outliers: tuple[float, ...] = ()

    @classmethod
    def from_values(cls, label: str, values: np.ndarray) -> BoxStats:
        """Whiskers reach the furthest value within 1.5 IQR of the box."""
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        margin = 1.5 * (q75 - q25)
        inside = values[(values >= q25 - margin) & (values <= q75 + margin)]
        outside = values[(values < q25 - margin) | (values > q75 + margin)]
        return cls(
            label, *map(float, (inside.min(), q25, median, q75, inside.max())), tuple(outside)
        )


def box_plot(boxes: Sequence[BoxStats], width: int, palette: Palette = DARK) -> Text:
    """One row per column, each on its own scale.

    Columns rarely share a unit, and a common axis would flatten all but the
    largest, so the ends of every row are labelled instead.
    """
    if not boxes:
        return _message("Choose at least one numeric column", palette)
    room = max(20, width)
    lines = []
    for box in boxes:
        low = min((box.low, *box.outliers))
        high = max((box.high, *box.outliers))
        middle = f"median {fmt.number(box.median)}"
        if box.outliers:
            middle += f" · {fmt.plural(len(box.outliers), 'outlier')}"
        scale = _scale_line([fmt.axis(low), middle, fmt.axis(high)], room)
        lines += [
            Text(fmt.truncate(fmt.label(box.label), room), style=f"bold {palette.text}"),
            _draw_box(box, low, high, room, palette),
            Text(scale, style=palette.muted),
            Text(),
        ]
    return _stack(lines[:-1])


def group_plot(boxes: Sequence[BoxStats], width: int, palette: Palette = DARK) -> Text:
    """Compare one number across groups: a row per group on a common scale.

    The scale covers the whiskers. Outliers beyond them would squeeze the boxes
    into a corner, so those are only counted.
    """
    if not boxes:
        return _message("No rows have both values", palette)
    label_width = min(max(cell_len(fmt.label(box.label)) for box in boxes), max(8, width // 4))
    notes = [f" {fmt.number(box.median)}" for box in boxes]
    note_width = max(map(len, notes))
    room = max(_MIN_PLOT, width - label_width - note_width - 1)
    low, high = min(box.low for box in boxes), max(box.high for box in boxes)
    lines = [Text(" " * (label_width + 1 + room) + "median".rjust(note_width), palette.muted)]
    for box, note in zip(boxes, notes, strict=True):
        line = Text(_pad(fmt.label(box.label), label_width) + " ", style=palette.text)
        inside = replace(box, outliers=tuple(v for v in box.outliers if low <= v <= high))
        # A thin body, or boxes on neighbouring rows would run into each other.
        line.append_text(_draw_box(inside, low, high, room, palette, body="━"))
        lines.append(line.append(note.rjust(note_width), palette.muted))
    scale = _scale_line([fmt.axis(low), fmt.axis(high)], room)
    lines.append(Text(" " * (label_width + 1) + scale, style=palette.muted))
    return _stack(lines)


def _draw_box(
    box: BoxStats, low: float, high: float, room: int, palette: Palette, body: str = "█"
) -> Text:
    span = (high - low) or 1

    def at(value: float) -> int:
        return round((value - low) / span * (room - 1))

    cells = [(" ", "")] * room
    for value in box.outliers:
        cells[at(value)] = ("•", palette.series[1])
    for index in range(at(box.low), at(box.high) + 1):
        cells[index] = ("─", palette.muted)
    cells[at(box.low)] = ("├", palette.muted)
    cells[at(box.high)] = ("┤", palette.muted)
    for index in range(at(box.q25), at(box.q75) + 1):
        cells[index] = (body, palette.mark)
    ground = f" on {palette.mark}" if body == "█" else ""
    ink = palette.ink if ground else palette.text
    cells[at(box.median)] = ("┃", f"bold {ink}{ground}")
    line = Text(no_wrap=True)
    for character, style in cells:
        line.append(character, style)
    return line


def violin_plot(
    samples: Sequence[tuple[str, np.ndarray]], width: int, palette: Palette = DARK, rows: int = 3
) -> Text:
    """Mirrored density per column, each on its own scale."""
    if not samples:
        return _message("Choose at least one numeric column", palette)
    room = max(20, width)
    lines = []
    for label, values in samples:
        lines.append(Text(fmt.truncate(fmt.label(label), room), style=f"bold {palette.text}"))
        low, high = float(values.min()), float(values.max())
        curve = density(values)
        if curve is None:
            reason = f"Every value is {fmt.number(low)}" if low == high else "Too few values"
            lines += [_message(reason, palette), Text()]
            continue
        canvas = Canvas(room, rows)
        heights = np.interp(np.linspace(low, high, canvas.width), curve["x"], curve["y"])
        reach = heights / heights.max() * (canvas.height / 2 - 1)
        centre = canvas.height // 2
        median = round((float(np.median(values)) - low) / (high - low) * (canvas.width - 1))
        for x, half in enumerate(reach):
            canvas.column(x, centre - 1 - round(half), centre + round(half), palette.mark)
        canvas.column(median, 0, canvas.height - 1, palette.text)
        lines += canvas.render()
        ticks = [fmt.axis(low), f"median {fmt.number(float(np.median(values)))}", fmt.axis(high)]
        lines += [Text(_scale_line(ticks, room), style=palette.muted), Text()]
    return _stack(lines[:-1])


@dataclass(frozen=True)
class _Frame:
    """Axes around a braille canvas."""

    canvas: Canvas
    low: float
    high: float
    x_ticks: Sequence[str]

    def render(self, palette: Palette, gutter: int) -> list[Text]:
        lines = []
        body = self.canvas.render()
        for index, content in enumerate(body):
            label = ""
            if index == 0:
                label = fmt.axis(self.high)
            elif index == len(body) - 1:
                label = fmt.axis(self.low)
            elif index == len(body) // 2 and len(body) > 5:
                label = fmt.axis(self.high - (self.high - self.low) * index / (len(body) - 1))
            line = Text(f"{label:>{gutter - 2}} ", style=palette.muted, no_wrap=True)
            line.append("┤" if label else "│", palette.line)
            line.append_text(content)
            lines.append(line)
        width = self.canvas.columns
        lines.append(Text(" " * (gutter - 1) + "└" + "─" * width, style=palette.line))
        lines.append(Text(" " * gutter + _scale_line(self.x_ticks, width), style=palette.muted))
        return lines


def _gutter(low: float, high: float) -> int:
    return max(4, *(len(fmt.axis(value)) for value in (low, high, (low + high) / 2))) + 2


def _position(values: np.ndarray, low: float, high: float, dots: int) -> np.ndarray:
    return np.rint((values - low) / ((high - low) or 1) * (dots - 1)).astype(int)


def scatter_plot(
    x: np.ndarray,
    y: np.ndarray,
    width: int,
    height: int,
    palette: Palette = DARK,
    groups: Sequence[tuple[str, np.ndarray, str]] = (),
    trend: bool = True,
) -> Text:
    """Points as braille dots, optionally split into ``(name, mask, color)`` groups."""
    if not len(x):
        return _message("No rows have both values", palette)
    x_low, x_high = float(x.min()), float(x.max())
    y_low, y_high = float(y.min()), float(y.max())
    gutter = _gutter(y_low, y_high)
    canvas = Canvas(max(_MIN_PLOT, width - gutter), max(3, height - 2 - bool(groups)))
    columns = _position(x, x_low, x_high, canvas.width)
    rows = _position(y, y_low, y_high, canvas.height)

    fitted = trend_line(x, y) if trend and not groups else None
    if fitted:
        slope, intercept, _ = fitted
        for column in range(canvas.width):
            value = slope * (x_low + (x_high - x_low) * column / (canvas.width - 1)) + intercept
            if y_low <= value <= y_high:
                row = int(_position(np.array([value]), y_low, y_high, canvas.height)[0])
                canvas.dot(column, row, palette.series[1])
    series = groups or [("", np.ones(len(x), dtype=bool), palette.mark)]
    for _, mask, color in series:
        for column, row in {*zip(columns[mask].tolist(), rows[mask].tolist(), strict=True)}:
            canvas.dot(column, row, color)

    ticks = [fmt.axis(x_low + (x_high - x_low) * share) for share in np.linspace(0, 1, 5)]
    lines = _Frame(canvas, y_low, y_high, ticks).render(palette, gutter)
    if groups:
        legend = Text(" " * gutter, no_wrap=True)
        for name, _, color in series:
            legend.append("● ", color)
            legend.append(f"{fmt.truncate(fmt.label(name), 20)}  ", palette.muted)
        lines.insert(0, legend)
    return _stack(lines)


def line_chart(
    y: Sequence[float | None],
    x_ticks: Sequence[str],
    width: int,
    height: int,
    palette: Palette = DARK,
) -> Text:
    """A line through evenly spaced values; None leaves a gap."""
    known = [value for value in y if value is not None]
    if not known:
        return _message("No values to plot", palette)
    low, high = min(known), max(known)
    gutter = _gutter(low, high)
    canvas = Canvas(max(_MIN_PLOT, width - gutter), max(3, height - 2))
    previous: tuple[int, int] | None = None
    for index, value in enumerate(y):
        if value is None:
            previous = None
            continue
        column = round(index / max(1, len(y) - 1) * (canvas.width - 1))
        row = int(_position(np.array([value]), low, high, canvas.height)[0])
        canvas.line(*(previous or (column, row)), column, row, palette.mark)
        previous = (column, row)
    return _stack(_Frame(canvas, low, high, x_ticks).render(palette, gutter))


def heatmap(
    matrix: Sequence[Sequence[float | None]],
    labels: Sequence[str],
    width: int,
    palette: Palette = DARK,
    height: int | None = None,
) -> Text:
    """Correlation matrix, with values printed in the cells when they fit.

    Rows are numbered and columns carry the numbers, since names seldom fit
    over a narrow column.
    """
    if len(labels) < 2:
        return _message("At least two columns are needed", palette)
    digits = len(str(len(labels)))
    label_width = min(max(cell_len(fmt.label(name)) for name in labels), max(8, width // 4))
    side = digits + 1 + label_width + 1
    cell = max(2, min(8, (width - side) // len(labels)))
    shown = min(len(labels), max(1, (width - side) // cell))
    if height is not None:
        shown = min(shown, max(2, height - 1 - (shown > height - 1)))

    header = Text(" " * side, no_wrap=True)
    for column in range(shown):
        header.append(str(column + 1).center(cell)[:cell], palette.muted)
    lines = [header]
    for index in range(shown):
        line = Text(f"{index + 1:>{digits}} ", style=palette.muted, no_wrap=True)
        line.append(_pad(fmt.label(labels[index]), label_width) + " ", palette.text)
        for column in range(shown):
            value = matrix[index][column]
            if value is None:
                line.append("·".center(cell), palette.muted)
                continue
            ground = palette.neutral if index == column else palette.diverging(value)
            text = "" if index == column or cell < 5 else fmt.signed(value)
            # On a light theme strong cells are dark enough to need light text.
            ink = "#ffffff" if abs(value) > 0.5 else palette.ink
            line.append(text.center(cell), Style(color=ink, bgcolor=ground))
        lines.append(line)
    if shown < len(labels):
        lines.append(_message(f"Showing {shown} of {len(labels)} columns", palette))
    return _stack(lines)


def missing_matrix(
    shares: dict[str, list[float]],
    width: int,
    palette: Palette = DARK,
    height: int | None = None,
) -> Text:
    """Where values are missing, from the first row (left) to the last (right)."""
    if not shares or not any(shares.values()):
        return _message("No rows to show", palette)
    names = list(shares)
    limit = len(names) if height is None else max(1, height - 2)
    label_width = min(max(cell_len(fmt.label(name)) for name in names), max(8, width // 4))
    room = max(_MIN_PLOT, width - label_width - 1)
    lines = []
    for name in names[:limit]:
        buckets = np.asarray(shares[name], dtype=float)
        line = Text(_pad(fmt.label(name), label_width) + " ", style=palette.text, no_wrap=True)
        for index in range(room):
            start = index * len(buckets) // room
            stop = max(start + 1, (index + 1) * len(buckets) // room)
            share = float(buckets[start:stop].mean())
            # Height as well as colour, so it still reads without colour. Even a
            # sliver of missing rows must be distinguishable from none.
            if share == 0:
                line.append("▁", palette.neutral)
            else:
                line.append(_COLUMN_BLOCKS[max(3, round(share * 8))], palette.series[1])
        lines.append(line)
    scale = _scale_line(["first row", "last row"], room)
    lines.append(Text(" " * (label_width + 1) + scale, style=palette.muted))
    if len(names) > limit:
        lines.append(_message(f"… {len(names) - limit} more columns", palette))
    return _stack(lines)


def pair_grid(
    data: dict[str, np.ndarray], width: int, height: int, palette: Palette = DARK
) -> Text:
    """Small scatter plots below the diagonal, correlations above it."""
    names = list(data)
    if len(names) < 2:
        return _message("Choose at least two numeric columns", palette)
    size = len(names)
    cell_width = max(8, (width - (size - 1)) // size)
    cell_height = max(3, (height - (size - 1)) // size)
    lines: list[Text] = []
    for row, vertical in enumerate(names):
        panels = []
        for column, horizontal in enumerate(names):
            x, y = data[horizontal], data[vertical]
            if row == column:
                panels.append(_caption(fmt.label(vertical), cell_width, cell_height, palette.text))
            elif row > column:
                canvas = Canvas(cell_width, cell_height)
                points = zip(
                    _position(x, x.min(), x.max(), canvas.width).tolist(),
                    _position(y, y.min(), y.max(), canvas.height).tolist(),
                    strict=True,
                )
                for point in {*points}:
                    canvas.dot(*point, palette.mark)
                panels.append(canvas.render())
            else:
                defined = x.std() > 0 and y.std() > 0
                value = float(np.corrcoef(x, y)[0, 1]) if defined else math.nan
                note = f"r = {fmt.signed(value)}" if defined else "undefined"
                panels.append(_caption(note, cell_width, cell_height, palette.muted))
        for index in range(cell_height):
            line = Text(no_wrap=True)
            for column, panel in enumerate(panels):
                line.append("│" if column else "", palette.line).append_text(panel[index])
            lines.append(line)
        if row < size - 1:
            lines.append(Text("┼".join(["─" * cell_width] * size), style=palette.line))
    return _stack(lines)


def _caption(text: str, width: int, height: int, color: str) -> list[Text]:
    text = fmt.truncate(text, width - 2)
    left = (width - cell_len(text)) // 2
    blank = " " * width
    middle = set_cell_size(" " * left + text, width)
    return [Text(middle if row == height // 2 else blank, style=color) for row in range(height)]
