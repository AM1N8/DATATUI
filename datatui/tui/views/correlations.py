from __future__ import annotations

from typing import Any

import polars as pl
from rich.console import Group, RenderableType
from rich.text import Text
from textual.binding import Binding

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.correlations import METHOD_LABELS, CorrelationPair, strength_label, strength_text
from datatui.core.kinds import DataType, numeric_values
from datatui.tui.views.base import Heading, Row, TableView
from datatui.visualizers import terminal
from datatui.visualizers.catalog import PLOTS, prepare

METER = 10
NAME = 20
MAX_PAIRS = 500
MAX_GROUPS = 8

_MEASURES = {
    "top_correlations": "the strongest measure for each pair",
    "pearson": "Pearson, for straight lines",
    "spearman": "Spearman, for any steady rise or fall",
    "cramers_v": "Cramér's V, for pairs of categories",
    "mixed": "numbers against categories",
}


class CorrelationsView(TableView):
    KEY, LABEL = "correlations", "Correlations"
    MASTER_TITLE = "Pairs"
    HEADINGS = (
        Heading("Column"),
        Heading("With"),
        Heading("Strength", numeric=True),
        Heading(""),
    )
    SORT = 2

    BINDINGS = [Binding("m", "measure", "Measure")]

    def __init__(self) -> None:
        super().__init__()
        self.measure = "top_correlations"

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        return analyzer.analyze_correlations()

    def action_measure(self) -> None:
        names = [*_MEASURES]
        self.measure = names[(names.index(self.measure) + 1) % len(names)]
        if self.result is not None:
            self.show(self.result)

    def show(self, result: dict[str, Any]) -> None:
        strong = [p for p in result["top_correlations"] if abs(p.correlation) >= 0.5]
        if strong:
            verb = "moves" if len(strong) == 1 else "move"
            sentence = f"{fmt.plural(len(strong), 'pair')} of columns {verb} together"
        elif result["top_correlations"]:
            sentence = "No two columns are strongly related"
        else:
            sentence = "There are no columns to compare"
        self.headline(sentence, f"Showing {_MEASURES[self.measure]}. Press m to change.")
        super().show(result)

    def nothing(self) -> str:
        return "No pair of columns can be compared this way"

    def rows(self, result: dict[str, Any]) -> list[Row]:
        ranked = sorted(result[self.measure], key=lambda pair: -abs(pair.correlation))
        rows = []
        for pair in ranked[:MAX_PAIRS]:
            value = pair.correlation
            color = self.palette.series[0 if value >= 0 else 1]
            rows.append(
                Row(
                    key=f"{pair.column1}\0{pair.column2}",
                    cells=(
                        fmt.truncate(pair.column1, NAME),
                        fmt.truncate(pair.column2, NAME),
                        strength_text(pair),
                        terminal.meter(abs(value), METER, color, self.palette.neutral),
                    ),
                    sort=(
                        pair.column1.casefold(),
                        pair.column2.casefold(),
                        abs(value),
                        abs(value),
                    ),
                    columns=(pair.column1, pair.column2),
                )
            )
        return rows

    def go_to_columns(self, columns: list[str]) -> None:
        self.go_to("\0".join(columns))

    def detail(self, row: Row, width: int) -> RenderableType:
        pair = self._pair(row)
        value = pair.correlation
        relation = Text.assemble(
            (strength_text(pair), "bold"),
            f"  {strength_label(value)}, ",
            METHOD_LABELS[pair.method],
        )
        blocks: list[RenderableType] = [relation, "", self._chart(pair, width)]
        matrix = {"spearman": "spearman_matrix", "cramers_v": "cramers_v_matrix"}.get(
            self.measure, "correlation_matrix"
        )
        names = self.result[matrix]["columns"]
        if len(names) > 2:
            label = "Cramér's V" if self.measure == "cramers_v" else self.measure.capitalize()
            label = label if self.measure in ("spearman", "cramers_v") else "Pearson"
            blocks += [
                "",
                self.render_as.heading(f"{label} between all columns"),
                terminal.heatmap(self.result[matrix]["matrix"], names, width, self.palette),
            ]
        return Group(*blocks)

    def _pair(self, row: Row) -> CorrelationPair:
        return next(
            pair
            for pair in self.result[self.measure]
            if (pair.column1, pair.column2) == row.columns
        )

    def _chart(self, pair: CorrelationPair, width: int) -> RenderableType:
        """Draw the pair in the way that suits its types."""
        assert self.analyzer is not None
        kinds, df = self.analyzer.kinds, self.analyzer.df
        first, second = pair.column1, pair.column2
        numeric = [name for name in (first, second) if kinds[name] is DataType.NUMERIC]
        if len(numeric) == 2:
            data = prepare(PLOTS["scatter"], df, {"x": first, "y": second}, kinds)
            x, y, _ = data.points(self.palette)
            return Group(
                Text(
                    f"{fmt.label(second)} (up) by {fmt.label(first)} (across)", self.palette.muted
                ),
                terminal.scatter_plot(x, y, width, 14, self.palette),
            )
        if numeric:
            (number,) = numeric
            group = second if number == first else first
            return Group(
                Text(f"{fmt.label(number)} by {fmt.label(group)}", self.palette.muted),
                terminal.group_plot(_groups(df, number, group), width, self.palette),
            )
        return self.render_as.cross_table(df, first, second)

    def open_row(self, row: Row) -> None:
        assert self.analyzer is not None
        if all(self.analyzer.kinds[name] is DataType.NUMERIC for name in row.columns):
            self.explorer.open_plot("scatter", {"x": row.columns[0], "y": row.columns[1]})
        else:
            super().open_row(row)


def _groups(df: pl.DataFrame, number: str, group: str) -> list[terminal.BoxStats]:
    """Summarise a number for each of the most common groups."""
    frame = df.select(pl.col(group).cast(pl.String).alias("group"), pl.col(number).alias("number"))
    frame = frame.drop_nulls()
    names = frame["group"].value_counts(sort=True)["group"].head(MAX_GROUPS).to_list()
    boxes = []
    for name in names:
        values = numeric_values(frame.filter(pl.col("group") == name)["number"]).to_numpy()
        if len(values):
            boxes.append(terminal.BoxStats.from_values(name, values))
    return sorted(boxes, key=lambda box: -box.median)
