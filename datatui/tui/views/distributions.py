from __future__ import annotations

from collections import Counter
from typing import Any

from rich.console import Group, RenderableType
from rich.text import Text
from textual.binding import Binding

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.distributions import histogram
from datatui.core.kinds import DataType, numeric_values
from datatui.tui.views.base import Heading, Row, TableView
from datatui.visualizers import terminal

SPARK = 14


class DistributionsView(TableView):
    KEY, LABEL = "distributions", "Distributions"
    HEADINGS = (
        Heading("Column"),
        Heading("Histogram"),
        Heading("Shape"),
        Heading("Skewness", numeric=True),
    )

    BINDINGS = [
        Binding("plus,equals_sign", "bins(5)", "More bins", key_display="+"),
        Binding("minus", "bins(-5)", "Fewer bins", key_display="-"),
    ]

    def on_mount(self) -> None:
        self.bins = self.explorer.settings.bins

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        return analyzer.analyze_distributions()["distributions"]

    def action_bins(self, change: int) -> None:
        self.bins = max(5, min(200, self.bins + change))
        self._schedule_detail()

    def show(self, result: dict[str, Any]) -> None:
        shapes = Counter(fmt.label(item.distribution_type) for item in result.values())
        if shapes:
            common = ", ".join(f"{count} {shape}" for shape, count in shapes.most_common(4))
            self.headline(
                f"{fmt.plural(len(result), 'numeric column')}: {common}",
                "Skewness says which way the tail leans, and how far.",
            )
        else:
            self.headline("There are no numeric columns to describe")
        super().show(result)

    def nothing(self) -> str:
        return "Distributions need at least one numeric column"

    def rows(self, result: dict[str, Any]) -> list[Row]:
        rows = []
        for name, item in result.items():
            counts, shape = item.histogram["counts"], fmt.label(item.distribution_type)
            known = bool(counts)
            rows.append(
                Row(
                    key=name,
                    cells=(
                        self.render_as.name_cell(name, DataType.NUMERIC),
                        terminal.sparkline(counts, SPARK, self.palette.mark),
                        shape,
                        fmt.number(item.skewness) if known else fmt.MISSING,
                    ),
                    sort=(
                        name.casefold(),
                        None,
                        shape,
                        item.skewness if known else None,
                    ),
                    columns=(name,),
                )
            )
        return rows

    def detail(self, row: Row, width: int) -> RenderableType:
        assert self.analyzer is not None
        item = self.result[row.key]
        values = numeric_values(self.analyzer.df[row.key])
        if len(values) == 0:
            return Text("This column has no values", self.palette.muted)
        bins = histogram(values, self.bins)
        quartiles = item.quartiles
        middle = f"{fmt.number(quartiles['q25'])} to {fmt.number(quartiles['q75'])}"
        return Group(
            terminal.histogram(
                bins["counts"], bins["edges"], width, 14, self.palette, quartiles["median"]
            ),
            "",
            self.render_as.facts(
                [
                    ("Middle half", middle),
                    ("Kurtosis", fmt.number(item.kurtosis)),
                    ("Best fit", item.fit_label),
                    ("Bins", f"{len(bins['counts'])}, change with + and -"),
                ]
            ),
            "",
            self.render_as.normality(item),
        )
