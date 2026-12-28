from __future__ import annotations

from typing import Any

from rich.console import Group, RenderableType

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import DataType, numeric_values
from datatui.core.outliers import MAX_MULTIVARIATE_ROWS
from datatui.tui.views.base import Heading, Row, TableView
from datatui.visualizers import terminal

METER = 10


class OutliersView(TableView):
    KEY, LABEL = "outliers", "Outliers"
    HEADINGS = (
        Heading("Column"),
        Heading("IQR", numeric=True),
        Heading("Z-score", numeric=True),
        Heading("MAD", numeric=True),
        Heading("Share", numeric=True),
        Heading(""),
    )
    SORT = 4

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        return analyzer.analyze_outliers()

    def show(self, result: dict[str, Any]) -> None:
        items = result["univariate"]
        affected = result["summary"]["columns_with_outliers_count"]
        unusual = result["multivariate"]
        if not items:
            self.headline("There are no numeric columns to check")
        elif not affected:
            self.headline("No value is far from the rest")
        else:
            verb = "has" if affected == 1 else "have"
            note = "Counts of values outside the normal range, by three methods."
            if unusual and unusual.outlier_count:
                note += f" {fmt.plural(unusual.outlier_count, 'row')} stand out across columns."
            elif self.analyzer and self.analyzer.total_rows > MAX_MULTIVARIATE_ROWS:
                note += " The file is too long to compare whole rows."
            self.headline(
                f"{affected} of {fmt.plural(len(items), 'numeric column')} {verb} outliers", note
            )
        super().show(result)

    def nothing(self) -> str:
        return "Outliers need at least one numeric column"

    def rows(self, result: dict[str, Any]) -> list[Row]:
        rows = []
        for name, item in result["univariate"].items():
            counts = (
                item.iqr_outlier_count,
                item.zscore_outlier_count,
                item.mad_outlier_count,
            )
            share = item.outlier_percentage
            color = self.palette.severity(share, 1, 5)
            rows.append(
                Row(
                    key=name,
                    cells=(
                        self.render_as.name_cell(name, DataType.NUMERIC),
                        *(f"{count:,}" for count in counts),
                        fmt.percent(share),
                        terminal.meter(share / 100, METER, color, self.palette.neutral),
                    ),
                    sort=(name.casefold(), *counts, share, share),
                    columns=(name,),
                )
            )
        return rows

    def detail(self, row: Row, width: int) -> RenderableType:
        assert self.analyzer is not None
        item = self.result["univariate"][row.key]
        values = numeric_values(self.analyzer.df[row.key]).to_numpy()
        if len(values) == 0:
            return "This column has no values"
        blocks: list[RenderableType] = [
            terminal.box_plot(
                [terminal.BoxStats.from_values(row.key, values)], width, self.palette
            ),
            "",
            self.render_as.facts(
                [
                    (
                        "Normal range",
                        f"{fmt.number(item.iqr_lower_bound)} to {fmt.number(item.iqr_upper_bound)}",
                    ),
                    ("Method", "within 1.5 times the interquartile range of the middle half"),
                ]
            ),
        ]
        if item.outlier_values:
            blocks += [
                "",
                self.render_as.heading("Most extreme"),
                self.render_as.extreme_values(item),
            ]
        if unusual := self.result["multivariate"]:
            blocks += [
                "",
                self.render_as.heading("Unusual rows"),
                self.render_as.unusual_rows(unusual),
            ]
        return Group(*blocks)
