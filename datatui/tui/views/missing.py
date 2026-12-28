from __future__ import annotations

from typing import Any

from rich.console import Group, RenderableType
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.tui.views.base import Heading, Row, TableView
from datatui.visualizers import terminal

METER = 12

_CAUSES = {
    "mcar": "The gaps do not follow any numeric column, so they may well be random.",
    "mar": "The gaps follow other columns, so dropping these rows would skew the data.",
    "all_missing": "The column is empty.",
    "no_missing": "Every row has a value.",
}


class MissingView(TableView):
    KEY, LABEL = "missing", "Missing"
    HEADINGS = (
        Heading("Column"),
        Heading("Missing", numeric=True),
        Heading("Share", numeric=True),
        Heading(""),
    )
    SORT = 1

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        analyzer.missing_matrix(200)
        return analyzer.analyze_missing()

    def show(self, result: dict[str, Any]) -> None:
        affected = len(result["columns_with_missing"])
        if affected:
            sentence = f"{affected} of {fmt.plural(result['columns_count'], 'column')} have gaps"
            if affected == 1:
                sentence = f"1 of {fmt.plural(result['columns_count'], 'column')} has gaps"
            complete = fmt.percent(result["complete_rows_percentage"])
            note = (
                f"{fmt.plural(result['total_missing_values'], 'empty cell')}, "
                f"{fmt.percent(result['overall_missing_percentage'])} of the table. "
                f"{complete} of rows are complete."
            )
        else:
            sentence, note = "Every cell has a value", ""
        self.headline(sentence, note)
        super().show(result)

    def rows(self, result: dict[str, Any]) -> list[Row]:
        assert self.analyzer is not None
        rows = []
        for name, column in result["columns"].items():
            share = column.missing_percentage
            color = self.palette.severity(share, 5, 30)
            rows.append(
                Row(
                    key=name,
                    cells=(
                        self.render_as.name_cell(name, self.analyzer.kinds[name]),
                        f"{column.missing_count:,}",
                        fmt.percent(share),
                        terminal.meter(share / 100, METER, color, self.palette.neutral),
                    ),
                    sort=(name.casefold(), column.missing_count, share, share),
                    columns=(name,),
                )
            )
        return rows

    def detail(self, row: Row, width: int) -> RenderableType:
        assert self.analyzer is not None
        blocks: list[RenderableType] = []
        if self.result["columns"][row.key].missing_count:
            cause = _CAUSES[self.analyzer.missing_type(row.key)]
            blocks += [Text(cause), ""]
        else:
            blocks += [Text(_CAUSES["no_missing"], self.palette.muted), ""]

        shares = self.analyzer.missing_matrix(200)
        affected = self.result["columns_with_missing"]
        if affected:
            others = [name for name in affected if name != row.key][:11]
            strips = {name: shares[name] for name in (row.key, *others)}
            blocks += [
                self.render_as.heading("Where the gaps are"),
                terminal.missing_matrix(strips, width, self.palette),
            ]
        together = [p for p in self.result["patterns"] if row.key in p.columns]
        if together:
            blocks += [
                "",
                self.render_as.heading("Rows by what they lack"),
                self.render_as.missing_patterns(together),
            ]
        return Group(*blocks)
