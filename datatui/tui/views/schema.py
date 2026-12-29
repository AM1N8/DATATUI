from __future__ import annotations

from typing import Any

from rich.console import Group, RenderableType
from rich.text import Text

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.schema import SemanticType
from datatui.tui.views.base import Heading, Row, TableView


class SchemaView(TableView):
    KEY, LABEL = "schema", "Schema"
    HEADINGS = (
        Heading("Column"),
        Heading("Stored as"),
        Heading("Looks like"),
        Heading("Unique", numeric=True),
        Heading("Missing", numeric=True),
    )

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        # The detail pane charts the values, so have the statistics ready too.
        analyzer.analyze_statistics()
        return analyzer.analyze_schema()

    def show(self, result: dict[str, Any]) -> None:
        counts = result["type_distribution"]
        kinds = ", ".join(f"{count} {kind}" for kind, count in counts.items())
        constant = len(result["constant_columns"])
        note = f"{fmt.megabytes(result['total_memory_mb'])} in memory."
        if constant:
            note += f" {fmt.plural(constant, 'column')} never {_vary(constant)}."
        self.headline(f"{fmt.plural(result['total_columns'], 'column')}: {kinds}", note)
        super().show(result)

    def rows(self, result: dict[str, Any]) -> list[Row]:
        rows = []
        for name, column in result["columns"].items():
            semantic = column.semantic_type
            looks = "" if semantic is SemanticType.NONE else fmt.label(semantic.value)
            missing = column.null_percentage
            rows.append(
                Row(
                    key=name,
                    cells=(
                        self.render_as.name_cell(name, column.data_type),
                        Text(fmt.dtype(column.dtype), self.palette.muted),
                        looks,
                        f"{column.unique_count:,}",
                        Text(
                            fmt.percent(missing) if missing else fmt.MISSING,
                            self.palette.severity(missing, 5, 30)
                            if missing
                            else self.palette.muted,
                        ),
                    ),
                    sort=(
                        name.casefold(),
                        column.dtype,
                        looks or None,
                        column.unique_count,
                        missing,
                    ),
                    columns=(name,),
                )
            )
        return rows

    def detail(self, row: Row, width: int) -> RenderableType:
        assert self.analyzer is not None
        column = self.result["columns"][row.key]
        return Group(
            self.render_as.column_schema(column),
            "",
            self.render_as.column_chart(self.analyzer, row.key, width),
        )


def _vary(count: int) -> str:
    return "varies" if count == 1 else "vary"
