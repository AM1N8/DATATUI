from __future__ import annotations

from typing import Any

from rich.console import Group, RenderableType

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.statistics import DatetimeStats, NumericStats
from datatui.tui.views.base import Heading, Row, TableView


class StatisticsView(TableView):
    """One row per column of any kind: what is typical, and how far values stray."""

    KEY, LABEL = "statistics", "Statistics"
    HEADINGS = (
        Heading("Column"),
        Heading("Typical", numeric=True),
        Heading("Lowest", numeric=True),
        Heading("Highest", numeric=True),
    )

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        analyzer.analyze_distributions()
        return analyzer.analyze_statistics()["statistics"]

    def show(self, result: dict[str, Any]) -> None:
        numeric = sum(isinstance(item, NumericStats) for item in result.values())
        self.headline(
            f"{numeric} of {fmt.plural(len(result), 'column')} are numeric",
            "Typical is the median, or the most common value.",
        )
        super().show(result)

    def rows(self, result: dict[str, Any]) -> list[Row]:
        assert self.analyzer is not None
        rows = []
        for name, item in result.items():
            typical, low, high = _figures(item)
            rows.append(
                Row(
                    key=name,
                    cells=(
                        self.render_as.name_cell(name, self.analyzer.kinds[name]),
                        *(self.render_as.value(value, 20) for value in (typical, low, high)),
                    ),
                    sort=(name.casefold(), *map(_number, (typical, low, high))),
                    columns=(name,),
                )
            )
        return rows

    def detail(self, row: Row, width: int) -> RenderableType:
        assert self.analyzer is not None
        chart = self.render_as.column_chart(self.analyzer, row.key, width)
        return Group(chart, "", self.render_as.column_statistics(self.result[row.key]))


def _figures(item: Any) -> tuple[Any, Any, Any]:
    """What is typical, lowest and highest, where that makes sense."""
    if isinstance(item, NumericStats) and item.count:
        return float(item.median), float(item.min), float(item.max)
    if isinstance(item, DatetimeStats):
        return None, item.min, item.max
    return getattr(item, "mode", None), None, None


def _number(value: Any) -> float | None:
    """Only numbers can be ranked against each other."""
    return value if isinstance(value, float) else None
