from __future__ import annotations

from typing import Any

from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, OptionList
from textual.widgets.option_list import Option

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import DataType
from datatui.tui.views.base import View
from datatui.tui.widgets import Gauge, Pane
from datatui.visualizers import terminal

SAMPLE_ROWS = 100
SAMPLE_COLUMNS = 100

_SENTENCES = {
    "excellent": "This data is in excellent shape",
    "good": "This data is in good shape",
    "fair": "This data needs some attention",
    "poor": "This data needs work before you rely on it",
}


class OverviewView(View):
    KEY, LABEL = "overview", "Overview"

    def compose_body(self) -> ComposeResult:
        with Horizontal(id="summary"):
            with Vertical(id="quality", classes="panel") as quality:
                quality.border_title = "Quality"
                yield Gauge(id="gauge")
                yield Pane(id="parts")
            findings = OptionList(id="findings", classes="panel")
            findings.border_title = "Findings"
            yield findings
        with Vertical(id="rows", classes="panel") as rows:
            rows.border_title = "First rows"
            yield DataTable(cursor_type="cell", cursor_foreground_priority="renderable")

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, Any]:
        return {
            "quality": analyzer.get_data_quality_score(),
            "findings": analyzer.get_insights(),
            "kinds": analyzer.kinds,
        }

    def show(self, result: dict[str, Any]) -> None:
        quality, findings = result["quality"], result["findings"]
        assert self.analyzer is not None
        if self.analyzer.total_rows and self.analyzer.total_columns:
            sentence = _SENTENCES[quality["quality_rating"]]
        else:
            sentence = "This file has no data rows"
        serious = sum(finding.severity < 2 for finding in findings)
        note = (
            f"{fmt.plural(serious, 'finding')} worth a look. Press enter on one for the evidence."
            if serious
            else "Nothing needs fixing. Press ? for the keys."
        )
        self.headline(sentence, note)
        self.query_one(Gauge).show(quality["overall_score"], quality["quality_rating"])
        self.query_one("#parts", Pane).show(self._parts(quality))

        options = self.query_one("#findings", OptionList)
        options.clear_options()
        for finding in findings:
            mark, color = self.render_as.severity(finding.severity)
            line = Text.assemble(
                (f"{mark} ", f"bold {color}"),
                (finding.title, "bold"),
                (f"\n  {finding.detail}", self.palette.muted),
            )
            options.add_option(Option(line))
        if findings:
            options.highlighted = 0
        else:
            done = Text.assemble(("✓ ", self.palette.success), "Nothing unusual stands out")
            options.add_option(Option(done, disabled=True))
        self._show_rows(result["kinds"])

    def _parts(self, quality: dict[str, Any]) -> Table:
        grid = Table.grid(padding=(0, 1))
        grid.add_column(style=self.palette.muted, no_wrap=True)
        grid.add_column(width=14)
        grid.add_column(justify="right")
        for label, key in (
            ("Complete", "completeness_score"),
            ("No duplicates", "uniqueness_score"),
            ("In normal range", "outlier_score"),
            ("Clean schema", "schema_score"),
        ):
            value = quality[key]
            color = self.palette.rating(value)
            meter = terminal.meter(value / 100, 14, color, self.palette.neutral)
            grid.add_row(label, meter, f"{value:.0f}")
        return grid

    def _show_rows(self, kinds: dict[str, DataType]) -> None:
        assert self.analyzer is not None
        frame = self.analyzer.df
        table = self.query_one("#rows DataTable", DataTable)
        table.clear(columns=True)
        names = frame.columns[:SAMPLE_COLUMNS]
        for index, name in enumerate(names):
            label = self.render_as.name_cell(name, kinds[name])
            label.justify = "right" if kinds[name] is DataType.NUMERIC else "left"
            table.add_column(label, key=str(index))
        for row in frame.select(names).head(SAMPLE_ROWS).iter_rows():
            table.add_row(
                *(
                    self.render_as.stored(value, 32, right=kinds[name] is DataType.NUMERIC)
                    for name, value in zip(names, row, strict=True)
                )
            )
        shown = min(SAMPLE_ROWS, len(frame))
        self.query_one("#rows").border_subtitle = f"{shown:,} of {len(frame):,}"

    def focus_main(self) -> None:
        self.query_one("#findings", OptionList).focus()

    @on(OptionList.OptionSelected, "#findings")
    def _open_finding(self, event: OptionList.OptionSelected) -> None:
        finding = self.result["findings"][event.option_index]
        self.explorer.show_view(finding.view, finding.columns)

    @on(DataTable.CellSelected)
    def _open_column(self, event: DataTable.CellSelected) -> None:
        assert self.analyzer is not None
        self.explorer.inspect_column(self.analyzer.df.columns[event.coordinate.column])
