"""Behaviour that views share: loading, failing, sorting, filtering, details."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import RenderableType
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Vertical, VerticalScroll
from textual.coordinate import Coordinate
from textual.timer import Timer
from textual.widgets import DataTable, Input
from textual.worker import get_current_worker

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.palette import Palette
from datatui.render import Renderer
from datatui.tui.widgets import Headline, Pane

if TYPE_CHECKING:
    from datatui.tui.app import DatatuiApp

__all__ = ["Heading", "Row", "TableView", "View"]


class View(Vertical):
    """One screenful of analysis.

    ``analyse`` runs in a worker thread and may be slow, so it must not touch
    widgets. Its result is handed to ``show`` on the main thread.
    """

    KEY: ClassVar[str]
    LABEL: ClassVar[str]

    def __init__(self) -> None:
        super().__init__(id=self.KEY)
        self.analyzer: DataAnalyzer | None = None
        self.result: Any = None

    @property
    def explorer(self) -> DatatuiApp:
        return self.app  # type: ignore[return-value]

    @property
    def palette(self) -> Palette:
        return self.explorer.palette

    @property
    def render_as(self) -> Renderer:
        return Renderer(self.palette)

    def compose(self) -> ComposeResult:
        yield Headline()
        yield from self.compose_body()

    def compose_body(self) -> ComposeResult:
        raise NotImplementedError

    def analyse(self, analyzer: DataAnalyzer) -> Any:
        raise NotImplementedError

    def show(self, result: Any) -> None:
        raise NotImplementedError

    def headline(self, sentence: str, note: str = "") -> None:
        self.query_one(Headline).show(sentence, note)

    # -- lifecycle -----------------------------------------------------------------

    def activate(self, analyzer: DataAnalyzer) -> None:
        """Called whenever the view comes to the front; analyses each dataset once."""
        if self.analyzer is not analyzer:
            self.analyzer, self.result = analyzer, None
            self.loading = True
            self._run(analyzer)
        else:
            self.focus_main()

    @work(thread=True, exclusive=True, group="analyse")
    def _run(self, analyzer: DataAnalyzer) -> None:
        worker = get_current_worker()
        try:
            result = self.analyse(analyzer)
        except Exception as error:
            if not worker.is_cancelled:
                self.app.call_from_thread(self._fail, error)
            return
        if not worker.is_cancelled:
            self.app.call_from_thread(self._finish, analyzer, result)

    def _finish(self, analyzer: DataAnalyzer, result: Any) -> None:
        if self.analyzer is not analyzer:
            return
        self.result = result
        self.loading = False
        self.show(result)
        if self.display:
            self.focus_main()

    def _fail(self, error: Exception) -> None:
        self.analyzer = None  # so that coming back tries again
        self.loading = False
        self.headline(f"{self.LABEL} could not be worked out", f"{type(error).__name__}: {error}")

    def focus_main(self) -> None:
        """Focus whatever the arrow keys should control."""

    def restyle(self) -> None:
        """Redraw with the colours of a new theme."""
        if self.result is not None:
            self.show(self.result)


@dataclass(frozen=True)
class Heading:
    label: str
    numeric: bool = False


@dataclass
class Row:
    """A table row. ``sort`` holds a plain value per cell, None sorting last."""

    key: str
    cells: Sequence[Text | str]
    sort: Sequence[Any]
    #: The columns of the dataset that this row is about.
    columns: tuple[str, ...] = ()


class TableView(View):
    """A table of results, with a pane that explains the highlighted row."""

    BINDINGS = [
        Binding("slash", "filter", "Filter", key_display="/"),
        Binding("s", "sort", "Sort"),
        Binding("S", "reverse", "Reverse", show=False),
        Binding("escape", "clear_filter", "Clear filter", show=False),
    ]

    HEADINGS: ClassVar[Sequence[Heading]]
    MASTER_TITLE: ClassVar[str] = "Columns"
    #: Column to sort by at first, or None to keep the order of ``rows``.
    SORT: ClassVar[int | None] = None

    def __init__(self) -> None:
        super().__init__()
        self.sort_by, self.descending = self.SORT, True
        self._rows: dict[str, Row] = {}
        self._visible: list[Row] = []
        self._pending: Timer | None = None
        self._wanted: str | None = None

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Filter by name", classes="filter")
        with Container(classes="split"):
            with Vertical(classes="panel master") as master:
                master.border_title = self.MASTER_TITLE
                yield DataTable(
                    cursor_type="row", fixed_columns=1, cursor_foreground_priority="renderable"
                )
            with VerticalScroll(classes="panel detail"):
                yield Pane()

    # -- to implement ----------------------------------------------------------------

    def rows(self, result: Any) -> list[Row]:
        raise NotImplementedError

    def detail(self, row: Row, width: int) -> RenderableType:
        """Explain a row. Runs in a worker thread, so it must not touch widgets."""
        raise NotImplementedError

    def nothing(self) -> str:
        """What to say when there are no rows at all."""
        return "There is nothing to show for this file"

    # -- table -----------------------------------------------------------------------

    @property
    def table(self) -> DataTable:
        return self.query_one(DataTable)

    @property
    def pane(self) -> VerticalScroll:
        return self.query_one(".detail", VerticalScroll)

    @property
    def highlighted(self) -> Row | None:
        row = self.table.cursor_row
        return self._visible[row] if 0 <= row < len(self._visible) else None

    def focus_main(self) -> None:
        self.table.focus()

    def show(self, result: Any) -> None:
        self._rows = {row.key: row for row in self.rows(result)}
        self._fill()

    def go_to(self, key: str) -> None:
        """Highlight a row, now or as soon as the results are in."""
        self._wanted = key
        if self.result is not None:
            self.query_one(Input).value = ""
            self._fill()

    def _fill(self) -> None:
        """Rebuild the table, keeping the highlighted row if it is still there."""
        table = self.table
        current = self._wanted or (self.highlighted.key if self.highlighted else None)
        self._wanted = None
        query = self.query_one(Input).value.casefold()
        rows = [
            row
            for row in self._rows.values()
            if not query or any(query in name.casefold() for name in row.columns or (row.key,))
        ]
        if self.sort_by is not None:
            index = self.sort_by
            known = [row for row in rows if row.sort[index] is not None]
            known.sort(key=lambda row: row.sort[index], reverse=self.descending)
            rows = known + [row for row in rows if row.sort[index] is None]
        self._visible = rows

        table.clear(columns=True)
        for index, heading in enumerate(self.HEADINGS):
            arrow = (" ↓" if self.descending else " ↑") if index == self.sort_by else ""
            label = Text(heading.label + arrow, justify="right" if heading.numeric else "left")
            table.add_column(label, key=str(index))
        for row in rows:
            cells = zip(row.cells, self.HEADINGS, strict=True)
            table.add_row(*(_cell(cell, heading) for cell, heading in cells), key=row.key)
        keys = [row.key for row in rows]
        if current in keys:
            table.cursor_coordinate = Coordinate(keys.index(current), 0)
        master = self.query_one(".master", Vertical)
        hidden = len(self._rows) - len(rows)
        master.border_subtitle = f"{len(rows)} of {len(self._rows)}" if hidden else ""
        self._schedule_detail()

    # -- detail ----------------------------------------------------------------------

    @on(DataTable.RowHighlighted)
    def _schedule_detail(self) -> None:
        # Holding an arrow key should not draw a chart for every row on the way.
        if self._pending:
            self._pending.stop()
        self._pending = self.set_timer(0.04, self._start_detail)

    def on_resize(self) -> None:
        if self.result is not None:
            self._schedule_detail()

    def _start_detail(self) -> None:
        row, width = self.highlighted, self.pane.scrollable_content_region.width
        pane = self.pane
        if row is None:
            pane.border_title = ""
            message = "No match" if self._rows else self.nothing()
            pane.query_one(Pane).show(Text(message, self.palette.muted))
        elif width > 0:
            self._draw_detail(row, width)

    @work(thread=True, exclusive=True, group="detail")
    def _draw_detail(self, row: Row, width: int) -> None:
        worker = get_current_worker()
        try:
            content = self.detail(row, width)
        except Exception as error:
            content = Text(f"This could not be drawn\n{type(error).__name__}: {error}")
        if not worker.is_cancelled:
            # The app may be closing while a chart is still being drawn.
            with contextlib.suppress(RuntimeError):
                self.app.call_from_thread(self._show_detail, row, content)

    def _show_detail(self, row: Row, content: RenderableType) -> None:
        if self.highlighted is not row:
            return
        pane = self.pane
        title = " and ".join(fmt.truncate(fmt.label(name), 40) for name in row.columns)
        pane.border_title = Text(title)  # a plain string would be parsed as markup
        pane.query_one(Pane).show(content)
        pane.scroll_home(animate=False)

    # -- actions ---------------------------------------------------------------------

    def action_filter(self) -> None:
        self.query_one(Input).add_class("-open").focus()

    def action_clear_filter(self) -> None:
        box = self.query_one(Input)
        box.value = ""
        box.remove_class("-open")
        self.table.focus()

    @on(Input.Changed)
    def _filter_changed(self) -> None:
        if self.result is not None:
            self._fill()

    @on(Input.Submitted)
    def _filter_done(self, event: Input.Submitted) -> None:
        if not event.value:
            event.input.remove_class("-open")
        self.table.focus()

    def action_sort(self) -> None:
        """Move on to the next column; numbers start from the largest."""
        index = 0 if self.sort_by is None else (self.sort_by + 1) % len(self.HEADINGS)
        self._sort(index, self.HEADINGS[index].numeric)

    def action_reverse(self) -> None:
        if self.sort_by is not None:
            self._sort(self.sort_by, not self.descending)

    @on(DataTable.HeaderSelected)
    def _header_clicked(self, event: DataTable.HeaderSelected) -> None:
        index = event.column_index
        again = index == self.sort_by
        self._sort(index, not self.descending if again else self.HEADINGS[index].numeric)

    def _sort(self, index: int, descending: bool) -> None:
        self.sort_by, self.descending = index, descending
        if self.result is not None:
            self._fill()

    @on(DataTable.RowSelected)
    def _open(self) -> None:
        if row := self.highlighted:
            self.open_row(row)

    def open_row(self, row: Row) -> None:
        if row.columns:
            self.explorer.inspect_column(row.columns[0])


def _cell(cell: Text | str, heading: Heading) -> Text:
    text = cell.copy() if isinstance(cell, Text) else Text(cell)
    if heading.numeric:
        text.justify = "right"
    return text
