from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from rich.console import RenderableType
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Vertical, VerticalScroll
from textual.widgets import Button, Label, OptionList, Select, SelectionList
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection
from textual.worker import get_current_worker

from datatui import formatting as fmt
from datatui.config import PLOT_FORMATS
from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import columns_of_kind
from datatui.palette import KIND_GLYPHS
from datatui.tui.modals import SaveScreen
from datatui.tui.views.base import View
from datatui.tui.widgets import Pane
from datatui.visualizers.catalog import (
    PLOTS,
    Field,
    PlotData,
    PlotError,
    PlotType,
    default_filename,
    prepare,
    suggest,
)

NONE = "\0none"


class PlotsView(View):
    """Choose a plot and its columns, watch it change, then save it as an image."""

    KEY, LABEL = "plots", "Plots"

    BINDINGS = [Binding("x", "save", "Save image")]

    def __init__(self) -> None:
        super().__init__()
        self.plot = PLOTS["histogram"]
        self.values: dict[str, dict[str, Any]] = {}
        self._requested: tuple[str, dict[str, Any]] | None = None

    def compose_body(self) -> ComposeResult:
        with Container(classes="split"):
            with Vertical(id="controls", classes="panel") as controls:
                controls.border_title = "Plot"
                yield OptionList(
                    *(Option(plot.label, id=key) for key, plot in PLOTS.items()), id="types"
                )
                yield Vertical(id="fields")
                yield Button("Save image", id="save")
            with VerticalScroll(id="preview", classes="panel") as preview:
                preview.border_title = "Preview"
                yield Pane(id="chart")

    def analyse(self, analyzer: DataAnalyzer) -> dict[str, dict[str, Any]]:
        return {key: suggest(plot, analyzer) for key, plot in PLOTS.items()}

    def show(self, result: dict[str, dict[str, Any]]) -> None:
        self.values = {key: dict(values) for key, values in result.items()}
        if self._requested:
            key, values = self._requested
            self._requested = None
            self.choose(key, values)
        else:
            self.choose(self.plot.key)

    def restyle(self) -> None:
        if self.result is not None:
            self.choose(self.plot.key)

    def focus_main(self) -> None:
        self.query_one("#types", OptionList).focus()

    # -- choosing ----------------------------------------------------------------------

    def choose(self, key: str, values: dict[str, Any] | None = None) -> None:
        """Switch to a plot, now or once the suggestions are in."""
        if self.result is None:
            self._requested = (key, values or {})
            return
        self.plot = PLOTS[key]
        self.values[key].update(values or {})
        self.headline(self.plot.label, f"{self.plot.summary}. Press x to save it as an image.")
        types = self.query_one("#types", OptionList)
        index = list(PLOTS).index(key)
        if types.highlighted != index:
            types.highlighted = index
        self._build_fields(self.plot)

    @on(OptionList.OptionHighlighted, "#types")
    def _type_changed(self, event: OptionList.OptionHighlighted) -> None:
        if self.result is not None and event.option_id and event.option_id != self.plot.key:
            self.choose(event.option_id)

    @work(exclusive=True, group="fields")
    async def _build_fields(self, plot: PlotType) -> None:
        holder = self.query_one("#fields", Vertical)
        async with self.batch():
            await holder.remove_children()
            for field in plot.fields:
                await holder.mount(Label(field.label), self._input(field))
        self._draw()

    def _input(self, field: Field) -> Select | SelectionList:
        assert self.analyzer is not None
        kinds = self.analyzer.kinds
        names = columns_of_kind(kinds, *field.kinds)
        value = self.values[self.plot.key].get(field.name)

        def label(name: str, width: int) -> Text:
            glyph = (KIND_GLYPHS[kinds[name]], self.palette.kind(kinds[name]))
            return Text.assemble(glyph, " ", fmt.truncate(fmt.name(name), width))

        if field.many:
            chosen = value or []
            items = [Selection(label(name, 18), name, name in chosen) for name in names]
            return SelectionList(*items, name=field.name)
        options = [(label(name, 22), name) for name in names]
        if field.optional or not options:
            options.insert(0, (Text("none", self.palette.muted), NONE))
        return Select(options, value=value or options[0][1], allow_blank=False, name=field.name)

    @on(Select.Changed)
    def _column_changed(self, event: Select.Changed) -> None:
        value = None if event.value == NONE else event.value
        self._set(event.select.name, value)

    @on(SelectionList.SelectedChanged)
    def _columns_changed(self, event: SelectionList.SelectedChanged) -> None:
        self._set(event.selection_list.name, list(event.selection_list.selected))

    def _set(self, field: str | None, value: Any) -> None:
        current = self.values[self.plot.key]
        if field in {f.name for f in self.plot.fields} and current.get(field) != value:
            current[field] = value
            self._draw()

    # -- drawing -----------------------------------------------------------------------

    def on_resize(self) -> None:
        if self.result is not None:
            self._draw()

    def _prepare(self) -> PlotData:
        assert self.analyzer is not None
        return prepare(
            self.plot,
            self.analyzer.df,
            self.values[self.plot.key],
            self.analyzer.kinds,
            self.explorer.settings.bins,
        )

    def _draw(self) -> None:
        region = self.query_one("#preview", VerticalScroll).scrollable_content_region
        if region.width > 0 and region.height > 0:
            self._draw_preview(self.plot, region.width, region.height)

    @work(thread=True, exclusive=True, group="preview")
    def _draw_preview(self, plot: PlotType, width: int, height: int) -> None:
        worker = get_current_worker()
        content: RenderableType
        try:
            content = plot.preview(self._prepare(), width, max(6, height - 1), self.palette)
        except PlotError as error:
            content = Text(str(error), self.palette.muted)
        except Exception as error:
            content = Text(f"This could not be drawn\n{type(error).__name__}: {error}")
        if not worker.is_cancelled:
            with contextlib.suppress(RuntimeError):
                self.app.call_from_thread(self.query_one("#chart", Pane).show, content)

    # -- saving ------------------------------------------------------------------------

    @on(Button.Pressed, "#save")
    def action_save(self) -> None:
        if self.result is None:
            return
        try:
            data = self._prepare()
        except PlotError as error:
            self.app.notify(str(error), title="Nothing to save yet", severity="warning")
            return
        settings = self.explorer.settings
        path = settings.plot_dir / default_filename(self.plot, data, settings.plot_format)
        plot = self.plot

        def save(path: Path | None) -> None:
            if path:
                self._export(plot, data, path)

        self.app.push_screen(SaveScreen("Save image", path, PLOT_FORMATS), save)

    @work(thread=True, group="export")
    def _export(self, plot: PlotType, data: PlotData, path: Path) -> None:
        try:
            plot.save(data, path, path.suffix[1:].lower(), self.explorer.settings.dpi, self.palette)
        except (OSError, PlotError) as error:
            message, severity = f"{path}: {error}", "error"
        else:
            message, severity = str(path), "information"
        title = "Image saved" if severity == "information" else "The image was not saved"
        self.app.call_from_thread(self.app.notify, message, title=title, severity=severity)
