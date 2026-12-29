"""Dialogs: help, saving a file, and everything about one column."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static
from textual.worker import get_current_worker

from datatui import formatting as fmt
from datatui.core.correlations import METHOD_LABELS, strength_text
from datatui.core.schema import SemanticType
from datatui.render import Renderer
from datatui.tui.widgets import Pane

if TYPE_CHECKING:
    from datatui.tui.app import DatatuiApp

__all__ = ["ColumnScreen", "HelpScreen", "SaveScreen"]

_HELP = [
    (
        "Anywhere",
        [
            ("1 to 8", "go to a view"),
            ("[  ]", "previous and next view"),
            ("tab", "move between panes"),
            ("e", "export an HTML report"),
            ("r", "read the file again"),
            ("t", "change the colours"),
            ("ctrl+p", "search every command and column"),
            ("q", "quit"),
        ],
    ),
    (
        "In a table",
        [
            ("↑  ↓", "explain another row"),
            ("enter", "open the row"),
            ("/", "filter by name, esc to clear"),
            ("s  S", "sort by the next column, reverse"),
        ],
    ),
    (
        "In some views",
        [
            ("m", "Correlations: change the measure"),
            ("+  -", "Distributions: more or fewer bins"),
            ("x", "Plots: save the image"),
        ],
    ),
]


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,question_mark,q", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        palette = self.app.palette  # type: ignore[attr-defined]
        with Vertical(id="help", classes="dialog") as dialog:
            dialog.border_title = "Keys"
            dialog.border_subtitle = "esc to close"
            with VerticalScroll():
                for index, (title, keys) in enumerate(_HELP):
                    grid = Table.grid(padding=(0, 2))
                    grid.add_column(width=10, style=palette.primary)
                    for key, meaning in keys:
                        grid.add_row(key, meaning)
                    gap = "\n" if index else ""
                    yield Pane(Group(Text(f"{gap}{title}", "bold"), grid))


class SaveScreen(ModalScreen[Path | None]):
    """Ask where to save. Returns None when cancelled."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, path: Path, formats: Sequence[str]):
        super().__init__()
        self.heading, self.path, self.formats = title, path, formats

    def compose(self) -> ComposeResult:
        with Vertical(id="saver", classes="dialog") as dialog:
            dialog.border_title = self.heading
            dialog.border_subtitle = "esc to cancel"
            kinds = " or ".join(f".{format}" for format in self.formats)
            yield Static(f"File name, ending in {kinds}", classes="hint")
            yield Input(str(self.path), id="path", select_on_focus=False)
            yield Static(id="state", classes="hint")
            with Horizontal():
                yield Button("Save", id="confirm")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def _problem(self) -> str | None:
        path = Path(self.query_one(Input).value.strip()).expanduser()
        if path.suffix[1:].lower() not in self.formats or not path.stem:
            return "Give the file one of these endings"
        return f"{path} is a folder" if path.is_dir() else None

    @on(Input.Changed)
    def _check(self) -> None:
        palette = self.app.palette  # type: ignore[attr-defined]
        problem = self._problem()
        path = Path(self.query_one(Input).value.strip()).expanduser()
        state = Text(f"Saves to {path.absolute()}", palette.muted)
        if problem:
            state = Text(f"! {problem}", palette.warning)
        elif path.exists():
            state = Text("! This file exists and will be replaced", palette.warning)
        self.query_one("#state", Static).update(state)
        self.query_one("#confirm", Button).disabled = problem is not None

    @on(Input.Submitted)
    @on(Button.Pressed, "#confirm")
    def _confirm(self) -> None:
        if self._problem() is None:
            self.dismiss(Path(self.query_one(Input).value.strip()).expanduser())

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)


class ColumnScreen(ModalScreen[None]):
    """Everything known about one column, from every analysis."""

    BINDINGS = [
        Binding("escape,q,enter", "dismiss", "Close"),
        Binding("left_square_bracket,left", "step(-1)", "Previous", key_display="["),
        Binding("right_square_bracket,right", "step(1)", "Next", key_display="]"),
    ]

    def __init__(self, column: str):
        super().__init__()
        self.column = column

    @property
    def explorer(self) -> DatatuiApp:
        return self.app  # type: ignore[return-value]

    def compose(self) -> ComposeResult:
        with Vertical(id="column", classes="dialog") as dialog:
            dialog.border_subtitle = "[ ] for the next column, esc to close"
            with VerticalScroll():
                yield Pane()

    def on_mount(self) -> None:
        self.query_one(VerticalScroll).focus()

    def on_resize(self) -> None:
        self.call_after_refresh(self._start)

    def action_step(self, change: int) -> None:
        assert self.explorer.analyzer is not None
        names = self.explorer.analyzer.df.columns
        self.column = names[(names.index(self.column) + change) % len(names)]
        self.query_one(VerticalScroll).scroll_home(animate=False)
        self._start()

    def _start(self) -> None:
        dialog = self.query_one("#column", Vertical)
        # As Text, because a plain string is parsed as markup and a column may
        # be called "[b]".
        dialog.border_title = Text(fmt.truncate(fmt.label(self.column), 60))
        width = self.query_one(VerticalScroll).scrollable_content_region.width
        if width > 0:
            self._draw(self.column, width)

    @work(thread=True, exclusive=True)
    def _draw(self, column: str, width: int) -> None:
        worker = get_current_worker()
        try:
            content = self._describe(column, width)
        except Exception as error:
            content = Text(f"This could not be worked out\n{type(error).__name__}: {error}")
        if not worker.is_cancelled:
            with contextlib.suppress(RuntimeError):
                self.app.call_from_thread(self.query_one(Pane).show, content)

    def _describe(self, column: str, width: int) -> RenderableType:
        analyzer = self.explorer.analyzer
        assert analyzer is not None
        render = Renderer(self.explorer.palette)
        known = analyzer.get_column_analysis(column)
        schema = known["schema"]

        about = [schema.data_type.value]
        if schema.semantic_type is not SemanticType.NONE:
            about.append(f"looks like {fmt.label(schema.semantic_type.value)}")
        about.append(f"stored as {fmt.dtype(schema.dtype)}")
        blocks: list[RenderableType] = [Text(", ".join(about), render.palette.muted), ""]

        findings = [f for f in analyzer.get_insights() if column in f.columns]
        if findings:
            blocks += [render.insights(findings), ""]

        facts = render.column_statistics(known["statistics"])
        if width >= 90:
            side = Table.grid(padding=(0, 4))
            side.add_column()
            side.add_column()
            side.add_row(facts, render.column_chart(analyzer, column, width - 36))
            blocks.append(side)
        else:
            blocks += [render.column_chart(analyzer, column, width), "", facts]

        if known["outliers"] and known["outliers"].outlier_count:
            outliers = known["outliers"]
            share = fmt.percent(outliers.outlier_percentage)
            blocks += [
                "",
                render.heading(f"{fmt.plural(outliers.outlier_count, 'outlier')} ({share})"),
                render.extreme_values(outliers),
            ]
        if known["distribution"]:
            shape = known["distribution"]
            blocks += [
                "",
                render.heading(f"Shape: {fmt.label(shape.distribution_type)}"),
                render.normality(shape),
            ]
        related = [pair for pair in known["correlations"] if abs(pair.correlation) >= 0.1]
        if related:
            grid: Any = render.table("Related to", ">Strength", "Measure")
            for pair in related[:8]:
                other = pair.column2 if pair.column1 == column else pair.column1
                grid.add_row(
                    fmt.truncate(other, 40), strength_text(pair), METHOD_LABELS[pair.method]
                )
            blocks += ["", grid]
        return Group(*blocks)
