"""The parts that surround every view."""

from __future__ import annotations

from rich.console import RenderableType
from rich.style import Style
from rich.styled import Styled
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Static

from datatui import formatting as fmt
from datatui.core.loader import DatasetInfo
from datatui.palette import Palette
from datatui.visualizers import terminal

__all__ = [
    "BRAND",
    "Gauge",
    "Headline",
    "NavItem",
    "Pane",
    "Sidebar",
    "TopBar",
]

BRAND = "▂▅█"


def palette_of(widget: Widget) -> Palette:
    return widget.app.palette  # type: ignore[attr-defined]


class Pane(Static):
    """Holds Rich tables and charts, on the colour of the panel around it.

    Textual gives Rich content no background of its own, so any cell without one
    would show the terminal's default colour instead.
    """

    def show(self, content: RenderableType) -> None:
        palette = palette_of(self)
        self.update(Styled(content, Style(color=palette.text, bgcolor=palette.surface)))


class TopBar(Horizontal):
    """What is open, and how good it is."""

    def compose(self) -> ComposeResult:
        yield Static(id="file")
        yield Static(id="score")

    def show(self, file_name: str, info: DatasetInfo | None, quality: dict | None) -> None:
        palette = palette_of(self)
        file = Text.assemble(
            (BRAND, palette.primary), " DataTUI  ", (file_name, "bold"), no_wrap=True
        )
        if info:
            facts = " · ".join(
                (
                    fmt.plural(info.rows, "row"),
                    fmt.plural(info.columns, "column"),
                    fmt.megabytes(info.file_size_mb),
                )
            )
            file.append(f"  {facts}", palette.muted)
        self.query_one("#file", Static).update(file)
        score = Text()
        if quality:
            value = quality["overall_score"]
            score = Text.assemble(
                ("quality ", palette.muted), (f"{value:.0f}", f"bold {palette.rating(value)}")
            )
        self.query_one("#score", Static).update(score)


class NavItem(Widget):
    """A view in the sidebar, with its key and its most telling figure."""

    current: reactive[bool] = reactive(False)
    # Rich calls two texts equal when only their colour differs, so always redraw.
    readout: reactive[Text] = reactive(Text, always_update=True)

    class Chosen(Message):
        def __init__(self, view: str):
            super().__init__()
            self.view = view

    def __init__(self, number: int, view: str, label: str):
        super().__init__(id=f"nav-{view}")
        self.number, self.view, self.label = number, view, label
        self.tooltip = label

    def watch_current(self, current: bool) -> None:
        self.set_class(current, "-current")

    def on_click(self) -> None:
        self.post_message(self.Chosen(self.view))

    def render(self) -> Text:
        palette = palette_of(self)
        width = self.size.width
        # A bar as well as a background, so the place is clear without colour.
        line = Text("▌" if self.current else " ", palette.primary, no_wrap=True)
        line.append(f"{self.number}", palette.primary if self.current else palette.muted)
        if width < 12:
            # No room for the figure, but still say where something needs a look.
            serious = self.readout.style in (palette.warning, palette.error)
            return line.append(" ").append("•" if serious else " ", self.readout.style)
        line.append(f" {self.label}", "bold" if self.current else palette.text)
        gap = width - line.cell_len - self.readout.cell_len - 1
        return line.append(" " * max(1, gap)).append_text(self.readout)


class Sidebar(Vertical):
    def __init__(self, groups: list[tuple[str, list[tuple[str, str]]]]):
        super().__init__()
        self.groups = groups

    def compose(self) -> ComposeResult:
        number = 0
        for index, (title, items) in enumerate(self.groups):
            if index:
                yield Static(classes="gap")
            yield Static(title, classes="group")
            for view, label in items:
                number += 1
                yield NavItem(number, view, label)

    def select(self, view: str) -> None:
        for item in self.query(NavItem):
            item.current = item.view == view

    def set_readout(self, view: str, readout: Text) -> None:
        self.query_one(f"#nav-{view}", NavItem).readout = readout

    def refresh_items(self) -> None:
        for item in self.query(NavItem):
            item.refresh()


class Headline(Static):
    """What the view found, in a sentence, before any table."""

    def show(self, sentence: str, note: str = "") -> None:
        text = Text(sentence, "bold")
        if note:
            text.append(f"\n{note}", f"not bold {palette_of(self).muted}")
        self.update(text)


class Gauge(Widget):
    """The quality score, drawn large and filled up to its value."""

    score: reactive[float] = reactive(0.0)

    _DIGITS = {
        "0": "█▀█ █ █ ▀▀▀", "1": "▀█   █  ▀▀▀", "2": "▀▀█ █▀▀ ▀▀▀", "3": "▀▀█ ▀▀█ ▀▀▀",
        "4": "█ █ ▀▀█   ▀", "5": "█▀▀ ▀▀█ ▀▀▀", "6": "█▀▀ █▀█ ▀▀▀", "7": "▀▀█   █   ▀",
        "8": "█▀█ █▀█ ▀▀▀", "9": "█▀█ ▀▀█ ▀▀▀",
    }  # fmt: skip

    def __init__(self, rating: str = "", **kwargs):
        super().__init__(**kwargs)
        self.rating = rating

    def show(self, score: float, rating: str) -> None:
        self.rating = rating
        self.animate("score", score, duration=0.6, easing="out_cubic")

    def render(self) -> Text:
        palette = palette_of(self)
        color = palette.rating(self.score)
        glyphs = [self._DIGITS[digit] for digit in f"{self.score:.0f}"]
        # The digits take three cells and a space each; the bar takes the rest.
        bar_width = max(8, self.size.width - len(glyphs) * 4 - 1)
        beside = (
            Text.assemble(("of 100, ", palette.muted), (self.rating, color)),
            terminal.meter(self.score / 100, bar_width, color, palette.line),
            Text(),
        )
        lines = []
        for row in range(3):
            digits = " ".join(glyph[row * 4 : row * 4 + 3] for glyph in glyphs)
            lines.append(Text(digits + "  ", color, no_wrap=True).append_text(beside[row]))
        return Text("\n").join(lines)
