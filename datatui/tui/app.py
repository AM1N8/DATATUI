"""The application: loads the file, holds the views and moves between them."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import ContentSwitcher, Footer, LoadingIndicator, Static
from textual.worker import get_current_worker

from datatui import formatting as fmt
from datatui.cli.banner import LOGO
from datatui.config import Settings
from datatui.core.analyzer import DataAnalyzer
from datatui.core.loader import DataLoader, DatasetInfo, LoaderError
from datatui.palette import PALETTES, Palette, blend, get_palette
from datatui.tui.modals import ColumnScreen, HelpScreen, SaveScreen
from datatui.tui.theme import DEFAULT_VARIABLES, THEMES, theme_name
from datatui.tui.views import GROUPS, VIEWS
from datatui.tui.views.base import TableView, View
from datatui.tui.views.correlations import CorrelationsView
from datatui.tui.views.plots import PlotsView
from datatui.tui.widgets import NavItem, Sidebar, TopBar

__all__ = ["DatatuiApp"]


class ColumnProvider(Provider):
    """Lets the command palette open any column by name."""

    @property
    def _columns(self) -> list[str]:
        analyzer = self.app.analyzer  # type: ignore[attr-defined]
        return analyzer.df.columns if analyzer else []

    async def discover(self) -> Hits:
        for name in self._columns[:20]:
            yield DiscoveryHit(
                Text(f"Column: {fmt.label(name)}"),
                partial(self.app.inspect_column, name),  # type: ignore[attr-defined]
            )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for name in self._columns:
            text = f"Column: {fmt.label(name)}"
            if (score := matcher.match(text)) > 0:
                yield Hit(
                    score,
                    matcher.highlight(text),
                    partial(self.app.inspect_column, name),  # type: ignore[attr-defined]
                )


class DatatuiApp(App[None]):
    TITLE = "DataTUI"
    CSS_PATH = "styles.tcss"
    COMMANDS = App.COMMANDS | {ColumnProvider}
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (80, "-medium"), (124, "-wide")]
    VERTICAL_BREAKPOINTS = [(0, "-short"), (30, "-tall")]

    BINDINGS = [
        *(
            Binding(str(number), f"view('{view.KEY}')", view.LABEL, show=False)
            for number, view in enumerate(VIEWS, 1)
        ),
        Binding("v", "view('plots')", "Plots", show=False),
        Binding("left_square_bracket", "step(-1)", "Previous view", show=False),
        Binding("right_square_bracket", "step(1)", "Next view", show=False),
        Binding("e", "report", "Report"),
        Binding("r", "reload", "Reload", show=False),
        Binding("t", "next_theme", "Theme"),
        Binding("question_mark", "help", "Help", key_display="?"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, file: Path, theme: str = "dark", settings: Settings | None = None):
        super().__init__()
        self.file = Path(file)
        self.settings = settings or Settings()
        self.palette: Palette = get_palette(theme)
        self.analyzer: DataAnalyzer | None = None
        self.info: DatasetInfo | None = None
        self.current = VIEWS[0].KEY
        for item in THEMES:
            self.register_theme(item)
        self.theme = theme_name(self.palette)

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return DEFAULT_VARIABLES

    def compose(self) -> ComposeResult:
        yield TopBar()
        with Horizontal(id="body"):
            yield Sidebar(
                [(title, [(view.KEY, view.LABEL) for view in views]) for title, views in GROUPS]
            )
            with ContentSwitcher(initial="loading", id="views"):
                with Vertical(id="loading"):
                    yield Static(id="logo")
                    yield Static(id="progress")
                    yield LoadingIndicator()
                with Vertical(id="failure"), Vertical():
                    yield Static(id="problem")
                for view in VIEWS:
                    yield view()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.load()

    # -- loading -----------------------------------------------------------------------

    @property
    def switcher(self) -> ContentSwitcher:
        return self.query_one("#views", ContentSwitcher)

    def load(self) -> None:
        self.analyzer = self.info = None
        self.query_one(TopBar).show(self.file.name, None, None)
        self.query_one("#logo", Static).update(self._logo())
        size = ""
        with contextlib.suppress(OSError):
            size = f" ({fmt.megabytes(self.file.stat().st_size / 1024 / 1024)})"
        progress = Text(f"\nReading {self.file.name}{size}", self.palette.muted)
        self.query_one("#progress", Static).update(progress)
        self.switcher.current = "loading"
        self._load(self.file)

    def _logo(self) -> Text:
        if self.size.width < 70:
            return Text.assemble(("▂▅█ ", self.palette.primary), ("DataTUI", "bold"))
        outline = blend(self.palette.background, self.palette.primary, 0.45)
        text = Text()
        for character in LOGO:
            text.append(character, self.palette.primary if character == "█" else outline)
        return text

    @work(thread=True, exclusive=True, group="load")
    def _load(self, file: Path) -> None:
        worker = get_current_worker()
        loader = DataLoader()
        try:
            df = loader.load(file)
        except LoaderError as error:
            if not worker.is_cancelled:
                self.call_from_thread(self._load_failed, str(error))
            return
        assert loader.info is not None
        if not worker.is_cancelled:
            self.call_from_thread(self._loaded, DataAnalyzer(df, file.stem), loader.info)

    def _load_failed(self, message: str) -> None:
        text = Text.assemble(
            ("✗ ", f"bold {self.palette.error}"),
            ("This file could not be opened", "bold"),
            f"\n\n{message}\n\n",
            ("Press ", self.palette.muted),
            ("r", self.palette.primary),
            (" to try again or ", self.palette.muted),
            ("q", self.palette.primary),
            (" to quit.", self.palette.muted),
        )
        self.query_one("#problem", Static).update(text)
        self.switcher.current = "failure"

    def _loaded(self, analyzer: DataAnalyzer, info: DatasetInfo) -> None:
        self.analyzer, self.info = analyzer, info
        self.query_one(TopBar).show(self.file.name, info, None)
        for warning in info.warnings:
            self.notify(warning, title="While reading", severity="warning", markup=False)
        self.show_view(self.current)
        self._measure(analyzer)

    @work(thread=True, exclusive=True, group="measure")
    def _measure(self, analyzer: DataAnalyzer) -> None:
        """Fill in the sidebar, which also has results ready before they are asked for."""
        worker = get_current_worker()
        for view, read in _READOUTS:
            if worker.is_cancelled:
                return
            try:
                readout = read(analyzer, self.palette)
            except Exception as error:  # the view itself will show what went wrong
                self.log.error(f"{view}: {error}")
                continue
            if not worker.is_cancelled:
                with contextlib.suppress(RuntimeError):
                    self.call_from_thread(self._show_readout, analyzer, view, readout)

    def _show_readout(self, analyzer: DataAnalyzer, view: str, readout: Text) -> None:
        if self.analyzer is not analyzer:
            return
        self.query_one(Sidebar).set_readout(view, readout)
        if view == "overview":
            quality = analyzer.get_data_quality_score()
            self.query_one(TopBar).show(self.file.name, self.info, quality)

    # -- moving around -----------------------------------------------------------------

    def show_view(self, key: str, columns: Iterable[str] = ()) -> None:
        """Bring a view to the front, on the row for ``columns`` if they are given."""
        self.current = key
        self.query_one(Sidebar).select(key)
        if self.analyzer is None:
            return
        view = self.query_one(f"#{key}", View)
        columns = list(columns)
        if columns and isinstance(view, CorrelationsView):
            view.go_to_columns(columns)
        elif columns and isinstance(view, TableView):
            view.go_to(columns[0])
        if self.switcher.current != key:
            self.switcher.current = key
        view.activate(self.analyzer)

    def action_view(self, key: str) -> None:
        self.show_view(key)

    def action_step(self, change: int) -> None:
        keys = [view.KEY for view in VIEWS]
        self.show_view(keys[(keys.index(self.current) + change) % len(keys)])

    @on(NavItem.Chosen)
    def _nav_chosen(self, event: NavItem.Chosen) -> None:
        self.show_view(event.view)

    def inspect_column(self, column: str) -> None:
        if self.analyzer and column in self.analyzer.df.columns:
            self.push_screen(ColumnScreen(column))

    def open_plot(self, key: str, values: dict[str, Any]) -> None:
        self.query_one(PlotsView).choose(key, values)
        self.show_view(PlotsView.KEY)

    # -- actions -----------------------------------------------------------------------

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_reload(self) -> None:
        self.load()

    def action_next_theme(self) -> None:
        names = [*PALETTES]
        self.use_palette(names[(names.index(self.palette.name) + 1) % len(names)])

    def use_palette(self, name: str) -> None:
        self.palette = get_palette(name)
        self.theme = theme_name(self.palette)

    def watch_theme(self, theme: str) -> None:
        """Rich content carries its own colours, so redraw it to match."""
        name = theme.removeprefix("datatui-")
        if name not in PALETTES or not self.is_mounted:
            return
        self.palette = get_palette(name)
        if self.analyzer is None:
            return
        for view in self.query(View):
            view.restyle()
        self.query_one(Sidebar).refresh_items()
        self.query_one(TopBar).show(self.file.name, self.info, None)
        self._measure(self.analyzer)

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        for view in VIEWS:
            yield SystemCommand(
                f"Go to {view.LABEL}",
                f"Open the {view.LABEL} view",
                partial(self.show_view, view.KEY),
            )
        for name in PALETTES:
            yield SystemCommand(
                f"Use {name} colours", "Change the theme", partial(self.use_palette, name)
            )
        yield SystemCommand("Export report", "Save an HTML report", self.action_report)
        yield SystemCommand("Reload", "Read the file again", self.action_reload)
        yield SystemCommand("Keys", "List every key", self.action_help)
        yield SystemCommand("Quit", "Leave DataTUI", self.action_quit)

    def action_report(self) -> None:
        if self.analyzer is None or self.info is None:
            return
        analyzer, info = self.analyzer, self.info

        def save(path: Path | None) -> None:
            if path:
                self.notify(path.name, title="Writing the report", timeout=2, markup=False)
                self._write_report(path, analyzer, info)

        self.push_screen(
            SaveScreen("Export report", Path(f"{self.file.stem}_report.html"), ("html",)), save
        )

    @work(thread=True, group="export")
    def _write_report(self, path: Path, analyzer: DataAnalyzer, info: DatasetInfo) -> None:
        from datatui.reports import write_report

        try:
            write_report(path, analyzer, info, self.settings.bins)
        except OSError as error:
            title, message, severity = "The report was not saved", str(error), "error"
        else:
            title, message, severity = "Report saved", str(path), "information"
        self.call_from_thread(self.notify, message, title=title, severity=severity, markup=False)


# -- sidebar figures -------------------------------------------------------------------


def _quality(analyzer: DataAnalyzer, palette: Palette) -> Text:
    score = analyzer.get_data_quality_score()["overall_score"]
    analyzer.get_insights()
    return Text(f"{score:.0f}", palette.rating(score))


def _columns(analyzer: DataAnalyzer, palette: Palette) -> Text:
    return Text(f"{analyzer.total_columns:,}", palette.muted)


def _missing(analyzer: DataAnalyzer, palette: Palette) -> Text:
    share = analyzer.analyze_missing()["overall_missing_percentage"]
    return Text(fmt.percent(share), palette.severity(share, 5, 30) if share else palette.muted)


def _outliers(analyzer: DataAnalyzer, palette: Palette) -> Text:
    count = analyzer.analyze_outliers(skip_multivariate=True)["summary"]["total_outlier_detections"]
    return Text(fmt.axis(count), palette.warning if count else palette.muted)


def _correlations(analyzer: DataAnalyzer, palette: Palette) -> Text:
    pairs = analyzer.analyze_correlations()["top_correlations"]
    strong = sum(abs(pair.correlation) >= 0.5 for pair in pairs)
    return Text(f"{strong:,}", palette.muted)


def _distributions(analyzer: DataAnalyzer, palette: Palette) -> Text:
    return Text(f"{len(analyzer.analyze_distributions()['distributions']):,}", palette.muted)


_READOUTS = [
    ("overview", _quality),
    ("schema", _columns),
    ("missing", _missing),
    ("outliers", _outliers),
    ("correlations", _correlations),
    ("distributions", _distributions),
]
