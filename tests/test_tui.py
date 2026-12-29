"""Drive the real application without a terminal."""

import asyncio
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from textual.widgets import DataTable, Input, Static

from datatui.config import Settings
from datatui.palette import PALETTES
from datatui.tui.app import DatatuiApp
from datatui.tui.modals import ColumnScreen, HelpScreen, SaveScreen
from datatui.tui.views import VIEWS
from datatui.tui.views.base import TableView
from datatui.visualizers import terminal
from datatui.visualizers.catalog import PLOTS


async def settle(app, pilot):
    """Wait for the worker threads, then for the drawing they asked for."""
    for _ in range(3):
        await pilot.pause(0.06)
        await app.workers.wait_for_complete()
    await pilot.pause()


def drive(path, script, size=(140, 40), **options):
    async def main():
        app = DatatuiApp(Path(path), **options)
        async with app.run_test(size=size) as pilot:
            await settle(app, pilot)
            await script(app, pilot)

    asyncio.run(main())


def pane_text(app, selector):
    """What a pane shows, as plain text."""
    from rich.console import Console

    console = Console(width=100)
    with console.capture() as capture:
        console.print(app.screen.query_one(selector, Static).content)
    return capture.get()


@pytest.fixture
def rides_file(rides, tmp_path):
    path = tmp_path / "rides.csv"
    rides.write_csv(path)
    return path


async def visit_everything(app, pilot):
    for number, view in enumerate(VIEWS, 1):
        await pilot.press(str(number))
        await settle(app, pilot)
        shown = app.query_one(f"#{view.KEY}")
        assert app.switcher.current == view.KEY
        assert shown.result is not None, f"{view.KEY} failed"
        if isinstance(shown, TableView):
            assert "could not be drawn" not in pane_text(app, f"#{view.KEY} .detail Static")
    for key in PLOTS:
        app.open_plot(key, {})
        await settle(app, pilot)
        assert "could not be drawn" not in pane_text(app, "#chart")


@pytest.mark.parametrize("size", [(50, 16), (80, 24), (110, 32), (200, 60)])
def test_every_view_at_every_size(rides_file, size):
    drive(rides_file, visit_everything, size=size)


@pytest.mark.parametrize(
    "frame",
    [
        pl.DataFrame({"a": [1]}),
        pl.DataFrame({"a": [None, None], "b": [None, "x"]}),
        pl.DataFrame({"[b]x[/b]": [1, 2, 3], "[/]": ["[red]", "[", "]"], "#": [True, None, None]}),
        pl.DataFrame({"n": [float("nan"), float("inf"), 1.0], "same": [5, 5, 5]}),
    ],
    ids=["one_cell", "empty_column", "markup", "not_finite"],
)  # fmt: skip
def test_awkward_files(frame, tmp_path):
    path = tmp_path / "awkward.parquet"
    frame.write_parquet(path)

    async def script(app, pilot):
        await visit_everything(app, pilot)
        for name in frame.columns:
            app.inspect_column(name)
            await settle(app, pilot)
            assert "could not be worked out" not in pane_text(app, "#column Static")
            await pilot.press("escape")

    drive(path, script)


def test_a_file_that_cannot_be_read_can_be_retried(tmp_path):
    path = tmp_path / "late.csv"

    async def script(app, pilot):
        assert app.switcher.current == "failure"
        await pilot.press("3", "e")
        assert app.switcher.current == "failure"
        path.write_text("a,b\n1,2\n3,4\n")
        await pilot.press("r")
        await settle(app, pilot)
        assert app.analyzer.total_rows == 2
        assert app.switcher.current == "statistics"

    drive(path, script)


def test_a_narrow_sidebar_still_marks_problems(rides_file):
    async def script(app, pilot):
        assert "•" in app.query_one("#nav-outliers").render().plain
        assert "•" not in app.query_one("#nav-schema").render().plain

    drive(rides_file, script, size=(80, 24))


def test_filter_and_sort(rides_file):
    async def script(app, pilot):
        await pilot.press("2")
        await settle(app, pilot)
        view = app.query_one("#schema")
        everything = view.query_one(DataTable).row_count
        name = app.analyzer.df.columns[0]
        await pilot.press("slash", *name[:4])
        await settle(app, pilot)
        assert 0 < view.query_one(DataTable).row_count < everything
        await pilot.press("enter", "escape")
        await settle(app, pilot)
        assert view.query_one(DataTable).row_count == everything
        await pilot.press("s")
        shown = [row.key.casefold() for row in view._visible]
        assert shown == sorted(shown)
        await pilot.press("S")
        assert [row.key.casefold() for row in view._visible] == shown[::-1]

    drive(rides_file, script)


def test_the_cursor_has_one_colour_in_every_table(rides_file):
    async def script(app, pilot):
        colours = set()
        for key in "234567":
            await pilot.press(key)
            await settle(app, pilot)
            table = app.query_one(f"#{app.current} DataTable")
            strip = table.render_line(table.cursor_row + 1)
            colours |= {part.style.bgcolor for part in strip if part.style and part.style.bgcolor}
        assert len(colours) == 1

    drive(rides_file, script)


def test_dialogs_open_and_close(rides_file):
    async def script(app, pilot):
        await pilot.press("question_mark")
        assert isinstance(app.screen, HelpScreen)
        await pilot.press("escape", "2")
        await settle(app, pilot)
        await pilot.press("enter")
        await settle(app, pilot)
        assert isinstance(app.screen, ColumnScreen)
        first = app.screen.column
        await pilot.press("right_square_bracket")
        assert app.screen.column != first
        await pilot.press("left_square_bracket", "escape")
        assert len(app.screen_stack) == 1

    drive(rides_file, script)


def test_report_and_image_are_saved(rides_file, tmp_path):
    async def script(app, pilot):
        await pilot.press("e")
        assert isinstance(app.screen, SaveScreen)
        box = app.screen.query_one(Input)
        box.value = "report.docx"
        await pilot.press("enter")
        assert isinstance(app.screen, SaveScreen), "an unsupported ending is refused"
        box.value = str(tmp_path / "out.html")
        await pilot.press("enter")
        await settle(app, pilot)
        assert (tmp_path / "out.html").stat().st_size > 1000

        await pilot.press("8")
        await settle(app, pilot)
        await pilot.press("x")
        app.screen.query_one(Input).value = str(tmp_path / "plot.svg")
        await pilot.press("enter")
        await settle(app, pilot)
        assert "<svg" in (tmp_path / "plot.svg").read_text()

    drive(rides_file, script, settings=Settings(plot_dir=tmp_path))


def test_changing_theme_redraws(rides_file):
    async def script(app, pilot):
        for view in VIEWS:
            app.show_view(view.KEY)
            await settle(app, pilot)
            for name in [*list(PALETTES)[1:], "dark"]:
                await pilot.press("t")
                await settle(app, pilot)
                assert app.palette.name == name
                assert app.theme == f"datatui-{name}"
                headline = app.query_one(f"#{view.KEY} Headline", Static).content
                assert app.palette.muted in str(headline.spans), view.KEY
                assert app.query_one("#nav-schema").readout.style == app.palette.muted

    drive(rides_file, script)


@pytest.mark.parametrize("tallest", [417, 1_000, 999_999, 1_000_000])
def test_the_histogram_axis_stays_straight(tallest):
    lines = terminal.histogram([1, tallest, 3], [0, 1, 2, 3], 60, 12).plain.splitlines()
    assert len({line.index(mark) for line in lines for mark in "┤│└" if mark in line}) == 1


def test_groups_share_one_scale():
    boxes = [
        terminal.BoxStats.from_values("low", np.arange(1, 6)),
        terminal.BoxStats.from_values("high", np.arange(101, 106)),
    ]
    low, high = terminal.group_plot(boxes, 60).plain.splitlines()[1:3]
    assert low.index("┃") < high.index("┃")
