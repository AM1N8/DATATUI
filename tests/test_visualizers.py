import numpy as np
import polars as pl
import pytest
from matplotlib.legend import Legend
from matplotlib.text import Text
from rich.cells import cell_len

from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import DataType
from datatui.palette import DARK, PALETTES
from datatui.visualizers import terminal
from datatui.visualizers.canvas import Canvas
from datatui.visualizers.catalog import PLOTS, PlotError, default_filename, prepare, suggest


def lines(text):
    return text.plain.splitlines()


def test_canvas_places_dots_from_the_bottom_left():
    canvas = Canvas(2, 1)
    canvas.dot(0, 0, "red")
    canvas.dot(3, 3, "red")
    canvas.dot(99, 99, "red")
    assert canvas.render()[0].plain == "\u2840\u2808"


def test_sparkline_and_meter_keep_small_values_visible():
    assert terminal.sparkline([0, 1, 1000], 3).plain == " ▁█"
    assert terminal.sparkline([], 4).plain == "    "
    assert terminal.meter(0, 4, "red", "blue").plain == "────"
    assert terminal.meter(0.0001, 4, "red", "blue").plain == "╸───"
    assert terminal.meter(0.5, 4, "red", "blue").plain == "━━──"
    assert terminal.meter(7, 4, "red", "blue").plain == "━━━━"


def test_histogram_columns_follow_the_counts():
    chart = lines(terminal.histogram([0, 5, 10], [0, 1, 2, 3], 14, 6))
    body = [row[6:] for row in chart[:4]]
    assert [sum(row[i] == "█" for row in body) for i in (0, 2, 4)] == [0, 2, 4]


def test_histogram_marks_the_median_inside_the_plot():
    for median in (0, 1.5, 3):
        marker = lines(terminal.histogram([3, 5, 1], [0, 1, 2, 3], 60, 8, median=median))[-2]
        assert "▲" in marker and cell_len(marker) <= 60


def test_box_whiskers_stop_at_the_last_value_inside_the_fences():
    box = terminal.BoxStats.from_values("x", np.array([1.0, 2, 3, 4, 5, 100]))
    assert (box.low, box.median, box.high, box.outliers) == (1, 3.5, 5, (100,))


def test_heatmap_reports_columns_that_do_not_fit():
    matrix = np.eye(30).tolist()
    chart = lines(terminal.heatmap(matrix, [f"c{i}" for i in range(30)], 40))
    assert chart[-1].startswith("Showing ")
    assert max(map(cell_len, chart)) <= 40


@pytest.mark.parametrize("size", [(24, 6), (60, 12), (140, 40)], ids=str)
@pytest.mark.parametrize("key", PLOTS)
def test_previews_fit_the_width(rides, key, size):
    analyzer = DataAnalyzer(rides)
    plot = PLOTS[key]
    data = prepare(plot, rides, suggest(plot, analyzer), analyzer.kinds)
    chart = lines(plot.preview(data, *size, DARK))
    assert chart
    assert max(map(cell_len, chart)) <= max(size[0], 36)


@pytest.mark.parametrize("key", PLOTS)
def test_every_plot_exports(rides, key, tmp_path):
    analyzer = DataAnalyzer(rides)
    plot = PLOTS[key]
    values = suggest(plot, analyzer)
    if any(field.name == "hue" for field in plot.fields):
        values["hue"] = "city"
    data = prepare(plot, rides, values, analyzer.kinds)
    for name, format in (("dark", "png"), ("light", "svg")):
        path = tmp_path / "new" / default_filename(plot, data, format)
        plot.save(data, path, format, 40, PALETTES[name])
        assert path.stat().st_size > 1000


@pytest.mark.parametrize("key", PLOTS)
def test_awkward_data_plots_or_explains(awkward_frames, key, tmp_path):
    plot = PLOTS[key]
    for name, df in awkward_frames.items():
        analyzer = DataAnalyzer(df)
        try:
            data = prepare(plot, df, suggest(plot, analyzer), analyzer.kinds)
            assert plot.preview(data, 60, 12, DARK).plain
            plot.save(data, tmp_path / f"{name}.png", dpi=30)
        except PlotError as error:
            assert str(error)


@pytest.mark.parametrize(
    ("key", "values", "message"),
    [
        ("histogram", {}, "choose a column"),
        ("histogram", {"column": "nope"}, "no column named 'nope'"),
        ("histogram", {"column": "city"}, "'city' is categorical; Histogram needs numeric"),
        ("pair", {"columns": ["fare"]}, "at least 2 columns"),
        ("box", {"columns": [f"c{i}" for i in range(9)]}, "no column named"),
        ("timeseries", {"x": "fare", "y": "fare"}, "needs datetime"),
    ],
)
def test_wrong_columns_are_explained(rides, key, values, message):
    with pytest.raises(PlotError, match=message):
        prepare(PLOTS[key], rides, values)


def test_suggestions_skip_identifiers(rides):
    analyzer = DataAnalyzer(rides)
    assert suggest(PLOTS["histogram"], analyzer)["column"] == "distance"
    scatter = suggest(PLOTS["scatter"], analyzer)
    assert {scatter["x"], scatter["y"]} == {"distance", "fare"}


def test_small_groups_are_pooled():
    df = pl.DataFrame({"x": range(60), "y": range(60), "g": [f"g{i % 5}" for i in range(60)]})
    data = prepare(PLOTS["scatter"], df, {"x": "x", "y": "y", "hue": "g"})
    groups = data.groups(DARK)
    assert [name for name, *_ in groups] == ["g0", "g1", "g2", "2 others"]
    assert sum(mask.sum() for _, mask, _ in groups) == 60


def test_timeline_averages_only_when_crowded(rides):
    plot = PLOTS["timeseries"]
    data = prepare(plot, rides, {"x": "started", "y": "fare"})
    assert data.timeline(1000)[2] is False
    dates, values, averaged = data.timeline(50)
    assert averaged and len(dates) == len(values) == 50
    assert values.mean() == pytest.approx(rides["fare"][:400].mean(), rel=0.01)


def test_filenames_are_portable():
    df = pl.DataFrame({"a/b: c*": [1, 2], "数据": [1, 2]})
    data = prepare(PLOTS["box"], df, {"columns": df.columns})
    assert default_filename(PLOTS["box"], data, "png") == "box_a-b-c_数据.png"


@pytest.mark.parametrize("name", ["_hidden", r"$\frac$", "$a$", "<b>&", "[red]"])
def test_images_show_names_as_they_are(name):
    """Matplotlib hides labels that start with _ and reads $...$ as maths."""
    df = pl.DataFrame({name: [1.0, 2, 3, 4], "y": [2.0, 1, 4, 3], "group": [name, "b"] * 2})
    kinds = {name: DataType.NUMERIC, "y": DataType.NUMERIC, "group": DataType.CATEGORICAL}
    for key, values in {
        "scatter": {"x": name, "y": "y", "hue": "group"},
        "pair": {"columns": [name, "y"], "hue": "group"},
        "histogram": {"column": name},
        "categorical": {"column": "group"},
    }.items():
        plot = PLOTS[key]
        figure = plot.draw(prepare(plot, df, values, kinds))
        figure.canvas.draw()
        shown = [text for text in figure.findobj(Text) if name in text.get_text()]
        assert shown, key
        assert not any(text.get_parse_math() for text in shown)
        for legend in figure.findobj(Legend):
            assert len(legend.get_texts()) == 2, key
