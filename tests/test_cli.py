"""The command line, run as a user would, minus the interactive explorer."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from datatui import __version__
from datatui.cli.main import app
from datatui.cli.options import CorrelationMethod, PlotFormat, PlotName, Theme
from datatui.config import PLOT_FORMATS
from datatui.core.correlations import METHODS
from datatui.palette import PALETTES
from datatui.visualizers.catalog import PLOTS

ANALYSES = [
    "inspect", "schema", "analyze", "stats", "missing", "outliers", "correlations", "distributions",
]  # fmt: skip


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATATUI_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("COLUMNS", "120")


@pytest.fixture
def rides_csv(rides, tmp_path):
    path = tmp_path / "rides.csv"
    rides.write_csv(path)
    return str(path)


def run(*args, code=0):
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    assert result.exit_code == code, result.output
    return result


def test_choices_match_the_modules_behind_them():
    assert {*PlotName.__members__} == {*PLOTS, "batch"}
    assert {*PlotFormat.__members__} == {*PLOT_FORMATS}
    assert {*Theme.__members__} == {*PALETTES}
    assert {*CorrelationMethod.__members__} == {*METHODS, "all"}


def test_version_and_welcome():
    assert run("--version").stdout == f"datatui {__version__}\n"
    assert "Usage" in run().stdout


@pytest.mark.parametrize("command", ANALYSES)
def test_output_modes(rides_csv, command):
    assert "rides.csv" in run(command, rides_csv).stdout
    json.loads(run(command, rides_csv, "--json").stdout, parse_constant=pytest.fail)
    lines = run(command, rides_csv, "-q").stdout.splitlines()
    assert lines and all("\t" in line for line in lines)


@pytest.mark.parametrize("command", ANALYSES)
def test_awkward_files(awkward_frames, tmp_path, command):
    for name, df in awkward_frames.items():
        if df.width == 0:
            continue
        path = tmp_path / f"{name}.parquet"
        df.write_parquet(path)
        run(command, path)
        json.loads(run(command, path, "--json").stdout, parse_constant=pytest.fail)
        run(command, path, "-q")


def test_names_that_look_like_markup(tmp_path):
    path = tmp_path / "markup.csv"
    path.write_text("[red]a,[/b] c\n1,[/]\n2,[bold]x\n3,y\n")
    for command in ANALYSES:
        output = run(command, path).stdout
        assert "[red]a" in output or command in ("missing", "correlations")
    assert "[bold]x" in run("inspect", path).stdout


@pytest.mark.parametrize("width", [40, 80, 200])
def test_nothing_is_wider_than_the_terminal(rides_csv, monkeypatch, width):
    monkeypatch.setenv("COLUMNS", str(width))
    for command in ANALYSES:
        widest = max(run(command, rides_csv).stdout.splitlines(), key=len)
        assert len(widest) <= width, (command, widest)


@pytest.mark.parametrize("command", ["schema", "stats", "outliers", "distributions"])
def test_column_details(rides_csv, command):
    assert run(command, rides_csv, "-c", "distance").stdout
    assert run(command, rides_csv, "-c", "DISTANCE").stdout
    error = run(command, rides_csv, "-c", "distence", code=2).stderr
    assert "no column named 'distence'" in error and "Did you mean distance?" in error


def test_wrong_kind_of_column_suggests_others(rides_csv):
    error = run("distributions", rides_csv, "-c", "city", code=2).stderr
    assert "'city' is categorical" in error and "distance" in error


@pytest.mark.parametrize("column", ["city", "started", "note", "electric", "currency"])
def test_stats_for_every_kind(rides_csv, column):
    assert run("stats", rides_csv, "-c", column).stdout


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("gone.csv", None, "gone.csv"),
        ("empty.csv", "", "empty"),
        ("notes.docx", "PK\x03\x04\x00\x00\x00", "notes.docx"),
        ("broken.json", "{", "broken.json"),
    ],
)
def test_unreadable_files(tmp_path, name, content, message):
    path = tmp_path / name
    if content is not None:
        path.write_text(content)
    for command in ("inspect", "report", "visualize"):
        result = run(command, path, code=1)
        assert message in result.stderr and "Traceback" not in result.stderr


def test_json_stays_clean_when_there_are_warnings(tmp_path):
    path = tmp_path / "french.csv"
    path.write_bytes("durée;coût\n1,5;2\n2,5;3\n".encode("cp1252"))
    result = run("inspect", path, "--json")
    assert "durée" in json.loads(result.stdout)["dataset"]["column_names"]
    assert "note" in result.stderr


def test_correlation_filters(rides_csv):
    def pairs(*args):
        return json.loads(run("correlations", rides_csv, "--json", *args).stdout)["pairs"]

    assert [(p["column1"], p["column2"]) for p in pairs("--min", "0.9")] == [("distance", "fare")]
    assert {p["method"] for p in pairs("--min", "0", "-m", "spearman")} == {"spearman"}
    assert {p["method"] for p in pairs("--min", "0", "-m", "cramers_v")} == {"cramers_v"}
    assert len(pairs("--min", "0", "-m", "all", "-n", "3")) == 3


def test_outlier_method_and_order(rides_csv):
    rows = run("outliers", rides_csv, "-m", "zscore", "-q").stdout.splitlines()
    counts = dict(row.split("\t") for row in rows)
    assert int(counts["distance"]) >= 1
    assert "95" in run("outliers", rides_csv, "-c", "distance").stdout


def test_missing_threshold(rides_csv):
    assert "No column is missing more than 60.0%" in run("missing", rides_csv, "-t", "60").stdout
    assert json.loads(run("missing", rides_csv, "-t", "60", "--json").stdout)["columns"] == {}


def test_analyze_saves_and_restricts(rides_csv, tmp_path):
    run("analyze", rides_csv, "-c", "fare, city", "-o", tmp_path / "out" / "result.json", "-q")
    saved = json.loads((tmp_path / "out" / "result.json").read_text())
    assert list(saved["schema"]["columns"]) == ["fare", "city"]


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.links, self.text = [], [], ""
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.links += [value for key, value in attrs if key in ("src", "href")]

    def handle_data(self, data):
        self.text += data


def test_report_is_self_contained(rides_csv, tmp_path):
    path = run("report", rides_csv, "-q").stdout.strip()
    page = Page((tmp_path / path).read_text(encoding="utf-8"))
    assert all(link.startswith("#") for link in page.links)
    for section in ("Missing values", "Distributions", "Categories", "Relationships"):
        assert section in page.text


def test_report_escapes_the_data(tmp_path):
    df = pl.DataFrame({"<script>x</script>": ["<img src=x>"] * 4, "n": [1, 2, 3, 4]})
    df.write_parquet(tmp_path / "evil.parquet")
    run("report", tmp_path / "evil.parquet", "-o", "evil.html")
    page = Page((tmp_path / "evil.html").read_text(encoding="utf-8"))
    assert page.tags.count("script") == 1
    assert "img" not in page.tags


def test_report_for_awkward_files(awkward_frames, tmp_path):
    for name, df in awkward_frames.items():
        if df.width:
            df.write_parquet(tmp_path / f"{name}.parquet")
            run("report", tmp_path / f"{name}.parquet", "-q")


def test_plot_with_chosen_and_default_columns(rides_csv, tmp_path):
    run("visualize", rides_csv, "-t", "scatter", "--dpi", "40")
    assert (tmp_path / "plots" / "scatter_distance_fare.png").exists()
    run("visualize", rides_csv, "-t", "box", "-c", "fare", "-o", "one.svg")
    assert (tmp_path / "one.svg").read_text().lstrip().startswith("<?xml")


def test_plot_preview_draws_and_saves_nothing(rides_csv, tmp_path):
    before = {*tmp_path.iterdir()}
    for name in PLOTS:
        assert run("visualize", rides_csv, "-t", name, "--preview").stdout.count("\n") > 5
    assert {*tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["-t", "histogram", "--x", "fare"], "does not use --x"),
        (["-t", "histogram", "-c", "city"], "'city' is categorical"),
        (["-t", "pair", "--columns", "fare"], "at least 2 columns"),
        (["-t", "histogram", "-o", "plot.gif"], "Cannot save a plot as .gif"),
    ],
)
def test_plot_mistakes(rides_csv, options, message):
    assert message in run("visualize", rides_csv, *options, code=2).stderr


def test_gallery(rides_csv, tmp_path):
    run("visualize", rides_csv, "--output-dir", "out", "--dpi", "30", "--theme", "light")
    page = Page((tmp_path / "out" / "index.html").read_text(encoding="utf-8"))
    images = [link for link in page.links if link.endswith(".png")]
    assert len(images) > 10
    assert all((tmp_path / "out" / image).exists() for image in images)


def test_config_command(tmp_path):
    assert "not created yet" in run("config").stdout
    run("config", "--init")
    assert (tmp_path / "config.toml").exists()
    assert "already exists" in run("config", "--init", code=1).stderr
    (tmp_path / "config.toml").write_text('theme = "neon"')
    assert "Invalid theme 'neon'" in run("config", code=1).stderr


def test_explorer_needs_a_terminal(rides_csv):
    assert "interactive terminal" in run("tui", rides_csv, code=1).stderr


@pytest.mark.parametrize(
    "command", ["inspect", "schema", "stats", "missing", "outliers", "distributions"]
)
def test_tables_fit_eighty_columns(command):
    """Figures stay whole at the usual width; only long text may be shortened."""
    example = Path(__file__).parent.parent / "examples" / "rides.csv"
    result = CliRunner().invoke(app, [command, str(example)], env={"COLUMNS": "80"})
    assert result.exit_code == 0
    assert not re.search(r"\d…", result.stdout.replace("2024-01-…", ""))
