"""Command definitions. Each command loads a file, analyses it and prints."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.text import Text

from datatui import __version__
from datatui.cli.options import (
    CorrelationMethod,
    File,
    Json,
    OutlierMethod,
    PlotFormat,
    PlotName,
    Quiet,
    Theme,
)

if TYPE_CHECKING:
    from datatui.cli.session import Session

__all__ = ["app", "main"]

app = typer.Typer(
    name="datatui",
    help="Understand a dataset without leaving the terminal.",
    epilog="Start with: datatui tui FILE",
    no_args_is_help=False,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
    pretty_exceptions_show_locals=False,
)

EXPLORE = "Explore"
ANALYSE = "Analyse"
PRODUCE = "Export"


def _column(help: str) -> Any:
    return typer.Option("--column", "-c", help=help, show_default=False)


def _open(file: Path, json_output: bool = False, quiet: bool = False) -> Session:
    from datatui.cli.session import Session

    session = Session(file, json_output, quiet)
    if session.decorated:
        session.header()
    return session


def _version(requested: bool) -> None:
    if requested:
        typer.echo(f"datatui {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def root(
    context: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", "-V", callback=_version, is_eager=True, help="Show the version"),
    ] = False,
) -> None:
    if context.invoked_subcommand is None:
        from datatui.cli.banner import banner

        Console().print(banner())
        typer.echo(context.get_help())


# -- explore -----------------------------------------------------------------------


@app.command(rich_help_panel=EXPLORE)
def tui(
    file: File,
    theme: Annotated[
        Theme | None,
        typer.Option("--theme", "-t", help="Colours to use", show_default="from settings"),
    ] = None,
) -> None:
    """Open the interactive explorer."""
    import sys

    from datatui.cli.session import fail, settings_or_exit

    settings = settings_or_exit()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        fail("The explorer needs an interactive terminal", "Try 'datatui inspect' in a script")
    from datatui.tui.app import DatatuiApp

    DatatuiApp(file, theme=theme.value if theme else settings.theme, settings=settings).run()


@app.command(rich_help_panel=EXPLORE)
def inspect(
    file: File,
    no_quality: Annotated[
        bool, typer.Option("--no-quality", help="Skip the quality score and findings")
    ] = False,
    sample: Annotated[int, typer.Option("--sample", "-s", min=0, help="Rows to show")] = 5,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Show the size, quality and first rows of a file."""

    session = _open(file, json_output, quiet)
    render = session.render
    analyzer = session.analyzer
    score, findings = None, []
    if not no_quality:
        with session.status("Checking quality"):
            score, findings = analyzer.get_data_quality_score(), analyzer.get_insights()
    if json_output:
        result: dict[str, Any] = {"dataset": session.info}
        if score:
            result |= {"quality": score, "insights": findings}
        if sample:
            result["sample"] = session.df.head(sample).to_dicts()
        return session.json(result)
    if quiet:
        rows = [("rows", session.info.rows), ("columns", session.info.columns)]
        if score:
            rows.append(("quality", score["overall_score"]))
        return session.tsv(rows)
    if score:
        session.print("", render.quality(score))
        session.section("Findings")
        session.print(render.insights(findings))
    if sample and session.df.width:
        session.section("First rows")
        session.print(render.sample(session.df.head(sample), analyzer.kinds, session.console.width))


@app.command(rich_help_panel=EXPLORE)
def schema(
    file: File,
    column: Annotated[str | None, _column("Show one column in detail")] = None,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """List columns with their types, uniqueness and gaps."""

    session = _open(file, json_output, quiet)
    render = session.render
    name = session.column(column) if column is not None else None
    summary = session.analyzer.analyze_schema()
    columns = [summary["columns"][name]] if name is not None else [*summary["columns"].values()]
    if json_output:
        return session.json(columns[0] if name is not None else summary)
    if quiet:
        return session.tsv(
            (item.column_name, item.data_type.value, item.dtype, item.unique_count, item.null_count)
            for item in columns
        )
    session.print("")
    session.print(render.column_schema(columns[0]) if name is not None else render.schema(columns))


# -- analyse -----------------------------------------------------------------------


@app.command(rich_help_panel=ANALYSE)
def analyze(
    file: File,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Save the full results as JSON", show_default=False),
    ] = None,
    skip_multivariate: Annotated[
        bool, typer.Option("--skip-multivariate", help="Skip outliers across columns")
    ] = False,
    columns: Annotated[
        str | None,
        typer.Option(
            "--columns", "-c", help="Only these columns, comma-separated", show_default=False
        ),
    ] = None,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Run every analysis and summarise it."""
    from datatui.cli.session import fail

    session = _open(file, json_output, quiet)
    render = session.render
    if columns is not None:
        session.restrict(columns)
    with session.status("Analysing"):
        result = session.analyzer.analyze_all(skip_multivariate, session.settings.bins)
    if output:
        import json

        from datatui.core.serialize import to_jsonable

        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(to_jsonable(result), indent=2, ensure_ascii=False, allow_nan=False)
            output.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            fail(f"Cannot write {output}: {error.strerror}")
    if json_output:
        return session.json(result)
    if quiet:
        return session.tsv(
            [
                ("rows", result.total_rows),
                ("columns", result.total_columns),
                ("quality", result.quality["overall_score"]),
                ("missing_percentage", round(result.missing["overall_missing_percentage"], 4)),
                ("duplicate_rows", result.quality["issues"]["duplicate_rows"]),
                (
                    "columns_with_outliers",
                    result.outliers["summary"]["columns_with_outliers_count"],
                ),
                ("findings", len(result.insights)),
            ]
        )
    session.print("", render.quality(result.quality))
    session.section("Findings")
    session.print(render.insights(result.insights))
    if result.schema["columns"]:
        session.section("Columns")
        session.print(render.schema(result.schema["columns"].values()))
    if shapes := result.distributions["distributions"]:
        session.section("Distributions")
        session.print(render.distributions(shapes.values()))
    pairs = [p for p in result.correlations["top_correlations"] if abs(p.correlation) >= 0.3]
    if pairs:
        session.section("Strongest relationships")
        session.print(render.correlations(pairs[:8]))
    if result.outliers["multivariate"]:
        session.section("Unusual rows")
        session.print(render.unusual_rows(result.outliers["multivariate"]))
    if output:
        session.print("")
        session.done("Results saved to", output)


@app.command(rich_help_panel=ANALYSE)
def stats(
    file: File,
    column: Annotated[str | None, _column("Show one column in detail")] = None,
    numeric_only: Annotated[
        bool, typer.Option("--numeric-only", help="Only numeric columns")
    ] = False,
    categorical_only: Annotated[
        bool, typer.Option("--categorical-only", help="Only categorical columns")
    ] = False,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Summarise the values of each column."""
    from datatui.cli.session import fail
    from datatui.core.statistics import CategoricalStats, NumericStats
    from datatui.palette import TERMINAL
    from datatui.visualizers import terminal

    if numeric_only and categorical_only:
        fail("Choose either --numeric-only or --categorical-only", code=2)
    session = _open(file, json_output, quiet)
    render = session.render
    name = session.column(column) if column is not None else None
    results = session.analyzer.analyze_statistics()["statistics"]
    if name is not None:
        results = {name: results[name]}
    elif numeric_only or categorical_only:
        wanted = NumericStats if numeric_only else CategoricalStats
        results = {key: item for key, item in results.items() if isinstance(item, wanted)}
    if json_output:
        return session.json(results[name] if name is not None else results)
    if quiet:
        return session.tsv(
            (key, item.count, item.null_count, *_quiet_statistics(item))
            for key, item in results.items()
        )
    session.print("")
    if name is None:
        if not results:
            return session.print(Text("No columns of that kind", TERMINAL.muted))
        blocks = render.statistics(results, session.analyzer.kinds)
        for index, block in enumerate(blocks):
            session.print(*([""] if index else []), block)
        return None
    item = results[name]
    session.print(render.column_statistics(item))
    width = min(session.console.width, 100)
    shape = session.analyzer.analyze_distributions(session.settings.bins)["distributions"].get(name)
    if shape and item.count:
        session.print("")
        bins = shape.histogram
        session.print(
            terminal.histogram(bins["counts"], bins["edges"], width, 12, TERMINAL, item.median)
        )
    elif getattr(item, "top_values", None):
        session.section("Most common")
        session.print(render.top_values(item.top_values, width))
    return None


def _quiet_statistics(item: Any) -> tuple[Any, ...]:
    from datatui.core.statistics import DatetimeStats, NumericStats

    if isinstance(item, NumericStats):
        return (item.mean, item.std, item.min, item.median, item.max) if item.count else ()
    if isinstance(item, DatetimeStats):
        return item.min, item.max
    return item.unique_count, getattr(item, "mode", None)


@app.command(rich_help_panel=ANALYSE)
def missing(
    file: File,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold", "-t", min=0, max=100, help="Only columns missing more than this %"
        ),
    ] = 0.0,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Find gaps, where they are and what goes missing together."""
    from datatui import formatting as fmt
    from datatui.palette import TERMINAL
    from datatui.visualizers import terminal

    session = _open(file, json_output, quiet)
    render = session.render
    result = session.analyzer.analyze_missing()
    if json_output:
        kept = {k: v for k, v in result["columns"].items() if v.missing_percentage > threshold}
        return session.json({**result, "columns": kept if threshold else result["columns"]})
    affected = sorted(
        (item for item in result["columns"].values() if item.missing_percentage > threshold),
        key=lambda item: -item.missing_count,
    )
    if quiet:
        return session.tsv(
            (item.column_name, item.missing_count, round(item.missing_percentage, 4))
            for item in affected
        )
    session.print("")
    if not result["total_missing_values"]:
        return session.print(Text.assemble(("✓ ", TERMINAL.success), "Every cell has a value"))
    if not affected:
        return session.print(
            Text(f"No column is missing more than {fmt.percent(threshold)}", TERMINAL.muted)
        )
    complete = fmt.percent(result["complete_rows_percentage"])
    session.print(
        f"{fmt.plural(result['total_missing_values'], 'empty cell')} in "
        f"{fmt.plural(len(result['columns_with_missing']), 'column')}. "
        f"{complete} of rows are complete.",
        "",
        render.missing(
            affected,
            session.analyzer.kinds,
            {item.column_name: session.analyzer.gap_cause(item.column_name) for item in affected},
        ),
    )
    width = min(session.console.width, 110)
    matrix = session.analyzer.missing_matrix(width)
    names = [item.column_name for item in affected[:15]]
    session.section("Where the gaps are")
    session.print(terminal.missing_matrix({name: matrix[name] for name in names}, width, TERMINAL))
    if result["patterns"]:
        session.section("What goes missing together")
        session.print(render.missing_patterns(result["patterns"]))
    return None


@app.command(rich_help_panel=ANALYSE)
def outliers(
    file: File,
    method: Annotated[
        OutlierMethod, typer.Option("--method", "-m", help="How to detect them")
    ] = OutlierMethod.all,
    column: Annotated[str | None, _column("Show one column in detail")] = None,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Find values far from the rest, and unusual rows."""
    from datatui.core.kinds import DataType
    from datatui.core.outliers import MAX_MULTIVARIATE_ROWS
    from datatui.palette import TERMINAL
    from datatui.render import OUTLIER_METHODS
    from datatui.visualizers import terminal

    session = _open(file, json_output, quiet)
    render = session.render
    name = session.column(column, DataType.NUMERIC) if column is not None else None
    with session.status("Looking for outliers"):
        result = session.analyzer.analyze_outliers(skip_multivariate=name is not None or quiet)
    methods = [*OUTLIER_METHODS] if method is OutlierMethod.all else [method.value]
    items = result["univariate"]
    if json_output:
        return session.json(items.get(name) if name is not None else result)

    def count(item: Any) -> int:
        if method is OutlierMethod.all:
            return item.outlier_count
        return getattr(item, OUTLIER_METHODS[method.value][1])

    if name is not None:
        items = {name: items[name]} if name in items else {}
    if quiet:
        return session.tsv((item.column_name, count(item)) for item in items.values())
    session.print("")
    if not items:
        message = "This column has no values" if name else "There are no numeric columns to check"
        return session.print(Text(message, TERMINAL.muted))
    session.print(render.outliers(sorted(items.values(), key=lambda i: -count(i)), methods))
    if name is not None:
        from datatui.core.kinds import numeric_values

        box = terminal.BoxStats.from_values(name, numeric_values(session.df[name]).to_numpy())
        session.print("", terminal.box_plot([box], min(session.console.width, 100), TERMINAL))
        if items[name].outlier_values:
            session.section("Most extreme", "by any method")
            session.print(render.extreme_values(items[name]))
    elif result["multivariate"]:
        session.section("Unusual rows", "found with an isolation forest")
        session.print(render.unusual_rows(result["multivariate"]))
    elif len(session.df) > MAX_MULTIVARIATE_ROWS:
        limit = f"{MAX_MULTIVARIATE_ROWS:,}"
        note = f"Rows are compared as a whole only in files of up to {limit} rows"
        session.print("", Text(note, TERMINAL.muted))
    return None


@app.command(rich_help_panel=ANALYSE)
def correlations(
    file: File,
    method: Annotated[
        CorrelationMethod,
        typer.Option("--method", "-m", help="Measure to use; 'all' fits it to each pair of types"),
    ] = CorrelationMethod.pearson,
    min_corr: Annotated[
        float, typer.Option("--min", min=0, max=1, help="Hide anything weaker")
    ] = 0.3,
    top: Annotated[int, typer.Option("--top", "-n", min=1, help="Pairs to show")] = 20,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Find columns that move together."""
    from datatui import formatting as fmt
    from datatui.palette import TERMINAL
    from datatui.visualizers import terminal

    session = _open(file, json_output, quiet)
    render = session.render
    with session.status("Comparing columns"):
        result = session.analyzer.analyze_correlations()
    every = result["top_correlations" if method is CorrelationMethod.all else method.value]
    ranked = sorted(every, key=lambda pair: -abs(pair.correlation))
    pairs = [pair for pair in ranked if abs(pair.correlation) >= min_corr][:top]
    matrix = result.get(
        {"spearman": "spearman_matrix", "cramers_v": "cramers_v_matrix", "mixed": ""}.get(
            method.value, "correlation_matrix"
        )
    )
    if json_output:
        return session.json({"method": method.value, "pairs": pairs, "matrix": matrix})
    if quiet:
        return session.tsv(
            (pair.column1, pair.column2, round(pair.correlation, 6), pair.method) for pair in pairs
        )
    session.print("")
    if pairs:
        session.print(render.correlations(pairs))
    else:
        strongest = f"; the strongest is {fmt.signed(ranked[0].correlation)}" if ranked else ""
        session.print(Text(f"No pair reaches {min_corr:g}{strongest}", TERMINAL.muted))
    if matrix and len(matrix["columns"]) > 1:
        session.section("Matrix", "blue rises together, orange moves apart")
        session.print(
            terminal.heatmap(
                matrix["matrix"], matrix["columns"], min(session.console.width, 120), TERMINAL
            )
        )
    return None


@app.command(rich_help_panel=ANALYSE)
def distributions(
    file: File,
    column: Annotated[str | None, _column("Show one column in detail")] = None,
    bins: Annotated[
        int | None,
        typer.Option("--bins", "-b", min=2, max=200, help="Histogram bins", show_default="30"),
    ] = None,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Describe the shape of numeric columns."""
    from datatui import formatting as fmt
    from datatui.core.kinds import DataType
    from datatui.palette import TERMINAL
    from datatui.visualizers import terminal

    session = _open(file, json_output, quiet)
    render = session.render
    name = session.column(column, DataType.NUMERIC) if column is not None else None
    with session.status("Fitting distributions"):
        result = session.analyzer.analyze_distributions(bins or session.settings.bins)
    items = result["distributions"]
    if json_output:
        return session.json(items.get(name) if name is not None else result)
    if name is not None:
        items = {name: items[name]} if name in items else {}
    if quiet:
        return session.tsv(
            (item.column_name, item.distribution_type, item.skewness, item.kurtosis)
            for item in items.values()
        )
    session.print("")
    if not items:
        message = "This column has no values" if name else "There are no numeric columns"
        return session.print(Text(message, TERMINAL.muted))
    if name is None:
        return session.print(render.distributions(items.values()))
    item = items[name]
    chart = terminal.histogram(
        item.histogram["counts"], item.histogram["edges"],
        min(session.console.width, 100), 14, TERMINAL, item.quartiles["median"],
    )  # fmt: skip
    rows = [
        ("Shape", fmt.label(item.distribution_type)),
        ("Skewness", fmt.number(item.skewness)),
        ("Kurtosis", fmt.number(item.kurtosis)),
        ("Best fit", item.fit_label),
    ]
    session.print(chart, "", render.facts(rows), "", render.normality(item))
    return None


# -- export ------------------------------------------------------------------------


@app.command(rich_help_panel=PRODUCE)
def report(
    file: File,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to save it", show_default="FILE_report.html"),
    ] = None,
    open_report: Annotated[bool, typer.Option("--open", help="Open it in the browser")] = False,
    json_output: Json = False,
    quiet: Quiet = False,
) -> None:
    """Write a self-contained HTML report."""
    from datatui.cli.session import fail
    from datatui.reports import write_report

    session = _open(file, json_output, quiet)
    with session.status("Analysing"):
        result = session.analyzer.analyze_all(bins=session.settings.bins)
    if json_output:
        return session.json(result)
    path = output or Path(f"{file.stem}_report.html")
    with session.status("Writing the report"):
        try:
            write_report(path, session.analyzer, session.info, session.settings.bins)
        except OSError as error:
            fail(f"Cannot write {path}: {error.strerror}")
    if quiet:
        typer.echo(path)
    else:
        session.done("Report saved to", path)
    if open_report:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())
    return None


@app.command(rich_help_panel=PRODUCE)
def visualize(
    file: File,
    type: Annotated[
        PlotName, typer.Option("--type", "-t", help="Plot to draw, or 'batch' for a gallery")
    ] = PlotName.batch,
    column: Annotated[str | None, _column("Column, for plots of one column")] = None,
    columns: Annotated[
        str | None, typer.Option("--columns", help="Columns, comma-separated", show_default=False)
    ] = None,
    x: Annotated[
        str | None, typer.Option("--x", help="X or date column", show_default=False)
    ] = None,
    y: Annotated[
        str | None, typer.Option("--y", help="Y or value column", show_default=False)
    ] = None,
    hue: Annotated[
        str | None, typer.Option("--hue", help="Column to colour by", show_default=False)
    ] = None,
    preview: Annotated[
        bool, typer.Option("--preview", "-p", help="Draw it in the terminal instead of saving")
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="File to save", show_default=False)
    ] = None,
    format: Annotated[
        PlotFormat | None, typer.Option("--format", help="File format", show_default="png")
    ] = None,
    dpi: Annotated[
        int | None,
        typer.Option("--dpi", min=30, max=1200, help="PNG resolution", show_default="200"),
    ] = None,
    top_n: Annotated[int, typer.Option("--top-n", min=1, max=100, help="Categories to show")] = 20,
    theme: Annotated[
        Theme | None, typer.Option("--theme", help="Plot colours", show_default="from settings")
    ] = None,
    batch: Annotated[bool, typer.Option("--batch", help="Same as --type batch")] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Folder for the gallery", show_default="plots"),
    ] = None,
) -> None:
    """Draw plots, one at a time or as a gallery.

    Columns you leave out are chosen for you.
    """
    from datatui.cli.session import fail
    from datatui.palette import TERMINAL, get_palette
    from datatui.visualizers.catalog import PLOTS, PlotError, default_filename, prepare, suggest

    session = _open(file)
    settings = session.settings
    palette = get_palette(theme.value if theme else settings.theme)
    resolution = dpi or settings.dpi
    if batch or type is PlotName.batch:
        folder = output_dir or settings.plot_dir
        kind = format.value if format else settings.plot_format
        return _gallery(session, folder, kind, resolution, palette, top_n)

    plot = PLOTS[type.value]
    given = {"column": column, "x": x, "y": y, "hue": hue}
    chosen: dict[str, Any] = {key: session.column(v) for key, v in given.items() if v is not None}
    if columns is not None:
        chosen["columns"] = session.columns(columns)
    names = {field.name for field in plot.fields}
    if "columns" in names and "column" in chosen:
        chosen.setdefault("columns", [chosen.pop("column")])
    if extra := sorted(set(chosen) - names):
        accepted = ", ".join(f"--{field.name}" for field in plot.fields) or "no columns"
        options = ", ".join(f"--{name}" for name in extra)
        fail(f"{plot.label} does not use {options}", f"It takes {accepted}", code=2)

    suffix = output.suffix.lstrip(".").lower() if output else ""
    if suffix and suffix not in (*PlotFormat.__members__,):
        fail(f"Cannot save a plot as .{suffix}", "Use .png, .svg or .pdf", code=2)
    kind = format.value if format else suffix or settings.plot_format
    try:
        values = {**suggest(plot, session.analyzer), **chosen}
        data = prepare(plot, session.df, values, session.analyzer.kinds, settings.bins, top_n)
        if preview:
            height = max(12, min(24, session.console.height - 8))
            chart = plot.preview(data, min(session.console.width, 110), height, TERMINAL)
            title = ", ".join(str(v) for v in _flat(data.values.values()))
            session.section(plot.label, title)
            return session.print("", chart)
        path = output or settings.plot_dir / default_filename(plot, data, kind)
        with session.status("Drawing"):
            plot.save(data, path, kind, resolution, palette)
    except PlotError as error:
        fail(str(error), code=2)
    except OSError as error:
        fail(f"Cannot write the plot: {error.strerror}")
    session.done("Plot saved to", path)
    return None


def _flat(values: Any) -> list[str]:
    names: list[str] = []
    for value in values:
        names += value if isinstance(value, list) else [value] if value else []
    return names


def _gallery(
    session: Session, folder: Path, format: str, dpi: int, palette: Any, top_n: int
) -> None:
    from datatui import formatting as fmt
    from datatui.cli.gallery import recommended, write_index
    from datatui.cli.session import fail
    from datatui.visualizers.catalog import PLOTS, PlotError, default_filename, prepare

    done: list[tuple[str, str, Path]] = []
    with session.status("Choosing plots"):
        plots = recommended(session.analyzer)
    try:
        for index, (key, values) in enumerate(plots, 1):
            plot = PLOTS[key]
            with session.status(f"Drawing {index} of {len(plots)}: {plot.label.lower()}"):
                try:
                    data = prepare(
                        plot,
                        session.df,
                        values,
                        session.analyzer.kinds,
                        session.settings.bins,
                        top_n,
                    )
                    path = folder / default_filename(plot, data, format)
                    plot.save(data, path, format, dpi, palette)
                except PlotError:
                    continue
            done.append((plot.label, ", ".join(_flat(data.values.values())), path))
        if not done:
            fail("There is nothing to plot in this file")
        write_index(folder / "index.html", session.info.file_path.name, done, palette)
    except OSError as error:
        fail(f"Cannot write to {folder}: {error.strerror}")
    session.done(f"{fmt.plural(len(done), 'plot')} saved to", folder / "index.html")


@app.command(rich_help_panel=PRODUCE)
def config(
    init: Annotated[bool, typer.Option("--init", help="Create the settings file")] = False,
) -> None:
    """Show the settings in use and where they come from."""
    from dataclasses import fields

    from datatui.cli.session import fail, settings_or_exit
    from datatui.config import TEMPLATE, config_path
    from datatui.palette import TERMINAL
    from datatui.render import Renderer

    console = Console(highlight=False)
    path = config_path()
    if init:
        if path.exists():
            fail(f"{path} already exists", "Edit it, or delete it to start again")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(TEMPLATE, encoding="utf-8")
        except OSError as error:
            fail(f"Cannot write {path}: {error.strerror}")
    state = "" if path.exists() else "  not created yet: run 'datatui config --init'"
    console.print(Text.assemble((str(path), "bold"), (state, TERMINAL.muted)), soft_wrap=True)
    settings = settings_or_exit()
    console.print("")
    rows = [(field.name, getattr(settings, field.name)) for field in fields(settings)]
    console.print(Renderer(TERMINAL).facts(rows))


def main() -> None:
    app()
