"""Export the recommended plots of a dataset with a page to browse them."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from datatui import formatting as fmt
from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import DataType, columns_of_kind
from datatui.core.schema import Cardinality, SemanticType
from datatui.palette import Palette
from datatui.visualizers.catalog import PLOTS, suggest

__all__ = ["recommended", "write_index"]


def recommended(analyzer: DataAnalyzer) -> list[tuple[str, dict[str, Any]]]:
    """Choose a handful of plots that give a first picture of the data."""
    if analyzer.total_rows == 0:
        return []
    schema = analyzer.analyze_schema()["columns"]

    def useful(*kinds: DataType) -> list[str]:
        return [
            name
            for name in columns_of_kind(analyzer.kinds, *kinds)
            if schema[name].semantic_type is not SemanticType.ID
            and schema[name].cardinality is not Cardinality.CONSTANT
        ]

    numeric = useful(DataType.NUMERIC)
    dates = useful(DataType.DATETIME)
    plots: list[tuple[str, dict[str, Any]]] = []
    if analyzer.analyze_missing()["total_missing_values"]:
        plots.append(("missing", {}))
    plots += [("histogram", {"column": name}) for name in numeric[:5]]
    if numeric:
        plots.append(("box", {"columns": numeric[:8]}))
    if len(numeric) > 1:
        plots += [("heatmap", {}), ("scatter", suggest(PLOTS["scatter"], analyzer))]
    categories = useful(DataType.CATEGORICAL, DataType.BOOLEAN)
    plots += [("categorical", {"column": name}) for name in categories[:3]]
    if dates and numeric:
        plots.append(("timeseries", {"x": dates[0], "y": numeric[0]}))
    return plots


def write_index(
    path: Path, dataset: str, plots: list[tuple[str, str, Path]], palette: Palette
) -> None:
    """Write a page of ``(title, columns, file)`` entries.

    Titles and file names come from the data, so everything is escaped.
    """
    cards = "\n".join(
        f'<figure><a href="{escape(file.name)}">{_embed(file, title)}</a>'
        f"<figcaption>{escape(title)} <span>{escape(columns)}</span></figcaption></figure>"
        for title, columns, file in plots
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{escape(dataset)} plots</title>
<style>
body {{ margin: 0 auto; max-width: 1400px; padding: 2rem 1.5rem;
       font: 16px/1.5 system-ui, sans-serif;
       background: {palette.background}; color: {palette.text}; }}
h1 {{ font-size: 1.5rem; margin: 0 0 1.5rem; }}
main {{ display: grid; gap: 1.25rem;
       grid-template-columns: repeat(auto-fill, minmax(min(100%, 420px), 1fr)); }}
figure {{ margin: 0; padding: .75rem;
         background: {palette.surface}; border-top: 2px solid {palette.line}; }}
img, object {{ width: 100%; display: block; }}
figcaption {{ padding-top: .5rem; }}
span {{ color: {palette.muted}; }}
</style>
<h1>{escape(dataset)}: {fmt.plural(len(plots), "plot")}</h1>
<main>
{cards}
</main>
</html>
""",
        encoding="utf-8",
    )


def _embed(file: Path, title: str) -> str:
    if file.suffix == ".pdf":
        return f"Open {escape(file.name)}"
    return f'<img src="{escape(file.name)}" alt="{escape(title)}" loading="lazy">'
