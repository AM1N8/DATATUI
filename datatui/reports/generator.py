"""Build the HTML report.

The page has no external scripts, styles or fonts, so it opens offline and can
be mailed around. Charts are plain HTML and SVG drawn by the template; this
module only works out the numbers behind them.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined

from datatui import __version__
from datatui import formatting as fmt
from datatui.core.analyzer import DEFAULT_BINS, DataAnalyzer
from datatui.core.correlations import METHOD_LABELS, strength_label, strength_text
from datatui.core.distributions import DistributionInfo
from datatui.core.kinds import DataType, columns_of_kind
from datatui.core.loader import DatasetInfo
from datatui.core.schema import SemanticType
from datatui.palette import DARK, KIND_GLYPHS, LIGHT, Palette

__all__ = ["render_report", "write_report"]

# Past these limits a report becomes slow to open and tedious to read. The page
# says so whenever it leaves something out.
MAX_CHARTS = 40
MAX_MATRIX = 25
MAX_PAIRS = 15
SAMPLE_ROWS = 10


def write_report(
    path: Path, analyzer: DataAnalyzer, info: DatasetInfo, bins: int = DEFAULT_BINS
) -> None:
    html = render_report(analyzer, info, bins)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def render_report(analyzer: DataAnalyzer, info: DatasetInfo, bins: int = DEFAULT_BINS) -> str:
    environment = Environment(
        loader=PackageLoader("datatui.reports"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters.update(
        number=fmt.number,
        percent=fmt.percent,
        signed=fmt.signed,
        axis=fmt.axis,
        label=fmt.label,
        cell=_cell,
        plural=fmt.plural,
        p_value=fmt.p_value,
    )
    result = analyzer.analyze_all(bins=bins)
    shapes = {
        name: shape
        for name, shape in result.distributions["distributions"].items()
        if shape.histogram["counts"]
    }
    pairs = [p for p in result.correlations["top_correlations"] if abs(p.correlation) >= 0.1]
    return environment.get_template("report.html").render(
        version=__version__,
        created=datetime.now().astimezone(),
        info=info,
        size=fmt.megabytes(info.file_size_mb),
        result=result,
        quality=_quality(result.quality),
        glyphs={kind.value: glyph for kind, glyph in KIND_GLYPHS.items()},
        columns=[
            {
                **asdict(column),
                "kind": column.data_type.value,
                "looks_like": ""
                if column.semantic_type is SemanticType.NONE
                else fmt.label(column.semantic_type.value),
                "outliers": result.outliers["univariate"].get(name),
            }
            for name, column in result.schema["columns"].items()
        ],
        histograms=[_histogram(shape) for shape in list(shapes.values())[:MAX_CHARTS]],
        hidden_histograms=max(0, len(shapes) - MAX_CHARTS),
        categories=_categories(analyzer),
        pairs=[
            {
                "pair": pair,
                "value": strength_text(pair),
                "strength": strength_label(pair.correlation),
                "measure": METHOD_LABELS[pair.method],
            }
            for pair in pairs[:MAX_PAIRS]
        ],
        matrix=_matrix(result.correlations["correlation_matrix"]),
        gaps=_gaps(analyzer),
        sample=analyzer.df.head(SAMPLE_ROWS),
        palettes={"light": LIGHT, "dark": DARK},
        kind_colors=_kind_colors,
    )


def _cell(value: Any) -> str:
    if value is None:
        return fmt.MISSING
    return fmt.number(value) if isinstance(value, float) else fmt.truncate(value, 60)


def _kind_colors(palette: Palette) -> dict[str, str]:
    return {kind.value: palette.kind(kind) for kind in DataType}


def _quality(quality: dict[str, Any]) -> dict[str, Any]:
    score = quality["overall_score"]
    parts = {
        "Completeness": quality["completeness_score"],
        "Uniqueness": quality["uniqueness_score"],
        "Values within normal range": quality["outlier_score"],
        "Schema": quality["schema_score"],
    }
    return {
        "score": round(score),
        "rating": quality["quality_rating"],
        "level": _level(score),
        "parts": [(name, value, _level(value)) for name, value in parts.items()],
    }


def _level(score: float) -> str:
    if score >= 75:
        return "good"
    return "warning" if score >= 60 else "critical"


def _histogram(shape: DistributionInfo) -> dict[str, Any]:
    counts, edges = shape.histogram["counts"], shape.histogram["edges"]
    top = max(counts, default=0) or 1
    low, high = edges[0], edges[-1]
    median = shape.quartiles["median"]
    return {
        "shape": shape,
        "bars": [
            {
                "height": count / top * 100,
                "title": f"{fmt.number(a)} to {fmt.number(b)}: {fmt.plural(count, 'row')}",
            }
            for count, a, b in zip(counts, edges, edges[1:], strict=False)
        ],
        "low": low,
        "high": high,
        "median": median,
        "median_at": (median - low) / (high - low) * 100 if high > low else 50,
    }


def _categories(analyzer: DataAnalyzer) -> list[dict[str, Any]]:
    names = columns_of_kind(analyzer.kinds, DataType.CATEGORICAL, DataType.BOOLEAN)
    statistics = analyzer.analyze_statistics()["statistics"]
    blocks = []
    for name in names[:MAX_CHARTS]:
        item = statistics[name]
        values = item.top_values[:8]
        if values:
            top = values[0][1]
            rows = [
                {"value": value, "count": count, "share": share, "width": count / top * 100}
                for value, count, share in values
            ]
            blocks.append({"name": name, "rows": rows, "hidden": item.unique_count - len(values)})
    return blocks


def _matrix(matrix: dict[str, Any]) -> dict[str, Any] | None:
    names = matrix["columns"][:MAX_MATRIX]
    if len(names) < 2:
        return None
    return {
        "names": names,
        "rows": [row[: len(names)] for row in matrix["matrix"][: len(names)]],
        "hidden": len(matrix["columns"]) - len(names),
    }


def _gaps(analyzer: DataAnalyzer) -> list[dict[str, Any]]:
    """Columns with missing values, emptiest first, and where in the file they are."""
    columns = analyzer.analyze_missing()["columns"].values()
    affected = sorted((c for c in columns if c.missing_count), key=lambda c: -c.missing_count)
    if not affected:
        return []
    shares = analyzer.missing_matrix(120)
    return [
        {
            "name": column.column_name,
            "count": column.missing_count,
            "percent": column.missing_percentage,
            # Keep a sliver of missing rows visible against none at all.
            "slices": [0 if share == 0 else 0.25 + 0.75 * share for share in shares[name]],
        }
        for column in affected[:MAX_CHARTS]
        for name in [column.column_name]
    ]
