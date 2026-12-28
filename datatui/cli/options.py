"""Choices and options shared by several commands.

The plot names are repeated here rather than read from the catalog, which takes
too long to import just to print ``--help``. A test keeps the two in step.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

__all__ = [
    "CorrelationMethod",
    "File",
    "Json",
    "OutlierMethod",
    "PlotFormat",
    "PlotName",
    "Quiet",
    "Theme",
]


class Theme(StrEnum):
    dark = "dark"
    light = "light"
    contrast = "contrast"


class OutlierMethod(StrEnum):
    iqr = "iqr"
    zscore = "zscore"
    mad = "mad"
    all = "all"


class CorrelationMethod(StrEnum):
    pearson = "pearson"
    spearman = "spearman"
    cramers_v = "cramers_v"
    mixed = "mixed"
    all = "all"


class PlotFormat(StrEnum):
    png = "png"
    svg = "svg"
    pdf = "pdf"


class PlotName(StrEnum):
    batch = "batch"
    histogram = "histogram"
    box = "box"
    violin = "violin"
    dist = "dist"
    scatter = "scatter"
    pair = "pair"
    heatmap = "heatmap"
    categorical = "categorical"
    timeseries = "timeseries"
    missing = "missing"


File = Annotated[
    Path,
    typer.Argument(help="CSV, TSV, JSON, JSON Lines, Parquet or Excel file", show_default=False),
]
Json = Annotated[bool, typer.Option("--json", help="Print the results as JSON")]
Quiet = Annotated[
    bool, typer.Option("--quiet", "-q", help="Print bare tab-separated values, for scripts")
]
