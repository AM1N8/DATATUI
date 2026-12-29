"""Human-readable values, shared by the CLI, the TUI and the reports."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from rich.cells import cell_len, set_cell_size

__all__ = [
    "MISSING",
    "axis",
    "dtype",
    "label",
    "megabytes",
    "name",
    "number",
    "p_value",
    "percent",
    "plural",
    "signed",
    "span",
    "truncate",
    "verbatim",
]

MISSING = "–"


def number(value: Any) -> str:
    """Format a number with separators and only as many decimals as it needs."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return MISSING
    value = float(value)
    magnitude = abs(value)
    if magnitude >= 1e12 or 0 < magnitude < 0.001:
        return f"{value:.2e}"
    if value == int(value) or magnitude >= 10_000:
        return f"{value:,.0f}"
    if magnitude >= 100:
        return f"{value:,.1f}"
    if magnitude >= 1:
        return f"{value:,.2f}"
    return f"{value:.3f}"


def span(low: float, high: float) -> str:
    """A range. An end that is only a rounding error away from zero is zero."""
    noise = abs(high - low) * 1e-12
    return " to ".join(number(0.0 if abs(end) < noise else end) for end in (low, high))


def verbatim(value: Any) -> str:
    """Show a value as it is stored, less noise such as seconds that are zero."""
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        small = 0 < abs(value) < 0.001
        return number(value) if small or abs(value) >= 1e12 else f"{round(value, 4):,}"
    if isinstance(value, datetime) and not (value.second or value.microsecond):
        return value.isoformat(" ", "minutes")
    return str(value)


def dtype(name: str) -> str:
    """Shorten a Polars type: ``Datetime(time_unit='us', ...)`` is ``Datetime``."""
    name = re.sub(
        r"Datetime\(time_unit='\w+', time_zone=(?:None|'([^']*)')\)",
        lambda match: f"Datetime ({match[1]})" if match[1] else "Datetime",
        name,
    )
    name = re.sub(r"(Duration|Categorical|Enum)\([^)]*\)", r"\1", name)
    return re.sub(r"\b(precision|scale|shape)=", "", name)


def signed(value: float | None) -> str:
    """Format a correlation: the sign always shows, except on zero."""
    if value is None or not math.isfinite(value):
        return MISSING
    return "0.00" if abs(value) < 0.005 else f"{value:+.2f}"


def axis(value: float) -> str:
    """Format a number for a chart axis, where every character counts."""
    magnitude = abs(value)
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e4, "k")):
        if magnitude >= limit:
            return f"{value / (1e3 if suffix == 'k' else limit):.3g}{suffix}"
    if magnitude and magnitude < 0.001:
        return f"{value:.0e}"
    return f"{value:.4g}"


def percent(value: float) -> str:
    """Format a percentage without rounding a small share down to zero."""
    if 0 < value < 0.1:
        return "<0.1%"
    if 99.9 < value < 100:
        return ">99.9%"
    return f"{value:.0f}%" if value in (0, 100) else f"{value:.1f}%"


def p_value(value: float | None) -> str:
    if value is None:
        return MISSING
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def megabytes(value: float) -> str:
    size = value * 1024 * 1024
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def plural(count: int, noun: str) -> str:
    """Return ``1 row`` or ``2,000 rows``."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def label(key: str) -> str:
    """Turn one of our own ``snake_case`` keys into words."""
    return key.replace("_", " ")


def name(text: str) -> str:
    """A column name or category as it is in the file, with blanks made visible."""
    return text if text.strip() else "(unnamed)"


def truncate(text: Any, width: int) -> str:
    """Fit text on one line of ``width`` cells, counting wide characters as two."""
    line = " ".join(str(text).split())
    if cell_len(line) <= width:
        return line
    return set_cell_size(line, max(0, width - 1)).rstrip() + "…" if width > 0 else ""
