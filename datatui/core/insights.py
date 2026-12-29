"""Turn analysis results into a short, ranked list of things worth knowing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from datatui.formatting import label, percent, plural

from .correlations import METHOD_LABELS, strength_text
from .loader import is_duplicate_name, is_unnamed
from .missing import GapCause
from .schema import SemanticType

__all__ = ["Finding", "Severity", "find_insights"]


class Severity(IntEnum):
    """Ordered so that sorting puts what matters most first."""

    CRITICAL = 0
    WARNING = 1
    NOTICE = 2


@dataclass
class Finding:
    severity: Severity
    title: str
    detail: str
    #: The view that shows the evidence, named as in the TUI.
    view: str
    columns: list[str] = field(default_factory=list)


MAX_PER_RULE = 3
#: A scale such as 1 to 5 has a rarely used end, not outliers.
SCALE_VALUES = 10


def find_insights(
    schema: dict[str, Any],
    missing: dict[str, Any],
    outliers: dict[str, Any],
    correlations: dict[str, Any],
    distributions: dict[str, Any],
    duplicate_rows: int | None,
    gap_cause: Callable[[str], GapCause | None],
) -> list[Finding]:
    rows = schema["total_rows"]
    if rows == 0:
        return [
            Finding(Severity.CRITICAL, "No rows to analyse", "The file only has a header", "schema")
        ]
    findings = [
        *_structure(schema, duplicate_rows, rows),
        *_missing(missing, gap_cause),
        *_outliers(outliers, schema),
        *_correlations(correlations, schema),
        *_distributions(distributions, schema),
    ]
    return sorted(findings, key=lambda finding: finding.severity)


def _names(columns: list[str]) -> str:
    shown = ", ".join(label(name) if not name.strip() else name for name in columns[:3])
    return f"{shown} and {len(columns) - 3} more" if len(columns) > 3 else shown


def _structure(schema: dict[str, Any], duplicate_rows: int | None, rows: int) -> list[Finding]:
    findings = []
    if duplicate_rows:
        share = duplicate_rows / rows * 100
        findings.append(
            Finding(
                Severity.WARNING,
                f"{plural(duplicate_rows, 'duplicate row')}",
                f"{percent(share)} of rows repeat an earlier one exactly",
                "overview",
            )
        )
    names = list(schema["columns"])
    if unnamed := [name for name in names if is_unnamed(name)]:
        findings.append(
            Finding(
                Severity.WARNING,
                f"{plural(len(unnamed), 'column')} without a name",
                "Often an index saved by another tool",
                "schema",
                unnamed,
            )
        )
    if repeated := [name for name in names if is_duplicate_name(name)]:
        findings.append(
            Finding(
                Severity.WARNING,
                "Repeated column names",
                f"Renamed on load: {_names(repeated)}",
                "schema",
                repeated,
            )
        )
    if constant := [
        name for name in schema["constant_columns"] if schema["columns"][name].unique_count == 1
    ]:
        findings.append(
            Finding(
                Severity.NOTICE,
                f"{plural(len(constant), 'column')} with a single value",
                f"{_names(constant)}: nothing to compare or model",
                "schema",
                constant,
            )
        )
    return findings


def _missing(missing: dict[str, Any], gap_cause: Callable[[str], GapCause | None]) -> list[Finding]:
    findings = []
    ranked = sorted(
        (info for info in missing["columns"].values() if info.missing_percentage >= 20),
        key=lambda info: -info.missing_percentage,
    )
    for info in ranked[:MAX_PER_RULE]:
        severe = info.missing_percentage >= 50
        detail = "Too sparse to impute safely" if severe else "Imputing or filtering will matter"
        cause = gap_cause(info.column_name)
        if cause and cause.through == "values" and cause.strength > 0.95:
            severe = False
            detail = f"It depends on {_names([cause.column])}, so this may be by design"
        findings.append(
            Finding(
                Severity.CRITICAL if severe else Severity.WARNING,
                f"{_names([info.column_name])} is {percent(info.missing_percentage)} empty",
                detail,
                "missing",
                [info.column_name],
            )
        )
    for group in _linked_groups(missing["related"])[:MAX_PER_RULE]:
        findings.append(
            Finding(
                Severity.NOTICE,
                f"{_names(group[:-1])} and {group[-1]} go missing together"
                if len(group) <= 3
                else f"{len(group)} columns go missing together",
                "The gaps share a cause, so they are not random"
                if len(group) <= 3
                else _names(group),
                "missing",
                group,
            )
        )
    return findings


def _linked_groups(related: list[tuple[str, str, float]]) -> list[list[str]]:
    """Merge pairs with near-identical gaps into groups of columns."""
    groups: list[list[str]] = []
    for first, second, strength in related:
        if strength <= 0.9:
            continue
        touching = [group for group in groups if first in group or second in group]
        merged = list(dict.fromkeys([*(n for g in touching for n in g), first, second]))
        groups = [group for group in groups if group not in touching] + [merged]
    return groups


def _outliers(outliers: dict[str, Any], schema: dict[str, Any]) -> list[Finding]:
    ranked = [
        (name, share)
        for name, share in outliers["summary"]["high_outlier_columns"]
        if schema["columns"][name].unique_count > SCALE_VALUES
    ]
    return [
        Finding(
            Severity.WARNING,
            f"{name} has {percent(share)} outliers",
            "Averages and correlations here are fragile",
            "outliers",
            [name],
        )
        for name, share in ranked[:MAX_PER_RULE]
    ]


def _correlations(correlations: dict[str, Any], schema: dict[str, Any]) -> list[Finding]:
    findings = []
    columns = schema["columns"]
    for pair in correlations["top_correlations"]:
        names = [pair.column1, pair.column2]
        if any(columns[name].semantic_type is SemanticType.ID for name in names):
            continue
        strength = abs(pair.correlation)
        if strength < 0.7 or len(findings) == MAX_PER_RULE:
            break
        findings.append(
            Finding(
                Severity.NOTICE,
                f"{names[0]} tracks {names[1]}",
                f"{strength_text(pair)} ({METHOD_LABELS[pair.method]})"
                + ("; one may be redundant" if strength >= 0.9 else ""),
                "correlations",
                names,
            )
        )
    return findings


def _distributions(distributions: dict[str, Any], schema: dict[str, Any]) -> list[Finding]:
    skewed = [
        name
        for name, info in distributions["distributions"].items()
        if info.skewness > 2
        and info.quartiles["min"] >= 0
        and schema["columns"][name].semantic_type is not SemanticType.ID
    ]
    if not skewed:
        return []
    return [
        Finding(
            Severity.NOTICE,
            f"{plural(len(skewed), 'column')} with a long right tail",
            f"{_names(skewed)}: a log scale may help",
            "distributions",
            skewed,
        )
    ]
