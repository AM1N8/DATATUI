"""The colours of DataTUI, defined once.

The Textual themes, Rich tables, Matplotlib figures and HTML report all read
from here. The azure comes from the project logo.

``series`` is ordered so that neighbours stay distinct under protanopia and
deuteranopia, on the matching surface. Keep that order when using several.
"""

from __future__ import annotations

from dataclasses import dataclass

from datatui.core.kinds import DataType

__all__ = ["DARK", "KIND_GLYPHS", "PALETTES", "TERMINAL", "Palette", "blend", "get_palette"]


@dataclass(frozen=True)
class Palette:
    name: str
    dark: bool
    background: str
    surface: str
    panel: str
    line: str
    text: str
    muted: str
    primary: str
    on_primary: str
    success: str
    warning: str
    error: str
    series: tuple[str, str, str, str, str]
    #: Middle of the diverging scale: visibly a filled cell, but no hue.
    neutral: str
    #: Text on a filled cell.
    ink: str

    @property
    def mark(self) -> str:
        """Colour of the marks in a chart with a single series."""
        return self.series[0]

    def kind(self, kind: DataType) -> str:
        blue, orange, green, violet, pink = self.series
        return {
            DataType.NUMERIC: blue,
            DataType.DATETIME: orange,
            DataType.TEXT: green,
            DataType.CATEGORICAL: violet,
            DataType.BOOLEAN: pink,
        }.get(kind, self.muted)

    def diverging(self, value: float) -> str:
        """Colour for -1 to 1: orange below zero, blue above."""
        value = max(-1.0, min(1.0, value))
        return blend(self.neutral, self.series[0 if value >= 0 else 1], abs(value))

    def sequential(self, share: float) -> str:
        """Colour for 0 to 1, from an empty cell to a full mark."""
        return blend(self.neutral, self.mark, max(0.0, min(1.0, share)))

    def severity(self, share: float, warning: float, error: float) -> str:
        """Colour a figure where higher is worse."""
        if share >= error:
            return self.error
        return self.warning if share >= warning else self.success

    def rating(self, score: float) -> str:
        """Colour a score where higher is better."""
        if score >= 75:
            return self.success
        return self.warning if score >= 60 else self.error


def blend(start: str, end: str, amount: float) -> str:
    """Mix two hex colours; an amount of 0 gives ``start`` and 1 gives ``end``."""
    pairs = ((int(start[i : i + 2], 16), int(end[i : i + 2], 16)) for i in (1, 3, 5))
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}" for a, b in pairs)


DARK = Palette(
    name="dark",
    dark=True,
    background="#0b1420",
    surface="#101c2b",
    panel="#17273a",
    line="#2b415a",
    text="#d9e5f2",
    muted="#8ba0b8",
    primary="#4fc1ff",
    on_primary="#0b1420",
    success="#58d6a0",
    warning="#f2c14e",
    error="#ff7185",
    series=("#2f9fe0", "#d9743f", "#2fa37f", "#8f6fe8", "#d65c95"),
    neutral="#233348",
    ink="#ffffff",
)

LIGHT = Palette(
    name="light",
    dark=False,
    background="#f4f7fa",
    surface="#ffffff",
    panel="#e6edf4",
    line="#c2cfdc",
    text="#14243a",
    muted="#4f6379",
    primary="#0b6fb3",
    on_primary="#ffffff",
    success="#1a7f55",
    warning="#8f5f00",
    error="#c22f45",
    series=("#0b78be", "#c4581f", "#0f8a6c", "#6a4bd0", "#bc3f7c"),
    neutral="#dde5ee",
    ink="#14243a",
)

# For projectors, bright rooms and low vision: pure ground, brighter inks.
CONTRAST = Palette(
    name="contrast",
    dark=True,
    background="#000000",
    surface="#000000",
    panel="#1b1b1b",
    line="#8a8a8a",
    text="#ffffff",
    muted="#d0d0d0",
    primary="#7fd4ff",
    on_primary="#000000",
    success="#7dffc4",
    warning="#ffe066",
    error="#ff9aa8",
    series=("#2f9fe0", "#d9743f", "#2fa37f", "#8f6fe8", "#d65c95"),
    neutral="#2e2e2e",
    ink="#ffffff",
)

# For command output, which lands on whatever background the terminal has: body
# text keeps the terminal's own colour, and accents are mid-tones that read on
# both black and white.
TERMINAL = Palette(
    name="terminal",
    dark=True,
    background="default",
    surface="default",
    panel="default",
    line="#76879b",
    text="default",
    muted="#76879b",
    primary="#2a8fd0",
    on_primary="#ffffff",
    success="#2e9e6b",
    warning="#b8860b",
    error="#e0455e",
    series=("#2a8fd0", "#cf6a36", "#2a9675", "#8263dd", "#cf5189"),
    neutral="#3a4c62",
    ink="#ffffff",
)

PALETTES = {palette.name: palette for palette in (DARK, LIGHT, CONTRAST)}

# One character per kind, so a type never depends on colour alone. These are in
# nearly every monospace font and are all one cell wide.
KIND_GLYPHS = {
    DataType.NUMERIC: "#",
    DataType.CATEGORICAL: "≡",
    DataType.DATETIME: "◊",
    DataType.TEXT: "¶",
    DataType.BOOLEAN: "±",
    DataType.UNKNOWN: "?",
}


def get_palette(name: str) -> Palette:
    return PALETTES.get(name, DARK)
