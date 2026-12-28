"""A braille drawing surface: every character cell holds 2 by 4 dots."""

from __future__ import annotations

import numpy as np
from rich.style import Style
from rich.text import Text

__all__ = ["Canvas"]

_BLANK = 0x2800
# Bit for each dot of a braille character, indexed by [row][column].
_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


class Canvas:
    """Dots are addressed from the bottom left, as on a chart."""

    def __init__(self, columns: int, rows: int):
        self.columns, self.rows = max(1, columns), max(1, rows)
        self.width, self.height = self.columns * 2, self.rows * 4
        self._bits = np.zeros((self.rows, self.columns), dtype=np.int32)
        self._colors = np.full((self.rows, self.columns), "", dtype=object)

    def dot(self, x: int, y: int, color: str) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            y = self.height - 1 - y
            self._bits[y // 4, x // 2] |= _DOTS[y % 4][x % 2]
            self._colors[y // 4, x // 2] = color

    def line(self, x0: int, y0: int, x1: int, y1: int, color: str) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for step in range(steps + 1):
            self.dot(
                round(x0 + (x1 - x0) * step / steps), round(y0 + (y1 - y0) * step / steps), color
            )

    def column(self, x: int, bottom: int, top: int, color: str) -> None:
        for y in range(bottom, top + 1):
            self.dot(x, y, color)

    def render(self) -> list[Text]:
        lines = []
        for bits, colors in zip(self._bits, self._colors, strict=True):
            line = Text(no_wrap=True)
            for value, color in zip(bits, colors, strict=True):
                line.append(
                    chr(_BLANK + int(value)) if value else " ", Style(color=color) if color else ""
                )
            lines.append(line)
        return lines
