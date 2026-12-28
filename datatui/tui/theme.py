"""Textual themes built from the shared palettes."""

from __future__ import annotations

from textual.theme import Theme

from datatui.palette import DARK, PALETTES, Palette, blend

__all__ = ["DEFAULT_VARIABLES", "THEMES", "theme_name"]


def theme_name(palette: Palette) -> str:
    return f"datatui-{palette.name}"


def _variables(palette: Palette) -> dict[str, str]:
    cursor = blend(palette.surface, palette.primary, 0.3 if palette.name == "contrast" else 0.2)
    return {
        "line": palette.line,
        "muted": palette.muted,
        "cursor": cursor,
        "block-cursor-background": cursor,
        "block-cursor-foreground": palette.text,
        "block-cursor-text-style": "none",
        "block-cursor-blurred-background": palette.panel,
        "block-cursor-blurred-foreground": palette.text,
        "block-cursor-blurred-text-style": "none",
        "border": palette.primary,
        "border-blurred": palette.line,
        "footer-background": palette.panel,
        "footer-foreground": palette.text,
        "footer-key-background": palette.panel,
        "footer-key-foreground": palette.primary,
        "footer-description-background": palette.panel,
        "footer-description-foreground": palette.muted,
        "footer-item-background": palette.panel,
        "input-cursor-background": palette.primary,
        "input-cursor-foreground": palette.on_primary,
        "input-selection-background": cursor,
        "scrollbar": palette.line,
        "scrollbar-hover": palette.muted,
        "scrollbar-active": palette.primary,
        "scrollbar-background": palette.surface,
        "scrollbar-background-hover": palette.surface,
        "scrollbar-background-active": palette.surface,
        "scrollbar-corner-color": palette.surface,
    }


THEMES = [
    Theme(
        name=theme_name(palette),
        primary=palette.primary,
        secondary=palette.series[3],
        accent=palette.primary,
        foreground=palette.text,
        background=palette.background,
        surface=palette.surface,
        panel=palette.panel,
        success=palette.success,
        warning=palette.warning,
        error=palette.error,
        dark=palette.dark,
        variables=_variables(palette),
    )
    for palette in PALETTES.values()
]

#: The stylesheet is parsed before a theme is active, so every variable that is
#: not Textual's own needs a value from the start.
DEFAULT_VARIABLES = _variables(DARK)
