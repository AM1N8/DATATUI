"""The wordmark, shown only when ``datatui`` runs without a command."""

from __future__ import annotations

from rich.text import Text

from datatui.palette import TERMINAL, blend

__all__ = ["LOGO", "banner"]

LOGO = """\
██████╗  █████╗ ████████╗ █████╗ ████████╗██╗   ██╗██╗
██╔══██╗██╔══██╗╚══██╔══╝██╔══██╗╚══██╔══╝██║   ██║██║
██║  ██║███████║   ██║   ███████║   ██║   ██║   ██║██║
██║  ██║██╔══██║   ██║   ██╔══██║   ██║   ██║   ██║██║
██████╔╝██║  ██║   ██║   ██║  ██║   ██║   ╚██████╔╝██║
╚═════╝ ╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝   ╚═╝    ╚═════╝ ╚═╝"""


def banner() -> Text:
    """Solid blocks in the brand colour, with their outline receding."""
    text = Text("\n", no_wrap=True)
    shade = blend(TERMINAL.primary, TERMINAL.muted, 0.7)
    for character in LOGO:
        text.append(character, TERMINAL.primary if character == "█" else shade)
    return text
