"""What every command shares: loading a file, printing, and failing politely."""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console, RenderableType
from rich.text import Text

from datatui import formatting as fmt
from datatui.config import ConfigError, Settings, load_settings
from datatui.core.analyzer import DataAnalyzer
from datatui.core.kinds import DataType, columns_of_kind
from datatui.core.loader import DataLoader, LoaderError
from datatui.core.serialize import to_jsonable
from datatui.palette import TERMINAL
from datatui.render import Renderer

__all__ = ["BRAND", "Session", "fail", "settings_or_exit"]

BRAND = "▂▅█"

_errors = Console(stderr=True, highlight=False)


def fail(message: str, hint: str = "", code: int = 1) -> NoReturn:
    text = Text.assemble(("error ", f"bold {TERMINAL.error}"), message)
    if hint:
        text.append(f"\n      {hint}", TERMINAL.muted)
    _errors.print(text, soft_wrap=True)
    raise typer.Exit(code)


def settings_or_exit() -> Settings:
    try:
        return load_settings()
    except ConfigError as error:
        fail(str(error), "Run 'datatui config' to see where settings are read from")


class Session:
    """A loaded file and the output mode chosen for it.

    Results go to stdout. Progress, warnings and errors go to stderr, so that
    ``--json`` and ``--quiet`` output can be piped safely.
    """

    palette = TERMINAL

    def __init__(self, file: Path, json_output: bool = False, quiet: bool = False):
        self.settings = settings_or_exit()
        self.json_output, self.quiet = json_output, quiet
        self.console = Console(highlight=False)
        loader = DataLoader()
        with self.status(f"Loading {file.name}"):
            try:
                self.df = loader.load(file)
            except LoaderError as error:
                fail(str(error))
        assert loader.info is not None
        self.info = loader.info
        for warning in self.info.warnings:
            _errors.print(Text.assemble(("note  ", f"bold {TERMINAL.warning}"), warning))

    @cached_property
    def analyzer(self) -> DataAnalyzer:
        return DataAnalyzer(self.df, self.info.file_path.stem)

    @cached_property
    def render(self) -> Renderer:
        return Renderer(self.palette)

    @property
    def decorated(self) -> bool:
        return not (self.json_output or self.quiet)

    @contextmanager
    def status(self, message: str) -> Iterator[None]:
        """Show a spinner while working, but only to someone who is watching."""
        if self.decorated and _errors.is_terminal:
            with _errors.status(Text(message, TERMINAL.muted), spinner_style=TERMINAL.primary):
                yield
        else:
            yield

    # -- output --------------------------------------------------------------------

    def header(self) -> None:
        facts = " · ".join(
            (
                fmt.plural(self.info.rows, "row"),
                fmt.plural(self.info.columns, "column"),
                fmt.megabytes(self.info.file_size_mb),
            )
        )
        line = Text.assemble(
            (BRAND, TERMINAL.primary), " ", (self.info.file_path.name, "bold"), "  ",
            (facts, TERMINAL.muted),
        )  # fmt: skip
        self.console.print(line)

    def print(self, *renderables: RenderableType) -> None:
        for renderable in renderables:
            self.console.print(renderable)

    def section(self, title: str, note: str = "") -> None:
        self.console.print()
        self.console.print(Text.assemble((title, "bold"), "  ", (note, TERMINAL.muted)))

    def done(self, message: str, detail: object = "") -> None:
        text = Text.assemble(("done  ", f"bold {TERMINAL.success}"), message, " ")
        self.console.print(text.append(str(detail), "bold"), soft_wrap=True)

    def json(self, data: Any) -> None:
        typer.echo(json.dumps(to_jsonable(data), indent=2, ensure_ascii=False, allow_nan=False))

    def tsv(self, rows: Iterable[Sequence[object]]) -> None:
        """Plain tab-separated lines, for scripts."""
        for row in rows:
            cells = ("" if cell is None else " ".join(str(cell).split()) for cell in row)
            typer.echo("\t".join(cells))

    # -- columns -------------------------------------------------------------------

    def column(self, name: str, *kinds: DataType) -> str:
        """Check a column given on the command line, or stop and explain."""
        columns = self.df.columns
        if name not in columns:
            folded = {column.casefold(): column for column in reversed(columns)}
            if name.casefold() in folded:
                return self.column(folded[name.casefold()], *kinds)
            close = difflib.get_close_matches(name.casefold(), folded, n=3)
            hint = (
                f"Did you mean {' or '.join(folded[match] for match in close)}?"
                if close
                else f"Columns: {', '.join(columns[:12])}{' …' if len(columns) > 12 else ''}"
            )
            fail(f"There is no column named '{name}'", hint, code=2)
        kind = self.analyzer.kinds[name]
        if kinds and kind not in kinds:
            wanted = " or ".join(kind.value for kind in kinds)
            suitable = columns_of_kind(self.analyzer.kinds, *kinds)
            fail(
                f"'{name}' is {kind.value}, but this needs a {wanted} column",
                f"Try {', '.join(suitable[:8])}" if suitable else "",
                code=2,
            )
        return name

    def columns(self, names: str, *kinds: DataType) -> list[str]:
        """Split a comma-separated option; a name that contains commas also works."""
        if names in self.df.columns:
            return [self.column(names, *kinds)]
        parts = [name.strip() for name in names.split(",") if name.strip()]
        if not parts:
            fail("No column names were given", code=2)
        return [self.column(name, *kinds) for name in dict.fromkeys(parts)]

    def restrict(self, names: str) -> None:
        self.df = self.df.select(self.columns(names))
        self.__dict__.pop("analyzer", None)
