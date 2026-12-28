"""User settings.

Values come from, in increasing order of priority: the defaults below, the
configuration file, environment variables, and command-line options.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from datatui.palette import PALETTES

__all__ = [
    "PLOT_FORMATS",
    "TEMPLATE",
    "ConfigError",
    "Settings",
    "config_path",
    "load_settings",
]

PLOT_FORMATS = ("png", "svg", "pdf")


class ConfigError(Exception):
    """A setting is invalid; the message names it and is safe to show."""


@dataclass(frozen=True)
class Settings:
    theme: str = "dark"
    bins: int = 30
    plot_dir: Path = Path("plots")
    plot_format: str = "png"
    dpi: int = 200

    def __post_init__(self) -> None:
        _require(self.theme in PALETTES, "theme", self.theme, " or ".join(PALETTES))
        _require(2 <= self.bins <= 200, "bins", self.bins, "a number from 2 to 200")
        _require(
            self.plot_format in PLOT_FORMATS,
            "plot_format",
            self.plot_format,
            " or ".join(PLOT_FORMATS),
        )
        _require(30 <= self.dpi <= 1200, "dpi", self.dpi, "a number from 30 to 1200")


def _require(valid: bool, name: str, value: object, expected: str) -> None:
    if not valid:
        raise ConfigError(f"Invalid {name} {value!r}: expected {expected}")


TEMPLATE = """\
# DataTUI settings. Delete a line to go back to its default.

theme = "dark"          # dark, light or contrast
bins = 30               # histogram bins, 2 to 200

# Where and how plots are exported
plot_dir = "plots"
plot_format = "png"     # png, svg or pdf
dpi = 200               # 30 to 1200, for png only
"""


def config_path(env: Mapping[str, str] = os.environ) -> Path:
    if override := env.get("DATATUI_CONFIG"):
        return Path(override).expanduser()
    if os.name == "nt" and env.get("APPDATA"):
        return Path(env["APPDATA"]) / "datatui" / "config.toml"
    base = env.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "datatui" / "config.toml"


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    path = config_path(env)
    values: dict[str, Any] = {}
    if path.is_file():
        try:
            values = tomllib.loads(path.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as error:
            raise ConfigError(f"Cannot read {path}: {error}") from error
    for field in fields(Settings):
        if (value := env.get(f"DATATUI_{field.name.upper()}")) is not None:
            values[field.name] = value

    known = {field.name: type(getattr(Settings(), field.name)) for field in fields(Settings)}
    if unknown := sorted(set(values) - set(known)):
        raise ConfigError(f"Unknown setting in {path}: {', '.join(unknown)}")
    return replace(Settings(), **{key: _coerce(key, v, known[key]) for key, v in values.items()})


def _coerce(name: str, value: Any, kind: type) -> Any:
    if issubclass(kind, Path):
        return Path(str(value)).expanduser()
    if kind is int:
        if isinstance(value, bool):
            raise ConfigError(f"Invalid {name} {value!r}: expected a whole number")
        try:
            return int(value)
        except (TypeError, ValueError) as error:
            raise ConfigError(f"Invalid {name} {value!r}: expected a whole number") from error
    return str(value)
