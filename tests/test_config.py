from pathlib import Path

import pytest

from datatui.config import TEMPLATE, ConfigError, Settings, config_path, load_settings
from datatui.core.kinds import DataType
from datatui.palette import DARK, KIND_GLYPHS, PALETTES, TERMINAL, blend


@pytest.fixture
def env(tmp_path):
    return {"DATATUI_CONFIG": str(tmp_path / "config.toml")}


def write(env, text):
    Path(env["DATATUI_CONFIG"]).write_text(text)


def test_defaults_without_a_file(env):
    assert load_settings(env) == Settings()


def test_template_is_valid_and_matches_the_defaults(env):
    write(env, TEMPLATE)
    assert load_settings(env) == Settings()


def test_environment_overrides_the_file(env):
    write(env, 'theme = "light"\nbins = 12\n')
    settings = load_settings({**env, "DATATUI_THEME": "contrast"})
    assert (settings.theme, settings.bins) == ("contrast", 12)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('theme = "neon"', "Invalid theme 'neon': expected dark or light or contrast"),
        ("bins = 1", "Invalid bins 1"),
        ('bins = "many"', "Invalid bins 'many': expected a whole number"),
        ("bins = true", "expected a whole number"),
        ('plot_format = "gif"', "Invalid plot_format 'gif'"),
        ("colour = 1", "Unknown setting"),
        ("theme = ", "Cannot read"),
    ],
)
def test_mistakes_are_explained(env, text, message):
    write(env, text)
    with pytest.raises(ConfigError, match=message):
        load_settings(env)


def test_config_path_follows_xdg(tmp_path):
    assert config_path({"XDG_CONFIG_HOME": str(tmp_path)}) == tmp_path / "datatui/config.toml"


def test_blend_endpoints_and_diverging_directions():
    assert blend("#000000", "#ffffff", 0.5) == "#808080"
    assert DARK.diverging(0) == DARK.neutral
    assert DARK.diverging(1) == DARK.series[0]
    assert DARK.diverging(-3) == DARK.series[1]


def luminance(color):
    channels = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("palette", PALETTES.values(), ids=PALETTES)
def test_text_and_marks_are_legible(palette):
    for ground in (palette.background, palette.surface, palette.panel):
        for ink in (palette.text, palette.muted):
            assert contrast(ink, ground) >= 4.5
    for ink in (palette.primary, palette.success, palette.warning, palette.error):
        assert contrast(ink, palette.surface) >= 4.5
    assert contrast(palette.on_primary, palette.primary) >= 4.5
    for mark in palette.series:
        assert contrast(mark, palette.surface) >= 3


def test_command_output_is_legible_on_any_background():
    accents = (*TERMINAL.series, TERMINAL.muted, TERMINAL.success, TERMINAL.warning)
    for color in (*accents, TERMINAL.primary, TERMINAL.error):
        assert min(contrast(color, "#ffffff"), contrast(color, "#101010")) >= 3


def test_every_kind_has_its_own_glyph():
    assert set(KIND_GLYPHS) == set(DataType)
    assert len(set(KIND_GLYPHS.values())) == len(DataType)
