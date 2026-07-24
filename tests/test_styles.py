from __future__ import annotations

import pytest

from gcode_animation.cli import build_parser, resolve_style
from gcode_animation.styles import (
    BLENDER_STYLE_PRESETS,
    MATPLOTLIB_STYLE_PRESETS,
    STYLE_NAMES,
)


def _parse(*args: str):
    return resolve_style(build_parser().parse_args(list(args)))


@pytest.mark.parametrize("style", STYLE_NAMES)
def test_every_matplotlib_style_resolves_all_visual_defaults(style: str):
    args = _parse("example.gcode", "--style", style)
    for key, expected in MATPLOTLIB_STYLE_PRESETS[style].items():
        assert getattr(args, key) == expected


def test_explicit_visual_options_override_style_defaults():
    args = _parse(
        "example.gcode",
        "--style",
        "cinematic",
        "--linewidth",
        "0.5",
        "--no-bloom",
        "--cmap",
        "mint",
        "--zoom",
        "1.9",
    )
    assert args.linewidth == pytest.approx(0.5)
    assert args.bloom is False
    assert args.cmap == "mint"
    assert args.zoom == pytest.approx(1.9)
    # Unspecified cinematic values still come from the preset.
    assert args.bloom_radius == MATPLOTLIB_STYLE_PRESETS["cinematic"]["bloom_radius"]


def test_blender_presets_cover_the_same_style_names():
    assert tuple(MATPLOTLIB_STYLE_PRESETS) == STYLE_NAMES
    assert tuple(BLENDER_STYLE_PRESETS) == STYLE_NAMES
