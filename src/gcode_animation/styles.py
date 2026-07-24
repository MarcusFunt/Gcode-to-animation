from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

STYLE_NAMES = ("technical", "balanced", "cinematic")

# Renderer defaults are applied only when the corresponding command-line option
# was not supplied explicitly. This keeps presets convenient without making them
# restrictive.
MATPLOTLIB_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "technical": {
        "cmap": "blueprint",
        "color_by": "z",
        "bg": "#070a12",
        "linewidth": 0.76,
        "travel_color": "#ff8a65",
        "travel_alpha": 0.045,
        "history_floor": 0.22,
        "hot_tail": 0.018,
        "layer_window": 18.0,
        "layer_floor": 0.45,
        "top_highlight": 0.48,
        "body_opacity": 0.76,
        "rear_visibility": 0.22,
        "ambient_light": 0.20,
        "key_light": 0.34,
        "light_color": "#c9efff",
        "bloom": False,
        "bloom_strength": 0.0,
        "bloom_threshold": 0.90,
        "bloom_radius": 1.0,
        "sharpen": 1.55,
        "vignette": 0.12,
        "ground": 0.40,
        "elev": 23.0,
        "azim": -52.0,
        "zoom": 2.05,
    },
    "balanced": {
        "cmap": "cyber",
        "color_by": "z",
        "bg": "#070a14",
        "linewidth": 0.92,
        "travel_color": "#ff5c78",
        "travel_alpha": 0.075,
        "history_floor": 0.10,
        "hot_tail": 0.024,
        "layer_window": 12.0,
        "layer_floor": 0.18,
        "top_highlight": 0.58,
        "body_opacity": 0.66,
        "rear_visibility": 0.16,
        "ambient_light": 0.14,
        "key_light": 0.30,
        "light_color": "#dcecff",
        "bloom": True,
        "bloom_strength": 0.11,
        "bloom_threshold": 0.87,
        "bloom_radius": 1.45,
        "sharpen": 1.15,
        "vignette": 0.22,
        "ground": 0.55,
        "elev": 25.0,
        "azim": -55.0,
        "zoom": 1.95,
    },
    "cinematic": {
        "cmap": "cyber",
        "color_by": "z",
        "bg": "#03050b",
        "linewidth": 1.38,
        "travel_color": "#ff496f",
        "travel_alpha": 0.11,
        "history_floor": 0.14,
        "hot_tail": 0.050,
        "layer_window": 18.0,
        "layer_floor": 0.25,
        "top_highlight": 0.78,
        "body_opacity": 0.48,
        "rear_visibility": 0.12,
        "ambient_light": 0.08,
        "key_light": 0.22,
        "light_color": "#ffd9f7",
        "bloom": True,
        "bloom_strength": 0.34,
        "bloom_threshold": 0.74,
        "bloom_radius": 3.2,
        "sharpen": 0.60,
        "vignette": 0.32,
        "ground": 0.62,
        "elev": 27.0,
        "azim": -48.0,
        "zoom": 1.85,
    },
}

BLENDER_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "technical": {
        "cmap": "blueprint",
        "color_by": "z",
        "samples": 128,
        "tube": 0.18,
        "emission": 1.6,
        "cool": 0.0,
        "rotate": 0.0,
        "elev": 23.0,
        "azim": -52.0,
        "zoom": 1.24,
        "bloom": False,
    },
    "balanced": {
        "cmap": "cyber",
        "color_by": "z",
        "samples": 192,
        "tube": 0.26,
        "emission": 3.4,
        "cool": 0.025,
        "rotate": 45.0,
        "elev": 27.0,
        "azim": -55.0,
        "zoom": 1.16,
        "bloom": True,
    },
    "cinematic": {
        "cmap": "cyber",
        "color_by": "z",
        "samples": 256,
        "tube": 0.34,
        "emission": 7.0,
        "cool": 0.08,
        "rotate": 120.0,
        "elev": 29.0,
        "azim": -48.0,
        "zoom": 1.10,
        "bloom": True,
    },
}


def apply_style_defaults(
    args: Namespace,
    presets: Mapping[str, Mapping[str, Any]],
) -> Namespace:
    """Apply a named style without replacing explicit CLI values."""
    style = getattr(args, "style", "balanced")
    try:
        values = presets[style]
    except KeyError as error:
        raise ValueError(f"unknown style preset: {style}") from error

    for name, value in values.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    return args
