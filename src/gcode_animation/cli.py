from __future__ import annotations

import argparse
import os

from .parser import parse_gcode
from .renderer import GCodeAnimator, _CUSTOM_CMAPS
from .styles import MATPLOTLIB_STYLE_PRESETS, STYLE_NAMES, apply_style_defaults

_QUALITY_PRESETS = {
    #            width  height  fps  crf  supersample
    "draft": (1280, 720, 24, 23, 1),
    "good": (1920, 1080, 30, 20, 1),
    "high": (2560, 1440, 60, 18, 2),
    "ultra": (3840, 2160, 60, 16, 2),
    "max": (3840, 2160, 60, 14, 3),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Turn 3D-printer G-code into a 2D or 3D animation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", nargs="?", help="input 3D-printer .gcode file")
    parser.add_argument("-o", "--output", help="output .mp4/.mov/.mkv/.webm/.gif/.png")
    parser.add_argument("--mode", choices=["2d", "3d"], default="2d")
    parser.add_argument("--style", choices=STYLE_NAMES, default="balanced")
    parser.add_argument("--cmap", default=None)
    parser.add_argument("--color-by", choices=["z", "feed", "order"], default=None)
    parser.add_argument("--title")

    parser.add_argument(
        "--duration",
        type=float,
        default=16.0,
        help="drawing duration in seconds; hold is additional",
    )
    parser.add_argument(
        "--hold",
        type=float,
        default=1.5,
        help="additional completed-frame hold in seconds",
    )
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--crf", type=int, default=None, help="video quality: lower is better")

    parser.add_argument("--bg", default=None)
    parser.add_argument("--linewidth", type=float, default=None)
    parser.add_argument("--travel-color", default=None)
    parser.add_argument("--travel-alpha", type=float, default=None)
    parser.add_argument("--no-travel", action="store_true")
    parser.add_argument(
        "--travel-weight",
        type=float,
        default=0.28,
        help="relative pacing weight; lower makes travel play faster",
    )
    parser.add_argument(
        "--travel-fade",
        type=float,
        default=0.035,
        help="fraction of path duration over which travel remains visible",
    )
    parser.add_argument(
        "--history-floor",
        type=float,
        default=None,
        help="minimum opacity of older deposited filament",
    )
    parser.add_argument(
        "--hot-tail",
        type=float,
        default=None,
        help="fraction of recent printed path kept near full brightness",
    )
    parser.add_argument(
        "--layer-window",
        type=float,
        default=None,
        help="approximate number of recent layers kept strongly visible",
    )
    parser.add_argument(
        "--layer-floor",
        type=float,
        default=None,
        help="minimum visibility for older layers after layer fading",
    )
    parser.add_argument(
        "--top-highlight",
        type=float,
        default=None,
        help="extra emphasis applied to the most recent layers",
    )
    parser.add_argument(
        "--body-opacity",
        type=float,
        default=None,
        help="opacity of deposited filament in 3D mode",
    )
    parser.add_argument(
        "--rear-visibility",
        type=float,
        default=None,
        help="visibility retained for toolpaths on the far side of the model",
    )
    parser.add_argument(
        "--ambient-light",
        type=float,
        default=None,
        help="neutral external fill-light strength in 3D mode",
    )
    parser.add_argument(
        "--key-light",
        type=float,
        default=None,
        help="directional key-light strength in 3D mode",
    )
    parser.add_argument("--light-color", default=None, help="external light colour")

    parser.add_argument("--quality", choices=list(_QUALITY_PRESETS), default="good")
    parser.add_argument("--supersample", type=int, default=None)
    bloom_group = parser.add_mutually_exclusive_group()
    bloom_group.add_argument("--bloom", dest="bloom", action="store_true")
    bloom_group.add_argument("--no-bloom", dest="bloom", action="store_false")
    parser.add_argument("--bloom-strength", type=float, default=None)
    parser.add_argument("--bloom-threshold", type=float, default=None)
    parser.add_argument("--bloom-radius", type=float, default=None)
    parser.add_argument("--sharpen", type=float, default=None, help="post-process sharpening strength")
    parser.add_argument("--vignette", type=float, default=None,
                        help="corner-darkening strength for depth/focus (0 disables)")
    parser.add_argument("--ground", type=float, default=None,
                        help="3D base grid/plate strength so the model is grounded (0 disables)")
    parser.set_defaults(bloom=None)

    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--zoom", type=float, default=None)

    parser.add_argument("--still", type=float, default=None, help="render one frame at progress [0..1]")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--list-cmaps", action="store_true")
    parser.add_argument("--list-styles", action="store_true")
    return parser


def resolve_style(args: argparse.Namespace) -> argparse.Namespace:
    return apply_style_defaults(args, MATPLOTLIB_STYLE_PRESETS)


def resolve_quality(args: argparse.Namespace) -> argparse.Namespace:
    width, height, fps, crf, supersample = _QUALITY_PRESETS[args.quality]
    args.width = width if args.width is None else args.width
    args.height = height if args.height is None else args.height
    args.fps = fps if args.fps is None else args.fps
    args.crf = crf if args.crf is None else args.crf
    args.supersample = supersample if args.supersample is None else args.supersample
    args.supersample = max(1, int(args.supersample))
    return args


def _validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.input:
        parser.error("an input G-code file is required")
    if not os.path.isfile(args.input):
        parser.error(f"file not found: {args.input}")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error("fps, width, and height must be positive")
    if args.duration < 0 or args.hold < 0:
        parser.error("duration and hold must be non-negative")
    if not 0.0 <= args.history_floor <= 1.0:
        parser.error("--history-floor must be between 0 and 1")
    if not 0.0 <= args.layer_floor <= 1.0:
        parser.error("--layer-floor must be between 0 and 1")
    if args.layer_window <= 0:
        parser.error("--layer-window must be positive")
    if args.top_highlight < 0:
        parser.error("--top-highlight must be non-negative")
    for name in ("body_opacity", "rear_visibility", "ambient_light", "key_light"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.sharpen < 0:
        parser.error("--sharpen must be non-negative")
    if not 0.0 <= args.vignette <= 1.0:
        parser.error("--vignette must be between 0 and 1")
    if args.ground < 0:
        parser.error("--ground must be non-negative")
    if args.hot_tail <= 0 or args.travel_fade <= 0:
        parser.error("--hot-tail and --travel-fade must be positive")
    if args.still is not None and not 0.0 <= args.still <= 1.0:
        parser.error("--still must be between 0 and 1")

    output = args.output
    if args.preview:
        return
    if output is None:
        args.output = "gcode_still.png" if args.still is not None else "gcode_animation.mp4"
        output = args.output
    extension = os.path.splitext(output)[1].lower()
    if args.still is not None:
        if extension != ".png":
            parser.error("still output must use .png")
    elif extension not in {".mp4", ".mov", ".mkv", ".webm", ".gif"}:
        parser.error("animation output must use .mp4, .mov, .mkv, .webm, or .gif")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_styles:
        for name in STYLE_NAMES:
            print(name)
        return 0
    args = resolve_quality(resolve_style(args))
    if args.list_cmaps:
        print("Custom colormaps:", ", ".join(_CUSTOM_CMAPS))
        print("Any built-in matplotlib colormap is also accepted.")
        return 0
    _validate(args, parser)

    if not args.preview:
        import matplotlib

        matplotlib.use("Agg", force=True)

    with open(args.input, "r", errors="ignore") as handle:
        result = parse_gcode(handle.read())

    printing_count = int(result.is_printing.sum())
    travel_count = int(result.is_travel.sum())
    if printing_count == 0:
        parser.error(
            "no positive-extrusion print moves were found; this tool accepts 3D-printer G-code only"
        )
    print(
        f"[ok] parsed {len(result.seg)} segments "
        f"({printing_count} printing, {travel_count} travel), "
        f"internal_units=mm, source_units={result.source_units}, style={args.style}"
    )
    GCodeAnimator(result, args).render()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
