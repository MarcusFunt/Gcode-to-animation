#!/usr/bin/env python3
"""High-quality Blender renderer for gcode-animation.

Run inside Blender:
    blender --background --python gcode_blender.py -- INPUT.gcode [options]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

try:
    import bpy
except ImportError:
    sys.stderr.write(
        "\nERROR: run this script inside Blender, for example:\n"
        "  blender --background --python gcode_blender.py -- file.gcode\n\n"
    )
    raise

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gcode_animation.parser import parse_gcode  # noqa: E402
from gcode_animation.styles import (  # noqa: E402
    BLENDER_STYLE_PRESETS,
    STYLE_NAMES,
    apply_style_defaults,
)

_CMAPS = {
    "cyber": ["#00e0ff", "#3d7bff", "#8a4dff", "#ff45c8"],
    "aurora": ["#00ffa3", "#00d4ff", "#4d7bff", "#b14dff"],
    "ice": ["#0a2a6b", "#1e6bff", "#00d4ff", "#eafcff"],
    "blueprint": ["#10294a", "#246a9b", "#52b9d8", "#b8efff"],
    "sunset": ["#2b0a5e", "#8a1f6b", "#e85d3b", "#ffd36b"],
    "ember": ["#340018", "#a1123c", "#ff5a1f", "#ffd267"],
    "mint": ["#053b2f", "#0f8a6a", "#3fd6a0", "#e7fff4"],
}


@dataclass
class Stroke:
    points: np.ndarray
    start_fraction: float
    end_fraction: float
    color_value: float


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="gcode_blender.py")
    parser.add_argument("input")
    parser.add_argument("-o", "--output", default="gcode_blender.mp4")
    parser.add_argument("--style", choices=STYLE_NAMES, default="balanced")
    parser.add_argument("--cmap", default=None)
    parser.add_argument("--color-by", choices=["z", "feed", "order"], default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--duration", type=float, default=16.0,
                        help="drawing duration; hold is additional")
    parser.add_argument("--hold", type=float, default=2.0)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--still", type=float, default=None)
    parser.add_argument("--tube", type=float, default=None, help="tube radius in mm")
    parser.add_argument("--emission", type=float, default=None)
    parser.add_argument("--cool", type=float, default=None,
                        help="fraction of the path retained as a hot-white trail")
    parser.add_argument("--rotate", type=float, default=None)
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--zoom", type=float, default=None)
    parser.add_argument("--travel", dest="no_travel", action="store_false")
    parser.add_argument("--no-floor", dest="floor", action="store_false")
    bloom_group = parser.add_mutually_exclusive_group()
    bloom_group.add_argument("--bloom", dest="bloom", action="store_true")
    bloom_group.add_argument("--no-bloom", dest="bloom", action="store_false")
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    parser.add_argument("--device", default="AUTO",
                        choices=["AUTO", "OPTIX", "CUDA", "HIP", "METAL", "CPU"])
    parser.add_argument("--max-points", type=int, default=400000,
                        help="0 disables simplification")
    parser.set_defaults(no_travel=True, floor=True, bloom=None)
    opts = apply_style_defaults(parser.parse_args(argv), BLENDER_STYLE_PRESETS)
    if opts.fps <= 0 or opts.width <= 0 or opts.height <= 0:
        parser.error("fps, width, and height must be positive")
    if opts.duration < 0 or opts.hold < 0:
        parser.error("duration and hold must be non-negative")
    if not 0.0 <= opts.cool <= 1.0:
        parser.error("--cool must be between 0 and 1")
    if opts.still is not None and not 0.0 <= opts.still <= 1.0:
        parser.error("--still must be between 0 and 1")
    if opts.still is None and os.path.splitext(opts.output)[1].lower() != ".mp4":
        parser.error("Blender animation output currently supports .mp4")
    return opts


def _srgb_to_linear(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _hex_linear(value: str) -> tuple[float, float, float, float]:
    value = value.lstrip("#")
    rgb = [int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return (*(_srgb_to_linear(channel) for channel in rgb), 1.0)


def _stops(name: str) -> list[tuple[float, float, float, float]]:
    colors = _CMAPS.get(name, _CMAPS["cyber"])
    return [_hex_linear(color) for color in colors]


def _sample_stops(stops, value: float):
    value = min(max(value, 0.0), 1.0)
    scaled = value * (len(stops) - 1)
    index = min(int(math.floor(scaled)), len(stops) - 2)
    fraction = scaled - index
    return tuple(stops[index][channel] * (1 - fraction) + stops[index + 1][channel] * fraction
                 for channel in range(4))


def _segment_color_values(seg: np.ndarray, feed: np.ndarray, mode: str) -> np.ndarray:
    if mode == "z" and np.ptp(seg[:, :, 2]) > 1e-8:
        mids = seg.mean(axis=1)[:, 2]
        return (mids - mids.min()) / max(np.ptp(mids), 1e-9)
    if mode == "feed":
        valid = feed[np.isfinite(feed) & (feed > 0)]
        if valid.size:
            return np.clip((feed - valid.min()) / max(np.ptp(valid), 1e-9), 0.0, 1.0)
    return np.linspace(0.0, 1.0, len(seg))


def _point_line_distances(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    denominator = float(np.dot(direction, direction))
    if denominator < 1e-20:
        return np.linalg.norm(points - start, axis=1)
    t = np.clip(((points - start) @ direction) / denominator, 0.0, 1.0)
    projections = start + t[:, None] * direction
    return np.linalg.norm(points - projections, axis=1)


def _rdp(points: np.ndarray, tolerance: float) -> np.ndarray:
    if len(points) <= 2 or tolerance <= 0:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        distances = _point_line_distances(points[first + 1:last], points[first], points[last])
        if distances.size == 0:
            continue
        local = int(np.argmax(distances))
        maximum = float(distances[local])
        if maximum > tolerance:
            index = first + 1 + local
            keep[index] = True
            stack.append((first, index))
            stack.append((index, last))
    return points[keep]


def _simplify_strokes(strokes: list[Stroke], max_points: int) -> list[Stroke]:
    total = sum(len(stroke.points) for stroke in strokes)
    if max_points <= 0 or total <= max_points:
        return strokes
    all_points = np.concatenate([stroke.points for stroke in strokes], axis=0)
    span = float(np.linalg.norm(np.ptp(all_points, axis=0)))
    low, high = 0.0, max(span, 1e-6)
    best = strokes
    for _ in range(18):
        tolerance = (low + high) / 2.0
        candidate = [Stroke(_rdp(stroke.points, tolerance), stroke.start_fraction,
                            stroke.end_fraction, stroke.color_value) for stroke in strokes]
        count = sum(len(stroke.points) for stroke in candidate)
        if count > max_points:
            low = tolerance
        else:
            best = candidate
            high = tolerance
    return best


def _make_strokes(seg: np.ndarray, values: np.ndarray) -> list[Stroke]:
    lengths = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    total = max(float(lengths.sum()), 1e-12)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)]) / total
    strokes: list[Stroke] = []
    start = 0
    while start < len(seg):
        end = start + 1
        while end < len(seg) and np.linalg.norm(seg[end, 0] - seg[end - 1, 1]) <= 1e-6:
            end += 1
        points = np.vstack([seg[start, 0], seg[start:end, 1]])
        weight = lengths[start:end]
        color = float(np.average(values[start:end], weights=weight)) if weight.sum() > 0 else float(values[start])
        strokes.append(Stroke(points, float(cumulative[start]), float(cumulative[end]), color))
        start = end
    return strokes


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_emission_material(name: str, color, strength: float):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = strength
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _set_linear_animation(id_block) -> None:
    animation = getattr(id_block, "animation_data", None)
    action = getattr(animation, "action", None) if animation else None
    if action:
        for curve in action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"


def _progress_frame(fraction: float, draw_frames: int) -> float:
    return 1.0 + min(max(fraction, 0.0), 1.0) * max(draw_frames - 1, 0)


def _build_stroke_object(stroke: Stroke, radius: float, material, draw_frames: int,
                         hot_fraction: float | None = None):
    curve = bpy.data.curves.new("toolpath_curve", type="CURVE")
    curve.dimensions = "3D"
    curve.fill_mode = "FULL"
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    curve.use_fill_caps = True
    try:
        curve.bevel_factor_mapping_start = "SPLINE"
        curve.bevel_factor_mapping_end = "SPLINE"
    except Exception:
        pass
    spline = curve.splines.new("POLY")
    spline.points.add(len(stroke.points) - 1)
    for point, coordinate in zip(spline.points, stroke.points):
        point.co = (*coordinate, 1.0)
    obj = bpy.data.objects.new("toolpath", curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)

    curve.bevel_factor_end = 0.0
    curve.keyframe_insert("bevel_factor_end", frame=1)
    curve.keyframe_insert("bevel_factor_end", frame=_progress_frame(stroke.start_fraction, draw_frames))
    curve.bevel_factor_end = 1.0
    curve.keyframe_insert("bevel_factor_end", frame=_progress_frame(stroke.end_fraction, draw_frames))

    if hot_fraction is not None:
        curve.bevel_factor_start = 0.0
        curve.keyframe_insert("bevel_factor_start", frame=1)
        curve.keyframe_insert(
            "bevel_factor_start",
            frame=_progress_frame(stroke.start_fraction + hot_fraction, draw_frames),
        )
        curve.bevel_factor_start = 1.0
        curve.keyframe_insert(
            "bevel_factor_start",
            frame=_progress_frame(stroke.end_fraction + hot_fraction, draw_frames),
        )
    _set_linear_animation(curve)
    return obj


def _tool_positions(seg: np.ndarray, frames: int) -> list[np.ndarray]:
    lengths = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    cumulative = np.cumsum(lengths)
    total = max(float(cumulative[-1]), 1e-12)
    positions = []
    for frame in range(frames):
        fraction = 1.0 if frames <= 1 else frame / (frames - 1)
        target = fraction * total
        index = min(int(np.searchsorted(cumulative, target, side="right")), len(seg) - 1)
        start_length = cumulative[index] - lengths[index]
        local = 1.0 if lengths[index] <= 1e-12 else (target - start_length) / lengths[index]
        positions.append(seg[index, 0] + np.clip(local, 0, 1) * (seg[index, 1] - seg[index, 0]))
    return positions


def _add_toolhead(seg: np.ndarray, radius: float, draw_frames: int, total_frames: int):
    material = _make_emission_material("toolhead_hot", (1.0, 1.0, 1.0, 1.0), 18.0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=max(radius * 2.2, 0.025))
    tool = bpy.context.object
    tool.name = "active_toolhead"
    tool.data.materials.append(material)
    positions = _tool_positions(seg, draw_frames)
    for index, position in enumerate(positions, start=1):
        tool.location = position
        tool.keyframe_insert("location", frame=index)
    tool.location = positions[-1]
    tool.keyframe_insert("location", frame=total_frames)
    _set_linear_animation(tool)
    return tool


def _setup_world() -> None:
    world = bpy.data.worlds.new("World") if not bpy.data.worlds else bpy.data.worlds[0]
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.003, 0.004, 0.009, 1.0)
    background.inputs["Strength"].default_value = 0.08


def _add_floor(zmin: float, radius: float) -> None:
    bpy.ops.mesh.primitive_plane_add(size=max(radius * 5.0, 12.0), location=(0, 0, zmin - 0.025))
    floor = bpy.context.object
    material = bpy.data.materials.new("floor")
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.005, 0.008, 0.018, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.2
    bsdf.inputs["Metallic"].default_value = 0.45
    floor.data.materials.append(material)


def _setup_camera(center, radius: float, elev: float, azim: float, zoom: float,
                  frame_start: int, frame_end: int, rotate: float):
    target = bpy.data.objects.new("camera_target", None)
    target.location = center
    bpy.context.collection.objects.link(target)
    pivot = bpy.data.objects.new("camera_pivot", None)
    bpy.context.collection.objects.link(pivot)

    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = 55.0
    camera_data.sensor_width = 36.0
    camera_data.clip_end = max(radius * 200.0, 1000.0)
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    scene = bpy.context.scene
    aspect = scene.render.resolution_x / max(scene.render.resolution_y, 1)
    fov_h = 2.0 * math.atan(camera_data.sensor_width / (2.0 * camera_data.lens))
    sensor_height = camera_data.sensor_width / max(aspect, 1e-9)
    fov_v = 2.0 * math.atan(sensor_height / (2.0 * camera_data.lens))
    limiting_fov = min(fov_h, fov_v)
    distance = radius / max(math.sin(limiting_fov / 2.0), 1e-6) / max(zoom, 1e-3)
    elevation, azimuth = math.radians(elev), math.radians(azim)
    camera.location = (
        distance * math.cos(elevation) * math.cos(azimuth),
        distance * math.cos(elevation) * math.sin(azimuth),
        distance * math.sin(elevation),
    )
    camera.parent = pivot
    constraint = camera.constraints.new("TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"
    camera_data.dof.use_dof = True
    camera_data.dof.focus_object = target
    camera_data.dof.aperture_fstop = 8.0

    if rotate:
        pivot.rotation_euler = (0, 0, 0)
        pivot.keyframe_insert("rotation_euler", frame=frame_start)
        pivot.rotation_euler = (0, 0, math.radians(rotate))
        pivot.keyframe_insert("rotation_euler", frame=frame_end)
        _set_linear_animation(pivot)


def _enable_gpu(preference: str) -> str:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU (Cycles addon unavailable)"
    order = [preference] if preference != "AUTO" else ["OPTIX", "CUDA", "HIP", "METAL"]
    for kind in order:
        if kind == "CPU":
            break
        try:
            prefs.compute_device_type = kind
            try:
                prefs.refresh_devices()
            except Exception:
                prefs.get_devices()
        except Exception:
            continue
        devices = [device for device in prefs.devices if device.type == kind]
        if devices:
            for device in prefs.devices:
                device.use = device.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return f"{kind} ({', '.join(device.name for device in devices)})"
    bpy.context.scene.cycles.device = "CPU"
    return "CPU"


def _set_eevee_engine(scene) -> str:
    for identifier in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = identifier
            return identifier
        except Exception:
            continue
    raise RuntimeError("this Blender version has no supported EEVEE engine")


def _setup_bloom() -> None:
    scene = bpy.context.scene
    if not hasattr(scene, "use_nodes"):
        print("[gcode_blender] scripted compositor bloom unavailable on this Blender version")
        return
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    if hasattr(glare, "glare_type"):
        glare.glare_type = "FOG_GLOW"
        glare.quality = "HIGH"
        glare.threshold = 1.0
        glare.size = 7
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], composite.inputs["Image"])


def _view_transforms() -> list[str]:
    try:
        return [item.name for item in
                bpy.context.scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    except Exception:
        return []


def main() -> None:
    opts = parse_args()
    with open(opts.input, "r", errors="ignore") as handle:
        data = parse_gcode(handle.read())
    keep = np.ones(len(data.seg), dtype=bool) if not opts.no_travel else data.is_printing
    seg = data.seg[keep].astype(float)
    feed = data.feed[keep]
    if not len(seg):
        raise SystemExit("No positive-extrusion print moves were found.")

    print_points = data.seg[data.is_printing].reshape(-1, 3) if data.is_printing.any() else seg.reshape(-1, 3)
    lo, hi = print_points.min(axis=0), print_points.max(axis=0)
    center = (lo + hi) / 2.0
    size_mm = hi - lo
    scale = 10.0 / max(float(size_mm.max()), 1e-6)
    seg = (seg - center) * scale
    radius = max(float(np.linalg.norm(size_mm * scale)) / 2.0, 1.0)
    zmin = float((lo[2] - center[2]) * scale)
    tube_radius = opts.tube * scale

    values = _segment_color_values(seg, feed, opts.color_by)
    strokes = _simplify_strokes(_make_strokes(seg, values), opts.max_points)
    print(
        f"[gcode_blender] {len(seg)} segments, {len(strokes)} strokes, "
        f"{sum(len(stroke.points) for stroke in strokes)} points, "
        f"model={size_mm[0]:.1f}x{size_mm[1]:.1f}x{size_mm[2]:.1f} mm"
    )

    _clear_scene()
    scene = bpy.context.scene
    scene.render.resolution_x = opts.width
    scene.render.resolution_y = opts.height
    scene.render.resolution_percentage = 100
    scene.render.fps = opts.fps
    scene.render.film_transparent = False
    scene.render.engine = "CYCLES" if opts.engine == "CYCLES" else _set_eevee_engine(scene)

    draw_frames = max(1, int(round(opts.duration * opts.fps)))
    hold_frames = int(round(opts.hold * opts.fps))
    total_frames = draw_frames + hold_frames
    scene.frame_start = 1
    scene.frame_end = total_frames

    stops = _stops(opts.cmap)
    palette = {}
    for stroke in strokes:
        key = min(int(round(stroke.color_value * 63)), 63)
        if key not in palette:
            palette[key] = _make_emission_material(
                f"path_{key:02d}", _sample_stops(stops, key / 63.0), opts.emission
            )
        _build_stroke_object(stroke, tube_radius, palette[key], draw_frames)

    if opts.cool > 0:
        hot = _make_emission_material("hot_trail", (1.0, 0.96, 0.88, 1.0), opts.emission * 1.8)
        for stroke in strokes:
            _build_stroke_object(stroke, tube_radius * 1.04, hot, draw_frames, opts.cool)

    _add_toolhead(seg, tube_radius, draw_frames, total_frames)
    _setup_world()
    if opts.floor:
        _add_floor(zmin, radius)
    _setup_camera((0.0, 0.0, 0.0), radius, opts.elev, opts.azim, opts.zoom,
                  scene.frame_start, scene.frame_end, opts.rotate)

    if opts.engine == "CYCLES":
        scene.cycles.samples = opts.samples
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPTIX"
        except Exception:
            pass
        print(f"[gcode_blender] Cycles device: {_enable_gpu(opts.device)}")
    else:
        try:
            scene.eevee.taa_render_samples = max(opts.samples, 64)
        except Exception:
            pass

    if opts.bloom:
        try:
            _setup_bloom()
        except Exception as error:
            print(f"[gcode_blender] bloom unavailable: {error}")
    scene.view_settings.view_transform = "AgX" if "AgX" in _view_transforms() else "Filmic"

    if opts.still is not None:
        frame = int(round(1 + opts.still * max(draw_frames - 1, 0)))
        scene.frame_set(frame)
        scene.render.image_settings.file_format = "PNG"
        output = opts.output
        if not output.lower().endswith(".png"):
            output = os.path.splitext(output)[0] + ".png"
        scene.render.filepath = os.path.abspath(output)
        print(f"[gcode_blender] rendering still frame {frame} -> {output}")
        bpy.ops.render.render(write_still=True)
    else:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
        scene.render.filepath = os.path.abspath(opts.output)
        print(f"[gcode_blender] rendering {total_frames} frames -> {opts.output}")
        bpy.ops.render.render(animation=True)
    print("[gcode_blender] done")


if __name__ == "__main__":
    main()
