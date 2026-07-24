from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .model import ParseResult

_WORD_RE = re.compile(r"([A-Za-z])\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_COMMENT_PAREN_RE = re.compile(r"\(.*?\)")
_EPS = 1e-9


def _strip_comment(line: str) -> str:
    line = _COMMENT_PAREN_RE.sub(" ", line)
    semi = line.find(";")
    return line[:semi] if semi != -1 else line


def _directed_sweep(a0: float, a1: float, clockwise: bool) -> float:
    if clockwise:
        while a1 >= a0:
            a1 -= 2.0 * math.pi
    else:
        while a1 <= a0:
            a1 += 2.0 * math.pi
    return a1 - a0


def _arc_center_from_radius(
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    radius: float,
    clockwise: bool,
) -> tuple[float, float] | None:
    du, dv = u1 - u0, v1 - v0
    chord = math.hypot(du, dv)
    if chord < _EPS:
        return None
    r_abs = abs(radius)
    if r_abs < _EPS or chord > 2.0 * r_abs + 1e-7:
        return None

    midpoint = ((u0 + u1) / 2.0, (v0 + v1) / 2.0)
    height = math.sqrt(max(r_abs * r_abs - (chord / 2.0) ** 2, 0.0))
    pu, pv = -dv / chord, du / chord
    candidates = [
        (midpoint[0] + height * pu, midpoint[1] + height * pv),
        (midpoint[0] - height * pu, midpoint[1] - height * pv),
    ]

    want_major = radius < 0.0
    ranked: list[tuple[bool, float, tuple[float, float]]] = []
    for center in candidates:
        a0 = math.atan2(v0 - center[1], u0 - center[0])
        a1 = math.atan2(v1 - center[1], u1 - center[0])
        sweep = _directed_sweep(a0, a1, clockwise)
        is_major = abs(sweep) > math.pi + 1e-7
        ranked.append((is_major == want_major, abs(sweep), center))

    matching = [item for item in ranked if item[0]]
    if matching:
        return matching[0][2]
    # A semicircle is directionally ambiguous, so either centre is valid.
    return min(ranked, key=lambda item: abs(item[1] - math.pi))[2]


def _plane_axes(plane: int) -> tuple[int, int, int, str, str]:
    # The u/v ordering preserves the conventional positive viewing normal:
    # G17 from +Z, G18 from +Y (ZX), G19 from +X (YZ).
    if plane == 18:
        return 2, 0, 1, "K", "I"
    if plane == 19:
        return 1, 2, 0, "J", "K"
    return 0, 1, 2, "I", "J"


def _arc_points(
    start: np.ndarray,
    end: np.ndarray,
    params: dict[str, float],
    unit_scale: float,
    clockwise: bool,
    plane: int,
    arc_center_absolute: bool,
) -> list[np.ndarray]:
    u_axis, v_axis, w_axis, u_word, v_word = _plane_axes(plane)
    u0, v0, w0 = start[u_axis], start[v_axis], start[w_axis]
    u1, v1, w1 = end[u_axis], end[v_axis], end[w_axis]

    center: tuple[float, float] | None = None
    if u_word in params or v_word in params:
        raw_u = params.get(u_word, 0.0) * unit_scale
        raw_v = params.get(v_word, 0.0) * unit_scale
        center = (raw_u, raw_v) if arc_center_absolute else (u0 + raw_u, v0 + raw_v)
    elif "R" in params:
        center = _arc_center_from_radius(
            u0,
            v0,
            u1,
            v1,
            params["R"] * unit_scale,
            clockwise,
        )

    if center is None:
        return [end.copy()]

    cu, cv = center
    radius = math.hypot(u0 - cu, v0 - cv)
    if radius < _EPS:
        return [end.copy()]

    a0 = math.atan2(v0 - cv, u0 - cu)
    if math.hypot(u1 - u0, v1 - v0) < 1e-8 and "R" not in params:
        # I/J/K full circle with the same in-plane endpoint.
        sweep = -2.0 * math.pi if clockwise else 2.0 * math.pi
    else:
        a1 = math.atan2(v1 - cv, u1 - cu)
        sweep = _directed_sweep(a0, a1, clockwise)

    arc_length = abs(sweep) * radius
    steps = max(
        2,
        int(math.ceil(max(abs(sweep) / math.radians(4.0), arc_length / 0.5))),
    )

    points: list[np.ndarray] = []
    for step in range(1, steps + 1):
        t = step / steps
        angle = a0 + sweep * t
        point = start.copy()
        point[u_axis] = cu + radius * math.cos(angle)
        point[v_axis] = cv + radius * math.sin(angle)
        point[w_axis] = w0 + (w1 - w0) * t
        if step == steps:
            point = end.copy()  # eliminate accumulated endpoint drift
        points.append(point)
    return points


@dataclass
class _RawSegment:
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    rapid: bool
    motion: int
    extrusion_delta: float
    feed: float


def parse_gcode(text: str) -> ParseResult:
    """Parse 3D-printer G-code into normalized straight segments.

    Supported motion and state:
      * G0/G1 linear moves
      * G2/G3 arcs in G17/G18/G19 planes
      * G20/G21 unit changes
      * G90/G91 axis positioning
      * G90.1/G91.1 arc-centre positioning
      * M82/M83 extruder positioning
      * G92 coordinate and extruder resets

    A move is classified as printing only when it is non-rapid and advances the
    extruder by a positive amount. Retractions, unretractions without XYZ motion,
    and non-extruding XYZ moves are travel.
    """
    pos = np.zeros(3, dtype=float)
    extruder = 0.0
    feed = 0.0
    absolute_axes = True
    absolute_extruder = True
    extruder_mode_explicit = False
    arc_center_absolute = False  # G91.1 is the usual printer-firmware default
    unit_scale = 1.0
    source_units_seen: set[str] = set()
    last_motion: int | None = None
    plane = 17
    uses_extrusion = False
    raw_segments: list[_RawSegment] = []

    def emit(
        start: np.ndarray,
        end: np.ndarray,
        rapid: bool,
        motion: int,
        extrusion_delta: float,
    ) -> None:
        if np.linalg.norm(end - start) < 1e-12:
            return
        raw_segments.append(
            _RawSegment(
                tuple(float(value) for value in start),
                tuple(float(value) for value in end),
                rapid,
                motion,
                float(extrusion_delta),
                float(feed),
            )
        )

    def target_from(params: dict[str, float]) -> np.ndarray:
        target = pos.copy()
        for index, word in enumerate(("X", "Y", "Z")):
            if word not in params:
                continue
            value = params[word] * unit_scale
            target[index] = value if absolute_axes else target[index] + value
        return target

    for raw_line in text.splitlines():
        clean = _strip_comment(raw_line)
        if not clean.strip():
            continue
        words = _WORD_RE.findall(clean)
        if not words:
            continue

        gcodes: list[float] = []
        mcodes: list[int] = []
        params: dict[str, float] = {}
        for letter, raw_value in words:
            letter = letter.upper()
            value = float(raw_value)
            if letter == "G":
                gcodes.append(value)
            elif letter == "M":
                mcodes.append(int(value))
            else:
                params[letter] = value

        if 82 in mcodes:
            absolute_extruder = True
            extruder_mode_explicit = True
        if 83 in mcodes:
            absolute_extruder = False
            extruder_mode_explicit = True

        for gcode in gcodes:
            if gcode in (0.0, 1.0, 2.0, 3.0):
                last_motion = int(gcode)
            elif gcode == 90.0:
                absolute_axes = True
                if not extruder_mode_explicit:
                    absolute_extruder = True
            elif gcode == 91.0:
                absolute_axes = False
                if not extruder_mode_explicit:
                    absolute_extruder = False
            elif gcode == 90.1:
                arc_center_absolute = True
            elif gcode == 91.1:
                arc_center_absolute = False
            elif gcode == 20.0:
                unit_scale = 25.4
                source_units_seen.add("in")
            elif gcode == 21.0:
                unit_scale = 1.0
                source_units_seen.add("mm")
            elif gcode in (17.0, 18.0, 19.0):
                plane = int(gcode)

        integer_gcodes = {int(code) for code in gcodes if float(code).is_integer()}
        if 92 in integer_gcodes:
            for index, word in enumerate(("X", "Y", "Z")):
                if word in params:
                    pos[index] = params[word] * unit_scale
            if "E" in params:
                extruder = params["E"] * unit_scale
            continue

        if "F" in params:
            feed = params["F"] * unit_scale

        explicit_motion = [int(code) for code in gcodes if code in (0.0, 1.0, 2.0, 3.0)]
        has_axis = any(word in params for word in ("X", "Y", "Z"))
        motion = explicit_motion[-1] if explicit_motion else (last_motion if has_axis else None)

        if motion is None:
            if "E" in params:
                uses_extrusion = True
                value = params["E"] * unit_scale
                extruder = value if absolute_extruder else extruder + value
            continue

        target = target_from(params)
        extrusion_delta = 0.0
        if "E" in params:
            uses_extrusion = True
            value = params["E"] * unit_scale
            new_extruder = value if absolute_extruder else extruder + value
            extrusion_delta = new_extruder - extruder
            extruder = new_extruder

        if motion in (2, 3):
            points = _arc_points(
                pos.copy(),
                target.copy(),
                params,
                unit_scale,
                clockwise=motion == 2,
                plane=plane,
                arc_center_absolute=arc_center_absolute,
            )
            per_segment_extrusion = extrusion_delta / max(len(points), 1)
            previous = pos.copy()
            for point in points:
                emit(previous, point, False, motion, per_segment_extrusion)
                previous = point
        else:
            emit(pos.copy(), target.copy(), motion == 0, motion, extrusion_delta)
        pos = target

    if not raw_segments:
        raise ValueError("No movement commands found in the G-code.")

    starts = np.asarray([segment.start for segment in raw_segments], dtype=float)
    ends = np.asarray([segment.end for segment in raw_segments], dtype=float)
    seg = np.stack([starts, ends], axis=1)
    rapid = np.asarray([segment.rapid for segment in raw_segments], dtype=bool)
    motion = np.asarray([segment.motion for segment in raw_segments], dtype=np.int16)
    extrusion = np.asarray([segment.extrusion_delta for segment in raw_segments], dtype=float)
    feeds = np.asarray([segment.feed for segment in raw_segments], dtype=float)
    printing = (~rapid) & (extrusion > _EPS)

    source_units = (
        "mixed"
        if len(source_units_seen) > 1
        else next(iter(source_units_seen), "mm")
    )
    return ParseResult(
        seg=seg,
        is_travel=~printing,
        feed=feeds,
        extrusion_delta=extrusion,
        motion_code=motion,
        uses_extrusion=uses_extrusion,
        units="mm",
        source_units=source_units,
    )
