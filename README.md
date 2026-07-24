# G-code Animation V1.4

A focused renderer for turning **3D-printer G-code** into polished 2D or 3D animations, still images, GIFs, and videos.

This version is intentionally limited to additive 3D-printer toolpaths.

## What this version includes

- Normalizes `G20` inch-mode XYZ coordinates, extrusion, arc parameters, and feed rates to millimetres.
- Keeps displayed dimensions in millimetres so the overlay never labels normalized values as inches.
- Supports `G2/G3` arcs using `I/J/K` or `R`, including `G17`, `G18`, and `G19` planes.
- Correctly handles `G90/G91`, `M82/M83`, `G90.1/G91.1`, and `G92`.
- Classifies only positive-extrusion, non-rapid moves as printing; retractions and non-extruding moves remain travel.
- Makes `--duration` the drawing time and adds `--hold` after the completed frame.
- Guarantees that the last drawing frame reaches 100%, including when `--hold 0` is used.
- Selects H.264 for MP4/MOV/MKV and VP9 for WebM.
- Checks FFmpeg exit status and removes failed partial outputs.
- Streams GIF frames directly to the encoder instead of retaining the full animation in RAM.
- Uses a standard `src/` project layout with regression tests.
- Uses persistent deposited-filament rendering, far-side depth suppression, and view-dependent external lighting so finished models no longer look like transparent X-rays.
- Includes per-style controls for 3D body opacity, rear-path visibility, ambient fill, directional key light, and light colour.
- Grounds 3D models on a subtle build-plate grid, fills the frame instead of floating in dead space, and adds a radial vignette for depth.
- Gives 3D mode the same overlay as 2D: title, live status, dimensions, and a progress bar.

## Project layout

```text
gcode-animation-v1.4/
├── pyproject.toml
├── README.md
├── gcode_animator.py          # compatibility launcher
├── gcode_blender.py           # optional Blender/Cycles renderer
├── make_sample.py
├── sample_gcode/
├── src/gcode_animation/
│   ├── cli.py
│   ├── model.py
│   ├── output.py
│   ├── parser.py
│   ├── renderer.py
│   ├── styles.py
│   └── timing.py
└── tests/
```

## Installation

Python 3.10 or newer is required. FFmpeg must be available on `PATH` for video output.

```bash
python -m pip install -e .
```

For development and regression tests:

```bash
python -m pip install -e ".[test]"
pytest
```

## Basic use

```bash
gcode-animate sample_gcode/3DBenchy_0.16mm_PLA_1h5m.gcode -o benchy.mp4
```

The compatibility launcher works without installation:

```bash
python gcode_animator.py sample_gcode/vase.gcode -o vase.mp4
```

### Still image

```bash
python gcode_animator.py sample_gcode/vase.gcode \
  --mode 3d --still 1.0 -o vase.png
```

### GIF

```bash
python gcode_animator.py sample_gcode/star.gcode \
  --quality draft --duration 6 --hold 1 -o star.gif
```

### WebM

```bash
python gcode_animator.py sample_gcode/spiro.gcode \
  --quality good --duration 10 -o spiro.webm
```


## Style presets

Select a complete visual profile with `--style`:

| Preset | Intended result |
|---|---|
| `technical` | Sharp extrusion detail with cool external key/fill lighting and strong depth separation |
| `balanced` | Denser, less transparent body with restrained glow and readable layer detail |
| `cinematic` | Thicker luminous paths, stronger bloom, softer sharpening and more camera motion |

```bash
python gcode_animator.py sample_gcode/3DBenchy_0.16mm_PLA_1h5m.gcode \
  --mode 3d --style technical --still 1 -o benchy_technical.png

python gcode_animator.py sample_gcode/3DBenchy_0.16mm_PLA_1h5m.gcode \
  --mode 3d --style balanced -o benchy_balanced.mp4

python gcode_animator.py sample_gcode/3DBenchy_0.16mm_PLA_1h5m.gcode \
  --mode 3d --style cinematic --rotate -o benchy_cinematic.mp4
```

The 3D lighting and solidity can also be overridden directly with `--body-opacity`, `--rear-visibility`, `--ambient-light`, `--key-light`, and `--light-color`. Composition is tunable with `--vignette` (corner darkening, `0` disables) and `--ground` (build-plate grid strength, `0` disables).

Explicit visual options override the preset. For example, this uses the technical profile but restores restrained bloom:

```bash
python gcode_animator.py sample_gcode/vase.gcode \
  --style technical --bloom --bloom-strength 0.08 -o vase.mp4
```

List the available profiles with:

```bash
python gcode_animator.py --list-styles
```

## Timing

`--duration` is strictly the drawing/reveal time. `--hold` is added afterward.

For example:

```bash
--fps 30 --duration 10 --hold 2
```

produces 300 drawing frames followed by 60 completed hold frames, for 360 frames total.

## Printer G-code interpretation

A movement is shown as deposited filament when:

- It is `G1`, `G2`, or `G3`, not `G0`.
- Its extrusion delta is positive after applying `M82/M83` and `G92` state.

All other movement is travel. Extruder-only retractions and unretractions update state but do not create zero-length path segments.

## Blender renderer

For higher-quality tube geometry and physically rendered emission:

```bash
blender --background --python gcode_blender.py -- \
  sample_gcode/vase.gcode --style balanced -o vase_blender.mp4
```

The Blender renderer accepts the same `technical`, `balanced`, and `cinematic` style names. It currently outputs MP4 animations or PNG stills and supports Cycles and EEVEE, optional floor geometry, compositor bloom, animated toolhead motion, path-color modes, and a recent hot-filament trail via `--cool`.

## Tests

The regression suite covers:

- Inch coordinate, extrusion, feed, `I/J/K`, and `R` conversion
- Endpoint-continuous arc tessellation
- All principal arc planes
- Absolute and relative extrusion
- Retraction and unretraction state
- `G92` resets
- Mixed units
- Frame completion and hold semantics
- Container-specific video codecs
- FFmpeg failure reporting and partial-file cleanup
- Style preset resolution and explicit-option overrides

Run it with:

```bash
pytest
```
