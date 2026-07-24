from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

from .model import ParseResult
from .output import finish_ffmpeg, open_ffmpeg
from .timing import FrameTiming

# --------------------------------------------------------------------------- #
#  Colour maps / theming
# --------------------------------------------------------------------------- #

_CUSTOM_CMAPS = {
    "cyber":  ["#00e0ff", "#3d7bff", "#8a4dff", "#ff45c8"],
    "aurora": ["#00ffa3", "#00d4ff", "#4d7bff", "#b14dff"],
    "ice":    ["#0a2a6b", "#1e6bff", "#00d4ff", "#eafcff"],
    "blueprint": ["#10294a", "#246a9b", "#52b9d8", "#b8efff"],
    "sunset": ["#2b0a5e", "#8a1f6b", "#e85d3b", "#ffd36b"],
    "ember":  ["#340018", "#a1123c", "#ff5a1f", "#ffd267"],
    "mint":   ["#053b2f", "#0f8a6a", "#3fd6a0", "#e7fff4"],
}


def make_cmap(name: str):
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    if name in _CUSTOM_CMAPS:
        return LinearSegmentedColormap.from_list(name, _CUSTOM_CMAPS[name], N=256)
    try:
        return colormaps.get_cmap(name)
    except (ValueError, KeyError):
        sys.stderr.write(f"[warn] unknown colormap '{name}', using 'cyber'.\n")
        return LinearSegmentedColormap.from_list("cyber", _CUSTOM_CMAPS["cyber"], N=256)


# --------------------------------------------------------------------------- #
#  Animation
# --------------------------------------------------------------------------- #

def _smoothstep(t: np.ndarray | float):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class GCodeAnimator:
    """Builds and renders the animation from a ParseResult."""

    def __init__(self, data: ParseResult, opts: argparse.Namespace):
        self.opts = opts
        self.units = data.units
        self.uses_e = data.uses_extrusion
        self.operation_name = "printing"

        seg = data.seg.astype(float)          # (N,2,3)
        self.is_travel = data.is_travel
        self.feed = data.feed

        if opts.no_travel:
            keep = ~self.is_travel
            seg = seg[keep]
            self.is_travel = self.is_travel[keep]
            self.feed = self.feed[keep]
            if len(seg) == 0:
                raise ValueError("Nothing left to draw after removing travel moves.")

        self.seg = seg
        self.N = len(seg)
        self.seg_mid = (self.seg[:, 0, :] + self.seg[:, 1, :]) / 2.0
        self.seg_mid_z = self.seg_mid[:, 2]

        printing_z = np.unique(np.round(self.seg_mid_z[~self.is_travel], 6))
        positive_steps = np.diff(printing_z)
        positive_steps = positive_steps[positive_steps > 1e-6]
        self.layer_height = float(np.median(positive_steps)) if positive_steps.size else max(float(self.size[2]) / 200.0 if hasattr(self, "size") else 0.2, 0.2)

        # Geometry / bounds — frame on the *drawn material*, not rapid/travel
        # moves (a stray "G0 X0 Y0" home should never wreck the composition).
        draw_mask = ~self.is_travel
        fpts = seg[draw_mask].reshape(-1, 3) if draw_mask.any() else seg.reshape(-1, 3)
        self.lo = fpts.min(axis=0)
        self.hi = fpts.max(axis=0)
        self.size = self.hi - self.lo
        self.center = (self.hi + self.lo) / 2.0
        if not positive_steps.size:
            self.layer_height = max(float(self.size[2]) / 200.0, 0.2)

        # Per-segment length and pacing weight (rapids advance faster).
        d = seg[:, 1, :] - seg[:, 0, :]
        self.seg_len = np.linalg.norm(d, axis=1)
        w = self.seg_len.copy()
        w[self.is_travel] *= opts.travel_weight  # rapids advance the "playhead" faster
        w = np.maximum(w, 1e-9)
        self.cum_end = np.cumsum(w)
        self.cum_start = self.cum_end - w
        self.total = float(self.cum_end[-1])
        self.seg_w = w

        # Colour value per segment.
        self.cmap = make_cmap(opts.cmap)
        self.color_rgb = self._segment_colors()

        # Split into "material" (draw) and "travel" collections.
        self.draw_idx = np.where(~self.is_travel)[0]
        self.trav_idx = np.where(self.is_travel)[0]

        self.timing = FrameTiming.create(opts.fps, opts.duration, opts.hold)
        self.draw_frames = self.timing.draw_frames
        self.hold_frames = self.timing.hold_frames
        self.frames = self.timing.total_frames

        # Manual glow line-layers are only needed when the bloom post-process
        # won't run: i.e. the live preview, or when bloom is disabled.
        self.use_glow = opts.preview or not opts.bloom

    # -- colours ----------------------------------------------------------- #
    def _segment_colors(self) -> np.ndarray:
        mid = (self.seg[:, 0, :] + self.seg[:, 1, :]) / 2.0
        mode = self.opts.color_by
        zr = self.size[2]
        if mode == "z" and zr < 1e-6:
            mode = "order"  # flat part -> gradient along the path instead
        if mode == "z":
            v = (mid[:, 2] - self.lo[2]) / max(zr, 1e-9)
        elif mode == "feed":
            f = self.feed.copy()
            finite = f[np.isfinite(f) & (f > 0)]
            fmax = finite.max() if finite.size else 1.0
            fmin = finite.min() if finite.size else 0.0
            v = np.clip((f - fmin) / max(fmax - fmin, 1e-9), 0, 1)
        else:  # order
            v = np.linspace(0.0, 1.0, self.N)
        return self.cmap(v)[:, :3]

    # -- reveal state for a given progress L ------------------------------- #
    def _progress_length(self, frame: int) -> float:
        return float(_smoothstep(self.timing.progress(frame))) * self.total

    def _history_alpha(self, completed_at: np.ndarray, length: float) -> np.ndarray:
        visible = completed_at <= length
        tail = max(self.opts.hot_tail * self.total, 1e-9)
        age = np.maximum(length - completed_at, 0.0)
        alpha = self.opts.history_floor + (1.0 - self.opts.history_floor) * np.exp(-age / tail)
        return visible.astype(float) * alpha

    def _travel_alpha(self, completed_at: np.ndarray, length: float) -> np.ndarray:
        visible = completed_at <= length
        tail = max(self.opts.travel_fade * self.total, 1e-9)
        age = np.maximum(length - completed_at, 0.0)
        return visible.astype(float) * self.opts.travel_alpha * np.exp(-age / tail)

    def _current_z(self, frame: int, length: float | None = None) -> float:
        if length is None:
            length = self._progress_length(frame)
        if self.N == 0:
            return 0.0
        g = int(np.searchsorted(self.cum_end, length, side="right"))
        g = min(max(g, 0), self.N - 1)
        if self.total <= 0:
            return float(self.seg[g, 1, 2])
        frac = (length - self.cum_start[g]) / max(self.seg_w[g], 1e-9)
        frac = float(np.clip(frac, 0.0, 1.0))
        return float(self.seg[g, 0, 2] + frac * (self.seg[g, 1, 2] - self.seg[g, 0, 2]))

    def _layer_visibility(self, z_now: float, z_values: np.ndarray) -> np.ndarray:
        band = max(self.layer_height * self.opts.layer_window, self.layer_height)
        dz = np.maximum(z_now - z_values, 0.0)
        vis = np.exp(-dz / band)
        return self.opts.layer_floor + (1.0 - self.opts.layer_floor) * vis

    def _layer_highlight(self, z_now: float, z_values: np.ndarray) -> np.ndarray:
        band = max(self.layer_height * 1.8, self.layer_height)
        dz = np.maximum(z_now - z_values, 0.0)
        return np.exp(-dz / band)

    def _three_d_lighting(self) -> tuple[np.ndarray, np.ndarray]:
        """Return lit RGB values and view-dependent visibility for print moves.

        Matplotlib's 3D line renderer has no surface normals or real lights. We
        approximate them from the model envelope and camera direction. The
        result is deliberately restrained: enough key/fill light to reveal the
        shape, while preserving individual extrusion paths.
        """
        mids = self.seg_mid[self.draw_idx]
        half = np.maximum(self.size / 2.0, 1e-6)
        rel = (mids - self.center) / half

        elev = math.radians(self.opts.elev)
        azim = math.radians(self.opts.azim)
        camera = np.array([
            math.cos(elev) * math.cos(azim),
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
        ], dtype=float)
        camera /= max(np.linalg.norm(camera), 1e-9)

        # Suppress far-side paths, which otherwise create the X-ray look.
        depth_raw = rel @ camera
        depth = (depth_raw - depth_raw.min()) / max(np.ptp(depth_raw), 1e-9)
        depth = _smoothstep(depth)
        visibility = self.opts.rear_visibility + (1.0 - self.opts.rear_visibility) * depth

        # Upper-left/front key light. Envelope direction is used as a cheap
        # outward-normal approximation for the toolpath shell.
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(camera, up)
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        right /= max(np.linalg.norm(right), 1e-9)
        light_dir = camera + 0.85 * up - 0.55 * right
        light_dir /= max(np.linalg.norm(light_dir), 1e-9)
        normals = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
        key = np.clip(normals @ light_dir, 0.0, 1.0)
        key = 0.25 + 0.75 * _smoothstep(key)

        base = self.color_rgb[self.draw_idx]
        light_rgb = np.array(_hex_rgb(self.opts.light_color), dtype=float)
        # Screen-like fill avoids washing dark colours into flat grey.
        fill = np.clip(self.opts.ambient_light + self.opts.key_light * key, 0.0, 1.0)
        lit = 1.0 - (1.0 - base) * (1.0 - fill[:, None] * light_rgb[None, :])
        lit *= (0.84 + 0.16 * key[:, None])
        return np.clip(lit, 0.0, 1.0), np.clip(visibility, 0.0, 1.0)

    # -- figure scaffolding ------------------------------------------------ #
    def _build_2d(self):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Rectangle

        o = self.opts
        w_in, h_in = o.width / o.dpi, o.height / o.dpi
        fig = plt.figure(figsize=(w_in, h_in), dpi=o.dpi)
        fig.patch.set_facecolor(o.bg)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(o.bg)
        ax.set_aspect("equal")
        ax.axis("off")

        margin = 0.08 * max(self.size[0], self.size[1], 1.0)
        # Aspect-correct limits so equal aspect never clips.
        xr = self.size[0] + 2 * margin
        yr = self.size[1] + 2 * margin
        view_aspect = h_in / w_in
        if yr / xr < view_aspect:
            yr = xr * view_aspect
        else:
            xr = yr / view_aspect
        cx, cy = self.center[0], self.center[1]
        ax.set_xlim(cx - xr / 2, cx + xr / 2)
        ax.set_ylim(cy - yr / 2, cy + yr / 2)

        self._draw_grid_2d(ax)

        draw_seg = self.seg[self.draw_idx][:, :, :2]
        trav_seg = self.seg[self.trav_idx][:, :, :2]

        # Low-opacity history, a crisper highlight pass for the newest layers,
        # then the active tip segment and tool-head. This keeps dense parts
        # readable instead of collapsing into a glowing blob.
        accent = self.cmap(0.82)
        self.glow1 = self.glow2 = None
        if self.use_glow:
            self.glow2 = LineCollection(draw_seg, linewidths=o.linewidth * 3.2,
                                        capstyle="round", joinstyle="round", zorder=3)
            self.glow1 = LineCollection(draw_seg, linewidths=o.linewidth * 1.8,
                                        capstyle="round", joinstyle="round", zorder=4)
        self.trav_lc = LineCollection(trav_seg, linewidths=o.linewidth * 0.55,
                                      linestyles="dashed", zorder=2)
        self.draw_lc = LineCollection(draw_seg, linewidths=o.linewidth,
                                      capstyle="round", joinstyle="round", zorder=5)
        self.highlight_lc = LineCollection(draw_seg, linewidths=o.linewidth * 1.15,
                                           capstyle="round", joinstyle="round", zorder=5.5)
        self.active_lc = LineCollection([[[0, 0], [0, 0]]],
                                        linewidths=o.linewidth * 1.45,
                                        capstyle="round", zorder=6)
        for c in (self.glow2, self.glow1, self.trav_lc, self.draw_lc, self.highlight_lc, self.active_lc):
            if c is not None:
                ax.add_collection(c)

        # Persistent RGBA buffers (mutate the alpha column each frame).
        nd = len(self.draw_idx)
        self.draw_rgba = np.ones((nd, 4)); self.draw_rgba[:, :3] = self.color_rgb[self.draw_idx]
        self.highlight_rgba = self.draw_rgba.copy()
        self.highlight_rgba[:, :3] = np.clip(self.highlight_rgba[:, :3] * 0.75 + 0.25, 0.0, 1.0)
        self.glow1_rgba = self.draw_rgba.copy()
        self.glow2_rgba = self.draw_rgba.copy()
        self.trav_rgba = np.zeros((len(self.trav_idx), 4))
        self.trav_rgba[:, :3] = np.array(_hex_rgb(o.travel_color))
        self.draw_end = self.cum_end[self.draw_idx]
        self.trav_end = self.cum_end[self.trav_idx]
        self.draw_mid_z = self.seg_mid_z[self.draw_idx]

        # Tool-head: halo + mid ring + hot core.
        self.th_halo, = ax.plot([], [], "o", ms=o.linewidth * 8.5, mfc=accent,
                                mec="none", alpha=0.12, zorder=7)
        self.th_mid, = ax.plot([], [], "o", ms=o.linewidth * 4.6, mfc=accent,
                               mec="none", alpha=0.38, zorder=8)
        self.th_core, = ax.plot([], [], "o", ms=o.linewidth * 2.15, mfc="white",
                                mec="none", alpha=0.95, zorder=9)

        self._build_overlay(ax, fig)
        self.fig, self.ax = fig, ax
        self._artists = [a for a in (self.glow2, self.glow1, self.trav_lc,
                         self.draw_lc, self.highlight_lc, self.active_lc, self.th_halo, self.th_mid,
                         self.th_core, self.bar_fill, self.txt_title, self.txt_stat,
                         self.txt_dims) if a is not None]
        return fig

    def _draw_grid_2d(self, ax):
        o = self.opts
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        step = _nice_step(max(self.size[0], self.size[1], 1.0))
        gx0 = math.floor(x0 / step) * step
        gy0 = math.floor(y0 / step) * step
        grid_c = _mix(o.bg, "#8fa3c8", 0.10)
        for gx in np.arange(gx0, x1 + step, step):
            ax.plot([gx, gx], [y0, y1], color=grid_c, lw=0.6, zorder=1)
        for gy in np.arange(gy0, y1 + step, step):
            ax.plot([x0, x1], [gy, gy], color=grid_c, lw=0.6, zorder=1)
        # Build-plate footprint.
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((self.lo[0], self.lo[1]), self.size[0], self.size[1],
                     fill=False, ec=_mix(o.bg, "#8fa3c8", 0.22), lw=1.0, zorder=1))

    def _build_overlay(self, ax, fig):
        import matplotlib.patheffects as pe
        from matplotlib.patches import FancyBboxPatch
        o = self.opts
        fg = _mix(o.bg, "#ffffff", 0.85)
        dim = _mix(o.bg, "#ffffff", 0.5)
        title = o.title or os.path.basename(o.input or "G-code")
        self.txt_title = ax.text(0.03, 0.955, title, transform=ax.transAxes,
                                 color=fg, fontsize=15, fontweight="bold",
                                 family="monospace", va="top", ha="left", zorder=10,
                                 path_effects=[pe.withStroke(linewidth=3, foreground=o.bg)])
        self.txt_stat = ax.text(0.97, 0.955, "", transform=ax.transAxes,
                                color=self.cmap(0.8), fontsize=13, family="monospace",
                                va="top", ha="right", zorder=10,
                                path_effects=[pe.withStroke(linewidth=3, foreground=o.bg)])
        dims = f"{self.size[0]:.0f} x {self.size[1]:.0f} x {self.size[2]:.0f} {self.units}"
        self.txt_dims = ax.text(0.03, 0.045, dims, transform=ax.transAxes,
                                color=dim, fontsize=11, family="monospace",
                                va="bottom", ha="left", zorder=10)
        # Progress bar.
        bx, by, bw, bh = 0.03, 0.028, 0.94, 0.007
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, transform=ax.transAxes,
                     boxstyle="round,pad=0,rounding_size=0.004",
                     fc=_mix(o.bg, "#ffffff", 0.10), ec="none", zorder=9))
        self.bar_fill = FancyBboxPatch((bx, by), 1e-4, bh, transform=ax.transAxes,
                     boxstyle="round,pad=0,rounding_size=0.004",
                     fc=self.cmap(0.75), ec="none", zorder=10)
        ax.add_patch(self.bar_fill)
        self._bar = (bx, by, bw, bh)

    # -- per-frame update (2D) -------------------------------------------- #
    def _update_2d(self, frame: int):
        L = self._progress_length(frame)

        z_here = self._current_z(frame, L)
        layer_vis = self._layer_visibility(z_here, self.draw_mid_z)
        top_vis = self._layer_highlight(z_here, self.draw_mid_z)
        da = self._history_alpha(self.draw_end, L)

        self.draw_rgba[:, 3] = da
        self.draw_lc.set_color(self.draw_rgba)
        self.highlight_rgba[:, 3] = np.clip(da * top_vis * self.opts.top_highlight, 0.0, 1.0)
        self.highlight_lc.set_color(self.highlight_rgba)
        if self.glow1 is not None:
            glow_alpha = da * top_vis
            self.glow1_rgba[:, 3] = glow_alpha * 0.045
            self.glow2_rgba[:, 3] = glow_alpha * 0.018
            self.glow1.set_color(self.glow1_rgba)
            self.glow2.set_color(self.glow2_rgba)

        self.trav_rgba[:, 3] = self._travel_alpha(self.trav_end, L)
        self.trav_lc.set_color(self.trav_rgba)

        # Active (partially drawn) segment + tool-head position.
        g = int(np.searchsorted(self.cum_end, L, side="right"))
        if g < self.N and self.total > 0:
            frac = (L - self.cum_start[g]) / self.seg_w[g]
            p0 = self.seg[g, 0, :2]
            p1 = self.seg[g, 1, :2]
            tip = p0 + np.clip(frac, 0, 1) * (p1 - p0)
            self.active_lc.set_segments([[p0, tip]])
            col = np.array(list(self.color_rgb[g]) + [1.0])
            if self.is_travel[g]:
                col = np.array(list(_hex_rgb(self.opts.travel_color)) + [self.opts.travel_alpha])
            self.active_lc.set_color([_brighten(col, 0.55)])
        else:
            tip = self.seg[-1, 1, :2]
            self.active_lc.set_segments([[tip, tip]])

        for h in (self.th_halo, self.th_mid, self.th_core):
            h.set_data([tip[0]], [tip[1]])

        # Overlay.
        pct = 0.0 if self.total == 0 else min(L / self.total, 1.0)
        self.txt_stat.set_text(
            f"{pct*100:4.0f}%   {self.operation_name.upper()}   Z {z_here:6.2f} {self.units}"
        )
        bx, by, bw, bh = self._bar
        self.bar_fill.set_width(max(bw * pct, 1e-4))
        return self._artists

    # -- 3D ---------------------------------------------------------------- #
    def _build_3d(self):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        o = self.opts
        fig = plt.figure(figsize=(o.width / o.dpi, o.height / o.dpi), dpi=o.dpi)
        fig.patch.set_facecolor(o.bg)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.0, 0.0, 1.0, 1.0])  # fill the figure; kills default margins
        ax.set_facecolor(o.bg)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((0, 0, 0, 0))
            pane.line.set_color((0, 0, 0, 0))
        ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

        span = max(float(self.size.max()), 1.0)
        margin = 0.07 * span
        ax.set_xlim(self.lo[0] - margin, self.hi[0] + margin)
        ax.set_ylim(self.lo[1] - margin, self.hi[1] + margin)
        ax.set_zlim(self.lo[2] - margin, self.hi[2] + margin)
        # Keep very flat first layers readable instead of collapsing the 3D box.
        camera_aspect = np.maximum(self.size, 0.06 * span)
        try:
            ax.set_box_aspect(camera_aspect, zoom=o.zoom)
        except TypeError:
            try:
                ax.set_box_aspect(camera_aspect)
            except Exception:
                pass

        if getattr(o, "ground", 0.0):
            self._draw_ground_3d(ax)

        draw_seg = self.seg[self.draw_idx]
        trav_seg = self.seg[self.trav_idx]
        self.draw_lc = Line3DCollection(draw_seg, linewidths=o.linewidth)
        self.highlight_lc = Line3DCollection(draw_seg, linewidths=o.linewidth * 1.18)
        self.glow1 = Line3DCollection(draw_seg, linewidths=o.linewidth * 2.0)             if self.use_glow else None
        self.trav_lc = Line3DCollection(trav_seg, linewidths=o.linewidth * 0.5,
                                        linestyles="dashed")
        self.active_lc = Line3DCollection([np.zeros((2, 3))],
                                          linewidths=o.linewidth * 1.45)
        if self.glow1 is not None:
            ax.add_collection3d(self.glow1)
        ax.add_collection3d(self.trav_lc)
        ax.add_collection3d(self.draw_lc)
        ax.add_collection3d(self.highlight_lc)
        ax.add_collection3d(self.active_lc)

        nd = len(self.draw_idx)
        lit_rgb, self.depth_visibility = self._three_d_lighting()
        self.draw_rgba = np.ones((nd, 4)); self.draw_rgba[:, :3] = lit_rgb
        self.highlight_rgba = self.draw_rgba.copy()
        self.highlight_rgba[:, :3] = np.clip(self.highlight_rgba[:, :3] * 0.68 + 0.32, 0.0, 1.0)
        self.glow1_rgba = self.draw_rgba.copy()
        self.trav_rgba = np.zeros((len(self.trav_idx), 4))
        self.trav_rgba[:, :3] = np.array(_hex_rgb(o.travel_color))
        self.draw_end = self.cum_end[self.draw_idx]
        self.trav_end = self.cum_end[self.trav_idx]
        self.draw_mid_z = self.seg_mid_z[self.draw_idx]

        self.th_core, = ax.plot([], [], [], "o", ms=o.linewidth * 2.7,
                                mfc="white", mec=self.cmap(0.85))
        self._build_overlay_fig(fig)
        self.fig, self.ax = fig, ax
        return fig

    def _draw_ground_3d(self, ax):
        """A faint grid + plate footprint on the base plane so the model reads
        as sitting on a build surface instead of floating in a void."""
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        o = self.opts
        g = float(o.ground)
        z0 = self.lo[2]
        span = max(self.size[0], self.size[1], 1.0)
        pad = 0.10 * span
        x0, x1 = self.lo[0] - pad, self.hi[0] + pad
        y0, y1 = self.lo[1] - pad, self.hi[1] + pad
        step = _nice_step(span)
        line_c = _mix(o.bg, "#8fb0e0", 0.14)
        segs = []
        gx = math.floor(x0 / step) * step
        while gx <= x1:
            segs.append([[gx, y0, z0], [gx, y1, z0]]); gx += step
        gy = math.floor(y0 / step) * step
        while gy <= y1:
            segs.append([[x0, gy, z0], [x1, gy, z0]]); gy += step
        if segs:
            grid = Line3DCollection(segs, colors=[line_c + (0.35 * g,)] * len(segs),
                                    linewidths=0.6, zorder=0)
            ax.add_collection3d(grid)
        # brighter plate outline around the actual footprint
        plate_c = _mix(o.bg, "#a9c6f5", 0.32)
        outline = [[[self.lo[0], self.lo[1], z0], [self.hi[0], self.lo[1], z0],
                    [self.hi[0], self.hi[1], z0], [self.lo[0], self.hi[1], z0],
                    [self.lo[0], self.lo[1], z0]]]
        ax.add_collection3d(Line3DCollection(outline, colors=[plate_c + (0.5 * g,)],
                                             linewidths=1.0, zorder=0))

    def _build_overlay_fig(self, fig):
        """Figure-level overlay (title, stat, dimensions, progress bar) drawn on a
        transparent full-figure axes so 3D gets the same polish as 2D."""
        import matplotlib.patheffects as pe
        from matplotlib.patches import FancyBboxPatch
        o = self.opts
        fg = _mix(o.bg, "#ffffff", 0.85)
        dim = _mix(o.bg, "#ffffff", 0.5)

        ov = fig.add_axes([0, 0, 1, 1], zorder=20)
        ov.set_axis_off()
        ov.patch.set_alpha(0.0)
        ov.set_xlim(0, 1)
        ov.set_ylim(0, 1)
        self.overlay_ax = ov

        title = o.title or os.path.basename(o.input or "G-code")
        self.txt_title = ov.text(0.03, 0.955, title, transform=ov.transAxes,
                                 color=fg, fontsize=15, fontweight="bold",
                                 family="monospace", va="top", ha="left",
                                 path_effects=[pe.withStroke(linewidth=3, foreground=o.bg)])
        self.txt_stat = ov.text(0.97, 0.955, "", transform=ov.transAxes,
                                color=self.cmap(0.8), fontsize=13, family="monospace",
                                va="top", ha="right",
                                path_effects=[pe.withStroke(linewidth=3, foreground=o.bg)])
        dims = f"{self.size[0]:.0f} x {self.size[1]:.0f} x {self.size[2]:.0f} {self.units}"
        self.txt_dims = ov.text(0.03, 0.045, dims, transform=ov.transAxes,
                                color=dim, fontsize=11, family="monospace",
                                va="bottom", ha="left")
        bx, by, bw, bh = 0.03, 0.028, 0.94, 0.007
        ov.add_patch(FancyBboxPatch((bx, by), bw, bh, transform=ov.transAxes,
                     boxstyle="round,pad=0,rounding_size=0.004",
                     fc=_mix(o.bg, "#ffffff", 0.10), ec="none"))
        self.bar_fill = FancyBboxPatch((bx, by), 1e-4, bh, transform=ov.transAxes,
                     boxstyle="round,pad=0,rounding_size=0.004",
                     fc=self.cmap(0.75), ec="none")
        ov.add_patch(self.bar_fill)
        self._bar = (bx, by, bw, bh)

    def _update_3d(self, frame: int):
        L = self._progress_length(frame)
        z_here = self._current_z(frame, L)
        layer_vis = self._layer_visibility(z_here, self.draw_mid_z)
        top_vis = self._layer_highlight(z_here, self.draw_mid_z)
        visible = (self.draw_end <= L).astype(float)
        body_alpha = visible * self.opts.body_opacity * self.depth_visibility
        # Keep the body persistent once deposited. A modest layer factor gives
        # depth without making old extrusion disappear.
        self.draw_rgba[:, 3] = np.clip(body_alpha * (0.82 + 0.18 * layer_vis), 0.0, 1.0)
        self.draw_lc.set_color(self.draw_rgba)
        self.highlight_rgba[:, 3] = np.clip(
            visible * top_vis * self.opts.top_highlight * self.depth_visibility,
            0.0,
            1.0,
        )
        self.highlight_lc.set_color(self.highlight_rgba)
        if self.glow1 is not None:
            self.glow1_rgba[:, 3] = visible * top_vis * self.depth_visibility * 0.028
            self.glow1.set_color(self.glow1_rgba)
        self.trav_rgba[:, 3] = self._travel_alpha(self.trav_end, L)
        self.trav_lc.set_color(self.trav_rgba)

        g = int(np.searchsorted(self.cum_end, L, side="right"))
        if g < self.N and self.total > 0:
            frac = (L - self.cum_start[g]) / self.seg_w[g]
            start = self.seg[g, 0]
            tip = start + np.clip(frac, 0, 1) * (self.seg[g, 1] - start)
            self.active_lc.set_segments([[start, tip]])
            active_color = self.color_rgb[g] if not self.is_travel[g] else _hex_rgb(self.opts.travel_color)
            self.active_lc.set_color([tuple(_brighten(np.array(list(active_color) + [1.0]), 0.5)[:3]) + (1.0,)])
        else:
            tip = self.seg[-1, 1]
            self.active_lc.set_segments([[tip, tip]])
        self.th_core.set_data_3d([tip[0]], [tip[1]], [tip[2]])

        if self.opts.rotate:
            self.ax.view_init(elev=self.opts.elev,
                              azim=self.opts.azim + 360.0 * frame / max(self.frames - 1, 1))
        pct = 0.0 if self.total == 0 else min(L / self.total, 1.0)
        self.txt_stat.set_text(
            f"{pct*100:4.0f}%   {self.operation_name.upper()}   Z {z_here:6.2f} {self.units}"
        )
        bx, by, bw, bh = self._bar
        self.bar_fill.set_width(max(bw * pct, 1e-4))
        return []

    # -- public render ----------------------------------------------------- #
    def render(self):
        import matplotlib
        if not self.opts.preview:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        is3d = self.opts.mode == "3d"
        fig = self._build_3d() if is3d else self._build_2d()
        update = self._update_3d if is3d else self._update_2d
        o = self.opts

        # ---- single still frame ---------------------------------------- #
        if o.still is not None:
            frame = int(round(np.clip(o.still, 0, 1) * max(self.draw_frames - 1, 0)))
            update(frame)
            fig.set_dpi(o.dpi * o.supersample)
            rgb = self._frame_rgb(fig)
            out = o.output or "gcode_still.png"
            from PIL import Image
            Image.fromarray(rgb).save(out)
            print(f"[ok] saved still -> {out}  ({rgb.shape[1]}x{rgb.shape[0]})")
            return out

        # ---- interactive preview (no bloom/SSAA) ----------------------- #
        if o.preview:
            from matplotlib.animation import FuncAnimation
            self._anim = FuncAnimation(fig, update, frames=self.frames,
                                       interval=1000 / o.fps, blit=not is3d,
                                       cache_frame_data=False)
            plt.show()
            return None

        # ---- high-quality frame-by-frame render ------------------------ #
        out = o.output or "gcode_animation.mp4"
        self._render_hq(fig, update, out)
        return out

    # -- HQ frame pipeline: supersample -> bloom -> downscale ------------- #
    def _target_wh(self):
        # x264 yuv420p needs even dimensions.
        return (self.opts.width - self.opts.width % 2,
                self.opts.height - self.opts.height % 2)

    def _frame_rgb(self, fig):
        """Draw the figure, apply bloom, downscale, and sharpen."""
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        if self.opts.bloom:
            rgb = self._bloom(rgb)
        tw, th = self._target_wh()
        from PIL import Image, ImageFilter
        img = Image.fromarray(rgb)
        if img.size != (tw, th):
            img = img.resize((tw, th), Image.LANCZOS)
        if self.opts.sharpen > 0:
            img = img.filter(
                ImageFilter.UnsharpMask(
                    radius=1.0,
                    percent=int(100 * self.opts.sharpen),
                    threshold=2,
                )
            )
        rgb = np.asarray(img)[:, :, :3]
        rgb = self._apply_vignette(rgb)
        return np.ascontiguousarray(rgb)

    def _apply_vignette(self, rgb):
        """Gentle radial corner-darkening for depth and focus. The centre stays
        untouched; only the outer field falls off (mask cached per resolution)."""
        strength = getattr(self.opts, "vignette", 0.0) or 0.0
        if strength <= 0.0:
            return rgb
        h, w = rgb.shape[:2]
        if getattr(self, "_vig_shape", None) != (h, w):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - (w - 1) / 2.0) / (w / 2.0)
            ny = (yy - (h - 1) / 2.0) / (h / 2.0)
            r = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)   # 0 centre .. 1 corner
            edge = np.clip((r - 0.32) / 0.68, 0.0, 1.0)       # inner 32% untouched
            self._vig = (edge * edge).astype(np.float32)
            self._vig_shape = (h, w)
        factor = (1.0 - strength * self._vig)[..., None]
        return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def _bloom(self, rgb_u8):
        """Multi-scale gaussian bloom. Blur runs on a downscaled bright layer."""
        from scipy.ndimage import gaussian_filter
        from PIL import Image
        o = self.opts
        img = rgb_u8.astype(np.float32) / 255.0
        H, W = img.shape[:2]
        lum = img.max(axis=2)
        t = o.bloom_threshold
        mask = np.clip((lum - t) / max(1e-6, 1.0 - t), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)  # soft-knee threshold
        bright = img * mask[..., None]

        # Downscale bright layer -> cheap blur -> upscale glow (bloom is low-freq).
        f = max(1, o.supersample)
        dw, dh = max(1, W // f), max(1, H // f)
        small = np.asarray(Image.fromarray((np.clip(bright, 0, 1) * 255).astype(np.uint8))
                           .resize((dw, dh), Image.BILINEAR)).astype(np.float32) / 255.0
        glow = np.zeros_like(small)
        for scale, wt in ((1.0, 0.5), (2.2, 0.32), (4.5, 0.18)):
            sigma = o.bloom_radius * scale
            for c in range(3):
                glow[..., c] += wt * gaussian_filter(small[..., c], sigma=sigma)
        glow_full = np.asarray(Image.fromarray((np.clip(glow, 0, 1) * 255).astype(np.uint8))
                               .resize((W, H), Image.BILINEAR)).astype(np.float32) / 255.0
        # Screen blending preserves fine line contrast better than raw addition.
        glow_full = np.clip(o.bloom_strength * glow_full, 0.0, 1.0)
        out = 1.0 - (1.0 - img) * (1.0 - glow_full)
        return (out * 255.0).astype(np.uint8)

    def _render_hq(self, fig, update, out):
        o = self.opts
        fig.set_dpi(o.dpi * o.supersample)
        tw, th = self._target_wh()
        ext = os.path.splitext(out)[1].lower()
        n = self.frames
        ss_note = f", SSAA x{o.supersample}" if o.supersample > 1 else ""
        bl_note = ", bloom" if o.bloom else ""
        print(f"[..] rendering {n} frames @ {tw}x{th}{ss_note}{bl_note} -> {out}")

        def tick(i):
            if i % max(n // 50, 1) == 0 or i == n - 1:
                sys.stdout.write(f"\r     {int(100*(i+1)/n):3d}%  frame {i+1}/{n}")
                sys.stdout.flush()

        if ext == ".gif":
            import imageio.v2 as imageio
            # imageio's writer encodes frames incrementally instead of retaining
            # the whole animation in a Python list.
            with imageio.get_writer(out, mode="I", duration=1000.0 / o.fps, loop=0) as writer:
                for i in range(n):
                    update(i)
                    writer.append_data(self._frame_rgb(fig))
                    tick(i)
        else:
            process = open_ffmpeg(out, tw, th, o.fps, o.crf)
            try:
                for i in range(n):
                    update(i)
                    try:
                        process.stdin.write(self._frame_rgb(fig).tobytes())
                    except BrokenPipeError:
                        break
                    tick(i)
            finally:
                finish_ffmpeg(process, out)
        sys.stdout.write("\n")
        size = os.path.getsize(out) / 1e6 if os.path.exists(out) else 0.0
        print(f"[ok] saved -> {out}  ({size:.1f} MB)")


# --------------------------------------------------------------------------- #
#  Small colour helpers
# --------------------------------------------------------------------------- #

def _hex_rgb(c):
    from matplotlib.colors import to_rgb
    return to_rgb(c)


def _mix(a, b, t):
    from matplotlib.colors import to_rgb
    ra, rb = np.array(to_rgb(a)), np.array(to_rgb(b))
    return tuple(ra * (1 - t) + rb * t)


def _brighten(rgba, amt=0.45):
    out = rgba.copy()
    out[:3] = out[:3] * (1 - amt) + amt  # push toward white
    return out


def _nice_step(size):
    raw = size / 8.0
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


