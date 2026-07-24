from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameTiming:
    fps: int
    draw_seconds: float
    hold_seconds: float
    draw_frames: int
    hold_frames: int
    total_frames: int

    @classmethod
    def create(cls, fps: int, draw_seconds: float, hold_seconds: float) -> "FrameTiming":
        if fps <= 0:
            raise ValueError("fps must be positive")
        if draw_seconds < 0 or hold_seconds < 0:
            raise ValueError("duration and hold must be non-negative")
        draw_frames = max(1, int(round(draw_seconds * fps)))
        hold_frames = int(round(hold_seconds * fps))
        return cls(fps, draw_seconds, hold_seconds, draw_frames, hold_frames,
                   draw_frames + hold_frames)

    def progress(self, frame: int) -> float:
        """Return exact [0,1] drawing progress for a zero-based frame index."""
        if self.draw_frames <= 1:
            return 1.0
        if frame >= self.draw_frames - 1:
            return 1.0
        return float(np.clip(frame / (self.draw_frames - 1), 0.0, 1.0))
