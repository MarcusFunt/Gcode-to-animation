from __future__ import annotations

import pytest

from gcode_animation.timing import FrameTiming


def test_duration_is_drawing_time_and_hold_is_additional():
    timing = FrameTiming.create(fps=10, draw_seconds=1.0, hold_seconds=0.5)
    assert timing.draw_frames == 10
    assert timing.hold_frames == 5
    assert timing.total_frames == 15
    assert timing.progress(0) == 0.0
    assert timing.progress(8) == pytest.approx(8 / 9)
    assert timing.progress(9) == 1.0
    assert timing.progress(14) == 1.0


def test_zero_hold_still_reaches_completion_on_final_frame():
    timing = FrameTiming.create(fps=30, draw_seconds=1.0, hold_seconds=0.0)
    assert timing.total_frames == 30
    assert timing.progress(timing.total_frames - 1) == 1.0
