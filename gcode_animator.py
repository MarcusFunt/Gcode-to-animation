#!/usr/bin/env python3
"""Compatibility entry point for the packaged G-code animator."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gcode_animation import FrameTiming, ParseResult, parse_gcode  # noqa: E402,F401
from gcode_animation.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
