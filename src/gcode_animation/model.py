from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParseResult:
    """Normalized 3D-printer toolpath data.

    Geometry, extrusion, and feed rates are always normalized to millimetres
    and millimetres per minute, regardless of G20/G21 switches in the source.
    """

    seg: np.ndarray
    is_travel: np.ndarray
    feed: np.ndarray
    extrusion_delta: np.ndarray
    motion_code: np.ndarray
    uses_extrusion: bool
    units: str = "mm"
    source_units: str = "mm"

    @property
    def is_printing(self) -> np.ndarray:
        """Boolean mask for moves that deposit filament."""
        return ~self.is_travel
