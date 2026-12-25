"""Training-only boundary-window reconstruction for GliZNet (ModernELECTRA §3.4)."""

from .config import WindowArgs
from .module import BoundaryWindowReconstruction
from .sampling import MAX_WIDTH, MIN_WIDTH, Windows, eligible_positions, sample_windows

__all__ = [
    "MAX_WIDTH",
    "MIN_WIDTH",
    "BoundaryWindowReconstruction",
    "WindowArgs",
    "Windows",
    "eligible_positions",
    "sample_windows",
]
