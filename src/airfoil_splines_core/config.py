"""Central project configuration constants.

This module gathers default numeric parameters and tunable hyper-parameters
used across the airfoil processing library so they live in one place.
Import these values instead of hard-coding magic numbers inside
numerical algorithms. Application defaults live in the consumers.
"""
from __future__ import annotations

# B-spline settings
MIN_CP_NEIGHBOR_DISTANCE: float = 1.0e-3

# Minimum Euclidean distance from the computed leading edge to neighboring
# original input points, as a fraction of chord length (1e-3 = 0.1%).
# Closer original points are discarded; the computed LE is always retained.
# Applies without input repaneling. Zero disables pruning except exact duplicates.
INPUT_LE_MIN_DISTANCE: float = 1.0e-3

# ---- Sampling & Debugging -----------------------------------------------
NUM_POINTS_CURVE_ERROR: int = 35000

# Input repaneling samples normalized fit data from the temporary cubic spline
# used to locate the true leading edge. The non-repaneled normalized input is
# kept for display and final error reporting.
ENABLE_INPUT_REPANELING: bool = True
INPUT_REPANEL_POINTS_PER_SURFACE: int = 51
INPUT_REPANEL_LE_BUNCH: float = 0.85
INPUT_REPANEL_TE_BUNCH: float = 0.30

# Number of points used for trailing edge vector calculations
# Higher numbers provide more robust tangent estimates but may be less sensitive to local geometry
DEFAULT_TE_VECTOR_POINTS: int = 2

# Soft TE handle quality penalty. It gently prefers the last free control point
# to form a reasonable handle direction and length with the trailing edge.
ENABLE_SOFT_TE_HANDLE_QUALITY: bool = True
DEFAULT_TE_HANDLE_QUALITY_WEIGHT: float = 0.05
TE_HANDLE_MIN_LENGTH: float = 0.040
TE_HANDLE_SHORT_LENGTH_WEIGHT: float = 0.25

# Debug and logging settings
DEBUG_WORKER_LOGGING: bool = False  # Enable detailed debug logging for worker/processing operations
