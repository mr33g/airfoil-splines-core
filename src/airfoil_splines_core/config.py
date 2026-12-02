"""Central configuration constants for airfoil-splines-core."""
from __future__ import annotations

# Minimum Euclidean distance from the computed leading edge to neighboring
# original input points, as a fraction of chord length (1e-3 = 0.1%).
# Closer original points are discarded; the computed LE is always retained.
INPUT_LE_MIN_DISTANCE: float = 1.0e-3

# Optional input repaneling defaults (disabled by default; auto_fit uses
# normalized original coordinates directly).
ENABLE_INPUT_REPANELING: bool = False
INPUT_REPANEL_POINTS_PER_SURFACE: int = 51
INPUT_REPANEL_LE_BUNCH: float = 0.85
INPUT_REPANEL_TE_BUNCH: float = 0.30

# Automatic degree-5 exact-G3 B-spline fitter defaults.
AUTO_FIT_DEGREE: int = 5
AUTO_FIT_CONTINUITY: int = 3
AUTO_FIT_TARGET_MAX_PPM: float = 100.0
AUTO_FIT_TARGET_RMS_PPM: float = 25.0
AUTO_FIT_MAX_POLES: int = 12
AUTO_FIT_ALLOW_ASYMMETRIC: bool = True
# Minimum spacing between adjacent control-point x positions as a fraction of
# uniform chordwise spacing (0.05 = loose clustering; ~0.35-0.50 = well-spread for PSO).
AUTO_FIT_MIN_SPACING_FRACTION: float = 0.4

# Noise-floor relaxation multipliers applied to estimated input coordinate noise.
AUTO_FIT_NOISE_MAX_MULTIPLIER: float = 3.5
AUTO_FIT_NOISE_RMS_MULTIPLIER: float = 1.25
AUTO_FIT_MIN_RELATIVE_IMPROVEMENT: float = 0.12

# Curvature-comb oscillation guard thresholds.
AUTO_FIT_AFT_TURN_PROMINENCE: float = 0.05
AUTO_FIT_MAX_TV_JUMP_RATIO: float = 1.65
AUTO_FIT_MAX_TV_JUMP_WITH_TURNS_RATIO: float = 1.30
AUTO_FIT_MAX_EXTRA_TURNS_TV_RATIO: float = 1.25
AUTO_FIT_GUARD_MIN_RMS_DROP: float = 0.25
AUTO_FIT_MAX_TE_CURVATURE_JUMP: float = 3.0
AUTO_FIT_GUARD_MAX_REF_MULTIPLIER: float = 4.0

# Leading-edge / forward-zone scale-invariant asinh(curvature) guard.
AUTO_FIT_FWD_X_MIN: float = 0.0005
AUTO_FIT_FWD_X_MAX: float = 0.15
AUTO_FIT_MAX_FWD_ASINH_EXCESS_TV: float = 0.20
AUTO_FIT_FWD_ASINH_MIN_JUMP: float = 0.15
