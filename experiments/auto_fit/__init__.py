"""Experimental automatic exact-G2/G3 B-spline fitter prototype."""
from .solver import (
    CompactAirfoilModel,
    fit_fixed_poles,
    invert_x,
    invert_x_bisection,
    project_closest_u,
)
from .diagnostics import (
    estimate_input_noise,
    evaluate_fit_diagnostics,
    nose_continuity_metrics,
    save_bsp,
)
from .adaptive import AutoFitConfig, AutoFitResult, auto_fit_airfoil

__all__ = [
    "AutoFitConfig",
    "AutoFitResult",
    "CompactAirfoilModel",
    "auto_fit_airfoil",
    "estimate_input_noise",
    "evaluate_fit_diagnostics",
    "fit_fixed_poles",
    "invert_x",
    "invert_x_bisection",
    "nose_continuity_metrics",
    "save_bsp",
]
