"""Automatic single-stage exact-G2/G3 B-spline fitting for normalized airfoils."""
from .adaptive import (
    AutoFitConfig,
    AutoFitResult,
    auto_fit_airfoil,
    auto_fit_config_for_bias,
    auto_fit_config_for_pso,
)
from .diagnostics import (
    count_prominent_turns,
    estimate_input_noise,
    estimate_side_noise_ppm,
    evaluate_fit_diagnostics,
    geometric_values,
    normal_error_metrics,
    nose_continuity_metrics,
    systematic_residual_metrics,
)
from .solver import (
    CompactAirfoilModel,
    invert_x,
    invert_x_bisection,
    marsden_u_squared_abscissae,
    project_closest_u,
)

__all__ = [
    "AutoFitConfig",
    "AutoFitResult",
    "CompactAirfoilModel",
    "auto_fit_airfoil",
    "auto_fit_config_for_bias",
    "auto_fit_config_for_pso",
    "count_prominent_turns",
    "estimate_input_noise",
    "estimate_side_noise_ppm",
    "evaluate_fit_diagnostics",
    "geometric_values",
    "invert_x",
    "invert_x_bisection",
    "marsden_u_squared_abscissae",
    "normal_error_metrics",
    "nose_continuity_metrics",
    "project_closest_u",
    "systematic_residual_metrics",
]
