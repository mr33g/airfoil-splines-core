"""Headless airfoil fitting, independent of Fusion and desktop UI frameworks."""
from .airfoil_processor import AirfoilProcessor
from .auto_fit import (
    AutoFitConfig,
    AutoFitResult,
    auto_fit_airfoil,
    auto_fit_config_for_bias,
    normal_error_metrics,
    project_closest_u,
)
from .bsp_exporter import export_bspline_to_bsp
from .bsp_importer import BSPModelData, load_bspline_from_bsp
from .data_loader import AirfoilData, load_airfoil_data, parse_airfoil_data
from .fixed_x import (
    DEFAULT_FIXED_X_DEGREE,
    DEFAULT_FIXED_X_KNOTS,
    DEFAULT_FIXED_X_POLES,
    FIXED_X_CHECK_PARAMETERS,
    FixedXConversion,
    convert_to_fixed_x,
    uniform_fixed_x_knots,
)
from .pso_prepare import (
    DEFAULT_PSO_MAX_POLES,
    DEFAULT_PSO_MAX_POLE_SPAN,
    DEFAULT_PSO_MIN_POLES,
    PSOConversion,
    convert_for_pso,
    refine_curve_for_pso,
)

__version__ = "0.6.0"
__all__ = [
    "AirfoilData",
    "AirfoilProcessor",
    "AutoFitConfig",
    "AutoFitResult",
    "BSPModelData",
    "FixedXConversion",
    "PSOConversion",
    "DEFAULT_FIXED_X_DEGREE",
    "DEFAULT_FIXED_X_KNOTS",
    "DEFAULT_FIXED_X_POLES",
    "FIXED_X_CHECK_PARAMETERS",
    "DEFAULT_PSO_MAX_POLES",
    "DEFAULT_PSO_MAX_POLE_SPAN",
    "DEFAULT_PSO_MIN_POLES",
    "auto_fit_airfoil",
    "auto_fit_config_for_bias",
    "convert_for_pso",
    "convert_to_fixed_x",
    "refine_curve_for_pso",
    "uniform_fixed_x_knots",
    "export_bspline_to_bsp",
    "load_airfoil_data",
    "load_bspline_from_bsp",
    "normal_error_metrics",
    "parse_airfoil_data",
    "project_closest_u",
]
