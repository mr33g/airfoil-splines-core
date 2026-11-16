"""Headless airfoil fitting, independent of Fusion and desktop UI frameworks."""
from .bspline_processor import BSplineProcessor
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

__version__ = "0.5.0"
__all__ = [
    "AirfoilData",
    "AirfoilProcessor",
    "BSPModelData",
    "BSplineProcessor",
    "FitResult",
    "FitAttempt",
    "FitRecovery",
    "FixedXConversion",
    "DEFAULT_FIXED_X_DEGREE",
    "DEFAULT_FIXED_X_KNOTS",
    "DEFAULT_FIXED_X_POLES",
    "FIXED_X_CHECK_PARAMETERS",
    "convert_to_fixed_x",
    "uniform_fixed_x_knots",
    "export_bspline_to_bsp",
    "load_airfoil_data",
    "load_bspline_from_bsp",
    "parse_airfoil_data",
    "fit_with_recovery",
]

from airfoil_splines_core.airfoil_processor import AirfoilProcessor
from airfoil_splines_core.bsp_exporter import export_bspline_to_bsp

from .fit_result import FitResult
from .fit_recovery import FitAttempt, FitRecovery, fit_with_recovery
