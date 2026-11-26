"""Experimental curvature-preserving first-stage fitting (opt-in).

This API does not replace BSplineProcessor or certify aesthetic curvature.
"""
from .api import CurvatureFitOptions, CurvatureFitResult, fit_curvature_preserving, refine_reference

__all__ = ['CurvatureFitOptions', 'CurvatureFitResult', 'fit_curvature_preserving', 'refine_reference']
