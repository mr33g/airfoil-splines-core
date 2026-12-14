"""Unit tests for post-fit geometry-preserving Boehm PSO preparation."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.interpolate import BSpline

from airfoil_splines_core import (
    AutoFitConfig,
    DEFAULT_PSO_MAX_POLES,
    DEFAULT_PSO_MAX_POLE_SPAN,
    DEFAULT_PSO_MIN_POLES,
    PSOConversion,
    auto_fit_airfoil,
    convert_for_pso,
    export_bspline_to_bsp,
    load_bspline_from_bsp,
    refine_curve_for_pso,
)
from airfoil_splines_core.auto_fit import CompactAirfoilModel, nose_continuity_metrics


def _clustered_single_span_curves() -> tuple[BSpline, BSpline]:
    """Build exact-G3 degree-5 6-pole curves with clustered upper interior poles."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 41)))
    dummy = np.column_stack((x, np.zeros_like(x)))
    model = CompactAirfoilModel(
        (dummy, dummy), (6, 6), degree=5, continuity=3, min_spacing_fraction=0.0
    )
    # Cluster upper interior x around ~0.63 / 0.65 (max_span > 0.55) while keeping exact G3 at LE
    z = np.array([
        np.log(0.011),
        1.7,
        -2.5, 0.55, 0.02,
        0.95, 0.65,
        -2.0, -0.5, 0.4,
        -0.45, 0.12,
    ])
    u_c, l_c = model.curves(z)
    return u_c, l_c


class PsoPrepareTests(unittest.TestCase):
    def test_defaults(self):
        self.assertAlmostEqual(DEFAULT_PSO_MAX_POLE_SPAN, 0.34)
        self.assertEqual(DEFAULT_PSO_MIN_POLES, 8)
        self.assertEqual(DEFAULT_PSO_MAX_POLES, 15)

    def test_single_span_six_pole_refinement_preserves_geometry_and_g3(self):
        upper, lower = _clustered_single_span_curves()
        orig_nose = nose_continuity_metrics((upper, lower))

        conv = convert_for_pso(upper, lower)
        self.assertIsInstance(conv, PSOConversion)
        self.assertTrue(conv.is_fitted())
        self.assertEqual(conv.source_poles, (6, 6))
        self.assertGreaterEqual(conv.poles[0], 8)
        self.assertGreaterEqual(conv.poles[1], 8)
        self.assertLessEqual(conv.max_pole_spans[0], DEFAULT_PSO_MAX_POLE_SPAN + 1e-12)
        self.assertLessEqual(conv.max_pole_spans[1], DEFAULT_PSO_MAX_POLE_SPAN + 1e-12)
        self.assertLess(conv.max_error_over_chord, 1e-14)

        # Clamped uniform knots preserved on single-span expansion
        for side_curve in conv.curves:
            m = len(side_curve.c) - side_curve.k - 1
            expected_knots = np.r_[
                np.zeros(side_curve.k + 1),
                np.linspace(0.0, 1.0, m + 2)[1:-1],
                np.ones(side_curve.k + 1),
            ]
            np.testing.assert_allclose(side_curve.t, expected_knots, atol=1e-15, rtol=0.0)

        new_nose = nose_continuity_metrics(conv.curves)
        self.assertAlmostEqual(
            new_nose["signed_curvature"][0], orig_nose["signed_curvature"][0], places=10
        )
        self.assertAlmostEqual(
            new_nose["signed_curvature"][1], orig_nose["signed_curvature"][1], places=10
        )
        self.assertAlmostEqual(
            new_nose["arc_curvature_derivative"][0],
            orig_nose["arc_curvature_derivative"][0],
            places=8,
        )
        self.assertAlmostEqual(
            new_nose["arc_curvature_derivative"][1],
            orig_nose["arc_curvature_derivative"][1],
            places=8,
        )
        self.assertLess(new_nose["relative_g2_mismatch"], 1e-12)
        self.assertLess(new_nose["relative_g3_mismatch"], 1e-12)

    def test_jx_gt3_fit_refines_to_nine_eight_and_respects_symmetric_flag(self):
        fixtures = Path(__file__).parent / "fixtures" / "auto_search_profiles.json"
        data = json.loads(fixtures.read_text(encoding="utf-8"))
        profile = data["profiles"]["JX-GT3-100"]
        upper_pts = np.asarray(profile["upper"], dtype=float)
        lower_pts = np.asarray(profile["lower"], dtype=float)

        fit = auto_fit_airfoil(upper_pts, lower_pts, AutoFitConfig())
        self.assertTrue(fit.is_fitted())
        self.assertEqual(fit.poles, (6, 6))

        asym = convert_for_pso(fit.upper_curve, fit.lower_curve, allow_asymmetric=True)
        self.assertEqual(asym.poles, (9, 8))
        self.assertLess(asym.max_error_over_chord, 1e-14)
        self.assertLessEqual(asym.max_pole_spans[0], DEFAULT_PSO_MAX_POLE_SPAN + 1e-12)
        self.assertLessEqual(asym.max_pole_spans[1], DEFAULT_PSO_MAX_POLE_SPAN + 1e-12)

        sym = convert_for_pso(fit.upper_curve, fit.lower_curve, allow_asymmetric=False)
        self.assertEqual(sym.poles, (9, 9))
        self.assertLess(sym.max_error_over_chord, 1e-14)

    def test_multi_span_seven_pole_refinement_avoids_nose_crushing(self):
        knots = np.array([0.0] * 6 + [0.5] + [1.0] * 6, dtype=float)
        cp = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.011],
                [0.025, 0.024],
                [0.140, 0.048],
                [0.580, 0.062],
                [0.780, 0.032],
                [1.0, 0.0],
            ],
            dtype=float,
        )
        curve = BSpline(knots, cp, 5)
        refined = refine_curve_for_pso(curve, max_pole_span=0.34, min_poles=8, max_poles=12)

        self.assertEqual(len(refined.c), 9)
        interior = refined.t[refined.k + 1 : -refined.k - 1]
        np.testing.assert_allclose(interior, [0.25, 0.5, 0.75], atol=1e-14, rtol=0.0)
        self.assertGreater(float(refined.c[2, 0]), 0.005)
        self.assertTrue(np.all(np.diff(refined.c[:, 0]) >= -1e-12))

        u = np.linspace(0.0, 1.0, 1001)
        drift = float(np.max(np.linalg.norm(refined(u) - curve(u), axis=1)))
        self.assertLess(drift, 1e-14)

    def test_passthrough_when_already_within_target_or_at_max_poles(self):
        upper, lower = _clustered_single_span_curves()
        already = convert_for_pso(upper, lower)
        again = convert_for_pso(already.upper_curve, already.lower_curve)
        self.assertEqual(again.added_poles, (0, 0))
        self.assertEqual(again.poles, already.poles)
        self.assertLess(again.max_error_over_chord, 1e-15)

        twelve = refine_curve_for_pso(upper, max_pole_span=0.01, min_poles=12, max_poles=12)
        self.assertEqual(len(twelve.c), 12)
        unchanged = refine_curve_for_pso(twelve, max_pole_span=0.01, min_poles=8, max_poles=10)
        self.assertEqual(len(unchanged.c), 12)
        np.testing.assert_allclose(unchanged.c, twelve.c, atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(unchanged.t, twelve.t, atol=1e-15, rtol=0.0)

    def test_bsp_roundtrip(self):
        upper, lower = _clustered_single_span_curves()
        conv = convert_for_pso(upper, lower)

        with tempfile.TemporaryDirectory() as tmpdir:
            bsp_path = Path(tmpdir) / "pso_seed.bsp"
            ok = export_bspline_to_bsp(conv, "pso_test", str(bsp_path))
            self.assertTrue(ok)
            loaded = load_bspline_from_bsp(str(bsp_path))
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.airfoil_name, "pso_test")
            self.assertEqual(loaded.upper_degree, conv.degree_upper)
            self.assertEqual(loaded.lower_degree, conv.degree_lower)
            np.testing.assert_allclose(
                loaded.upper_control_points, conv.upper_control_points, atol=1e-15, rtol=0.0
            )
            np.testing.assert_allclose(
                loaded.lower_control_points, conv.lower_control_points, atol=1e-15, rtol=0.0
            )
            np.testing.assert_allclose(
                loaded.upper_knots, conv.upper_knot_vector, atol=1e-15, rtol=0.0
            )
            np.testing.assert_allclose(
                loaded.lower_knots, conv.lower_knot_vector, atol=1e-15, rtol=0.0
            )

    def test_validation_errors(self):
        upper, lower = _clustered_single_span_curves()

        with self.assertRaises(ValueError):
            refine_curve_for_pso(upper, max_pole_span=0.0)
        with self.assertRaises(ValueError):
            refine_curve_for_pso(upper, max_pole_span=1.5)
        with self.assertRaises(ValueError):
            refine_curve_for_pso(upper, min_poles=5)
        with self.assertRaises(ValueError):
            refine_curve_for_pso(upper, min_poles=9, max_poles=8)
        with self.assertRaises(ValueError):
            refine_curve_for_pso(upper, min_poles=True)  # type: ignore[arg-type]

        bad_non_monotone = BSpline(
            upper.t.copy(),
            np.array(
                [
                    [0.0, 0.0],
                    [0.0, 0.01],
                    [0.5, 0.04],
                    [0.3, 0.05],
                    [0.8, 0.03],
                    [1.0, 0.0],
                ]
            ),
            5,
        )
        with self.assertRaises(ValueError):
            refine_curve_for_pso(bad_non_monotone)

        bad_unclamped = BSpline(
            np.linspace(0.0, 1.0, len(upper.t)),
            upper.c.copy(),
            5,
        )
        with self.assertRaises(ValueError):
            convert_for_pso(bad_unclamped, lower)


if __name__ == "__main__":
    unittest.main()
