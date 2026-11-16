"""Numerical contracts for the paired fixed-x conversion."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq

from airfoil_splines_core.fixed_x import (
    DEFAULT_FIXED_X_DEGREE,
    DEFAULT_FIXED_X_KNOTS,
    DEFAULT_FIXED_X_POLES,
    FIXED_X_CHECK_PARAMETERS,
    convert_to_fixed_x,
    heights_at_x,
    uniform_fixed_x_knots,
)
from airfoil_splines_core import export_bspline_to_bsp, load_bspline_from_bsp


def features(curve, sign):
    """Independent derivative-root screen, including every knot span."""
    edges = np.unique(curve.t)
    grid = np.unique(np.concatenate([
        np.linspace(a, b, 2049) for a, b in zip(edges[:-1], edges[1:])
    ]))

    def values(u):
        velocity, acceleration, jerk = (
            curve(u, nu=order) for order in (1, 2, 3)
        )
        speed2 = np.sum(velocity * velocity, axis=-1)
        cross = (
            velocity[..., 0] * acceleration[..., 1]
            - velocity[..., 1] * acceleration[..., 0]
        )
        cross_derivative = (
            velocity[..., 0] * jerk[..., 1]
            - velocity[..., 1] * jerk[..., 0]
        )
        return (
            sign * (
                cross_derivative * speed2
                - 3 * cross * np.sum(velocity * acceleration, axis=-1)
            ),
            sign * cross,
        )

    result = []
    sampled = values(grid)
    for column in (0, 1):
        indices = np.flatnonzero(
            np.signbit(sampled[column][:-1])
            != np.signbit(sampled[column][1:])
        )
        roots = [
            brentq(
                lambda u: float(values(u)[column]),
                grid[index],
                grid[index + 1],
                xtol=1e-14,
                rtol=1e-14,
            )
            for index in indices
        ]
        result.append(sum(1e-12 < u < 1 - 1e-12 for u in roots))
    return tuple(result)


class FixedXTests(unittest.TestCase):
    def test_default_basis_is_degree_four_with_35_poles(self):
        self.assertEqual(DEFAULT_FIXED_X_DEGREE, 4)
        self.assertEqual(DEFAULT_FIXED_X_POLES, 35)
        self.assertEqual(
            len(DEFAULT_FIXED_X_KNOTS),
            DEFAULT_FIXED_X_POLES + DEFAULT_FIXED_X_DEGREE + 1,
        )
        np.testing.assert_array_equal(
            DEFAULT_FIXED_X_KNOTS[5:-5], np.arange(1, 31) / 31
        )

    def test_configurable_degree_and_pole_count_generate_uniform_knots(self):
        knots = np.r_[np.zeros(4), np.ones(4)]
        reference = [
            BSpline(
                knots,
                [[0., 0.], [0., sign * .03], [1 / 3, sign * .02], [1., 0.]],
                3,
            )
            for sign in (1., -1.)
        ]
        result = convert_to_fixed_x(*reference, degree=3, pole_count=12)
        self.assertEqual(result.pole_count, 12)
        np.testing.assert_array_equal(result.knots, uniform_fixed_x_knots(3, 12))

    def test_configurable_degree_and_pole_count_with_explicit_knots(self):
        knots = np.r_[np.zeros(4), np.ones(4)]
        x = np.array([0., 0., 1 / 3, 1.])
        y = np.array([0., .08 / 3, .16 / 3 + .001 / 3, .001])
        reference = [
            BSpline(knots, np.c_[x, sign * y], 3) for sign in (1., -1.)
        ]
        result = convert_to_fixed_x(*reference, degree=3, knots=knots)
        self.assertEqual(result.degree, 3)
        self.assertEqual(result.pole_count, 4)
        u = np.linspace(0., 1., 1003)
        for side in (0, 1):
            np.testing.assert_allclose(
                result.curve(side)(u), reference[side](u), atol=2e-13, rtol=0.
            )
            np.testing.assert_allclose(
                result.curve(side)(u)[:, 0], u**2, atol=2e-15, rtol=0.
            )

    def test_default_endpoints_exact_x_mapping_and_g2(self):
        knots = np.r_[np.zeros(4), np.ones(4)]
        x = np.array([0., 0., 1 / 3, 1.])
        y = np.array([0., .08 / 3, .16 / 3 + .001 / 3, .001])
        reference = [
            BSpline(knots, np.c_[x, sign * y], 3) for sign in (1., -1.)
        ]
        result = convert_to_fixed_x(*reference)
        self.assertLess(result.max_error_over_chord, 1e-13)
        self.assertEqual(result.pole_count, 35)
        self.assertEqual(result.ordinates[0, 1], -result.ordinates[1, 1])
        for side in (0, 1):
            curve = result.curve(side)
            np.testing.assert_allclose(
                curve(FIXED_X_CHECK_PARAMETERS)[:, 0],
                FIXED_X_CHECK_PARAMETERS**2,
                atol=1e-13,
                rtol=0.,
            )
            np.testing.assert_allclose(
                curve([0., 1.]), reference[side]([0., 1.]), atol=1e-15, rtol=0.
            )
            np.testing.assert_array_equal(curve.t, DEFAULT_FIXED_X_KNOTS)

        derivatives = [result.curve(side)(0., nu=1) for side in (0, 1)]
        accelerations = [result.curve(side)(0., nu=2) for side in (0, 1)]
        radii = [
            np.linalg.norm(derivative)**3
            / abs(
                derivative[0] * acceleration[1]
                - derivative[1] * acceleration[0]
            )
            for derivative, acceleration in zip(derivatives, accelerations)
        ]
        self.assertEqual(derivatives[0][0], 0.)
        self.assertEqual(derivatives[1][0], 0.)
        self.assertAlmostEqual(radii[0], radii[1], places=13)

    def test_result_exports_as_a_normal_bsp_representation(self):
        knots = np.r_[np.zeros(4), np.ones(4)]
        reference = [
            BSpline(
                knots,
                [[0., 0.], [0., sign * .03], [1 / 3, sign * .02], [1., 0.]],
                3,
            )
            for sign in (1., -1.)
        ]
        result = convert_to_fixed_x(*reference)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed_x.bsp"
            self.assertTrue(export_bspline_to_bsp(result, "fixed x", path))
            loaded = load_bspline_from_bsp(path)
        self.assertEqual(loaded.upper_degree, DEFAULT_FIXED_X_DEGREE)
        self.assertEqual(len(loaded.upper_control_points), DEFAULT_FIXED_X_POLES)
        np.testing.assert_array_equal(
            loaded.upper_control_points, result.upper_control_points
        )
        np.testing.assert_array_equal(loaded.lower_knots, result.knots)

    def test_saved_mh_hq_default_conversion_regression(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures" / "smooth_references.json").read_text()
        )
        expected_features = {
            "MH32": [(2, 1), (1, 1)],
            "HQ2512": [(0, 1), (3, 1)],
        }
        for name, entry in fixture["profiles"].items():
            with self.subTest(profile=name):
                references = [
                    BSpline(value["knots"], value["poles"], value["degree"])
                    for value in (entry["upper"], entry["lower"])
                ]
                result = convert_to_fixed_x(*references)
                self.assertLess(result.max_error_over_chord, 1.1e-5)
                for side, sign in enumerate((-1, 1)):
                    self.assertEqual(
                        features(result.curve(side), sign),
                        expected_features[name][side],
                    )

    def test_reference_x_inversion_against_scalar_solver(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures" / "smooth_references.json").read_text()
        )
        record = fixture["profiles"]["MH32"]["upper"]
        curve = BSpline(record["knots"], record["poles"], record["degree"])
        x = np.r_[0., np.geomspace(1e-14, 1e-3, 30), np.linspace(.01, 1., 71)]
        expected = [
            curve(
                0. if value == 0 else 1. if value == 1 else brentq(
                    lambda u: float(curve(u)[0]) - value,
                    0., 1., xtol=1e-15,
                )
            )[1]
            for value in x
        ]
        np.testing.assert_allclose(
            heights_at_x(curve, x), expected, atol=1e-13, rtol=0.
        )

    def test_rejects_invalid_knots_and_nonmonotone_reference(self):
        knots = np.r_[np.zeros(4), np.ones(4)]
        curve = BSpline(
            knots, [[0., 0.], [0., .03], [1 / 3, .03], [1., .001]], 3
        )
        with self.assertRaises(ValueError):
            convert_to_fixed_x(curve, curve, knots=DEFAULT_FIXED_X_KNOTS[:-1])
        with self.assertRaises(ValueError):
            convert_to_fixed_x(curve, curve, degree=3, pole_count=3)
        with self.assertRaises(ValueError):
            convert_to_fixed_x(curve, curve, degree=3, knots=knots, pole_count=5)
        invalid = BSpline(
            knots, [[0., 0.], [.6, .03], [.3, .03], [1., .001]], 3
        )
        with self.assertRaises(ValueError):
            convert_to_fixed_x(invalid, curve)


if __name__ == "__main__":
    unittest.main()
