"""Geometric G3 checks with nonzero curvature derivative and unequal speeds."""
import unittest

import numpy as np
from scipy.interpolate import BSpline

from airfoil_splines_core.bspline_helper import compute_curvature_derivative_at_zero
from airfoil_splines_core.optimization.continuity_metrics import (
    curvature_derivative_value_and_cp_grad, start_derivative_weights,
)


class G3ContinuityTests(unittest.TestCase):
    def test_arc_derivative_is_invariant_to_speed_and_join_orientation(self):
        # r(t)=(t,t^2+t^3), t=speed*u. At t=0, kappa=2 and
        # d(kappa)/ds=6. Negative speed follows the other side of the
        # same smooth join outward: curvature reverses, its arc derivative
        # does not. A circle's zero derivative would hide the original bug.
        knots = np.array([0., 0., 0., 0., 1., 1., 1., 1.])
        for speed in (.4, 1., 2.3, -.7):
            cp = np.array([[0., 0.], [speed/3, 0.],
                           [2*speed/3, speed**2/3],
                           [speed, speed**2+speed**3]])
            curve = BSpline(knots, cp, 3)
            weights = start_derivative_weights(4, knots, 3, 3)
            with self.subTest(speed=speed):
                for w in (weights, None):
                    value, _ = curvature_derivative_value_and_cp_grad(cp, knots, 3, w)
                    self.assertAlmostEqual(value, 6., places=10)
                # Keep the public helper's original parameter semantics.
                self.assertAlmostEqual(compute_curvature_derivative_at_zero(cp, knots, 3),
                                       6*abs(speed), places=10)
                def curvature(u):
                    a, b = curve(u, nu=1), curve(u, nu=2)
                    return (a[0]*b[1]-a[1]*b[0])/np.linalg.norm(a)**3
                self.assertAlmostEqual(curvature(0), 2*np.sign(speed), places=10)
                h = 1e-6
                independent = (curvature(h)-curvature(-h))/(2*h*np.linalg.norm(curve(0, nu=1)))
                self.assertAlmostEqual(value, independent, places=7)

    def test_arc_gradient_matches_independent_curvature_differences(self):
        cp = np.array([[0., 0.], [.1, .3], [.4, .5], [.9, -.1]])
        knots = np.array([0., 0., 0., 0., 1., 1., 1., 1.])
        weights = start_derivative_weights(4, knots, 3, 3)
        _, gradient = curvature_derivative_value_and_cp_grad(cp, knots, 3, weights)

        def independent(points):
            curve = BSpline(knots, points, 3)
            def curvature(u):
                a, b = curve(u, nu=1), curve(u, nu=2)
                return (a[0]*b[1]-a[1]*b[0])/np.linalg.norm(a)**3
            h = 1e-5
            return (curvature(h)-curvature(-h))/(2*h*np.linalg.norm(curve(0, nu=1)))

        expected = np.zeros_like(cp)
        for index in np.ndindex(cp.shape):
            plus, minus = cp.copy(), cp.copy()
            plus[index] += 1e-5
            minus[index] -= 1e-5
            expected[index] = (independent(plus)-independent(minus))/2e-5
        np.testing.assert_allclose(gradient, expected, rtol=2e-5, atol=2e-5)
