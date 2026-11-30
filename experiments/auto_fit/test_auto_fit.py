"""Unit tests for the experimental automatic exact-G2/G3 B-spline fitter."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.interpolate import BSpline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from auto_fit import (
    AutoFitConfig,
    CompactAirfoilModel,
    auto_fit_airfoil,
    estimate_input_noise,
    invert_x,
    nose_continuity_metrics,
)


def _independent_nose_k_and_ks(curve: BSpline) -> tuple[float, float]:
    """Compute signed curvature and d(kappa)/ds at u=0 by independent forward differences."""
    def kappa(u: float) -> float:
        d1 = curve(u, nu=1)
        d2 = curve(u, nu=2)
        return float((d1[0] * d2[1] - d1[1] * d2[0]) / (np.linalg.norm(d1) ** 3))

    h = 1e-6
    k0 = kappa(0.0)
    k1 = kappa(h)
    k2 = kappa(2.0 * h)
    # 2nd-order one-sided derivative at u=0
    dk_du = (-3.0 * k0 + 4.0 * k1 - k2) / (2.0 * h)
    speed0 = float(np.linalg.norm(curve(0.0, nu=1)))
    return k0, dk_du / speed0


def _synthetic_g3_deg5_airfoil() -> tuple[tuple[BSpline, BSpline], tuple[np.ndarray, np.ndarray]]:
    """Construct a known cambered degree-5, 6-pole exact-G3 airfoil with lower inflection."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 81)))
    # Placeholder data with exact endpoints just to construct the model
    dummy_u = np.column_stack((x, np.zeros_like(x)))
    dummy_u[-1, 1] = 0.0002
    dummy_l = np.column_stack((x, np.zeros_like(x)))
    dummy_l[-1, 1] = -0.0002

    model = CompactAirfoilModel((dummy_u, dummy_l), (6, 6), degree=5, continuity=3, min_spacing_fraction=0.0)
    z = np.array([
        np.log(0.012),    # LE radius R = 0.012
        1.8,              # Nonzero dimensionless curvature slope S_tilde = 1.8
        -1.2, -0.3, 0.2,  # Upper x-spacing logits (asymmetric speeds!)
        0.95, 0.52,       # Upper y3, y4 (scaled by 0.1)
        -0.7, 0.1, -0.2,  # Lower x-spacing logits (different from upper!)
        -0.40, 0.08,      # Lower y3, y4 (creates mild aft reflex/inflection)
    ])
    curves = model.curves(z)
    obs = tuple(
        np.column_stack((x, c(invert_x(c, x))[:, 1]))
        for c in curves
    )
    return curves, obs


class AutoFitNumericalTests(unittest.TestCase):
    def test_exact_g2_and_g3_for_deg4_and_deg5_asymmetric_speeds(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        rng = np.random.default_rng(7)
        for degree in (4, 5):
            for continuity in (2, 3):
                poles = (degree + 2, degree + 4)  # Deliberately asymmetric pole counts
                with self.subTest(degree=degree, continuity=continuity, poles=poles):
                    model = CompactAirfoilModel(obs, poles, degree=degree, continuity=continuity)
                    z = model.initial_parameters()
                    # Perturb to guarantee strongly unequal speeds & nonzero curvature slope
                    z = z + rng.normal(scale=0.15, size=model.size)
                    z[model.slices[0][0].start] += 0.8
                    z[model.slices[1][0].start] -= 0.8
                    if continuity == 3:
                        z[1] = 2.35
                    curves = model.curves(z)

                    # Verify speeds differ significantly at LE
                    speed_u = float(np.linalg.norm(curves[0](0.0, nu=1)))
                    speed_l = float(np.linalg.norm(curves[1](0.0, nu=1)))
                    self.assertGreater(abs(speed_u - speed_l) / max(speed_u, speed_l), 0.20)

                    # Analytic nose check
                    nose = nose_continuity_metrics(curves)
                    self.assertLess(nose["relative_g2_mismatch"], 1e-12)
                    if continuity == 3:
                        self.assertLess(nose["relative_g3_mismatch"], 1e-11)
                        expected_ks = z[1] / (np.exp(z[0]) ** 2)
                        self.assertAlmostEqual(nose["arc_curvature_derivative"][0], expected_ks, delta=1e-6 * abs(expected_ks))
                        self.assertAlmostEqual(nose["arc_curvature_derivative"][1], expected_ks, delta=1e-6 * abs(expected_ks))

                    # Independent finite-difference check at LE
                    k_u, ks_u = _independent_nose_k_and_ks(curves[0])
                    k_l, ks_l = _independent_nose_k_and_ks(curves[1])
                    self.assertAlmostEqual(abs(k_u), abs(k_l), places=8)
                    if continuity == 3:
                        self.assertLess(abs(ks_u - ks_l) / max(1.0, abs(ks_u)), 1e-4)

    def test_analytic_jacobian_matches_finite_differences(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        rng = np.random.default_rng(19)
        for residual_mode in ("normal", "vertical"):
            for degree in (4, 5):
                for continuity in (2, 3):
                    poles = (degree + 2, degree + 3)
                    with self.subTest(residual_mode=residual_mode, degree=degree, continuity=continuity):
                        model = CompactAirfoilModel(
                            obs,
                            poles,
                            degree=degree,
                            continuity=continuity,
                            residual_mode=residual_mode,
                            te_max_curvature=0.2,
                        )
                        z = model.initial_parameters() + rng.normal(scale=0.05, size=model.size)
                        _, jac = model.evaluate(z)
                        # Check 3 random directions (away from optimum, with active TE curvature guard)
                        h = 1e-6
                        for _ in range(3):
                            v = rng.normal(size=model.size)
                            v /= np.linalg.norm(v)
                            fd = (model.evaluate(z + h * v)[0] - model.evaluate(z - h * v)[0]) / (2.0 * h)
                            an = jac @ v
                            rel = float(np.linalg.norm(fd - an) / max(1.0, np.linalg.norm(an)))
                            self.assertLess(rel, 1e-5)

    def test_exact_recovery_of_known_deg5_g3_airfoil(self):
        truth, obs = _synthetic_g3_deg5_airfoil()
        res = auto_fit_airfoil(obs[0], obs[1], AutoFitConfig(degree=5, continuity=3))
        self.assertTrue(res.valid_geometry)
        self.assertTrue(res.passed_target)
        self.assertEqual(res.status, "converged")
        self.assertEqual(res.poles, (6, 6))
        self.assertLess(res.metrics["max_ppm"], 0.1)
        self.assertLess(res.metrics["nose"]["relative_g3_mismatch"], 1e-10)

        # Verify dense truth agreement away from observations
        x_dense = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 2001)))
        for c_fit, c_true in zip(res.curves, truth):
            diff = np.max(np.abs(c_fit(invert_x(c_fit, x_dense))[:, 1] - c_true(invert_x(c_true, x_dense))[:, 1]))
            self.assertLess(diff * 1e6, 0.1)

    def test_noise_estimator_and_quantized_data_stopping(self):
        truth, obs = _synthetic_g3_deg5_airfoil()

        clean_noise = estimate_input_noise(obs[0], obs[1])
        self.assertLess(clean_noise["max_sigma_ppm"], 5.0)

        # Round interior ordinates to 3 decimal places (~289 ppm uniform quantization sigma)
        rounded = tuple(np.column_stack((s[:, 0], np.round(s[:, 1], 3))) for s in obs)
        for r, s in zip(rounded, obs):
            r[[0, -1]] = s[[0, -1]]

        noisy_est = estimate_input_noise(rounded[0], rounded[1])
        self.assertGreater(noisy_est["max_sigma_ppm"], 150.0)
        self.assertLess(noisy_est["max_sigma_ppm"], 450.0)

        # Adaptive fitter should recognize the noise floor and stay compact (6 poles) instead of overfitting
        res = auto_fit_airfoil(rounded[0], rounded[1], AutoFitConfig(degree=5, continuity=3))
        self.assertTrue(res.valid_geometry)
        self.assertEqual(res.poles, (6, 6))

        # And it should stay well below the 500 ppm quantization error!
        x_dense = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 2001)))
        truth_err_ppm = max(
            float(np.max(np.abs(cf(invert_x(cf, x_dense))[:, 1] - ct(invert_x(ct, x_dense))[:, 1]))) * 1e6
            for cf, ct in zip(res.curves, truth)
        )
        self.assertLess(truth_err_ppm, 320.0)


if __name__ == "__main__":
    unittest.main()
