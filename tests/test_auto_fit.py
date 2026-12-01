"""Unit tests for the promoted airfoil_splines_core.auto_fit package and normal metrics."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.interpolate import BSpline

from airfoil_splines_core import (
    AutoFitConfig,
    auto_fit_airfoil,
    convert_to_fixed_x,
    normal_error_metrics,
)
from airfoil_splines_core.auto_fit import (
    CompactAirfoilModel,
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
    dk_du = (-3.0 * k0 + 4.0 * k1 - k2) / (2.0 * h)
    speed0 = float(np.linalg.norm(curve(0.0, nu=1)))
    return k0, dk_du / speed0


def _synthetic_g3_deg5_airfoil() -> tuple[tuple[BSpline, BSpline], tuple[np.ndarray, np.ndarray]]:
    """Construct a known cambered degree-5, 6-pole exact-G3 airfoil with lower inflection."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 81)))
    dummy_u = np.column_stack((x, np.zeros_like(x)))
    dummy_u[-1, 1] = 0.0002
    dummy_l = np.column_stack((x, np.zeros_like(x)))
    dummy_l[-1, 1] = -0.0002

    model = CompactAirfoilModel((dummy_u, dummy_l), (6, 6), degree=5, continuity=3, min_spacing_fraction=0.0)
    z = np.array([
        np.log(0.012),
        1.8,
        -1.2, -0.3, 0.2,
        0.95, 0.52,
        -0.7, 0.1, -0.2,
        -0.40, 0.08,
    ])
    curves = model.curves(z)
    obs = tuple(np.column_stack((x, c(invert_x(c, x))[:, 1])) for c in curves)
    return curves, obs


class AutoFitCoreTests(unittest.TestCase):
    def test_exact_g2_and_g3_for_deg4_and_deg5_asymmetric_speeds(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        rng = np.random.default_rng(7)
        for degree in (4, 5):
            for continuity in (2, 3):
                poles = (degree + 2, degree + 4)
                with self.subTest(degree=degree, continuity=continuity, poles=poles):
                    model = CompactAirfoilModel(obs, poles, degree=degree, continuity=continuity)
                    z = model.initial_parameters() + rng.normal(scale=0.15, size=model.size)
                    z[model.slices[0][0].start] += 0.8
                    z[model.slices[1][0].start] -= 0.8
                    if continuity == 3:
                        z[1] = 2.35
                    curves = model.curves(z)

                    speed_u = float(np.linalg.norm(curves[0](0.0, nu=1)))
                    speed_l = float(np.linalg.norm(curves[1](0.0, nu=1)))
                    self.assertGreater(abs(speed_u - speed_l) / max(speed_u, speed_l), 0.20)

                    nose = nose_continuity_metrics(curves)
                    self.assertLess(nose["relative_g2_mismatch"], 1e-12)
                    if continuity == 3:
                        self.assertLess(nose["relative_g3_mismatch"], 1e-11)
                        expected_ks = z[1] / (np.exp(z[0]) ** 2)
                        self.assertAlmostEqual(
                            nose["arc_curvature_derivative"][0], expected_ks, delta=1e-6 * abs(expected_ks)
                        )
                        self.assertAlmostEqual(
                            nose["arc_curvature_derivative"][1], expected_ks, delta=1e-6 * abs(expected_ks)
                        )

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
                        h = 1e-6
                        for _ in range(3):
                            v = rng.normal(size=model.size)
                            v /= np.linalg.norm(v)
                            fd = (model.evaluate(z + h * v)[0] - model.evaluate(z - h * v)[0]) / (2.0 * h)
                            an = jac @ v
                            rel = float(np.linalg.norm(fd - an) / max(1.0, np.linalg.norm(an)))
                            self.assertLess(rel, 1e-5)

    def test_exact_recovery_and_fixed_x_compatibility(self):
        truth, obs = _synthetic_g3_deg5_airfoil()
        res = auto_fit_airfoil(obs[0], obs[1], AutoFitConfig(degree=5, continuity=3))
        self.assertTrue(res.valid_geometry)
        self.assertTrue(res.passed_target)
        self.assertEqual(res.status, "converged")
        self.assertEqual(res.poles, (6, 6))
        self.assertLess(res.metrics["max_normal_ppm"], 0.1)
        self.assertLess(res.metrics["nose"]["relative_g3_mismatch"], 1e-10)

        # Output curves must work directly with fixed_x conversion
        fixed = convert_to_fixed_x(*res.curves)
        self.assertLess(fixed.max_error_over_chord, 1e-5)

    def test_noise_estimator_and_quantized_data_stopping(self):
        truth, obs = _synthetic_g3_deg5_airfoil()
        clean_noise = estimate_input_noise(obs[0], obs[1])
        self.assertLess(clean_noise["max_sigma_ppm"], 5.0)

        rounded = tuple(np.column_stack((s[:, 0], np.round(s[:, 1], 3))) for s in obs)
        for r, s in zip(rounded, obs):
            r[[0, -1]] = s[[0, -1]]

        noisy_est = estimate_input_noise(rounded[0], rounded[1])
        self.assertGreater(noisy_est["max_sigma_ppm"], 150.0)
        self.assertLess(noisy_est["max_sigma_ppm"], 450.0)

        res = auto_fit_airfoil(rounded[0], rounded[1], AutoFitConfig(degree=5, continuity=3))
        self.assertTrue(res.valid_geometry)
        self.assertEqual(res.poles, (6, 6))

    def test_normal_error_metrics_matches_exact_perpendicular_distance(self):
        # 45-degree line from (0, 0) to (1, 1); unit normal (-1, 1)/sqrt(2)
        curve = BSpline([0.0, 0.0, 1.0, 1.0], [[0.0, 0.0], [1.0, 1.0]], 1)
        offsets = np.linspace(-0.002, 0.002, 11)
        t = np.linspace(0.1, 0.9, 11)
        normal = np.array([-1.0, 1.0]) / np.sqrt(2.0)
        # data = r(t) - offset * normal  =>  (r(t) - data) . normal = +offset
        pts = np.column_stack((t, t)) - offsets[:, None] * normal[None, :]
        metrics = normal_error_metrics(curve, pts)
        np.testing.assert_allclose(metrics["signed_residuals"], offsets, atol=1e-13)
        np.testing.assert_allclose(metrics["parameters"], t, atol=1e-13)
        self.assertAlmostEqual(metrics["max_error"], 0.002, places=12)

        # Empty data handled cleanly
        empty = normal_error_metrics(curve, np.zeros((0, 2)))
        self.assertEqual(empty["max_error"], 0.0)
        self.assertEqual(empty["max_error_idx"], -1)

    def test_invalid_inputs_and_config_raise_value_error(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        with self.assertRaises(ValueError):
            AutoFitConfig(degree=2)
        with self.assertRaises(ValueError):
            AutoFitConfig(continuity=1)
        with self.assertRaises(ValueError):
            AutoFitConfig(residual_mode="invalid")
        with self.assertRaises(ValueError):
            AutoFitConfig(guard_max_ref_multiplier=0.0)
        with self.assertRaises(ValueError):
            auto_fit_airfoil(obs[0][:3], obs[1])
        bad = obs[0].copy()
        bad[5, 0] = bad[4, 0]
        with self.assertRaises(ValueError):
            auto_fit_airfoil(bad, obs[1])

    def test_per_side_curvature_guard_freezes_single_degraded_surface(self):
        # Construct an asymmetric exact-G3 case where at (7, 7) -> (8, 8) upper triggers
        # curvature_guard while lower still benefits cleanly from an 8th pole.
        _, base_obs = _synthetic_g3_deg5_airfoil()
        x = base_obs[0][:, 0]
        obs_u = base_obs[0].copy()
        obs_l = base_obs[1].copy()
        obs_u[:, 1] += 0.0045 * np.sin(np.pi * x) * np.exp(-((x - 0.58) / 0.16) ** 2)
        obs_u[[0, -1]] = base_obs[0][[0, -1]]
        obs_l[:, 1] += 1.5e-4 * np.exp(-((x - 0.55) / 0.18) ** 2) * np.sin(5.0 * np.pi * x)
        obs_l[[0, -1]] = base_obs[1][[0, -1]]

        sym = auto_fit_airfoil(obs_u, obs_l, AutoFitConfig(allow_asymmetric=False))
        asym = auto_fit_airfoil(obs_u, obs_l, AutoFitConfig(allow_asymmetric=True))
        self.assertTrue(asym.valid_geometry)
        self.assertEqual(sym.poles, (7, 7))
        self.assertEqual(asym.poles, (7, 8))
        self.assertIn("freeze_upper_curvature_guard", [h["decision"] for h in asym.history])
        self.assertLess(asym.metrics["per_side"][1]["max_ppm"], sym.metrics["per_side"][1]["max_ppm"])


if __name__ == "__main__":
    unittest.main()
