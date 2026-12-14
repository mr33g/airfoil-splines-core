"""Unit tests for the promoted airfoil_splines_core.auto_fit package and normal metrics."""
from __future__ import annotations

import unittest
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import BSpline

from airfoil_splines_core import (
    AutoFitConfig,
    auto_fit_config_for_bias,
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
    def test_bias_preserves_noise_floor_and_numerical_search_controls(self):
        base = AutoFitConfig(noise_max_multiplier=2.7, noise_rms_multiplier=0.9,
                             min_spacing_fraction=0.28, max_poles=10,
                             max_search_nfev=750)
        unchanged = ("noise_max_multiplier", "noise_rms_multiplier", "max_poles",
                     "min_poles", "min_spacing_fraction", "min_relative_improvement",
                     "max_nfev", "max_search_nfev")
        for bias in (-1.0, -0.5, 0.0, 0.5, 1.0):
            cfg = auto_fit_config_for_bias(bias, base)
            for name in unchanged:
                self.assertEqual(getattr(cfg, name), getattr(base, name), (bias, name))
            self.assertAlmostEqual(cfg.target_max_ppm, 100.0 * 3.0 ** (-bias))

    def test_noise_dominated_tolerances_do_not_depend_on_bias(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        rounded = tuple(np.column_stack((s[:, 0], np.round(s[:, 1], 3))) for s in obs)
        for r, s in zip(rounded, obs):
            r[[0, -1]] = s[[0, -1]]
        results = [auto_fit_airfoil(*rounded, auto_fit_config_for_bias(bias))
                   for bias in (-1.0, 0.0, 1.0)]
        for result in results:
            self.assertTrue(result.passed_target)
            self.assertEqual(result.effective_max_ppm, results[0].effective_max_ppm)
            self.assertEqual(result.effective_rms_ppm, results[0].effective_rms_ppm)
            for i, side in enumerate(("upper", "lower")):
                sigma = result.noise_estimate[side]["sigma_ppm"]
                self.assertAlmostEqual(result.effective_max_ppm[i], 3.5 * sigma)
                self.assertAlmostEqual(result.effective_rms_ppm[i], 1.25 * sigma)

    def test_auto_search_recovers_compact_real_profiles_without_bias(self):
        fixture = json.loads((Path(__file__).parent / "fixtures" /
                              "auto_search_profiles.json").read_text())
        for name, entry in fixture["profiles"].items():
            with self.subTest(profile=name):
                data = tuple(np.array(entry[side]) for side in ("upper", "lower"))
                cfg = AutoFitConfig()
                result = auto_fit_airfoil(*data, cfg)
                self.assertTrue(result.passed_target)
                self.assertEqual(result.poles, (6, 6))
                self.assertLess(result.metrics["rms_ppm"], 10.0)
                self.assertLess(result.metrics["max_ppm"], 40.0)
                self.assertLess(result.metrics["nose"]["relative_g3_mismatch"], 1e-10)
                self.assertTrue(any(h["min_spacing_fraction"] < 0.15 for h in result.history))
                for side in result.metrics["per_side"]:
                    self.assertEqual(side["aft_turns_005"], 0)
                    self.assertLess(side["fwd_slope_rebound"], 1e-8)

    def test_auto_search_continues_promising_solve_within_shared_budget(self):
        _, data = _synthetic_g3_deg5_airfoil()
        cfg = AutoFitConfig(max_nfev=5, max_search_nfev=600,
                            max_poles=6, target_max_ppm=0.1, target_rms_ppm=0.025)
        result = auto_fit_airfoil(*data, cfg)
        self.assertTrue(result.passed_target)
        self.assertLess(result.metrics["max_ppm"], 0.1)
        step = result.history[0]
        self.assertEqual(step["nfev"], sum(a["nfev"] for a in step["search"]))
        self.assertLessEqual(step["nfev"], cfg.max_search_nfev)
        self.assertTrue(any(a["solver_calls"] > 1 for a in step["search"]))
        self.assertEqual(sum(a["selected"] for a in step["search"]), 1)

    def test_auto_search_honors_small_budget_and_reports_unmet_target(self):
        _, data = _synthetic_g3_deg5_airfoil()
        result = auto_fit_airfoil(*data, AutoFitConfig(
            max_nfev=50, max_search_nfev=1, max_poles=6))
        self.assertFalse(result.passed_target)
        self.assertEqual(result.history[0]["nfev"], 1)

    def test_auto_search_is_deterministic(self):
        _, data = _synthetic_g3_deg5_airfoil()
        cfg = AutoFitConfig(max_nfev=5, max_search_nfev=600)
        first, second = (auto_fit_airfoil(*data, cfg) for _ in range(2))
        self.assertEqual(first.poles, second.poles)
        self.assertEqual(first.status, second.status)
        for a, b in zip(first.curves, second.curves):
            np.testing.assert_array_equal(a.c, b.c)

    def test_auto_search_rejects_more_accurate_but_oscillatory_alternatives(self):
        from airfoil_splines_core.auto_fit import adaptive

        entry = json.loads((Path(__file__).parent / "fixtures" /
                            "auto_search_profiles.json").read_text())["profiles"]["JX-GT3-100"]
        data = tuple(np.array(entry[side]) for side in ("upper", "lower"))
        original = adaptive.evaluate_fit_diagnostics
        calls = 0

        def inject_oscillations(*args, **kwargs):
            nonlocal calls
            diag = original(*args, **kwargs)
            calls += 1
            if calls > 1:
                # Adversarial diagnostic: better positional fit must not override
                # a severe curvature deterioration during parameter search.
                for side in diag["per_side"]:
                    side["fwd_slope_rebound"] = 2.0
                    side["aft_turns_005"] = 20
            return diag

        with patch.object(adaptive, "evaluate_fit_diagnostics", inject_oscillations):
            result = auto_fit_airfoil(*data, AutoFitConfig(max_poles=6))
        self.assertFalse(result.passed_target)
        step = result.history[0]
        self.assertEqual(step["min_spacing_fraction"], 0.4)
        self.assertTrue(any(a["passed_target"] and not a["curvature_safe"]
                            for a in step["search"]))

    def test_auto_search_keeps_base_spacing_on_intermediate_steps(self):
        entry = json.loads((Path(__file__).parent / "fixtures" /
                            "auto_search_profiles.json").read_text())["profiles"]["JX-GT3-100"]
        data = tuple(np.array(entry[side]) for side in ("upper", "lower"))
        cfg = AutoFitConfig(target_max_ppm=15.0, target_rms_ppm=4.0, max_poles=8)
        result = auto_fit_airfoil(*data, cfg)
        refine_steps = [h for h in result.history if h["decision"].startswith("refine")]
        self.assertTrue(refine_steps)
        for step in refine_steps:
            self.assertEqual(step["min_spacing_fraction"], 0.4)

    def test_auto_search_skips_relaxed_spacings_when_coarse_step_is_far_off_target(self):
        _, obs = _synthetic_g3_deg5_airfoil()
        x = obs[0][:, 0]
        perturbed_upper = np.column_stack((x, obs[0][:, 1] + 0.004 * np.sin(4.0 * np.pi * x) * x * (1.0 - x)))
        result = auto_fit_airfoil(
            perturbed_upper, obs[1],
            AutoFitConfig(target_max_ppm=100.0, target_rms_ppm=25.0),
        )
        first_step = result.history[0]
        self.assertEqual(first_step["poles"], (6, 6))
        self.assertEqual(first_step["min_spacing_fraction"], 0.4)
        self.assertTrue(all(a["min_spacing_fraction"] == 0.4 for a in first_step["search"]))

    def test_final_diagnostics_use_requested_quality_thresholds(self):
        from airfoil_splines_core.auto_fit.diagnostics import evaluate_fit_diagnostics

        _, data = _synthetic_g3_deg5_airfoil()
        cfg = AutoFitConfig(aft_turn_prominence=1000.0, fwd_x_min=0.02, fwd_x_max=0.5)
        result = auto_fit_airfoil(*data, cfg)
        expected = evaluate_fit_diagnostics(
            result.curves, data, independent_inversion=True,
            aft_turn_prominence=cfg.aft_turn_prominence,
            fwd_x_min=cfg.fwd_x_min, fwd_x_max=cfg.fwd_x_max)
        for actual, wanted in zip(result.metrics["per_side"], expected["per_side"]):
            self.assertEqual(actual["aft_turns_005"], wanted["aft_turns_005"])
            self.assertAlmostEqual(actual["fwd_slope_rebound"], wanted["fwd_slope_rebound"])

    def test_invalid_noise_and_search_settings_are_rejected(self):
        for name, value in (("noise_max_multiplier", 0), ("noise_rms_multiplier", np.nan),
                            ("max_nfev", 0), ("max_search_nfev", -1),
                            ("max_search_nfev", True),
                            ("min_spacing_fraction", -0.1), ("min_spacing_fraction", np.nan)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                AutoFitConfig(**{name: value})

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


def _fake_diag(max_ppm: float, rms_ppm: float, *, coh_ppm: float | None = None,
               aft_tv: float = 1.0, aft_turns: int = 0) -> dict:
    coh = max_ppm if coh_ppm is None else coh_ppm
    side = {
        "max_ppm": float(max_ppm),
        "rms_ppm": float(rms_ppm),
        "coherent_max_ppm": float(coh),
        "aft_curvature_tv": float(aft_tv),
        "aft_turns_005": int(aft_turns),
        "te_curvature_max": 0.5,
        "fwd_asinh_excess_tv": 0.0,
        "fwd_slope_rebound": 0.0,
    }
    return {
        "metric_mode": "normal",
        "max_ppm": float(max_ppm),
        "rms_ppm": float(rms_ppm),
        "coherent_max_ppm": float(coh),
        "max_normal_ppm": float(max_ppm),
        "rms_normal_ppm": float(rms_ppm),
        "max_vertical_ppm": float(max_ppm),
        "rms_vertical_ppm": float(rms_ppm),
        "min_thickness": 0.05,
        "min_te_dx": 0.05,
        "nose": {"relative_g2_mismatch": 0.0, "relative_g3_mismatch": 0.0},
        "per_side": [dict(side), dict(side)],
    }


class AutoFitStoppingTests(unittest.TestCase):
    def _run_with_fake_model(self, diag_by_poles_and_spacing, fn):
        from airfoil_splines_core.auto_fit import adaptive

        curves, obs = _synthetic_g3_deg5_airfoil()

        class _TaggedCurves(tuple):
            pass

        class _FakeModel:
            def __init__(self, data, poles, *, min_spacing_fraction=0.05, **kwargs):
                self.poles = poles
                self.spacing = float(min_spacing_fraction)

            def initial_parameters(self, warm_curves=None):
                return np.zeros(4, dtype=float)

            def evaluate(self, z):
                return np.ones(4, dtype=float), None

            def fit(self, initial_z=None, warm_curves=None, max_nfev=300):
                tagged = _TaggedCurves(curves)
                tagged.poles = self.poles
                tagged.spacing = self.spacing
                return tagged, {
                    "success": True,
                    "status": 2,
                    "nfev": 10,
                    "seconds": 0.01,
                    "cost": 1.0,
                    "parameters": np.zeros(4, dtype=float),
                }

        def _fake_eval(c, *args, **kwargs):
            if hasattr(c, "poles"):
                return diag_by_poles_and_spacing[(c.poles, round(c.spacing, 4))]
            return _fake_diag(140.0, 42.0)

        with patch.object(adaptive, "CompactAirfoilModel", _FakeModel), \
             patch.object(adaptive, "evaluate_fit_diagnostics", _fake_eval):
            return fn(adaptive, curves, obs)

    def test_search_adopts_relaxed_spacing_when_base_stalls(self):
        diags = {
            ((7, 7), 0.4): _fake_diag(195.0, 58.0),
            ((7, 7), 0.15): _fake_diag(130.0, 35.0),
            ((7, 7), 0.05): _fake_diag(125.0, 34.0),
        }

        def _run(adaptive, curves, obs):
            cfg = AutoFitConfig(max_poles=12)
            _, info, _ = adaptive._search_at_poles(
                obs, (7, 7), cfg, (100.0, 100.0), (25.0, 25.0),
                curves, _fake_diag(200.0, 60.0), (True, True),
            )
            return info

        info = self._run_with_fake_model(diags, _run)
        self.assertEqual(info["min_spacing_fraction"], 0.15)

    def test_search_tries_relaxed_spacing_above_6x_error_when_base_stalled(self):
        diags = {
            ((7, 7), 0.4): _fake_diag(695.0, 198.0),
            ((7, 7), 0.15): _fake_diag(180.0, 40.0),
            ((7, 7), 0.05): _fake_diag(175.0, 39.0),
        }

        def _run(adaptive, curves, obs):
            cfg = AutoFitConfig(max_poles=12)
            _, info, _ = adaptive._search_at_poles(
                obs, (7, 7), cfg, (100.0, 100.0), (25.0, 25.0),
                curves, _fake_diag(700.0, 200.0), (True, True),
            )
            return info

        info = self._run_with_fake_model(diags, _run)
        self.assertEqual(info["min_spacing_fraction"], 0.15)
        self.assertTrue(any(a["min_spacing_fraction"] == 0.15 for a in info["attempts"]))

    def test_search_adopts_meaningfully_better_relaxed_candidate_at_max_poles(self):
        diags = {
            ((12, 12), 0.4): _fake_diag(350.0, 60.0),
            ((12, 12), 0.15): _fake_diag(120.0, 26.0),
            ((12, 12), 0.05): _fake_diag(118.0, 25.5),
        }

        def _run(adaptive, curves, obs):
            cfg = AutoFitConfig(max_poles=12)
            _, info, _ = adaptive._search_at_poles(
                obs, (12, 12), cfg, (100.0, 100.0), (25.0, 25.0),
                curves, _fake_diag(400.0, 100.0), (True, True),
            )
            return info

        info = self._run_with_fake_model(diags, _run)
        self.assertEqual(info["min_spacing_fraction"], 0.15)

    def test_diminishing_returns_reports_curvature_guard_if_search_hit_guard(self):
        diags = {
            ((6, 6), 0.4): _fake_diag(140.0, 42.0),
            ((6, 6), 0.15): _fake_diag(140.0, 42.0),
            ((6, 6), 0.05): _fake_diag(140.0, 42.0),
            ((7, 7), 0.4): _fake_diag(68.0, 22.0, aft_tv=100.0, aft_turns=10),
            ((7, 7), 0.15): _fake_diag(68.0, 22.0, aft_tv=100.0, aft_turns=10),
            ((7, 7), 0.05): _fake_diag(138.0, 41.0, aft_tv=1.0, aft_turns=0),
        }

        def _run(adaptive, curves, obs):
            return auto_fit_airfoil(obs[0], obs[1], AutoFitConfig(max_poles=12))

        res = self._run_with_fake_model(diags, _run)
        self.assertEqual(res.status, "curvature_guard")
        self.assertEqual(res.poles, (6, 6))

    def test_default_guard_thresholds_and_accurate_bias_range(self):
        default_cfg = AutoFitConfig()
        self.assertLessEqual(default_cfg.max_fwd_slope_rebound, 0.55)
        self.assertAlmostEqual(default_cfg.aft_turn_prominence, 0.035)
        self.assertAlmostEqual(default_cfg.min_relative_improvement, 0.15)
        self.assertAlmostEqual(default_cfg.guard_min_rms_drop, 0.32)

        accurate_cfg = auto_fit_config_for_bias(1.0, default_cfg)
        self.assertGreater(accurate_cfg.max_fwd_slope_rebound, 2.5)
        self.assertGreater(accurate_cfg.aft_turn_prominence, default_cfg.aft_turn_prominence)
        self.assertLess(accurate_cfg.guard_min_rms_drop, 0.16)

    def test_forward_slope_rebound_guard_catches_shelf_dent_and_creep(self):
        from airfoil_splines_core.auto_fit.adaptive import _curvature_degraded_sides

        cfg = AutoFitConfig()
        prev_d = _fake_diag(140.0, 35.0)
        curr_d = _fake_diag(130.0, 26.0)
        curr_d["per_side"][1]["fwd_slope_rebound"] = 2.6

        # Incremented lower side with monotone kappa (fwd_asinh_excess_tv == 0)
        # must still be flagged by fwd_slope_rebound.
        self.assertEqual(
            _curvature_degraded_sides(prev_d, curr_d, (False, True), (100.0, 100.0), cfg),
            (False, True),
        )
        # Coupled rebound on the non-incremented lower side flags the incremented upper side.
        self.assertEqual(
            _curvature_degraded_sides(prev_d, curr_d, (True, False), (100.0, 100.0), cfg),
            (True, False),
        )

        # Multi-step creep (0.40 -> 0.65) slips through without baseline, caught via min_fwd_slope_seen.
        prev_creep = _fake_diag(90.0, 22.0)
        prev_creep["per_side"][1]["fwd_slope_rebound"] = 0.40
        curr_creep = _fake_diag(80.0, 20.0)
        curr_creep["per_side"][1]["fwd_slope_rebound"] = 0.65
        self.assertEqual(
            _curvature_degraded_sides(prev_creep, curr_creep, (False, True), (100.0, 100.0), cfg),
            (False, False),
        )
        self.assertEqual(
            _curvature_degraded_sides(
                prev_creep,
                curr_creep,
                (False, True),
                (100.0, 100.0),
                cfg,
                min_fwd_slope_seen=(0.0, 0.0),
            ),
            (False, True),
        )

    def test_aft_guard_catches_coupled_non_incremented_turn_explosion(self):
        from airfoil_splines_core.auto_fit.adaptive import _curvature_degraded_sides

        cfg = AutoFitConfig()
        prev_d = _fake_diag(80.0, 20.0, aft_tv=10.0, aft_turns=2)
        curr_d = _fake_diag(78.0, 19.5, aft_tv=10.0, aft_turns=2)
        curr_d["per_side"][1]["aft_turns_005"] = 4

        self.assertEqual(
            _curvature_degraded_sides(prev_d, curr_d, (True, False), (100.0, 100.0), cfg),
            (True, False),
        )

    def test_aft_guard_catches_near_target_turn_burst_despite_large_drop(self):
        from airfoil_splines_core.auto_fit.adaptive import _curvature_degraded_sides

        cfg = AutoFitConfig()
        prev_d = _fake_diag(100.0, 26.0, aft_tv=10.0, aft_turns=2)
        curr_d = _fake_diag(50.0, 15.0, aft_tv=11.0, aft_turns=4)

        self.assertEqual(
            _curvature_degraded_sides(prev_d, curr_d, (True, True), (100.0, 100.0), cfg),
            (True, True),
        )

    def test_aft_guard_catches_severe_turn_explosion_even_from_coarse_curve(self):
        from airfoil_splines_core.auto_fit.adaptive import _curvature_degraded_sides

        cfg = AutoFitConfig()
        prev_d = _fake_diag(400.0, 120.0, aft_turns=1)
        curr_d = _fake_diag(120.0, 35.0, aft_turns=6)

        self.assertEqual(
            _curvature_degraded_sides(prev_d, curr_d, (True, False), (100.0, 100.0), cfg),
            (True, False),
        )

    def test_coupled_refine_does_not_staircase_when_passing_side_improves(self):
        # Upper stalls near 135 ppm while lower already passed (<= 100/25 ppm) and
        # keeps dropping; coupled_refine_other_side must not reset stalls on lower's gain.
        def _side_diag(mx, rms):
            d = _fake_diag(mx, rms)
            return d["per_side"][0]

        def _pair(u_mx, u_rms, l_mx, l_rms):
            d = _fake_diag(max(u_mx, l_mx), max(u_rms, l_rms))
            d["per_side"][0] = _side_diag(u_mx, u_rms)
            d["per_side"][1] = _side_diag(l_mx, l_rms)
            return d

        diags = {}
        for sp in (0.4, 0.15, 0.05):
            diags[((6, 6), sp)] = _pair(135.0, 35.0, 50.0, 15.0)
            diags[((7, 6), sp)] = _pair(134.0, 34.5, 48.0, 14.5)
            diags[((7, 7), sp)] = _pair(133.0, 34.0, 12.0, 4.0)
            diags[((8, 7), sp)] = _pair(132.0, 33.8, 10.0, 3.5)

        def _run(adaptive, curves, obs):
            return auto_fit_airfoil(obs[0], obs[1], AutoFitConfig(max_poles=12))

        res = self._run_with_fake_model(diags, _run)
        self.assertEqual(res.status, "noise_floor")
        self.assertEqual(res.poles, (6, 6))


if __name__ == "__main__":
    unittest.main()
