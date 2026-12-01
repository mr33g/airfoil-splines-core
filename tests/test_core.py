"""Core headless contract tests: loading, TE thickening, BSP export, and no UI imports."""
from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np

from airfoil_splines_core import (
    AirfoilProcessor,
    auto_fit_airfoil,
    bspline_helper,
    export_bspline_to_bsp,
    load_airfoil_data,
    load_bspline_from_bsp,
    parse_airfoil_data,
)


def _naca0012_selig_text(n: int = 41) -> str:
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 0.12 / 0.2 * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    upper = np.column_stack((x, yt))[::-1]
    lower = np.column_stack((x[1:], -yt[1:]))
    pts = np.vstack((upper, lower))
    return "NACA 0012\n" + "\n".join(f"{px:.8f} {py:.8f}" for px, py in pts) + "\n"


class CoreTests(unittest.TestCase):
    def test_no_application_imports(self):
        forbidden = {"PySide6", "pyqtgraph", "matplotlib", "adsk", "ezdxf"}
        src_root = Path(__file__).resolve().parents[1] / "src" / "airfoil_splines_core"
        for py_file in src_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]
                else:
                    names = []
                for mod in names:
                    self.assertNotIn(mod, forbidden, f"Forbidden import {mod} in {py_file}")

    def test_loader_and_processor_headless_roundtrip(self):
        text = _naca0012_selig_text()
        parsed = parse_airfoil_data(text, logger_func=lambda _: None)
        self.assertEqual(parsed.name, "NACA 0012")
        self.assertFalse(parsed.blunt_te)
        np.testing.assert_allclose(parsed.upper[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(parsed.lower[0], [0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(parsed.upper[-1, 0]), 1.0, places=10)

        with tempfile.TemporaryDirectory() as tmp:
            dat_path = Path(tmp) / "naca0012.dat"
            dat_path.write_text(text, encoding="utf-8")
            loaded = load_airfoil_data(str(dat_path), logger_func=lambda _: None)
            np.testing.assert_allclose(loaded.upper, parsed.upper, atol=1e-12)

            proc = AirfoilProcessor(logger_func=lambda _: None)
            self.assertTrue(proc.load_airfoil_data_and_initialize_model(str(dat_path)))
            u_ref, l_ref = proc.error_reference_data()
            fit = auto_fit_airfoil(u_ref, l_ref)
            self.assertTrue(fit.is_fitted())
            self.assertTrue(fit.passed_target)

            bsp_path = Path(tmp) / "naca0012.bsp"
            self.assertTrue(export_bspline_to_bsp(fit, proc.airfoil_name, str(bsp_path), logger_func=lambda _: None))
            bsp = load_bspline_from_bsp(bsp_path)
            self.assertEqual(bsp.upper_degree, 5)
            self.assertEqual(bsp.lower_degree, 5)
            np.testing.assert_allclose(bsp.upper_control_points, fit.upper_control_points, atol=1e-12)

    def test_te_thickening_preserves_le_and_does_not_mutate_source(self):
        parsed = parse_airfoil_data(_naca0012_selig_text(), logger_func=lambda _: None)
        u_orig = parsed.upper.copy()
        l_orig = parsed.lower.copy()
        u_t, l_t = bspline_helper.apply_te_thickness_to_reference(parsed.upper, parsed.lower, 0.004)
        np.testing.assert_array_equal(parsed.upper, u_orig)
        np.testing.assert_array_equal(parsed.lower, l_orig)
        np.testing.assert_allclose(u_t[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(l_t[0], [0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(u_t[-1, 1] - l_t[-1, 1]), 0.004, places=10)

    def test_unit_te_pole_offsets_preserve_g3_nose_and_match_blend(self):
        from scipy.interpolate import BSpline
        from airfoil_splines_core import normal_error_metrics
        from airfoil_splines_core.auto_fit import nose_continuity_metrics

        parsed = parse_airfoil_data(_naca0012_selig_text(), logger_func=lambda _: None)
        fit = auto_fit_airfoil(parsed.upper, parsed.lower)
        dy_u = bspline_helper.unit_te_thickness_pole_offsets(fit.upper_curve)
        dy_l = bspline_helper.unit_te_thickness_pole_offsets(fit.lower_curve)

        u_cp = fit.upper_control_points.copy()
        l_cp = fit.lower_control_points.copy()
        u_cp[:, 1] += 0.005 * dy_u
        l_cp[:, 1] -= 0.005 * dy_l
        u_curve = BSpline(fit.upper_knot_vector, u_cp, fit.degree_upper)
        l_curve = BSpline(fit.lower_knot_vector, l_cp, fit.degree_lower)

        self.assertAlmostEqual(float(u_curve(1.0)[1] - l_curve(1.0)[1]), 0.01, places=10)
        nose = nose_continuity_metrics((u_curve, l_curve))
        self.assertLess(nose["relative_g2_mismatch"], 1e-12)
        self.assertLess(nose["relative_g3_mismatch"], 1e-10)

        u_ref, l_ref = bspline_helper.apply_te_thickness_to_reference(parsed.upper, parsed.lower, 0.01)
        self.assertLess(normal_error_metrics(u_curve, u_ref)["max_error"], 1e-4)
        self.assertLess(normal_error_metrics(l_curve, l_ref)["max_error"], 1e-4)


if __name__ == "__main__":
    unittest.main()
