from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from airfoil_splines_core import config, data_loader


class LeadingEdgeSpacingTests(unittest.TestCase):
    def insert_le(self, points, threshold, scale=1.0, angle=0.0):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        contour = np.asarray(points, dtype=float) @ rotation.T * scale
        original = contour.copy()
        # Isolate insertion from the numerical LE search, including exact
        # threshold distances and points on both sides of the insertion index.
        sle = 0.5 * (len(contour) - 1)
        located = (contour, np.arange(len(contour)), None, None, sle, np.zeros(2))
        with patch.object(config, "INPUT_LE_MIN_DISTANCE", threshold), \
                patch.object(data_loader, "_locate_real_le_on_spline", return_value=located):
            result, index = data_loader._find_real_le_on_spline(contour, lambda _: None)
        np.testing.assert_array_equal(contour, original)
        return result, index

    def test_prunes_neighbors_on_both_sides_and_keeps_computed_le(self):
        points = [[1, .01], [.1, .1], [0, .00005],
                  [0, -.00004], [.1, -.1], [1, -.01]]
        for scale in (0.001, 1.0, 1000.0):
            for angle in (0.0, 0.7):
                with self.subTest(scale=scale, angle=angle):
                    result, index = self.insert_le(points, 1e-4, scale, angle)
                    self.assertEqual(len(result), 5)
                    self.assertEqual(index, 2)
                    np.testing.assert_array_equal(result[index], [0, 0])
                    self.assertGreaterEqual(np.linalg.norm(result[index - 1]), 1e-4 * scale)
                    self.assertGreaterEqual(np.linalg.norm(result[index + 1]), 1e-4 * scale)

    def test_retains_points_at_threshold_using_full_euclidean_distance(self):
        points = [[1, .01], [0, .0001], [0, -.0001], [1, -.01]]
        result, index = self.insert_le(points, 1e-4)
        self.assertEqual(index, 2)
        np.testing.assert_array_equal(np.delete(result, index, axis=0), points)

    def test_zero_threshold_preserves_nearby_points(self):
        points = [[1, .01], [0, .000001], [0, -.000001], [1, -.01]]
        result, index = self.insert_le(points, 0)
        np.testing.assert_array_equal(np.delete(result, index, axis=0), points)

    def test_exact_existing_le_is_not_duplicated(self):
        points = [[1, .01], [.1, .1], [0, 0], [.1, -.1], [1, -.01]]
        result, index = self.insert_le(points, 0)
        self.assertEqual(index, 2)
        np.testing.assert_array_equal(result, points)

    def test_large_threshold_preserves_trailing_edges(self):
        points = [[1, .01], [.1, .1], [.1, -.1], [1, -.01]]
        result, index = self.insert_le(points, 2)
        np.testing.assert_array_equal(result, [points[0], [0, 0], points[-1]])
        self.assertEqual(index, 1)

    def test_invalid_config_is_rejected(self):
        for threshold in (-1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "INPUT_LE_MIN_DISTANCE"):
                self.insert_le([[1, .01], [.1, .1], [.1, -.1], [1, -.01]], threshold)

    def test_normalization_prunes_original_point_near_spline_le(self):
        # A rounded symmetric nose sampled just to either side of its true LE.
        y = np.array([.3, .2, .1, .03, .000001, -.000001, -.03, -.1, -.2, -.3])
        contour = np.column_stack(((y / .3) ** 2, y))
        text = "Rounded nose\n" + "\n".join(f"{x:.12g} {v:.12g}" for x, v in contour)
        for threshold, expected_count in ((0.0, 6), (1e-4, 5)):
            with patch.object(config, "INPUT_LE_MIN_DISTANCE", threshold):
                data = data_loader.parse_airfoil_data(text, logger_func=lambda _: None, repanel_input=False)
            for side in (data.upper, data.lower):
                self.assertEqual(len(side), expected_count)
                np.testing.assert_array_equal(side[0], [0, 0])
                self.assertEqual(side[-1, 0], 1.0)
                self.assertGreaterEqual(np.linalg.norm(side[1]), threshold)


if __name__ == "__main__":
    unittest.main()
