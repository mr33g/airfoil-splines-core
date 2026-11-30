"""B-spline helper functions for airfoil geometry and visualization."""
from __future__ import annotations

import numpy as np
from scipy import interpolate, optimize


def create_knot_vector(num_control_points: int, degree: int) -> np.ndarray:
    """Create a clamped uniform knot vector on [0, 1]."""
    num_internal = num_control_points - degree - 1
    if num_internal < 0:
        raise ValueError(
            f"Number of control points ({num_control_points}) must be >= degree + 1 ({degree + 1})"
        )
    if num_internal == 0:
        return np.concatenate([np.zeros(degree + 1), np.ones(degree + 1)])
    internal = np.linspace(0.0, 1.0, num_internal + 2)[1:-1]
    return np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])


def normalize_vector(vec: np.ndarray | None) -> np.ndarray | None:
    """Normalize a 2D vector, or return None if normalization fails."""
    if vec is None:
        return None
    try:
        v = np.asarray(vec, dtype=float)
        n = float(np.hypot(v[0], v[1]))
        if n <= 1e-12:
            return None
        return v / n
    except Exception:
        return None


def apply_te_thickness_to_reference(
    upper_data: np.ndarray,
    lower_data: np.ndarray,
    target_te_thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Adjust copies of normalized LE-to-TE surfaces to the requested gap."""
    adjusted_upper = upper_data.copy()
    adjusted_lower = lower_data.copy()

    if len(adjusted_upper) == 0 or len(adjusted_lower) == 0:
        return adjusted_upper, adjusted_lower

    original_te = abs(float(adjusted_upper[-1, 1] - adjusted_lower[-1, 1]))
    te_delta = float(target_te_thickness) - original_te
    if abs(te_delta) <= 1e-9:
        return adjusted_upper, adjusted_lower

    blend_range = 0.8
    decay = 1.0 / blend_range - 1.0
    half_delta = 0.5 * te_delta
    for surface, offset in ((adjusted_upper, half_delta), (adjusted_lower, -half_delta)):
        x = np.clip(surface[:, 0], 0.0, 1.0)
        surface[:, 1] += offset * x * np.exp(-decay * (1.0 - x))
    return adjusted_upper, adjusted_lower


def calculate_curvature_comb_data(
    upper_curve: interpolate.BSpline,
    lower_curve: interpolate.BSpline,
    num_points_per_segment: int = 200,
    scale_factor: float = 0.050,
):
    """Calculate curvature comb visualization hair segments for both surfaces."""
    all_curves_combs = []
    for curve in (upper_curve, lower_curve):
        curve_comb_hairs = []
        t_start = curve.t[curve.k]
        t_end = curve.t[-(curve.k + 1)]
        t_vals = np.linspace(t_start, t_end, num_points_per_segment)
        curve_points = curve(t_vals)
        derivatives_1 = curve.derivative(1)(t_vals)
        derivatives_2 = curve.derivative(2)(t_vals)

        x_prime = derivatives_1[:, 0]
        y_prime = derivatives_1[:, 1]
        x_double_prime = derivatives_2[:, 0]
        y_double_prime = derivatives_2[:, 1]

        numerator = x_prime * y_double_prime - y_prime * x_double_prime
        denominator = (x_prime**2 + y_prime**2) ** 1.5
        curvatures = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12
        )

        tangent_norms = np.sqrt(x_prime**2 + y_prime**2)
        unit_tangents = np.zeros_like(derivatives_1)
        valid_tangents = tangent_norms > 1e-12
        unit_tangents[valid_tangents] = (
            derivatives_1[valid_tangents] / tangent_norms[valid_tangents, np.newaxis]
        )

        normals = np.zeros_like(unit_tangents)
        normals[:, 0] = -unit_tangents[:, 1]
        normals[:, 1] = unit_tangents[:, 0]

        comb_lengths = -curvatures * scale_factor
        end_points = curve_points + normals * comb_lengths[:, np.newaxis]

        for j in range(num_points_per_segment):
            curve_comb_hairs.append(np.array([curve_points[j], end_points[j]]))

        all_curves_combs.append(curve_comb_hairs)

    return all_curves_combs if all_curves_combs else None


def find_closest_point_on_spline(
    curve: interpolate.BSpline,
    data_point: np.ndarray,
    initial_param: float | None = None,
) -> tuple[np.ndarray, float]:
    """Find the point on a B-spline curve closest to a given data point."""
    t_start = curve.t[curve.k]
    t_end = curve.t[-(curve.k + 1)]

    if initial_param is None:
        t_vals = np.linspace(t_start, t_end, 100)
        curve_points = curve(t_vals)
        distances = np.linalg.norm(curve_points - data_point, axis=1)
        initial_param = float(t_vals[int(np.argmin(distances))])

    initial_param = max(t_start, min(t_end, initial_param))

    def distance_squared(u):
        u_clamped = max(t_start, min(t_end, u))
        diff = curve(u_clamped) - data_point
        return float(np.dot(diff, diff))

    try:
        result = optimize.minimize_scalar(
            distance_squared,
            bounds=(t_start, t_end),
            method="bounded",
            options={"xatol": 1e-9},
        )
        u_optimal = float(result.x)
    except Exception:
        u_optimal = initial_param

    u_optimal = max(t_start, min(t_end, u_optimal))
    return curve(u_optimal), u_optimal
