from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline

from airfoil_splines_core import config


def _remove_consecutive_duplicates(points: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    if len(points) == 0:
        return points
    diffs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], diffs > tol))
    return points[keep]


def _compute_arc_length(points: np.ndarray) -> np.ndarray:
    diffs = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    s = np.zeros(len(points), dtype=float)
    s[1:] = np.cumsum(seg_lengths)
    return s


def _build_contour_from_surfaces(
    upper_surface: np.ndarray, lower_surface: np.ndarray
) -> np.ndarray:
    upper_te_to_le = np.flipud(upper_surface)
    if len(lower_surface) > 0 and np.allclose(upper_te_to_le[-1], lower_surface[0]):
        lower_part = lower_surface[1:]
    else:
        lower_part = lower_surface
    return np.vstack([upper_te_to_le, lower_part])


def _build_cubic_contour_spline(contour: np.ndarray):
    contour = _remove_consecutive_duplicates(contour)
    if len(contour) < 4:
        raise ValueError("Not enough points to compute cubic spline for leading edge detection.")

    s = _compute_arc_length(contour)
    if not np.all(np.diff(s) > 0):
        raise ValueError("Arc-length parameter is not strictly increasing; check for duplicate points.")

    x = contour[:, 0]
    y = contour[:, 1]
    x_spline = CubicSpline(s, x)
    y_spline = CubicSpline(s, y)
    return contour, s, x_spline, y_spline


def _locate_real_le_on_spline(contour: np.ndarray, logger_func=print):
    contour, s, x_spline, y_spline = _build_cubic_contour_spline(contour)

    x = contour[:, 0]
    y = contour[:, 1]

    x_te = 0.5 * (x[0] + x[-1])
    y_te = 0.5 * (y[0] + y[-1])

    sle = None
    for i in range(2, len(contour) - 2):
        dxte = x[i] - x_te
        dyte = y[i] - y_te
        dx = x[i + 1] - x[i]
        dy = y[i + 1] - y[i]
        dotp = dxte * dx + dyte * dy
        if dotp < 0.0:
            sle = s[i]
            break
    if sle is None:
        sle = s[int(np.argmin(x))]

    ds_eps = (s[-1] - s[0]) * 1.0e-10
    for _ in range(50):
        x_le = x_spline(sle)
        y_le = y_spline(sle)
        dxds = x_spline(sle, 1)
        dyds = y_spline(sle, 1)
        dxdd = x_spline(sle, 2)
        dydd = y_spline(sle, 2)

        x_chord = x_le - x_te
        y_chord = y_le - y_te
        res = x_chord * dxds + y_chord * dyds
        ress = dxds * dxds + dyds * dyds + x_chord * dxdd + y_chord * dydd
        if np.isclose(ress, 0.0):
            break
        dsle = -res / ress
        max_step = 0.02 * max(abs(x_chord) + abs(y_chord), 1.0e-12)
        dsle = np.clip(dsle, -max_step, max_step)
        sle = np.clip(sle + dsle, s[0], s[-1])
        if abs(dsle) < ds_eps:
            break
    else:
        logger_func("Warning: LE spline search did not converge; using last estimate.")

    x_le = float(x_spline(sle))
    y_le = float(y_spline(sle))
    le_point = np.array([x_le, y_le], dtype=float)
    return contour, s, x_spline, y_spline, sle, le_point


def _find_real_le_on_spline(
    contour: np.ndarray, logger_func=print
) -> tuple[np.ndarray, int]:
    contour, s, _x_spline, _y_spline, sle, le_point = _locate_real_le_on_spline(
        contour,
        logger_func,
    )

    min_distance = float(config.INPUT_LE_MIN_DISTANCE)
    if not np.isfinite(min_distance) or min_distance < 0:
        raise ValueError("INPUT_LE_MIN_DISTANCE must be finite and non-negative.")
    chord_length = float(np.linalg.norm(0.5 * (contour[0] + contour[-1]) - le_point))
    min_dist_tol = min_distance * chord_length
    insert_idx = int(np.searchsorted(s, sle))

    # Locate the LE before pruning so the original contour defines its position.
    # Remove only consecutive neighbors on either side, preserving both TE points.
    dists = np.linalg.norm(contour - le_point, axis=1)
    too_close = (dists < min_dist_tol) | (dists == 0.0)
    left = right = insert_idx
    while left > 1 and too_close[left - 1]:
        left -= 1
    while right < len(contour) - 1 and too_close[right]:
        right += 1
    contour = np.vstack((contour[:left], le_point, contour[right:]))
    logger_func(
        "Inserted real LE point from spline definition. "
        f"Index {left}, point ({le_point[0]:.8f}, {le_point[1]:.8f}); "
        f"discarded {right - left} original neighboring point(s) "
        f"within {min_distance:.3g} chord."
    )
    le_index = left
    return contour, le_index


def _sample_spline_side(
    x_spline: CubicSpline,
    y_spline: CubicSpline,
    s_start: float,
    s_stop: float,
    count: int,
    le_bunch: float,
    te_bunch: float,
) -> np.ndarray:
    count = max(2, int(count))

    le_bunch = float(np.clip(le_bunch, 0.0, 1.0))
    te_bunch = float(np.clip(te_bunch, 0.0, 1.0))
    ufac_start = np.clip(0.1 - le_bunch * 0.1, 0.0, 0.5)
    beta = np.linspace(ufac_start, 0.65, count) * np.pi
    u = (1.0 - np.cos(beta)) * 0.5
    u = u - u[0]
    if not np.isclose(u[-1], 0.0):
        u = u / u[-1]
    if te_bunch > 0.0:
        te_exponent = 1.0 + te_bunch * 0.15
        u = 1.0 - (1.0 - u) ** te_exponent
    u[0] = 0.0
    u[-1] = 1.0

    s_values = s_start + (s_stop - s_start) * u
    return np.column_stack((x_spline(s_values), y_spline(s_values)))


def _repanel_contour_from_spline(
    contour: np.ndarray,
    logger_func=print,
    points_per_surface: int | None = None,
    le_bunch: float | None = None,
    te_bunch: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Samples fresh LE->TE upper/lower point sets from the same cubic contour
    spline used for real-LE detection.
    """
    contour, s, x_spline, y_spline, sle, le_point = _locate_real_le_on_spline(
        contour,
        logger_func,
    )

    le_index = int(np.searchsorted(s, sle))
    if le_index <= 0 or le_index >= len(contour):
        raise ValueError("Leading edge is at contour boundary; cannot repanel input.")

    configured_count = (
        config.INPUT_REPANEL_POINTS_PER_SURFACE
        if points_per_surface is None
        else int(points_per_surface)
    )
    if configured_count > 0:
        upper_count = lower_count = configured_count
    else:
        upper_count = le_index + 1
        lower_count = len(contour) - le_index

    le_bunch = config.INPUT_REPANEL_LE_BUNCH if le_bunch is None else float(le_bunch)
    te_bunch = config.INPUT_REPANEL_TE_BUNCH if te_bunch is None else float(te_bunch)

    upper_surface = _sample_spline_side(
        x_spline,
        y_spline,
        sle,
        s[0],
        upper_count,
        le_bunch,
        te_bunch,
    )
    lower_surface = _sample_spline_side(
        x_spline,
        y_spline,
        sle,
        s[-1],
        lower_count,
        le_bunch,
        te_bunch,
    )

    upper_surface[0] = le_point
    lower_surface[0] = le_point
    upper_surface[-1] = contour[0]
    lower_surface[-1] = contour[-1]

    logger_func(
        "Repaneled input cubic spline. "
        f"Upper points: {len(upper_surface)}, lower points: {len(lower_surface)}, "
        f"LE bunch: {le_bunch:.3g}, TE bunch: {te_bunch:.3g}."
    )
    return upper_surface, lower_surface


def _split_contour_at_le(
    contour: np.ndarray, le_index: int
) -> tuple[np.ndarray, np.ndarray]:
    if le_index <= 0 or le_index >= len(contour) - 1:
        raise ValueError("Leading edge index is at contour boundary; input may be malformed.")
    upper_surface = np.flipud(contour[: le_index + 1])
    lower_surface = contour[le_index:]
    return upper_surface, lower_surface


def prepare_surfaces_with_real_le(
    upper_surface: np.ndarray,
    lower_surface: np.ndarray,
    logger_func=print,
    repanel: bool = False,
    points_per_surface: int | None = None,
    le_bunch: float | None = None,
    te_bunch: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Builds a closed contour from upper/lower surfaces, finds the real leading edge
    using the spline-normal definition, inserts that point, and splits back into
    LE->TE ordered surfaces.
    """
    contour = _build_contour_from_surfaces(upper_surface, lower_surface)
    if repanel:
        return _repanel_contour_from_spline(
            contour,
            logger_func,
            points_per_surface=points_per_surface,
            le_bunch=le_bunch,
            te_bunch=te_bunch,
        )
    contour, le_index = _find_real_le_on_spline(contour, logger_func)
    return _split_contour_at_le(contour, le_index)


def prepare_surfaces_from_selig_contour(
    all_coords: np.ndarray,
    logger_func=print,
    repanel: bool = False,
    points_per_surface: int | None = None,
    le_bunch: float | None = None,
    te_bunch: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Takes a Selig-style contour (TE upper -> around LE -> TE lower),
    finds/inserts the real leading edge, and splits into LE->TE surfaces.
    """
    if repanel:
        return _repanel_contour_from_spline(
            all_coords,
            logger_func,
            points_per_surface=points_per_surface,
            le_bunch=le_bunch,
            te_bunch=te_bunch,
        )
    contour, le_index = _find_real_le_on_spline(all_coords, logger_func)
    return _split_contour_at_le(contour, le_index)


def normalize_airfoil_data(
    upper_surface,
    lower_surface,
    logger_func=print,
    real_le_prepared: bool = False,
    repanel: bool | None = None,
    points_per_surface: int | None = None,
    le_bunch: float | None = None,
    te_bunch: float | None = None,
):
    """
    Normalizes airfoil coordinates to have a chord length of 1, with the
    leading edge at (0,0) and the trailing edge chord-line at (1,0) if appropriate.

    This process preserves the shape of the airfoil by performing translation,
    rotation, and scaling. For thick trailing edges, y-normalization is only performed
    if the TE y-values are not symmetric about y=0.
    """
    # Ensure LE is the real spline-defined LE and surfaces are ordered LE->TE.
    if not real_le_prepared:
        if repanel is None:
            repanel = config.ENABLE_INPUT_REPANELING
        upper_surface, lower_surface = prepare_surfaces_with_real_le(
            upper_surface,
            lower_surface,
            logger_func,
            repanel=repanel,
            points_per_surface=points_per_surface,
            le_bunch=le_bunch,
            te_bunch=te_bunch,
        )

    le_point = upper_surface[0].copy()
    te_upper = upper_surface[-1]
    te_lower = lower_surface[-1]
    te_point = (te_upper + te_lower) / 2.0

    logger_func(f"Normalizing airfoil. Original LE: {le_point}, Original TE (midpoint): {te_point}")

    # Translate so LE is at the origin (0,0)
    upper_translated = upper_surface - le_point
    lower_translated = lower_surface - le_point
    te_translated = te_point - le_point

    # Rotate so the TE point lies on the positive x-axis.
    if np.allclose(te_translated, [0.0, 0.0]):
        logger_func("Warning: Leading and trailing edges are coincident. Cannot determine rotation.")
        rotation_angle = 0.0
    else:
        rotation_angle = -np.arctan2(te_translated[1], te_translated[0])

    if abs(rotation_angle) > 0:
        rotation_matrix = np.array(
            [
                [np.cos(rotation_angle), -np.sin(rotation_angle)],
                [np.sin(rotation_angle), np.cos(rotation_angle)],
            ]
        )
        upper_rotated = upper_translated @ rotation_matrix.T
        lower_rotated = lower_translated @ rotation_matrix.T
        te_rotated = te_translated @ rotation_matrix.T
    else:
        upper_rotated = upper_translated
        lower_rotated = lower_translated
        te_rotated = te_translated

    chord_length = te_rotated[0]

    if np.isclose(chord_length, 0):
        raise ValueError("Cannot normalize airfoil with zero chord length.")

    logger_func(
        f"Detected chord length: {chord_length:.6f}, rotating by {np.rad2deg(rotation_angle):.4f} degrees."
    )

    upper_normalized = upper_rotated / chord_length
    lower_normalized = lower_rotated / chord_length

    # --- Trailing edge y-normalization logic ---
    y_te_upper = upper_normalized[-1, 1]
    y_te_lower = lower_normalized[-1, 1]
    tol = 1e-8
    if np.isclose(y_te_upper, y_te_lower, atol=tol):
        # Not thickened, proceed as before: shift so TE is at y=0
        y_shift = (y_te_upper + y_te_lower) / 2.0
        logger_func(f"TE y-values equal (not thickened). Shifting y by {-y_shift:.8f}.")
        upper_normalized[:, 1] -= y_shift
        lower_normalized[:, 1] -= y_shift
    elif np.isclose(y_te_upper, -y_te_lower, atol=tol):
        # Thickened and symmetric, do not shift y
        logger_func(
            "TE y-values are symmetric about y=0 (thickened trailing edge). No y-shift performed."
        )
    else:
        # Not symmetric, shift so TE midpoint is at y=0
        y_shift = (y_te_upper + y_te_lower) / 2.0
        logger_func(f"TE y-values not symmetric. Shifting y by {-y_shift:.8f}.")
        upper_normalized[:, 1] -= y_shift
        lower_normalized[:, 1] -= y_shift

    # Enforce exact normalized boundary conditions after rotation/scaling.
    # For split trailing edges, the rotation is based on the TE midpoint, which can leave
    # the individual upper/lower TE points slightly skewed in x due to floating-point drift.
    upper_normalized[0] = np.array([0.0, 0.0], dtype=float)
    lower_normalized[0] = np.array([0.0, 0.0], dtype=float)
    upper_normalized[-1, 0] = 1.0
    lower_normalized[-1, 0] = 1.0

    y_te_upper = float(upper_normalized[-1, 1])
    y_te_lower = float(lower_normalized[-1, 1])
    if np.isclose(y_te_upper, y_te_lower, atol=tol):
        upper_normalized[-1, 1] = 0.0
        lower_normalized[-1, 1] = 0.0
    else:
        te_half_gap = 0.5 * (y_te_upper - y_te_lower)
        upper_normalized[-1, 1] = te_half_gap
        lower_normalized[-1, 1] = -te_half_gap

    return upper_normalized, lower_normalized


class AirfoilData(NamedTuple):
    """Normalized LE-to-TE surfaces and trailing-edge geometry from the input."""

    upper: np.ndarray
    lower: np.ndarray
    name: str
    blunt_te: bool
    te_thickness: float


def load_airfoil_data(filename, logger_func=print, repanel_input: bool | None = None, *,
                      points_per_surface: int = config.INPUT_REPANEL_POINTS_PER_SURFACE,
                      le_bunch: float = config.INPUT_REPANEL_LE_BUNCH,
                      te_bunch: float = config.INPUT_REPANEL_TE_BUNCH) -> AirfoilData:
    """Read a DAT file; parsing and preparation are also available for text."""
    with open(filename, "r") as stream:
        text = stream.read()
    return parse_airfoil_data(text, logger_func=logger_func, repanel_input=repanel_input,
                             points_per_surface=points_per_surface,
                             le_bunch=le_bunch, te_bunch=te_bunch)


def parse_airfoil_data(text: str, logger_func=print, repanel_input: bool | None = None, *,
                      points_per_surface: int = config.INPUT_REPANEL_POINTS_PER_SURFACE,
                      le_bunch: float = config.INPUT_REPANEL_LE_BUNCH,
                      te_bunch: float = config.INPUT_REPANEL_TE_BUNCH) -> AirfoilData:
    """Parse Selig or Lednicer DAT text into normalized surfaces."""
    input_repanel = config.ENABLE_INPUT_REPANELING if repanel_input is None else bool(repanel_input)
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        raise ValueError("Airfoil data is empty or contains no valid data.")

    airfoil_name = lines[0]
    coords_start_line = 1

    is_lednicer = False
    num_upper_points = 0
    num_lower_points = 0

    # 1. Try Lednicer with count line (both numbers close to int and > 1)
    if len(lines) > 1:
        parts = lines[1].split()
        if len(parts) == 2:
            try:
                n1 = float(parts[0])
                n2 = float(parts[1])
                is_n1_int = abs(n1 - int(round(n1))) < 1e-6 and n1 > 1
                is_n2_int = abs(n2 - int(round(n2))) < 1e-6 and n2 > 1
                if is_n1_int and is_n2_int:
                    num_upper_points = int(round(n1))
                    num_lower_points = int(round(n2))
                    total_points = num_upper_points + num_lower_points
                    if abs(len(lines) - (2 + total_points)) <= 1:
                        is_lednicer = True
                        coords_start_line = 2
            except ValueError:
                pass

    # 2. Slope-based detection if not already Lednicer
    if not is_lednicer:
        slope_start = coords_start_line
        sample_coords = []
        for i in range(slope_start, min(slope_start + 5, len(lines))):
            try:
                x, y = map(float, lines[i].split())
                sample_coords.append(x)
            except Exception:
                break
        if len(sample_coords) >= 3:
            if sample_coords[-1] > sample_coords[0]:
                is_lednicer = True
                logger_func(f"Detected Lednicer format for '{airfoil_name}' (by x slope).")
            elif sample_coords[-1] < sample_coords[0]:
                is_lednicer = False
                logger_func(f"Detected Selig-like format for '{airfoil_name}' (by x slope).")
            else:
                logger_func(f"Ambiguous x slope for '{airfoil_name}'. Defaulting to Selig-like format.")
                is_lednicer = False
        else:
            logger_func(
                f"Insufficient coordinate data to determine format for '{airfoil_name}'. Defaulting to Selig-like format."
            )
            is_lednicer = False

    if is_lednicer:
        if coords_start_line == 2:
            logger_func(
                f"Detected Lednicer format for '{airfoil_name}' (by count line). "
                f"Expected upper points: {num_upper_points}, lower points: {num_lower_points}."
            )
            all_coords_raw = np.array(
                [list(map(float, line.split())) for line in lines[coords_start_line:]]
            )
            if len(all_coords_raw) != (num_upper_points + num_lower_points):
                logger_func(
                    f"Warning: Declared points ({num_upper_points + num_lower_points}) "
                    f"do not match actual points read ({len(all_coords_raw)}). Attempting to proceed."
                )
            upper_surface = all_coords_raw[:num_upper_points]
            lower_surface = all_coords_raw[num_upper_points:]
        else:
            logger_func(f"Detected Lednicer format for '{airfoil_name}' (by x slope, no count line).")
            all_coords_raw = np.array(
                [list(map(float, line.split())) for line in lines[coords_start_line:]]
            )
            midpoint = len(all_coords_raw) // 2
            upper_surface = all_coords_raw[:midpoint]
            lower_surface = all_coords_raw[midpoint:]
        # Basic validation: check if LE point is consistent
        if not (
            np.allclose(upper_surface[0], lower_surface[0])
            and np.allclose(upper_surface[0], [0.0, 0.0])
        ):
            logger_func(
                "Warning: Leading edge points are not consistent or not at (0,0) in Lednicer format. "
                "Data may need normalization."
            )
    else:
        logger_func(f"Detected Selig-like format for '{airfoil_name}'.")
        coords_str = lines[coords_start_line:]
        all_coords = np.array([list(map(float, line.split())) for line in coords_str if line])
        upper_surface, lower_surface = prepare_surfaces_from_selig_contour(
            all_coords,
            logger_func,
            repanel=input_repanel,
            points_per_surface=points_per_surface,
            le_bunch=le_bunch,
            te_bunch=te_bunch,
        )

    # Always normalize the data to ensure consistency.
    upper_surface, lower_surface = normalize_airfoil_data(
        upper_surface,
        lower_surface,
        logger_func,
        real_le_prepared=is_lednicer is False,
        repanel=input_repanel,
        points_per_surface=points_per_surface,
        le_bunch=le_bunch,
        te_bunch=te_bunch,
    )

    # Detect thickened trailing edge (symmetric about y=0)
    y_te_upper = upper_surface[-1, 1]
    y_te_lower = lower_surface[-1, 1]
    tol = 1e-8
    te_thickness = abs(y_te_upper - y_te_lower)
    thickened = False
    if (not np.isclose(y_te_upper, y_te_lower, atol=tol)) and np.isclose(
        y_te_upper, -y_te_lower, atol=tol
    ):
        thickened = True
        logger_func("Trailing edge is thickened and symmetric about y=0.")

    return AirfoilData(upper_surface, lower_surface, airfoil_name, thickened, te_thickness)


def find_shoulder_x_coords(upper_data, lower_data):
    """
    Identifies the x-coordinates for the upper and lower shared vertices (shoulder points)
    based on maximum/minimum y-values in the original airfoil data.
    """
    upper_max_y_idx = np.argmax(upper_data[:, 1])
    upper_shoulder_x = upper_data[upper_max_y_idx, 0]

    lower_min_y_idx = np.argmin(lower_data[:, 1])
    lower_shoulder_x = lower_data[lower_min_y_idx, 0]

    return upper_shoulder_x, lower_shoulder_x


def export_airfoil_to_selig_format(upper_surface, lower_surface, airfoil_name, filename):
    """
    Export airfoil data in Selig format to a .dat file.
    """
    with open(filename, "w") as f:
        f.write(f"{airfoil_name}\n")

        for i in range(len(upper_surface) - 1, -1, -1):
            x, y = upper_surface[i]
            f.write(f"{x:.6f} {y:.6f}\n")

        for i in range(1, len(lower_surface)):
            x, y = lower_surface[i]
            f.write(f"{x:.6f} {y:.6f}\n")
