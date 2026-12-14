"""Geometry-preserving Boehm knot insertion for fixed-x PSO optimization seeds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, insert

from . import config as core_config

DEFAULT_PSO_MAX_POLE_SPAN: float = 0.34
DEFAULT_PSO_MIN_POLES: int = 8
DEFAULT_PSO_MAX_POLES: int = core_config.AUTO_FIT_MAX_POLES

PSO_CHECK_PARAMETERS = np.unique(
    np.r_[0.0, np.linspace(0.0, 1.0, 2001), np.geomspace(1e-8, 0.03, 100), 1.0]
)
PSO_CHECK_PARAMETERS.setflags(write=False)


def _validate_reference(curve: BSpline) -> None:
    if not isinstance(curve, BSpline):
        raise ValueError("Expected a scipy.interpolate.BSpline reference curve.")
    if isinstance(curve.k, bool) or int(curve.k) < 2:
        raise ValueError("Reference B-spline degree must be an integer >= 2.")
    coefficients = np.asarray(curve.c, dtype=float)
    knots = np.asarray(curve.t, dtype=float)
    if (
        coefficients.ndim != 2
        or coefficients.shape[1] != 2
        or len(coefficients) < int(curve.k) + 1
        or len(knots) != len(coefficients) + int(curve.k) + 1
        or not np.isfinite(coefficients).all()
        or not np.isfinite(knots).all()
        or float(knots[curve.k]) != 0.0
        or float(knots[-curve.k - 1]) != 1.0
        or not np.allclose(curve([0.0, 1.0])[:, 0], [0.0, 1.0], rtol=0.0, atol=1e-12)
        or abs(float(curve(0.0)[1])) > 1e-12
        or np.any(np.diff(coefficients[:, 0]) < -1e-12)
    ):
        raise ValueError(
            "Expected finite normalized LE-to-TE reference splines with monotone x"
        )


def _validate_pso_params(
    degree: int,
    max_pole_span: float | None,
    min_poles: int,
    max_poles: int,
) -> tuple[float | None, int, int]:
    if (
        isinstance(min_poles, bool)
        or not isinstance(min_poles, (int, np.integer))
        or int(min_poles) < degree + 1
    ):
        raise ValueError("min_poles must be an integer >= degree + 1.")
    if (
        isinstance(max_poles, bool)
        or not isinstance(max_poles, (int, np.integer))
        or int(max_poles) < int(min_poles)
    ):
        raise ValueError("max_poles must be an integer >= min_poles.")
    if max_pole_span is not None:
        if (
            isinstance(max_pole_span, bool)
            or not np.isfinite(max_pole_span)
            or float(max_pole_span) <= 0.0
            or float(max_pole_span) > 1.0
        ):
            raise ValueError("max_pole_span must be None or in (0, 1].")
        max_pole_span = float(max_pole_span)
    return max_pole_span, int(min_poles), int(max_poles)


def _max_active_pole_span(curve: BSpline) -> float:
    """Return max chordwise pole gap excluding vertical LE tangent pole pairs."""
    x = np.asarray(curve.c[:, 0], dtype=float)
    start = 1 if len(x) > 2 and abs(float(x[1] - x[0])) <= 1e-12 else 0
    return float(np.max(np.diff(x[start:])))


def _insert_knot_clean(curve: BSpline, u: float) -> BSpline:
    """Insert a knot via Boehm/FITPACK and strip trailing padded zero rows."""
    ins = insert(float(u), curve)
    n_valid = len(ins.t) - int(ins.k) - 1
    return BSpline(ins.t.copy(), ins.c[:n_valid].copy(), int(ins.k))


def refine_curve_for_pso(
    curve: BSpline,
    *,
    max_pole_span: float | None = DEFAULT_PSO_MAX_POLE_SPAN,
    min_poles: int = DEFAULT_PSO_MIN_POLES,
    max_poles: int = DEFAULT_PSO_MAX_POLES,
) -> BSpline:
    """Insert interior knots without altering geometry until pole span/count targets hold."""
    _validate_reference(curve)
    k = int(curve.k)
    n0 = len(curve.c)
    max_pole_span, min_poles, max_poles = _validate_pso_params(
        k, max_pole_span, min_poles, max_poles
    )

    def _meets_target(c: BSpline) -> bool:
        return len(c.c) >= min_poles and (
            max_pole_span is None or _max_active_pole_span(c) <= max_pole_span + 1e-12
        )

    base = BSpline(curve.t.copy(), curve.c.copy(), k)
    if _meets_target(base) or n0 >= max_poles:
        return base

    interior_breaks = np.unique(base.t[k : len(base.t) - k])
    if n0 == k + 1 and len(interior_breaks) == 2:
        start_n = max(min_poles, n0 + 1)
        last_cand = base
        for target_n in range(start_n, max_poles + 1):
            m = target_n - (k + 1)
            knots_to_add = np.linspace(0.0, 1.0, m + 2)[1:-1]
            cand = BSpline(base.t.copy(), base.c.copy(), k)
            for u_k in knots_to_add:
                cand = _insert_knot_clean(cand, float(u_k))
            last_cand = cand
            if _meets_target(cand):
                return cand
        return last_cand

    curr = base
    while len(curr.c) < max_poles and not _meets_target(curr):
        breaks = np.unique(curr.t[k : len(curr.t) - k])
        best_cand: BSpline | None = None
        best_score: tuple[int, float, float] | None = None
        for idx in range(len(breaks) - 1):
            u_a = float(breaks[idx])
            u_b = float(breaks[idx + 1])
            dt = u_b - u_a
            if dt <= 1e-12:
                continue
            u_mid = 0.5 * (u_a + u_b)
            cand = _insert_knot_clean(curr, u_mid)
            span = _max_active_pole_span(cand)
            if _meets_target(cand) or (
                max_pole_span is not None and span <= max_pole_span + 1e-12
            ):
                score = (0, -round(dt, 12), span)
            else:
                score = (1, round(span, 12), -round(dt, 12))
            if best_score is None or score < best_score:
                best_score = score
                best_cand = cand
        if best_cand is None:
            break
        curr = best_cand
    return curr


@dataclass
class PSOConversion:
    """Derived PSO-ready B-spline pair with exact geometry preservation."""

    curves: tuple[BSpline, BSpline]
    source_poles: tuple[int, int]
    poles: tuple[int, int]
    max_pole_spans: tuple[float, float]
    max_error_over_chord: float
    side_max_errors_over_chord: tuple[float, float]

    def is_fitted(self) -> bool:
        return self.curves is not None

    def curve(self, side: int) -> BSpline:
        if side not in (0, 1):
            raise ValueError("PSO surface index must be 0 (upper) or 1 (lower)")
        return self.curves[side]

    @property
    def upper_curve(self) -> BSpline:
        return self.curves[0]

    @property
    def lower_curve(self) -> BSpline:
        return self.curves[1]

    @property
    def upper_control_points(self) -> np.ndarray:
        return self.curves[0].c

    @property
    def lower_control_points(self) -> np.ndarray:
        return self.curves[1].c

    @property
    def upper_knot_vector(self) -> np.ndarray:
        return self.curves[0].t

    @property
    def lower_knot_vector(self) -> np.ndarray:
        return self.curves[1].t

    @property
    def degree(self) -> int:
        return int(self.curves[0].k)

    @property
    def degree_upper(self) -> int:
        return int(self.curves[0].k)

    @property
    def degree_lower(self) -> int:
        return int(self.curves[1].k)

    @property
    def num_cp_upper(self) -> int:
        return int(self.poles[0])

    @property
    def num_cp_lower(self) -> int:
        return int(self.poles[1])

    @property
    def added_poles(self) -> tuple[int, int]:
        return (
            self.poles[0] - self.source_poles[0],
            self.poles[1] - self.source_poles[1],
        )

    @property
    def is_sharp_te(self) -> bool:
        return bool(np.linalg.norm(self.curves[0].c[-1] - self.curves[1].c[-1]) <= 1e-8)

    def calculate_curvature_comb_data(
        self, num_points_per_segment: int = 200, scale_factor: float = 0.050
    ):
        from . import bspline_helper

        return bspline_helper.calculate_curvature_comb_data(
            self.curves[0], self.curves[1], num_points_per_segment, scale_factor
        )


def convert_for_pso(
    upper: BSpline,
    lower: BSpline,
    *,
    max_pole_span: float | None = DEFAULT_PSO_MAX_POLE_SPAN,
    min_poles: int = DEFAULT_PSO_MIN_POLES,
    max_poles: int = DEFAULT_PSO_MAX_POLES,
    allow_asymmetric: bool = True,
) -> PSOConversion:
    """Prepare a fitted airfoil B-spline pair for fixed-x PSO optimization."""
    u_ref = refine_curve_for_pso(
        upper,
        max_pole_span=max_pole_span,
        min_poles=min_poles,
        max_poles=max_poles,
    )
    l_ref = refine_curve_for_pso(
        lower,
        max_pole_span=max_pole_span,
        min_poles=min_poles,
        max_poles=max_poles,
    )

    if not allow_asymmetric and len(u_ref.c) != len(l_ref.c):
        target_poles = max(len(u_ref.c), len(l_ref.c))
        effective_max = max(int(max_poles), target_poles)
        if len(u_ref.c) < target_poles:
            u_ref = refine_curve_for_pso(
                upper,
                max_pole_span=max_pole_span,
                min_poles=target_poles,
                max_poles=effective_max,
            )
        if len(l_ref.c) < target_poles:
            l_ref = refine_curve_for_pso(
                lower,
                max_pole_span=max_pole_span,
                min_poles=target_poles,
                max_poles=effective_max,
            )

    err_u = float(
        np.max(np.linalg.norm(u_ref(PSO_CHECK_PARAMETERS) - upper(PSO_CHECK_PARAMETERS), axis=1))
    )
    err_l = float(
        np.max(np.linalg.norm(l_ref(PSO_CHECK_PARAMETERS) - lower(PSO_CHECK_PARAMETERS), axis=1))
    )
    return PSOConversion(
        curves=(u_ref, l_ref),
        source_poles=(len(upper.c), len(lower.c)),
        poles=(len(u_ref.c), len(l_ref.c)),
        max_pole_spans=(
            _max_active_pole_span(u_ref),
            _max_active_pole_span(l_ref),
        ),
        max_error_over_chord=max(err_u, err_l),
        side_max_errors_over_chord=(err_u, err_l),
    )
