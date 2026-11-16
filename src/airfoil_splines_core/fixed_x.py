"""Paired conversion of normalized airfoils to exact ``x(u) = u**2`` splines.

The ordinate fit is a linear least-squares solve.  It does not optimize knots,
smooth the result, repair curvature, or alter the supplied reference curves.
Degree and pole count are configurable.  Unless an explicit compatible knot
vector is supplied, the converter uses clamped knots with uniformly spaced
simple interior knots in parameter ``u``.  The production default is degree 4
with 35 poles.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from . import bspline_helper


def uniform_fixed_x_knots(degree: int, pole_count: int) -> np.ndarray:
    """Return a clamped unit-domain vector with simple uniform interior knots."""
    if (
        not isinstance(degree, (int, np.integer))
        or isinstance(degree, bool)
        or degree < 2
    ):
        raise ValueError("Fixed-x degree must be an integer of at least two")
    if (
        not isinstance(pole_count, (int, np.integer))
        or isinstance(pole_count, bool)
        or pole_count < degree + 1
    ):
        raise ValueError(
            "Fixed-x pole count must be an integer of at least degree plus one"
        )
    interior_count = int(pole_count) - int(degree) - 1
    return np.r_[
        np.zeros(int(degree) + 1),
        np.arange(1, interior_count + 1) / (interior_count + 1),
        np.ones(int(degree) + 1),
    ]


# Shared production basis selected for curvature-feature preservation across
# the accepted reference population.  Keep alternatives explicit at call sites.
DEFAULT_FIXED_X_DEGREE = 4
DEFAULT_FIXED_X_POLES = 35
DEFAULT_FIXED_X_KNOTS = uniform_fixed_x_knots(
    DEFAULT_FIXED_X_DEGREE, DEFAULT_FIXED_X_POLES
)
DEFAULT_FIXED_X_KNOTS.setflags(write=False)

# Fit and report grids are deliberately separate.  The held-out grid includes
# additional samples close to the leading edge.
FIXED_X_FIT_PARAMETERS = np.unique(
    np.r_[np.linspace(0., 1., 2401), np.geomspace(1e-7, .03, 100)]
)
FIXED_X_CHECK_PARAMETERS = np.unique(
    np.r_[0., (np.arange(16000) + .5) / 16000,
          np.geomspace(1e-8, .03, 200), 1.]
)
FIXED_X_FIT_PARAMETERS.setflags(write=False)
FIXED_X_CHECK_PARAMETERS.setflags(write=False)


@dataclass
class FixedXConversion:
    """A derived fixed-abscissa representation and its conversion errors."""

    knots: np.ndarray
    ordinates: np.ndarray
    abscissae: np.ndarray
    degree: int
    max_error_over_chord: float
    side_max_errors_over_chord: tuple[float, float]

    @property
    def pole_count(self) -> int:
        return len(self.abscissae)

    @property
    def upper_control_points(self) -> np.ndarray:
        return np.c_[self.abscissae, self.ordinates[0]]

    @property
    def lower_control_points(self) -> np.ndarray:
        return np.c_[self.abscissae, self.ordinates[1]]

    @property
    def upper_curve(self) -> BSpline:
        return self.curve(0)

    @property
    def lower_curve(self) -> BSpline:
        return self.curve(1)

    @property
    def upper_knot_vector(self) -> np.ndarray:
        return self.knots

    @property
    def lower_knot_vector(self) -> np.ndarray:
        return self.knots

    @property
    def degree_upper(self) -> int:
        return self.degree

    @property
    def degree_lower(self) -> int:
        return self.degree

    def curve(self, side: int) -> BSpline:
        if side not in (0, 1):
            raise ValueError("Fixed-x surface index must be 0 (upper) or 1 (lower)")
        return BSpline(
            self.knots,
            np.c_[self.abscissae, self.ordinates[side]],
            self.degree,
        )

    def calculate_curvature_comb_data(
        self, num_points_per_segment=200, scale_factor=0.050
    ):
        """Return comb segments using the same representation as a fitted model."""
        return bspline_helper.calculate_curvature_comb_data(
            self.upper_curve,
            self.lower_curve,
            num_points_per_segment,
            scale_factor,
        )


def parameters_at_x(curve: BSpline, x) -> np.ndarray:
    """Invert a normalized monotone spline with vectorized bracketed bisection."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.any((x < 0.) | (x > 1.)):
        raise ValueError("Chord positions must be finite and within [0, 1]")
    low, high = np.zeros_like(x), np.ones_like(x)
    for _ in range(56):
        middle = (low + high) / 2.
        below = curve(middle)[..., 0] < x
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    return np.where(x == 0., 0., np.where(x == 1., 1., (low + high) / 2.))


def heights_at_x(curve: BSpline, x) -> np.ndarray:
    """Evaluate a normalized parametric curve's ordinate at chord positions."""
    return curve(parameters_at_x(curve, x))[..., 1]


def _validate_reference(curve: BSpline) -> None:
    coefficients = np.asarray(curve.c)
    knots = np.asarray(curve.t)
    if (
        coefficients.ndim != 2
        or coefficients.shape[1] != 2
        or not np.isfinite(coefficients).all()
        or not np.isfinite(knots).all()
        or curve.t[curve.k] != 0.
        or curve.t[-curve.k - 1] != 1.
        or not np.allclose(
            curve([0., 1.])[:, 0], [0., 1.], rtol=0., atol=1e-12
        )
        or abs(float(curve(0.)[1])) > 1e-12
        or np.any(np.diff(coefficients[:, 0]) < -1e-12)
    ):
        raise ValueError(
            "Expected finite normalized LE-to-TE reference splines with monotone x"
        )


def _validate_basis(knots, degree: int) -> tuple[np.ndarray, int]:
    if (
        not isinstance(degree, (int, np.integer))
        or isinstance(degree, bool)
        or degree < 2
    ):
        raise ValueError("Fixed-x degree must be an integer of at least two")
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 1:
        raise ValueError("Fixed-x knots must be a one-dimensional vector")
    count = len(knots) - int(degree) - 1
    interior = knots[degree + 1:-degree - 1]
    if (
        count < degree + 1
        or not np.isfinite(knots).all()
        or np.any(np.diff(knots) < 0.)
        or not np.all(knots[:degree + 1] == 0.)
        or not np.all(knots[-degree - 1:] == 1.)
        or np.any((interior <= 0.) | (interior >= 1.))
    ):
        raise ValueError(
            "Expected clamped unit-domain knots compatible with the fixed-x degree"
        )
    if interior.size:
        _, multiplicities = np.unique(interior, return_counts=True)
        if np.any(multiplicities > degree):
            raise ValueError("Fixed-x interior-knot multiplicity exceeds the degree")
    return knots, count


def convert_to_fixed_x(
    upper: BSpline,
    lower: BSpline,
    *,
    knots=None,
    degree: int = DEFAULT_FIXED_X_DEGREE,
    pole_count: int | None = None,
) -> FixedXConversion:
    """Fit paired ordinates while preserving endpoints and enforcing nose G2.

    With no explicit ``knots``, the production basis is degree 4 with 35 poles
    and clamped, uniformly spaced simple interior knots.  With
    explicit knots, the pole count is ``len(knots) - degree - 1``; an optional
    ``pole_count`` is then checked for consistency.  The abscissae always
    represent the exact normalized mapping ``x(u) = u**2``.

    With a common first knot interval and opposite equal first ordinate poles,
    the upper and lower splines have identical leading-edge curvature.
    """
    if knots is None:
        selected_count = DEFAULT_FIXED_X_POLES if pole_count is None else pole_count
        if degree == DEFAULT_FIXED_X_DEGREE and selected_count == DEFAULT_FIXED_X_POLES:
            knots = DEFAULT_FIXED_X_KNOTS
        else:
            knots = uniform_fixed_x_knots(degree, selected_count)
    knots, count = _validate_basis(knots, degree)
    if pole_count is not None and pole_count != count:
        raise ValueError(
            "Fixed-x pole count is incompatible with the supplied knot vector"
        )
    for curve in (upper, lower):
        _validate_reference(curve)

    targets = np.array([
        heights_at_x(curve, FIXED_X_FIT_PARAMETERS**2)
        for curve in (upper, lower)
    ])
    basis = BSpline(knots, np.eye(count), degree)(FIXED_X_FIT_PARAMETERS)
    matrix = np.zeros((2 * len(FIXED_X_FIT_PARAMETERS), 1 + 2 * (count - 3)))
    fixed = np.zeros_like(targets)
    for side, sign in enumerate((1., -1.)):
        rows = slice(
            side * len(FIXED_X_FIT_PARAMETERS),
            (side + 1) * len(FIXED_X_FIT_PARAMETERS),
        )
        matrix[rows, 0] = sign * basis[:, 1]
        matrix[
            rows,
            1 + side * (count - 3):1 + (side + 1) * (count - 3),
        ] = basis[:, 2:-1]
        fixed[side] = targets[side, -1] * basis[:, -1]

    solution, _, rank, _ = np.linalg.lstsq(
        matrix, (targets - fixed).ravel(), rcond=None
    )
    if (
        rank != matrix.shape[1]
        or not np.isfinite(solution).all()
        or solution[0] <= 0.
    ):
        raise ValueError("Fixed-x conversion has no regular full-rank solution")

    ordinates = np.zeros((2, count))
    ordinates[:, 1] = (solution[0], -solution[0])
    ordinates[:, -1] = targets[:, -1]
    for side in (0, 1):
        ordinates[side, 2:-1] = solution[
            1 + side * (count - 3):1 + (side + 1) * (count - 3)
        ]

    # B-spline coefficients for the polynomial u**2 on this degree/knot basis.
    windows = np.lib.stride_tricks.sliding_window_view(knots[1:-1], degree)
    abscissae = (
        windows.sum(axis=1)**2 - (windows * windows).sum(axis=1)
    ) / (degree * (degree - 1))
    abscissae[-1] = 1.

    result = FixedXConversion(
        knots.copy(), ordinates, abscissae, int(degree), 0., (0., 0.)
    )
    errors = tuple(
        float(np.max(np.abs(
            result.curve(side)(FIXED_X_CHECK_PARAMETERS)[:, 1]
            - heights_at_x(reference, FIXED_X_CHECK_PARAMETERS**2)
        )))
        for side, reference in enumerate((upper, lower))
    )
    result.side_max_errors_over_chord = errors
    result.max_error_over_chord = max(errors)
    return result
