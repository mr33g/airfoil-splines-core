"""Exact-G2 / exact-G3 ordered-x B-spline solver for arbitrary degree >= 3.

Parameterizes upper and lower normalized surfaces directly so that:
- Leading edge is fixed at (0, 0) with vertical tangents (P1_x = 0).
- Trailing edge endpoints match the supplied normalized surface endpoints.
- Control-point x coordinates are strictly increasing on [0, 1] via a
  Marsden-floored softmax spacing map (prevents pole collapse and TE handle
  degeneracy by construction, with zero inequality constraints).
- Geometric G2 at the leading edge is exact by construction via one shared
  nose radius R = exp(z[0]).
- Geometric G3 at the leading edge (when continuity == 3) is exact by
  construction via one dimensionless shared curvature-slope parameter
  S_tilde = R^2 * d(kappa)/ds(0), solving y2 in closed form for each side.

Solved with scipy.optimize.least_squares (TRF) and exact implicit-x Jacobians.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.interpolate import BSpline
try:
    from scipy.interpolate import _dierckx as _scipy_dierckx
except ImportError:  # pragma: no cover
    _scipy_dierckx = None
from scipy.optimize import least_squares

from ..bspline_helper import create_knot_vector


def _eval_spline(
    t: np.ndarray,
    c: np.ndarray,
    k: int,
    u: np.ndarray,
    nu: int = 0,
) -> np.ndarray:
    """Evaluate a clamped B-spline via C backend without BSpline wrapper overhead."""
    if _scipy_dierckx is not None:
        return _scipy_dierckx.evaluate_spline(t, c, k, u, nu, True)
    return BSpline(t, c, k)(u, nu=nu)


def invert_x_bisection(curve: BSpline, x: np.ndarray, iters: int = 52) -> np.ndarray:
    """Invert x(u) on [0, 1] using pure vectorized bisection."""
    x_arr = np.asarray(x, dtype=float)
    start = float(curve(0.0)[0])
    end = float(curve(1.0)[0])
    lo = np.zeros(len(x_arr), dtype=float)
    hi = np.ones(len(x_arr), dtype=float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        left = curve(mid)[:, 0] < x_arr
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    u = 0.5 * (lo + hi)
    u[x_arr <= start] = 0.0
    u[x_arr >= end] = 1.0
    return u


def invert_x(
    curve: BSpline, x: np.ndarray, initial_u: np.ndarray | None = None
) -> np.ndarray:
    """Safeguarded vectorized Newton inversion of monotone x(u) with bisection fallback."""
    x_arr = np.asarray(x, dtype=float)
    endpoints = curve(np.array([0.0, 1.0]))[:, 0]
    start, end = float(endpoints[0]), float(endpoints[1])
    if end <= start or np.any(np.diff(curve.c[:, 0]) < -1e-14):
        return invert_x_bisection(curve, x_arr)

    if initial_u is not None and len(initial_u) == len(x_arr):
        u = np.clip(np.asarray(initial_u, dtype=float).copy(), 0.0, 1.0)
    else:
        u = np.sqrt(np.clip((x_arr - start) / (end - start), 0.0, 1.0))

    lo = np.zeros(len(x_arr), dtype=float)
    hi = np.ones(len(x_arr), dtype=float)
    active = (x_arr > start) & (x_arr < end)
    eps_tol = 4.0 * np.finfo(float).eps

    for _ in range(20):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        uu = u[ix]
        f = curve(uu)[:, 0] - x_arr[ix]
        d = curve(uu, nu=1)[:, 0]
        lo[ix] = np.where(f < 0.0, uu, lo[ix])
        hi[ix] = np.where(f >= 0.0, uu, hi[ix])
        step = np.divide(f, d, out=np.full_like(f, np.inf), where=d > 0.0)
        new = uu - step
        done = (f == 0.0) | (np.isfinite(step) & (np.abs(step) <= eps_tol))
        safe = np.isfinite(new) & (new > lo[ix]) & (new < hi[ix])
        new = np.where(safe | done, new, 0.5 * (lo[ix] + hi[ix]))
        u[ix] = np.clip(new, 0.0, 1.0)
        active[ix[done]] = False

    ix = np.flatnonzero(active)
    if len(ix):
        ll = lo[ix]
        hh = hi[ix]
        for _ in range(48):
            mid = 0.5 * (ll + hh)
            left = curve(mid)[:, 0] < x_arr[ix]
            ll = np.where(left, mid, ll)
            hh = np.where(left, hh, mid)
        u[ix] = 0.5 * (ll + hh)

    u[x_arr <= start] = 0.0
    u[x_arr >= end] = 1.0
    return u


def _invert_x_and_y_raw(
    t: np.ndarray,
    cp: np.ndarray,
    k: int,
    x_arr: np.ndarray,
    initial_u: np.ndarray | None = None,
    *,
    tol: float = 1e-8,
    iters: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast safeguarded Newton inversion returning (u, y(u)) for monotone x(u)."""
    x_start = float(cp[0, 0])
    x_end = float(cp[-1, 0])
    if x_end <= x_start or np.any(np.diff(cp[:, 0]) < -1e-14):
        curve = BSpline(t, cp, k)
        u = invert_x_bisection(curve, x_arr)
        return u, curve(u)[:, 1]

    if initial_u is not None and len(initial_u) == len(x_arr):
        u = np.clip(np.asarray(initial_u, dtype=float).copy(), 0.0, 1.0)
    else:
        u = np.sqrt(np.clip((x_arr - x_start) / (x_end - x_start), 0.0, 1.0))

    lo = np.zeros(len(x_arr), dtype=float)
    hi = np.ones(len(x_arr), dtype=float)
    active = (x_arr > x_start) & (x_arr < x_end)

    for _ in range(iters):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        uu = u[ix]
        pt = _eval_spline(t, cp, k, uu, 0)
        f = pt[:, 0] - x_arr[ix]
        d = _eval_spline(t, cp, k, uu, 1)[:, 0]
        lo[ix] = np.where(f < 0.0, uu, lo[ix])
        hi[ix] = np.where(f >= 0.0, uu, hi[ix])
        step = np.divide(f, d, out=np.full_like(f, np.inf), where=d > 0.0)
        new = uu - step
        done = (np.abs(f) <= 1e-11) | (np.isfinite(step) & (np.abs(step) <= tol))
        safe = np.isfinite(new) & (new > lo[ix]) & (new < hi[ix])
        u[ix] = np.clip(np.where(safe | done, new, 0.5 * (lo[ix] + hi[ix])), 0.0, 1.0)
        active[ix[done]] = False

    ix = np.flatnonzero(active)
    if len(ix):
        ll = lo[ix]
        hh = hi[ix]
        for _ in range(36):
            mid = 0.5 * (ll + hh)
            left = _eval_spline(t, cp, k, mid, 0)[:, 0] < x_arr[ix]
            ll = np.where(left, mid, ll)
            hh = np.where(left, hh, mid)
        u[ix] = 0.5 * (ll + hh)

    u[x_arr <= x_start] = 0.0
    u[x_arr >= x_end] = 1.0
    y = _eval_spline(t, cp, k, u, 0)[:, 1]
    return u, y


def _project_closest_u_raw(
    t: np.ndarray,
    cp: np.ndarray,
    k: int,
    pts: np.ndarray,
    initial_u: np.ndarray,
    *,
    endpoints: tuple[np.ndarray, np.ndarray],
    tol: float = 1e-9,
    iters: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest-point Newton projection returning (u, r(u), r'(u))."""
    u = np.clip(np.asarray(initial_u, dtype=float).copy(), 0.0, 1.0)
    n_pts = len(pts)
    active = np.ones(n_pts, dtype=bool)
    c0, c1 = endpoints
    at_start = ((pts[:, 0] - float(c0[0])) ** 2 + (pts[:, 1] - float(c0[1])) ** 2) <= 1e-24
    at_end = ((pts[:, 0] - float(c1[0])) ** 2 + (pts[:, 1] - float(c1[1])) ** 2) <= 1e-24
    u[at_start] = 0.0
    u[at_end] = 1.0
    active[at_start | at_end] = False

    for _ in range(iters):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        uu = u[ix]
        pp = pts[ix]
        r = _eval_spline(t, cp, k, uu, 0)
        d1 = _eval_spline(t, cp, k, uu, 1)
        d2 = _eval_spline(t, cp, k, uu, 2)
        diff = r - pp
        g = diff[:, 0] * d1[:, 0] + diff[:, 1] * d1[:, 1]
        v2 = d1[:, 0] * d1[:, 0] + d1[:, 1] * d1[:, 1]
        gp = v2 + diff[:, 0] * d2[:, 0] + diff[:, 1] * d2[:, 1]
        denom = np.where(gp > 0.25 * v2, gp, np.maximum(v2, 1e-24))
        step = np.clip(g / denom, -0.25, 0.25)

        at_lo_opt = (uu <= 0.0) & (g >= 0.0)
        at_hi_opt = (uu >= 1.0) & (g <= 0.0)
        done = (
            at_lo_opt
            | at_hi_opt
            | (np.abs(step) <= tol)
            | (np.abs(g) <= tol * np.sqrt(np.maximum(v2, 1e-24)))
        )

        u_try = np.clip(uu - step, 0.0, 1.0)
        need_check = (~done) & (np.abs(step) > 5e-4)
        if np.any(need_check):
            c_idx = np.flatnonzero(need_check)
            dist2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
            d_try = _eval_spline(t, cp, k, u_try[c_idx], 0) - pp[c_idx]
            dist2_try = d_try[:, 0] * d_try[:, 0] + d_try[:, 1] * d_try[:, 1]
            bad_local = dist2_try > dist2[c_idx] + 1e-24
            if np.any(bad_local):
                b_idx = c_idx[bad_local]
                s_b = step[b_idx].copy()
                u_b = uu[b_idx]
                p_b = pp[b_idx]
                d2_b = dist2[b_idx]
                for _bt in range(10):
                    s_b *= 0.5
                    cand = np.clip(u_b - s_b, 0.0, 1.0)
                    dc = _eval_spline(t, cp, k, cand, 0) - p_b
                    d2_cand = dc[:, 0] * dc[:, 0] + dc[:, 1] * dc[:, 1]
                    improved = d2_cand <= d2_b + 1e-24
                    u_try[b_idx[improved]] = cand[improved]
                    still = ~improved
                    if not np.any(still):
                        break
                    b_idx = b_idx[still]
                    s_b = s_b[still]
                    u_b = u_b[still]
                    p_b = p_b[still]
                    d2_b = d2_b[still]
                else:
                    u_try[b_idx] = u_b
                    done[b_idx] = True

        u[ix] = np.where(done, uu, u_try)
        active[ix[done]] = False

    r_final = _eval_spline(t, cp, k, u, 0)
    d1_final = _eval_spline(t, cp, k, u, 1)
    return u, r_final, d1_final


def project_closest_u(
    curve: BSpline,
    points: np.ndarray,
    initial_u: np.ndarray | None = None,
    iters: int = 25,
) -> np.ndarray:
    """Find exact closest-point parameter u in [0, 1] minimizing ||r(u) - p||^2.

    Solves g(u) = (r(u) - p) . r'(u) = 0 with safeguarded Newton using
    Gauss-Newton curvature fallback ||r'(u)||^2 when g'(u) <= 0, plus
    backtracking line search on D(u) = 0.5 ||r(u) - p||^2 so distance is
    monotonically nonincreasing for every point.
    """
    pts = np.asarray(points, dtype=float)
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros(0, dtype=float)

    if initial_u is not None and len(initial_u) == n_pts:
        u0 = np.clip(np.asarray(initial_u, dtype=float), 0.0, 1.0)
    else:
        u0 = invert_x(curve, pts[:, 0])

    t_c = np.ascontiguousarray(curve.t, dtype=float)
    cp_c = np.ascontiguousarray(curve.c, dtype=float)
    if cp_c.ndim == 1:
        cp_c = cp_c[:, None]
    u, _, _ = _project_closest_u_raw(
        t_c,
        cp_c,
        int(curve.k),
        pts,
        u0,
        endpoints=(curve(0.0), curve(1.0)),
        tol=1e-13,
        iters=iters,
    )
    return u


def marsden_u_squared_abscissae(knots: np.ndarray, degree: int) -> np.ndarray:
    """Exact B-spline control points representing x(u) = u^2 on clamped knots."""
    windows = np.lib.stride_tricks.sliding_window_view(knots[1:-1], degree)
    abscissae = (
        np.sum(windows, axis=1) ** 2 - np.sum(windows * windows, axis=1)
    ) / (degree * (degree - 1))
    abscissae[0] = 0.0
    abscissae[1] = 0.0
    abscissae[-1] = 1.0
    return abscissae


class CompactAirfoilModel:
    """Coupled upper/lower B-spline model with exact LE G2 or G3 by construction."""

    def __init__(
        self,
        data: Sequence[np.ndarray],
        poles: int | tuple[int, int],
        *,
        degree: int = 5,
        continuity: int = 3,
        residual_mode: str = "normal",
        min_spacing_fraction: float = 0.05,
        x_spacing_reg_weight: float = 0.0,
        thickness_guard_weight: float = 5000.0,
        te_max_curvature: float = 3.0,
        te_curvature_guard_weight: float = 5.0,
    ):
        if len(data) != 2:
            raise ValueError("Expected (upper_data, lower_data).")
        if degree < 3:
            raise ValueError("Degree must be >= 3.")
        if continuity not in (2, 3):
            raise ValueError("Continuity must be 2 (G2) or 3 (G3).")
        if residual_mode not in ("normal", "vertical"):
            raise ValueError("residual_mode must be 'normal' or 'vertical'.")

        self.degree = int(degree)
        self.continuity = int(continuity)
        self.residual_mode = str(residual_mode)
        self.min_spacing_fraction = float(np.clip(min_spacing_fraction, 0.0, 0.5))
        self.x_spacing_reg_weight = float(max(0.0, x_spacing_reg_weight))
        self.poles_per_side = (
            (int(poles[0]), int(poles[1]))
            if isinstance(poles, tuple)
            else (int(poles), int(poles))
        )
        for n in self.poles_per_side:
            min_n = max(self.degree + 1, 4)
            if n < min_n:
                raise ValueError(f"Pole count {n} must be >= {min_n} for degree {self.degree}.")

        self.data = tuple(np.asarray(s, dtype=float) for s in data)
        self.knots = tuple(create_knot_vector(n, self.degree) for n in self.poles_per_side)
        self.basis = tuple(
            BSpline(kv, np.eye(n), self.degree)
            for kv, n in zip(self.knots, self.poles_per_side)
        )

        # Marsden x(u)=u^2 reference intervals provide a natural nose-bunched
        # spacing floor that prevents adjacent poles from collapsing anywhere.
        self.marsden_intervals = []
        self.spacing_floors = []
        self._marsden_logits = []
        self.free_fraction = 1.0 - self.min_spacing_fraction
        for kv in self.knots:
            xc = marsden_u_squared_abscissae(kv, self.degree)
            intervals = np.maximum(np.diff(np.r_[0.0, xc[2:]]), 1e-8)
            intervals = intervals / np.sum(intervals)
            self.marsden_intervals.append(intervals)
            floor = self.min_spacing_fraction * intervals
            self.spacing_floors.append(floor)
            free_sm = np.maximum((intervals - floor) / self.free_fraction, 1e-6)
            self._marsden_logits.append(np.clip(np.log(free_sm[:-1] / free_sm[-1]), -4.8, 4.8))

        # Exact basis derivative weights at u = 0 for each side
        self.a = []
        self.w21 = []
        self.w22 = []
        self.w32 = []
        self.w33 = []
        for b in self.basis:
            d1 = b(0.0, nu=1)
            d2 = b(0.0, nu=2)
            d3 = b(0.0, nu=3)
            self.a.append(float(d1[1]))
            self.w21.append(float(d2[1]))
            self.w22.append(float(d2[2]))
            self.w32.append(float(d3[2]))
            self.w33.append(float(d3[3]))

        self.mx = tuple(n - 3 for n in self.poles_per_side)
        self.my = tuple(n - 3 if self.continuity == 2 else n - 4 for n in self.poles_per_side)
        offset = 1 if self.continuity == 2 else 2
        self.slices: list[tuple[slice, slice]] = []
        for mx, my in zip(self.mx, self.my):
            sx = slice(offset, offset + mx)
            offset += mx
            sy = slice(offset, offset + my)
            offset += my
            self.slices.append((sx, sy))
        self.size = offset

        # Lightweight hinge guards (strictly zero for healthy airfoils)
        self.thickness_guard_weight = float(thickness_guard_weight)
        self.thickness_grid = np.linspace(0.01, 0.99, 41)
        self.te_max_curvature = float(te_max_curvature)
        self.te_curvature_guard_weight = float(te_curvature_guard_weight)
        self.te_u_grid = np.array([0.92, 0.95, 0.975, 0.99, 1.0], dtype=float)
        self._te_b1 = tuple(b(self.te_u_grid, nu=1) for b in self.basis)
        self._te_b2 = tuple(b(self.te_u_grid, nu=2) for b in self.basis)

        # Caches and pre-allocated buffers for fast residual / lazy-Jacobian eval
        self._knots_c = tuple(np.ascontiguousarray(kv, dtype=float) for kv in self.knots)
        self._eye = tuple(np.ascontiguousarray(np.eye(n, dtype=float)) for n in self.poles_per_side)
        self._zero_th_res = np.zeros(len(self.thickness_grid), dtype=float)
        self._zero_th_jac = np.zeros((len(self.thickness_grid), self.size), dtype=float)
        self._zero_te_jac = np.zeros((len(self.te_u_grid), self.size), dtype=float)
        self._fun_cache: tuple[np.ndarray, np.ndarray, tuple, list, tuple | None, list] | None = None
        self._jac_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._last_u_data: list[np.ndarray | None] = [None, None]
        self._last_u_thick: list[np.ndarray | None] = [None, None]

    def control_points(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map optimization vector z to (cp_upper, cp_lower)."""
        z_arr = np.asarray(z)
        radius = np.exp(z_arr[0])
        s_tilde = z_arr[1] if self.continuity == 3 else 0.0
        cps = []

        for side, sign in enumerate((1.0, -1.0)):
            sx, sy = self.slices[side]
            x_te = self.data[side][-1, 0]
            y_te = self.data[side][-1, 1]

            logits = np.concatenate((z_arr[sx], np.array([0.0], dtype=z_arr.dtype)))
            shifted = logits - np.max(logits.real)
            sm = np.exp(shifted)
            sm = sm / np.sum(sm)
            intervals = self.spacing_floors[side] + self.free_fraction * sm
            x = np.concatenate((np.zeros(2, dtype=z_arr.dtype), np.cumsum(intervals) * x_te))

            # Exact G2 handle: kappa(0) = -sign * w22 * x2 / (a * y1)^2 = -sign / R
            y1 = sign * np.sqrt(self.w22[side] * x[2] * radius) / self.a[side]

            if self.continuity == 2:
                y = np.concatenate((
                    np.array([0.0, y1], dtype=z_arr.dtype),
                    0.1 * z_arr[sy],
                    np.array([y_te], dtype=z_arr.dtype),
                ))
            else:
                y_prime = self.a[side] * y1
                x_dd = self.w22[side] * x[2]
                x_ddd = self.w32[side] * x[2] + self.w33[side] * x[3]
                y_dd = (s_tilde * x_dd + y_prime * x_ddd / x_dd) / 3.0
                y2 = (y_dd - self.w21[side] * y1) / self.w22[side]
                y = np.concatenate((
                    np.array([0.0, y1, y2], dtype=z_arr.dtype),
                    0.1 * z_arr[sy],
                    np.array([y_te], dtype=z_arr.dtype),
                ))

            cp = np.empty((len(x), 2), dtype=x.dtype)
            cp[:, 0] = x
            cp[:, 1] = y
            cps.append(cp)

        return cps[0], cps[1]

    def control_points_and_jac(
        self, z: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Fast analytic control points and exact Jacobian d(cp)/dz."""
        z_arr = np.asarray(z, dtype=float)
        radius = float(np.exp(z_arr[0]))
        s_tilde = float(z_arr[1]) if self.continuity == 3 else 0.0

        cps = []
        dcps = []

        for side, sign in enumerate((1.0, -1.0)):
            n = self.poles_per_side[side]
            mx = self.mx[side]
            my = self.my[side]
            sx, sy = self.slices[side]
            x_te = float(self.data[side][-1, 0])
            y_te = float(self.data[side][-1, 1])

            logits = np.empty(mx + 1, dtype=float)
            logits[:mx] = z_arr[sx]
            logits[mx] = 0.0
            shifted = logits - np.max(logits)
            sm = np.exp(shifted)
            sm /= np.sum(sm)

            intervals = self.spacing_floors[side] + self.free_fraction * sm
            x = np.empty(n, dtype=float)
            x[0] = 0.0
            x[1] = 0.0
            x[2:] = np.cumsum(intervals) * x_te

            # Analytic d(intervals)/d(logits[:mx]):
            #   d(sm_i)/d(l_j) = sm_i * (delta_ij - sm_j)
            dsm_dl = -np.outer(sm, sm[:mx])
            dsm_dl[np.arange(mx), np.arange(mx)] += sm[:mx]
            dx_dl = np.cumsum(self.free_fraction * x_te * dsm_dl, axis=0)  # shape (mx+1, mx)

            dcp = np.zeros((n, 2, self.size), dtype=float)
            dcp[2:, 0, sx] = dx_dl

            # y1 = sign * sqrt(w22 * x2 * radius) / a
            a = self.a[side]
            w21 = self.w21[side]
            w22 = self.w22[side]
            y1 = sign * float(np.sqrt(w22 * x[2] * radius)) / a
            # dy1/dz0 = 0.5 * y1 (since d(sqrt(R))/d(log R) = 0.5 * sqrt(R))
            # dy1/dx2 = 0.5 * y1 / x2
            dcp[1, 1, 0] = 0.5 * y1
            dcp[1, 1, sx] = (0.5 * y1 / x[2]) * dx_dl[0]

            y = np.empty(n, dtype=float)
            y[0] = 0.0
            y[1] = y1
            y[-1] = y_te

            if self.continuity == 2:
                y[2:-1] = 0.1 * z_arr[sy]
                if my > 0:
                    dcp[2:-1, 1, sy] = 0.1 * np.eye(my)
            else:
                # y2 = (S_tilde * x2) / 3 + (a * y1 * (w32 * x2 + w33 * x3)) / (3 * w22^2 * x2) - (w21 / w22) * y1
                #    = (S_tilde / 3) * x2 + ((a * w32)/(3 * w22^2) - w21/w22) * y1 + (a * w33 / (3 * w22^2)) * (y1 * x3 / x2)
                w32 = self.w32[side]
                w33 = self.w33[side]
                c1 = (a * w32) / (3.0 * w22 * w22) - w21 / w22
                c2 = (a * w33) / (3.0 * w22 * w22)
                ratio = x[3] / x[2]
                y2 = (s_tilde / 3.0) * x[2] + (c1 + c2 * ratio) * y1
                y[2] = y2
                y[3:-1] = 0.1 * z_arr[sy]
                if my > 0:
                    dcp[3:-1, 1, sy] = 0.1 * np.eye(my)

                dy2_dy1 = c1 + c2 * ratio
                dy2_dx2 = (s_tilde / 3.0) - c2 * y1 * (x[3] / (x[2] * x[2]))
                dy2_dx3 = c2 * (y1 / x[2])

                dcp[2, 1, 0] = dy2_dy1 * dcp[1, 1, 0]
                dcp[2, 1, 1] = x[2] / 3.0
                dcp[2, 1, sx] = dy2_dy1 * dcp[1, 1, sx] + dy2_dx2 * dx_dl[0] + dy2_dx3 * dx_dl[1]

            cp = np.empty((len(x), 2), dtype=x.dtype)
            cp[:, 0] = x
            cp[:, 1] = y
            cps.append(cp)
            dcps.append(dcp)

        return (cps[0], cps[1]), (dcps[0], dcps[1])

    def curves(self, z: np.ndarray) -> tuple[BSpline, BSpline]:
        cp_u, cp_l = self.control_points(np.asarray(z, dtype=float))
        return (
            BSpline(self.knots[0], cp_u, self.degree),
            BSpline(self.knots[1], cp_l, self.degree),
        )

    def _x_to_logits(self, x_cp: np.ndarray, side: int) -> np.ndarray:
        """Invert Marsden-floored softmax to recover logits from ordered x control points."""
        x_te = float(self.data[side][-1, 0])
        intervals = np.diff(x_cp[1:]) / x_te
        free_sm = (intervals - self.spacing_floors[side]) / self.free_fraction
        free_sm = np.maximum(free_sm, 1e-6)
        return np.clip(np.log(free_sm[:-1] / free_sm[-1]), -4.8, 4.8)

    def initial_parameters(self, warm_curves: tuple[BSpline, BSpline] | None = None) -> np.ndarray:
        """Deterministic initial guess (from x=u^2 Marsden poles, or projected from warm_curves)."""
        z = np.zeros(self.size, dtype=float)

        if warm_curves is not None:
            # Project previous converged curves onto this basis for fast, monotone warm-start
            k0 = []
            ks0 = []
            for c in warm_curves:
                d1, d2, d3 = c(0.0, nu=1), c(0.0, nu=2), c(0.0, nu=3)
                v2 = float(np.dot(d1, d1))
                cross = float(d1[0] * d2[1] - d1[1] * d2[0])
                cross_p = float(d1[0] * d3[1] - d1[1] * d3[0])
                dot = float(np.dot(d1, d2))
                k0.append(cross / (v2 ** 1.5))
                ks0.append(cross_p / (v2 ** 2) - 3.0 * cross * dot / (v2 ** 3))
            radius = float(np.clip(2.0 / max(abs(k0[0]) + abs(k0[1]), 1e-6), 1e-5, 0.2))
            z[0] = np.log(radius)

            # Project x(u) and y(u) of warm_curves onto new basis on dense u grid
            u_proj = np.linspace(0.0, 1.0, 121)
            for side in (0, 1):
                sx, _ = self.slices[side]
                mat = self.basis[side](u_proj)
                x_targ = warm_curves[side](u_proj)[:, 0] - mat[:, -1] * self.data[side][-1, 0]
                sol_x, _, _, _ = np.linalg.lstsq(mat[:, 2:-1], x_targ, rcond=None)
                x_cp = np.r_[0.0, 0.0, sol_x, self.data[side][-1, 0]]
                if np.all(np.diff(x_cp[1:]) > 1e-5):
                    z[sx] = self._x_to_logits(x_cp, side)
                else:
                    # Fallback to Marsden x=u^2
                    z[sx] = self._x_to_logits(marsden_u_squared_abscissae(self.knots[side], self.degree) * self.data[side][-1, 0], side)

            # Fit y ordinates against warm_curves at their own parameter grid (or data)
            cp_base = self.control_points(z)
            self._solve_initial_y(z, cp_base, use_u_from_x=True)
            return z

        # Fresh deterministic Marsden initialization
        estimates = []
        for s in self.data:
            near = s[(s[:, 0] > 1e-6) & (s[:, 0] < 0.008)]
            if len(near) == 0:
                near = s[1:min(5, len(s))]
            valid = near[:, 0] > 1e-10
            if np.any(valid):
                estimates.extend((near[valid, 1] ** 2 / (2.0 * near[valid, 0])).tolist())
        radius = float(np.clip(np.median(estimates) if estimates else 0.01, 1e-4, 0.1))
        z[0] = np.log(radius)

        for side in (0, 1):
            sx, _ = self.slices[side]
            xc = marsden_u_squared_abscissae(self.knots[side], self.degree) * self.data[side][-1, 0]
            z[sx] = self._x_to_logits(xc, side)

        cp_base = self.control_points(z)
        self._solve_initial_y(z, cp_base, use_u_from_x=False)
        return z

    def _solve_initial_y(self, z: np.ndarray, cp_base: tuple[np.ndarray, np.ndarray], *, use_u_from_x: bool) -> None:
        u_list = []
        for side, s in enumerate(self.data):
            if use_u_from_x:
                c_tmp = BSpline(self.knots[side], cp_base[side], self.degree)
                u_list.append(invert_x(c_tmp, s[:, 0]))
            else:
                u_list.append(np.sqrt(np.clip(s[:, 0] / s[-1, 0], 0.0, 1.0)))

        if self.continuity == 2:
            for side, s in enumerate(self.data):
                _, sy = self.slices[side]
                mat = self.basis[side](u_list[side])
                target = s[:, 1] - mat[:, 1] * cp_base[side][1, 1] - mat[:, -1] * s[-1, 1]
                sol, _, _, _ = np.linalg.lstsq(mat[:, 2:-1], target, rcond=None)
                z[sy] = np.clip(sol / 0.1, -4.5, 4.5)
        else:
            rows = []
            rhs = []
            my_u, my_l = self.my
            n_cols = 1 + my_u + my_l
            for side, s in enumerate(self.data):
                mat = self.basis[side](u_list[side])
                cp0 = cp_base[side]  # evaluated at S_tilde = 0
                x2 = cp0[2, 0]
                y1 = cp0[1, 1]
                y2_0 = cp0[2, 1]
                target = s[:, 1] - mat[:, 1] * y1 - mat[:, 2] * y2_0 - mat[:, -1] * s[-1, 1]
                block = np.zeros((len(s), n_cols), dtype=float)
                block[:, 0] = mat[:, 2] * (x2 / 3.0)
                if side == 0 and my_u > 0:
                    block[:, 1 : 1 + my_u] = mat[:, 3:-1]
                elif side == 1 and my_l > 0:
                    block[:, 1 + my_u :] = mat[:, 3:-1]
                rows.append(block)
                rhs.append(target)
            sol, _, _, _ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
            z[1] = float(np.clip(sol[0], -20.0, 20.0))
            if my_u > 0:
                z[self.slices[0][1]] = np.clip(sol[1 : 1 + my_u] / 0.1, -4.5, 4.5)
            if my_l > 0:
                z[self.slices[1][1]] = np.clip(sol[1 + my_u :] / 0.1, -4.5, 4.5)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.empty(self.size, dtype=float)
        hi = np.empty(self.size, dtype=float)
        lo[0] = np.log(1e-6)
        hi[0] = np.log(0.25)
        if self.continuity == 3:
            lo[1] = -50.0
            hi[1] = 50.0
        for sx, sy in self.slices:
            lo[sx] = -5.0
            hi[sx] = 5.0
            lo[sy] = -5.0
            hi[sy] = 5.0
        return lo, hi

    def _eval_fun(self, z: np.ndarray) -> np.ndarray:
        """Compute scaled residual vector and cache intermediate state for _eval_jac."""
        z_arr = np.asarray(z, dtype=float)
        if self._fun_cache is not None and np.array_equal(z_arr, self._fun_cache[0]):
            return self._fun_cache[1]

        cp_u, cp_l = self.control_points(z_arr)
        cps = (np.ascontiguousarray(cp_u, dtype=float), np.ascontiguousarray(cp_l, dtype=float))

        residuals = []
        scale = 1e-4
        side_state = []
        r_sides = []

        # 1. Data-fitting residuals on original normalized points
        for side, s in enumerate(self.data):
            cp = cps[side]
            kv = self._knots_c[side]
            u0 = self._last_u_data[side]
            if u0 is None:
                u0 = np.sqrt(np.clip(s[:, 0] / max(float(s[-1, 0]), 1e-12), 0.0, 1.0))

            if self.residual_mode == "normal":
                u, r, d1 = _project_closest_u_raw(
                    kv,
                    cp,
                    self.degree,
                    s,
                    u0,
                    endpoints=(cp[0], cp[-1]),
                    tol=1e-9,
                )
                self._last_u_data[side] = u
                spd = np.maximum(np.sqrt(d1[:, 0] ** 2 + d1[:, 1] ** 2), 1e-15)
                nx = -d1[:, 1] / spd
                ny = d1[:, 0] / spd
                diff = r - s
                res = nx * diff[:, 0] + ny * diff[:, 1]
                side_state.append((u, nx, ny))
                r_sides.append(r)
            else:
                u, y_val = _invert_x_and_y_raw(
                    kv, cp, self.degree, s[:, 0], u0, tol=1e-12, iters=20
                )
                self._last_u_data[side] = u
                res = y_val - s[:, 1]
                side_state.append((u, None, None))
                r_sides.append(np.column_stack((s[:, 0], y_val)))

            residuals.append(res / scale)

        # 2. Hinge guard: nonnegative interior thickness (zero when upper >= lower)
        thick_state = None
        if self.thickness_guard_weight > 0.0:
            x0, y0 = r_sides[0][:, 0], r_sides[0][:, 1]
            x1, y1 = r_sides[1][:, 0], r_sides[1][:, 1]
            if np.any(np.diff(x0) < 0.0) or np.any(np.diff(x1) < 0.0):
                near_idx = np.arange(len(self.thickness_grid))
            else:
                approx_thick = (
                    np.interp(self.thickness_grid, x0, y0)
                    - np.interp(self.thickness_grid, x1, y1)
                )
                near_thresh = 2e-3 if min(len(self.data[0]), len(self.data[1])) < 30 else 5e-4
                near_idx = np.flatnonzero(approx_thick <= near_thresh)

            if near_idx.size == 0:
                residuals.append(self._zero_th_res)
            else:
                x_sub = self.thickness_grid[near_idx]
                u_sub = []
                y_sub = []
                for side in (0, 1):
                    u0_all = self._last_u_thick[side]
                    u0_sub = np.sqrt(x_sub) if u0_all is None else u0_all[near_idx]
                    ut, yt = _invert_x_and_y_raw(
                        self._knots_c[side], cps[side], self.degree, x_sub, u0_sub, tol=1e-8
                    )
                    if u0_all is None:
                        u0_all = np.sqrt(self.thickness_grid)
                        self._last_u_thick[side] = u0_all
                    u0_all[near_idx] = ut
                    u_sub.append(ut)
                    y_sub.append(yt)
                thick_sub = y_sub[0] - y_sub[1]
                active_sub = thick_sub < 0.0
                if np.any(active_sub):
                    viol = np.zeros(len(self.thickness_grid), dtype=float)
                    viol[near_idx] = np.maximum(0.0, -thick_sub)
                    residuals.append(self.thickness_guard_weight * viol)
                    thick_state = (near_idx[active_sub], u_sub[0][active_sub], u_sub[1][active_sub])
                else:
                    residuals.append(self._zero_th_res)

        # 3. Hinge guard: prevent artificial trailing-edge curvature whip (|kappa| <= te_max_curvature)
        te_state = []
        if self.te_curvature_guard_weight > 0.0:
            w_te = self.te_curvature_guard_weight
            k_lim = self.te_max_curvature
            for side in (0, 1):
                cp = cps[side]
                d1 = self._te_b1[side] @ cp  # (M, 2)
                d2 = self._te_b2[side] @ cp  # (M, 2)
                v2 = np.maximum(d1[:, 0] ** 2 + d1[:, 1] ** 2, 1e-24)
                spd = np.sqrt(v2)
                cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
                kappa = cross / (v2 * spd)
                abs_k = np.abs(kappa)
                residuals.append(w_te * np.maximum(0.0, abs_k - k_lim))
                te_state.append((abs_k > k_lim, kappa, d1, d2, v2, spd, cross))

        # 4. Optional Marsden logit L2 regularization (disabled by default for CAD fits)
        if self.x_spacing_reg_weight > 0.0:
            w_reg = self.x_spacing_reg_weight
            for side in (0, 1):
                sx, _ = self.slices[side]
                if self.mx[side] > 0:
                    residuals.append(w_reg * (z_arr[sx] - self._marsden_logits[side]))

        res_vec = np.concatenate(residuals)
        self._fun_cache = (z_arr.copy(), res_vec, cps, side_state, thick_state, te_state)
        return res_vec

    def _eval_jac(self, z: np.ndarray) -> np.ndarray:
        """Compute exact analytic Jacobian matrix, reusing _fun_cache state."""
        z_arr = np.asarray(z, dtype=float)
        if self._jac_cache is not None and np.array_equal(z_arr, self._jac_cache[0]):
            return self._jac_cache[1]
        if self._fun_cache is None or not np.array_equal(z_arr, self._fun_cache[0]):
            self._eval_fun(z_arr)

        _, _, cps, side_state, thick_state, te_state = self._fun_cache
        _, dcps = self.control_points_and_jac(z_arr)
        jacobians = []
        scale = 1e-4

        for side in (0, 1):
            u, nx, ny = side_state[side]
            kv = self._knots_c[side]
            mat = _eval_spline(kv, self._eye[side], self.degree, u, 0)
            dcp = dcps[side]
            if self.residual_mode == "normal":
                jac = nx[:, None] * (mat @ dcp[:, 0, :]) + ny[:, None] * (mat @ dcp[:, 1, :])
            else:
                d1 = _eval_spline(kv, cps[side], self.degree, u, 1)
                slope = np.divide(d1[:, 1], d1[:, 0], out=np.zeros(len(u)), where=d1[:, 0] > 1e-15)
                jac = mat @ dcp[:, 1, :] - (mat @ dcp[:, 0, :]) * slope[:, None]
            jacobians.append(jac / scale)

        if self.thickness_guard_weight > 0.0:
            if thick_state is not None:
                act_idx, u0_a, u1_a = thick_state
                t_jac = np.zeros((len(self.thickness_grid), self.size), dtype=float)
                y_jacs = []
                for side, ut in ((0, u0_a), (1, u1_a)):
                    kv = self._knots_c[side]
                    mat = _eval_spline(kv, self._eye[side], self.degree, ut, 0)
                    d1 = _eval_spline(kv, cps[side], self.degree, ut, 1)
                    slope = np.divide(d1[:, 1], d1[:, 0], out=np.zeros(len(ut)), where=d1[:, 0] > 1e-15)
                    dcp = dcps[side]
                    y_jacs.append(mat @ dcp[:, 1, :] - (mat @ dcp[:, 0, :]) * slope[:, None])
                t_jac[act_idx] = -self.thickness_guard_weight * (y_jacs[0] - y_jacs[1])
                jacobians.append(t_jac)
            else:
                jacobians.append(self._zero_th_jac)

        if self.te_curvature_guard_weight > 0.0:
            w_te = self.te_curvature_guard_weight
            for side in (0, 1):
                active, kappa, d1, d2, v2, spd, cross = te_state[side]
                if np.any(active):
                    dcp = dcps[side]
                    b1 = self._te_b1[side]
                    b2 = self._te_b2[side]
                    sgn = np.where(kappa >= 0.0, 1.0, -1.0)
                    jx1 = b1 @ dcp[:, 0, :]
                    jy1 = b1 @ dcp[:, 1, :]
                    jx2 = b2 @ dcp[:, 0, :]
                    jy2 = b2 @ dcp[:, 1, :]
                    dcross = (
                        jx1 * d2[:, 1:2]
                        + d1[:, 0:1] * jy2
                        - jy1 * d2[:, 0:1]
                        - d1[:, 1:2] * jx2
                    )
                    dv2 = 2.0 * (d1[:, 0:1] * jx1 + d1[:, 1:2] * jy1)
                    dk = dcross / (v2 * spd)[:, None] - 1.5 * cross[:, None] * dv2 / (v2 * v2 * spd)[:, None]
                    jacobians.append(w_te * np.where(active[:, None], sgn[:, None] * dk, 0.0))
                else:
                    jacobians.append(self._zero_te_jac)

        if self.x_spacing_reg_weight > 0.0:
            w_reg = self.x_spacing_reg_weight
            for side in (0, 1):
                sx, _ = self.slices[side]
                mx = self.mx[side]
                if mx > 0:
                    reg_jac = np.zeros((mx, self.size), dtype=float)
                    reg_jac[np.arange(mx), np.arange(sx.start, sx.stop)] = w_reg
                    jacobians.append(reg_jac)

        jac_mat = np.vstack(jacobians)
        self._jac_cache = (z_arr.copy(), jac_mat)
        return jac_mat

    def evaluate_residuals(self, z: np.ndarray) -> np.ndarray:
        """Return scaled residuals without computing the Jacobian."""
        return self._eval_fun(z)

    def evaluate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (residuals, jacobian) scaled in units of 1e-4 chord (100 ppm)."""
        return self._eval_fun(z), self._eval_jac(z)

    def fit(
        self,
        *,
        initial_z: np.ndarray | None = None,
        warm_curves: tuple[BSpline, BSpline] | None = None,
        max_nfev: int = 300,
        ftol: float = 1e-10,
        xtol: float = 1e-10,
        gtol: float = 1e-10,
    ) -> tuple[tuple[BSpline, BSpline], dict]:
        """Run bound-constrained TRF nonlinear least squares."""
        lo, hi = self.bounds()
        if initial_z is not None:
            z0 = np.asarray(initial_z, dtype=float).copy()
        else:
            z0 = self.initial_parameters(warm_curves=warm_curves)
        z0 = np.clip(z0, lo + 1e-9, hi - 1e-9)

        tic = time.perf_counter()
        result = least_squares(
            self._eval_fun,
            z0,
            jac=self._eval_jac,
            bounds=(lo, hi),
            x_scale="jac",
            method="trf",
            loss="linear",
            max_nfev=max_nfev,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
        )
        elapsed = time.perf_counter() - tic
        curves = self.curves(result.x)
        info = {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "seconds": float(elapsed),
            "optimality": float(result.optimality),
            "cost": float(result.cost),
            "radius": float(np.exp(result.x[0])),
            "s_tilde": float(result.x[1]) if self.continuity == 3 else None,
            "degree": self.degree,
            "continuity": self.continuity,
            "poles": self.poles_per_side,
            "variables": self.size,
            "parameters": result.x.copy(),
        }
        return curves, info
