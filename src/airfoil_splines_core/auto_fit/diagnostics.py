"""Noise estimation, systematic-residual analysis, and curvature diagnostics."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.interpolate import BSpline

from .. import config as core_config
from .solver import invert_x, invert_x_bisection, project_closest_u


def geometric_values(
    d1: np.ndarray, d2: np.ndarray, d3: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (signed_curvature, d_curvature_ds, speed) from curve derivatives."""
    v2 = np.sum(d1 * d1, axis=-1)
    safe_v2 = np.maximum(v2, 1e-30)
    cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    cross_prime = d1[..., 0] * d3[..., 1] - d1[..., 1] * d3[..., 0]
    dot = np.sum(d1 * d2, axis=-1)
    curvature = cross / (safe_v2 ** 1.5)
    curvature_s = cross_prime / (safe_v2 ** 2) - 3.0 * cross * dot / (safe_v2 ** 3)
    return curvature, curvature_s, np.sqrt(safe_v2)


def nose_continuity_metrics(curves: Sequence[BSpline]) -> dict:
    """Measure exact leading-edge curvature and arc-length curvature derivative."""
    k = []
    ks = []
    for curve in curves:
        d1, d2, d3 = (curve(np.array([0.0]), nu=i) for i in (1, 2, 3))
        kv, ksv, _ = geometric_values(d1, d2, d3)
        k.append(float(kv[0]))
        ks.append(float(ksv[0]))
    k_scale = max(abs(k[0]), abs(k[1]), 1e-12)
    ks_scale = max(1.0, abs(ks[0]), abs(ks[1]))
    return {
        "signed_curvature": k,
        "arc_curvature_derivative": ks,
        "le_radius": float(2.0 / (abs(k[0]) + abs(k[1]))) if (abs(k[0]) + abs(k[1])) > 0 else float("inf"),
        "relative_g2_mismatch": float(abs(abs(k[0]) - abs(k[1])) / k_scale),
        "relative_g3_mismatch": float(abs(ks[0] - ks[1]) / ks_scale),
    }


def estimate_side_noise_ppm(surface: np.ndarray) -> dict[str, float]:
    """Estimate coordinate noise sigma (ppm) via leave-one-out cubic interpolation in sqrt(x)."""
    pts = np.asarray(surface, dtype=float)
    n = len(pts)
    if n < 7:
        return {"sigma_ppm": 0.0, "p90_ppm": 0.0, "samples": 0}

    t = np.sqrt(np.clip(pts[:, 0], 0.0, 1.0))
    y = pts[:, 1]
    normalized_errs = []

    for k in range(2, n - 2):
        idx = (k - 2, k - 1, k + 1, k + 2)
        tn = t[list(idx)]
        if np.any(np.diff(tn) <= 1e-10):
            continue
        tk = t[k]
        weights = np.empty(4, dtype=float)
        valid = True
        for j in range(4):
            num = 1.0
            den = 1.0
            for m in range(4):
                if m == j:
                    continue
                num *= tk - tn[m]
                den *= tn[j] - tn[m]
            if abs(den) <= 1e-15:
                valid = False
                break
            weights[j] = num / den
        if not valid:
            continue
        amp = float(np.sqrt(1.0 + np.dot(weights, weights)))
        if amp > 10.0:
            continue
        y_hat = float(np.dot(weights, y[list(idx)]))
        normalized_errs.append(abs(float(y[k]) - y_hat) / amp)

    if not normalized_errs:
        return {"sigma_ppm": 0.0, "p90_ppm": 0.0, "samples": 0}

    arr = np.asarray(normalized_errs, dtype=float)
    sigma_ppm = float(1.4826 * np.median(arr) * 1e6)
    p90_ppm = float(np.percentile(arr, 90) * 1e6)
    return {"sigma_ppm": sigma_ppm, "p90_ppm": p90_ppm, "samples": int(len(arr))}


def estimate_input_noise(upper: np.ndarray, lower: np.ndarray) -> dict:
    """Estimate input coordinate roughness/noise per surface."""
    u = estimate_side_noise_ppm(upper)
    l = estimate_side_noise_ppm(lower)
    return {
        "upper": u,
        "lower": l,
        "max_sigma_ppm": max(u["sigma_ppm"], l["sigma_ppm"]),
    }


def systematic_residual_metrics(signed_residuals_ppm: np.ndarray) -> dict:
    """Separate coherent multi-point error from isolated single-point/alternating noise."""
    r = np.asarray(signed_residuals_ppm, dtype=float)
    if r.size == 0:
        return {
            "rms_ppm": 0.0,
            "max_ppm": 0.0,
            "max_idx": -1,
            "coherent_max_ppm": 0.0,
            "lag1_autocorr": 0.0,
        }

    abs_r = np.abs(r)
    max_idx = int(np.argmax(abs_r))
    max_ppm = float(abs_r[max_idx])
    rms_ppm = float(np.sqrt(np.mean(r * r)))

    # Coherent error metric:
    #   1. 3-point moving average of signed residuals
    #   2. 2-point consecutive same-sign minimum (catches 2-pt nose/TE humps while ignoring 1-pt spikes)
    if r.size >= 3:
        ma3 = np.abs((r[:-2] + r[1:-1] + r[2:]) / 3.0)
        ma3_max = float(np.max(ma3))
    else:
        ma3_max = max_ppm

    if r.size >= 2:
        same_sign = (r[:-1] * r[1:]) > 0.0
        pair_min = np.where(same_sign, np.minimum(abs_r[:-1], abs_r[1:]), 0.0)
        pair_max = float(np.max(pair_min))
    else:
        pair_max = max_ppm

    coherent_max = max(ma3_max, pair_max)

    if r.size >= 4:
        r0 = r[:-1] - np.mean(r[:-1])
        r1 = r[1:] - np.mean(r[1:])
        denom = float(np.linalg.norm(r0) * np.linalg.norm(r1))
        lag1 = float(np.dot(r0, r1) / denom) if denom > 1e-12 else 0.0
    else:
        lag1 = 0.0

    return {
        "rms_ppm": rms_ppm,
        "max_ppm": max_ppm,
        "max_idx": max_idx,
        "coherent_max_ppm": float(coherent_max),
        "lag1_autocorr": lag1,
    }


def count_prominent_turns(values: np.ndarray, prominence: float) -> int:
    """Count local extrema with at least the given prominence."""
    y = np.asarray(values, dtype=float)
    if y.size < 3:
        return 0
    # Find strict local extrema (handling flat plateaus simply)
    dy = np.diff(y)
    # Remove zero-slope duplicates while preserving extrema
    keep = np.r_[True, dy != 0.0]
    ys = y[keep]
    if ys.size < 3:
        return 0
    s = np.sign(np.diff(ys))
    turn_idx = np.flatnonzero(s[:-1] * s[1:] < 0) + 1
    if turn_idx.size == 0:
        return 0

    count = 0
    for idx in turn_idx:
        val = ys[idx]
        is_max = ys[idx] > ys[idx - 1]
        if is_max:
            left_ref = val
            for j in range(idx - 1, -1, -1):
                if ys[j] > val:
                    break
                if ys[j] < left_ref:
                    left_ref = ys[j]
            right_ref = val
            for j in range(idx + 1, len(ys)):
                if ys[j] > val:
                    break
                if ys[j] < right_ref:
                    right_ref = ys[j]
            prom = val - max(left_ref, right_ref)
        else:
            left_ref = val
            for j in range(idx - 1, -1, -1):
                if ys[j] < val:
                    break
                if ys[j] > left_ref:
                    left_ref = ys[j]
            right_ref = val
            for j in range(idx + 1, len(ys)):
                if ys[j] < val:
                    break
                if ys[j] > right_ref:
                    right_ref = ys[j]
            prom = min(left_ref, right_ref) - val
        if prom >= prominence:
            count += 1
    return int(count)


def evaluate_fit_diagnostics(
    curves: Sequence[BSpline],
    data: Sequence[np.ndarray],
    *,
    n_grid: int = 1001,
    independent_inversion: bool = False,
    metric_mode: str = "normal",
    fwd_x_min: float = core_config.AUTO_FIT_FWD_X_MIN,
    fwd_x_max: float = core_config.AUTO_FIT_FWD_X_MAX,
    aft_turn_prominence: float = core_config.AUTO_FIT_AFT_TURN_PROMINENCE,
) -> dict:
    """Compute positional (normal and vertical), geometric, and curvature diagnostics."""
    inv = invert_x_bisection if independent_inversion else invert_x
    x_grid = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_grid)))

    per_side = []
    all_primary_res = []
    all_normal_res = []
    all_vertical_res = []
    y_grids = []

    for side, (curve, pts) in enumerate(zip(curves, data)):
        # Vertical residuals
        u_vert = inv(curve, pts[:, 0])
        vert_res_ppm = (curve(u_vert)[:, 1] - pts[:, 1]) * 1e6
        all_vertical_res.append(vert_res_ppm)

        # Exact closest-point signed normal residuals
        u_norm = project_closest_u(curve, pts, initial_u=u_vert)
        r_n = curve(u_norm)
        d1_n = curve(u_norm, nu=1)
        spd_n = np.maximum(np.sqrt(d1_n[:, 0] ** 2 + d1_n[:, 1] ** 2), 1e-15)
        diff_n = r_n - pts
        norm_res_ppm = ((-d1_n[:, 1] * diff_n[:, 0] + d1_n[:, 0] * diff_n[:, 1]) / spd_n) * 1e6
        all_normal_res.append(norm_res_ppm)

        primary_res = norm_res_ppm if metric_mode == "normal" else vert_res_ppm
        all_primary_res.append(primary_res)
        pos = systematic_residual_metrics(primary_res)
        pos["max_x"] = float(pts[pos["max_idx"], 0]) if pos["max_idx"] >= 0 else 0.0
        pos["max_normal_ppm"] = float(np.max(np.abs(norm_res_ppm))) if norm_res_ppm.size else 0.0
        pos["rms_normal_ppm"] = float(np.sqrt(np.mean(norm_res_ppm * norm_res_ppm))) if norm_res_ppm.size else 0.0
        pos["max_vertical_ppm"] = float(np.max(np.abs(vert_res_ppm))) if vert_res_ppm.size else 0.0
        pos["rms_vertical_ppm"] = float(np.sqrt(np.mean(vert_res_ppm * vert_res_ppm))) if vert_res_ppm.size else 0.0

        # Dense curvature & thickness grid
        u_grid = inv(curve, x_grid)
        y_grids.append(curve(u_grid)[:, 1])
        d1, d2, d3 = (curve(u_grid, nu=i) for i in (1, 2, 3))
        kappa, kappa_s, _ = geometric_values(d1, d2, d3)

        aft01 = x_grid >= 0.01
        aft02 = x_grid >= 0.02
        aft90 = x_grid >= 0.90
        fwd = (x_grid >= fwd_x_min) & (x_grid <= fwd_x_max)
        k_aft01 = kappa[aft01]
        k_aft02 = kappa[aft02]
        k_te = kappa[aft90]
        ak_fwd = np.arcsinh(kappa[fwd])
        fwd_asinh_excess_tv = (
            max(0.0, float(np.sum(np.abs(np.diff(ak_fwd))) - abs(ak_fwd[-1] - ak_fwd[0])))
            if ak_fwd.size >= 2
            else 0.0
        )
        x_fwd = x_grid[fwd]
        if x_fwd.size >= 2 and abs(float(kappa[0])) > 1e-12:
            nose_sign = -1.0 if float(kappa[0]) < 0.0 else 1.0
            decay_fwd = -nose_sign * kappa_s[fwd]
            shoulder_end = max(1, min(int(np.searchsorted(x_fwd, 0.02)) + 1, decay_fwd.size))
            peak_ix = int(np.argmax(decay_fwd[:shoulder_end]))
            d_tail = decay_fwd[peak_ix:]
            if d_tail.size >= 2:
                ad_slope = np.arcsinh(d_tail / 20.0)
                fwd_slope_rebound = float(np.max(ad_slope - np.minimum.accumulate(ad_slope)))
            else:
                fwd_slope_rebound = 0.0
        else:
            fwd_slope_rebound = 0.0

        turns_002 = count_prominent_turns(k_aft01, 0.02)
        turns_005 = count_prominent_turns(k_aft01, aft_turn_prominence)
        aft_tv = float(np.sum(np.abs(np.diff(k_aft02))))
        te_k_max = float(np.max(np.abs(k_te))) if k_te.size else 0.0

        # Curvature inflections aft of x=0.02 (ignore tiny |k| < 0.01)
        sig = np.where(np.abs(k_aft02) >= 0.01, np.sign(k_aft02), 0.0)
        nz = sig[sig != 0.0]
        inflections = int(np.sum(nz[:-1] * nz[1:] < 0.0)) if nz.size >= 2 else 0

        # Control polygon spacing health
        cp_x = np.asarray(curve.c[:, 0], dtype=float)
        dx = np.diff(cp_x[1:])  # positive intervals from P1(x=0) to TE
        med_dx = float(np.median(dx)) if dx.size else 1.0
        min_dx = float(np.min(dx)) if dx.size else 0.0
        te_dx = float(cp_x[-1] - cp_x[-2])

        per_side.append({
            **pos,
            "aft_turns_002": turns_002,
            "aft_turns_005": turns_005,
            "aft_inflections": inflections,
            "aft_curvature_tv": aft_tv,
            "fwd_asinh_excess_tv": fwd_asinh_excess_tv,
            "fwd_slope_rebound": fwd_slope_rebound,
            "te_curvature_max": te_k_max,
            "min_cp_dx": min_dx,
            "min_rel_cp_dx": float(min_dx / med_dx) if med_dx > 1e-15 else 0.0,
            "te_dx": te_dx,
            "poles": int(len(curve.c)),
            "degree": int(curve.k),
        })

    all_res_arr = np.concatenate(all_primary_res)
    all_norm_arr = np.concatenate(all_normal_res)
    all_vert_arr = np.concatenate(all_vertical_res)
    thickness = y_grids[0] - y_grids[1]
    nose = nose_continuity_metrics(curves)

    return {
        "metric_mode": metric_mode,
        "max_ppm": float(np.max(np.abs(all_res_arr))),
        "rms_ppm": float(np.sqrt(np.mean(all_res_arr * all_res_arr))),
        "max_normal_ppm": float(np.max(np.abs(all_norm_arr))),
        "rms_normal_ppm": float(np.sqrt(np.mean(all_norm_arr * all_norm_arr))),
        "max_vertical_ppm": float(np.max(np.abs(all_vert_arr))),
        "rms_vertical_ppm": float(np.sqrt(np.mean(all_vert_arr * all_vert_arr))),
        "coherent_max_ppm": max(per_side[0]["coherent_max_ppm"], per_side[1]["coherent_max_ppm"]),
        "min_thickness": float(np.min(thickness)),
        "min_te_dx": min(per_side[0]["te_dx"], per_side[1]["te_dx"]),
        "total_aft_turns_002": per_side[0]["aft_turns_002"] + per_side[1]["aft_turns_002"],
        "total_aft_turns_005": per_side[0]["aft_turns_005"] + per_side[1]["aft_turns_005"],
        "total_aft_curvature_tv": per_side[0]["aft_curvature_tv"] + per_side[1]["aft_curvature_tv"],
        "nose": nose,
        "per_side": per_side,
    }


def normal_error_metrics(
    curve: BSpline,
    original_data: np.ndarray,
) -> dict[str, float | int | np.ndarray]:
    """Compute exact closest-point signed normal (perpendicular) error metrics.

    For LE-to-TE curves, positive residuals indicate the curve lies above the
    data point along the +90-degree rotated unit tangent normal ``(-t_y, t_x)``.
    """
    pts = np.asarray(original_data, dtype=float)
    if pts.size == 0:
        empty = np.zeros((0,), dtype=float)
        return {
            "signed_residuals": empty,
            "abs_residuals": empty,
            "sum_sq": 0.0,
            "rms": 0.0,
            "max_error": 0.0,
            "max_error_idx": -1,
            "u_at_max_error": 0.0,
            "parameters": empty,
        }

    u_closest = project_closest_u(curve, pts)
    r = curve(u_closest)
    d1 = curve(u_closest, nu=1)
    speed = np.maximum(np.sqrt(d1[:, 0] ** 2 + d1[:, 1] ** 2), 1e-15)
    nx = -d1[:, 1] / speed
    ny = d1[:, 0] / speed
    diff = r - pts
    signed_residuals = nx * diff[:, 0] + ny * diff[:, 1]
    abs_residuals = np.abs(signed_residuals)
    sum_sq = float(np.sum(signed_residuals * signed_residuals))
    rms = float(np.sqrt(np.mean(signed_residuals * signed_residuals)))
    max_idx = int(np.argmax(abs_residuals))
    max_error = float(abs_residuals[max_idx])
    u_at_max = float(u_closest[max_idx])
    return {
        "signed_residuals": signed_residuals,
        "abs_residuals": abs_residuals,
        "sum_sq": sum_sq,
        "rms": rms,
        "max_error": max_error,
        "max_error_idx": max_idx,
        "u_at_max_error": u_at_max,
        "parameters": u_closest,
    }
