"""Single-stage adaptive automatic B-spline fitter.

Starts at the most compact representation (single-span Bezier: n = degree + 1)
and increases poles only on the surface(s) where coherent positional error
exceeds the adaptive tolerance, warm-starting from the previous fit and
stopping early if the input noise floor or curvature-oscillation guard is met.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
from scipy.interpolate import BSpline

from .diagnostics import estimate_input_noise, evaluate_fit_diagnostics
from .solver import CompactAirfoilModel


@dataclass(frozen=True)
class AutoFitConfig:
    degree: int = 5
    continuity: int = 3
    residual_mode: str = "normal"
    target_max_ppm: float = 100.0
    target_rms_ppm: float = 25.0
    min_poles: int | None = None
    max_poles: int = 12
    allow_asymmetric: bool = True
    noise_max_multiplier: float = 3.5
    noise_rms_multiplier: float = 1.25
    min_relative_improvement: float = 0.12
    max_tv_jump_ratio: float = 1.65
    max_te_curvature_jump: float = 3.0
    min_spacing_fraction: float = 0.05
    max_nfev: int = 300


@dataclass
class AutoFitResult:
    curves: tuple[BSpline, BSpline] | None
    poles: tuple[int, int]
    degree: int
    continuity: int
    status: str
    passed_target: bool
    valid_geometry: bool
    noise_estimate: dict
    effective_max_ppm: tuple[float, float]
    effective_rms_ppm: tuple[float, float]
    metrics: dict
    seconds: float
    history: list[dict] = field(default_factory=list)


def _is_geometrically_valid(diag: dict, continuity: int) -> bool:
    if not np.isfinite(diag["max_ppm"]) or not np.isfinite(diag["rms_ppm"]):
        return False
    if diag["min_thickness"] < -1e-6:
        return False
    if diag["min_te_dx"] < 0.002:
        return False
    if diag["nose"]["relative_g2_mismatch"] > 1e-6:
        return False
    if continuity == 3 and diag["nose"]["relative_g3_mismatch"] > 1e-5:
        return False
    return True


def _side_passes(side_diag: dict, eff_max: float, eff_rms: float) -> bool:
    if side_diag["rms_ppm"] > eff_rms:
        return False
    if side_diag["max_ppm"] <= eff_max:
        return True
    # Allow isolated 1-point outlier if coherent multi-point error is well inside target
    if side_diag["coherent_max_ppm"] <= 0.75 * eff_max and side_diag["max_ppm"] <= 1.5 * eff_max:
        return True
    return False


def _curvature_degraded(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    eff_max: tuple[float, float],
    cfg: AutoFitConfig,
) -> bool:
    """Detect overfitting where extra poles introduce spurious curvature oscillations."""
    for side in (0, 1):
        if not incremented_sides[side]:
            continue
        prev_s = prev_diag["per_side"][side]
        curr_s = curr_diag["per_side"][side]
        prev_err = max(prev_s["coherent_max_ppm"], prev_s["rms_ppm"])
        curr_err = max(curr_s["coherent_max_ppm"], curr_s["rms_ppm"])
        rel_drop = (prev_err - curr_err) / max(prev_err, 1e-9)

        # Do not block refinement when the previous curve is still far off-shape (> 2.5x target)
        # and the extra pole makes genuine progress, unless curvature literally explodes.
        tv_ratio = curr_s["aft_curvature_tv"] / max(prev_s["aft_curvature_tv"], 0.25)
        extra_turns_005 = curr_s["aft_turns_005"] - prev_s["aft_turns_005"]
        te_k_ratio = curr_s["te_curvature_max"] / max(prev_s["te_curvature_max"], 1.0)

        if prev_s["coherent_max_ppm"] > 2.5 * eff_max[side] and rel_drop >= 0.20:
            if tv_ratio <= 6.0 or curr_s["aft_curvature_tv"] <= 60.0:
                continue

        if tv_ratio > 4.0 and curr_s["aft_curvature_tv"] > 40.0:
            return True

        if rel_drop < 0.35:
            if tv_ratio > cfg.max_tv_jump_ratio and extra_turns_005 >= 1:
                return True
            if extra_turns_005 >= 2 and prev_s["coherent_max_ppm"] <= 2.0 * eff_max[side]:
                return True
            if te_k_ratio > cfg.max_te_curvature_jump and curr_s["te_curvature_max"] > 5.0:
                return True
    return False


def _diminishing_returns(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    cfg: AutoFitConfig,
) -> bool:
    """Return True if incrementing poles gave negligible positional gain on every bumped side."""
    improved_any = False
    for side in (0, 1):
        if not incremented_sides[side]:
            continue
        prev_s = prev_diag["per_side"][side]
        curr_s = curr_diag["per_side"][side]
        rms_drop = (prev_s["rms_ppm"] - curr_s["rms_ppm"]) / max(prev_s["rms_ppm"], 1e-9)
        coh_drop = (prev_s["coherent_max_ppm"] - curr_s["coherent_max_ppm"]) / max(
            prev_s["coherent_max_ppm"], 1e-9
        )
        max_drop = (prev_s["max_ppm"] - curr_s["max_ppm"]) / max(prev_s["max_ppm"], 1e-9)
        if max(rms_drop, coh_drop, max_drop) >= cfg.min_relative_improvement:
            improved_any = True
    return not improved_any


def auto_fit_airfoil(
    upper_data: np.ndarray,
    lower_data: np.ndarray,
    config: AutoFitConfig | None = None,
) -> AutoFitResult:
    """Automatically fit an airfoil using adaptive exact-G2/G3 complexity selection."""
    cfg = config or AutoFitConfig()
    tic = time.perf_counter()

    data = (np.asarray(upper_data, dtype=float), np.asarray(lower_data, dtype=float))
    noise = estimate_input_noise(data[0], data[1])
    eff_max = (
        max(cfg.target_max_ppm, cfg.noise_max_multiplier * noise["upper"]["sigma_ppm"]),
        max(cfg.target_max_ppm, cfg.noise_max_multiplier * noise["lower"]["sigma_ppm"]),
    )
    eff_rms = (
        max(cfg.target_rms_ppm, cfg.noise_rms_multiplier * noise["upper"]["sigma_ppm"]),
        max(cfg.target_rms_ppm, cfg.noise_rms_multiplier * noise["lower"]["sigma_ppm"]),
    )

    start_n = cfg.degree + 1 if cfg.min_poles is None else max(cfg.min_poles, cfg.degree + 1)
    n_u = start_n
    n_l = start_n

    best_curves: tuple[BSpline, BSpline] | None = None
    best_diag: dict | None = None
    best_poles = (n_u, n_l)
    history: list[dict] = []
    status = "failed"
    prev_incremented = (False, False)
    stall_count = 0

    while True:
        model = CompactAirfoilModel(
            data,
            (n_u, n_l),
            degree=cfg.degree,
            continuity=cfg.continuity,
            residual_mode=cfg.residual_mode,
            min_spacing_fraction=cfg.min_spacing_fraction,
        )
        curves, info = model.fit(warm_curves=None, max_nfev=cfg.max_nfev)
        diag = evaluate_fit_diagnostics(
            curves, data, independent_inversion=False, metric_mode=cfg.residual_mode
        )

        # If fresh Marsden init landed worse than previous best, retry from warm_curves
        if (
            best_curves is not None
            and best_diag is not None
            and diag["rms_ppm"] > 0.98 * best_diag["rms_ppm"]
        ):
            warm_curves_out, warm_info = model.fit(warm_curves=best_curves, max_nfev=cfg.max_nfev)
            warm_diag = evaluate_fit_diagnostics(
                warm_curves_out, data, independent_inversion=False, metric_mode=cfg.residual_mode
            )
            if warm_diag["rms_ppm"] < diag["rms_ppm"]:
                curves, info, diag = warm_curves_out, warm_info, warm_diag

        valid = _is_geometrically_valid(diag, cfg.continuity)
        passes_u = _side_passes(diag["per_side"][0], eff_max[0], eff_rms[0])
        passes_l = _side_passes(diag["per_side"][1], eff_max[1], eff_rms[1])
        passes_both = valid and passes_u and passes_l

        step_record = {
            "poles": (n_u, n_l),
            "valid": valid,
            "passes_both": passes_both,
            "max_ppm": diag["max_ppm"],
            "rms_ppm": diag["rms_ppm"],
            "coherent_max_ppm": diag["coherent_max_ppm"],
            "per_side_max_ppm": [diag["per_side"][0]["max_ppm"], diag["per_side"][1]["max_ppm"]],
            "per_side_rms_ppm": [diag["per_side"][0]["rms_ppm"], diag["per_side"][1]["rms_ppm"]],
            "per_side_turns_005": [
                diag["per_side"][0]["aft_turns_005"],
                diag["per_side"][1]["aft_turns_005"],
            ],
            "per_side_tv": [
                diag["per_side"][0]["aft_curvature_tv"],
                diag["per_side"][1]["aft_curvature_tv"],
            ],
            "min_thickness": diag["min_thickness"],
            "nfev": info["nfev"],
            "seconds": info["seconds"],
            "decision": "",
        }

        if not valid:
            step_record["decision"] = "invalid_geometry"
            history.append(step_record)
            if best_curves is not None:
                status = "geometry_guard"
                break
            if n_u >= cfg.max_poles and n_l >= cfg.max_poles:
                status = "failed"
                break
            n_u = min(n_u + 1, cfg.max_poles)
            n_l = min(n_l + 1, cfg.max_poles)
            prev_incremented = (True, True)
            continue

        if best_diag is not None and any(prev_incremented):
            if _curvature_degraded(best_diag, diag, prev_incremented, eff_max, cfg):
                step_record["decision"] = "rejected_curvature_guard"
                history.append(step_record)
                status = "curvature_guard"
                break

            if not passes_both and _diminishing_returns(best_diag, diag, prev_incremented, cfg):
                # If error is still well above target & noise floor, allow one patience step
                # (sometimes an odd/even knot parity unlocks a sharp mid/aft feature).
                still_systematic = any(
                    prev_incremented[s] and diag["per_side"][s]["coherent_max_ppm"] > 2.0 * eff_max[s]
                    for s in (0, 1)
                )
                if still_systematic and stall_count == 0 and (n_u < cfg.max_poles or n_l < cfg.max_poles):
                    stall_count += 1
                    # Keep best_curves if strictly better, otherwise advance
                    if diag["rms_ppm"] < best_diag["rms_ppm"]:
                        best_curves, best_diag, best_poles = curves, diag, (n_u, n_l)
                else:
                    step_record["decision"] = "stopped_diminishing_returns"
                    history.append(step_record)
                    status = "noise_floor"
                    break
            else:
                stall_count = 0
                best_curves = curves
                best_diag = diag
                best_poles = (n_u, n_l)
        else:
            best_curves = curves
            best_diag = diag
            best_poles = (n_u, n_l)

        if passes_both:
            best_curves = curves
            best_diag = diag
            best_poles = (n_u, n_l)
            step_record["decision"] = "accepted_target_met"
            history.append(step_record)
            status = "converged"
            break

        need_u = (not passes_u) and n_u < cfg.max_poles
        need_l = (not passes_l) and n_l < cfg.max_poles
        if not cfg.allow_asymmetric and (need_u or need_l):
            need_u = n_u < cfg.max_poles
            need_l = n_l < cfg.max_poles

        if not need_u and not need_l:
            step_record["decision"] = "max_poles_reached"
            history.append(step_record)
            status = "max_poles_reached"
            break

        step_record["decision"] = f"refine({'U' if need_u else ''}{'L' if need_l else ''})"
        history.append(step_record)
        n_u += 1 if need_u else 0
        n_l += 1 if need_l else 0
        prev_incremented = (need_u, need_l)

    if best_curves is not None:
        final_diag = evaluate_fit_diagnostics(
            best_curves, data, independent_inversion=True, metric_mode=cfg.residual_mode
        )
        final_valid = _is_geometrically_valid(final_diag, cfg.continuity)
        final_passed = (
            final_valid
            and _side_passes(final_diag["per_side"][0], eff_max[0], eff_rms[0])
            and _side_passes(final_diag["per_side"][1], eff_max[1], eff_rms[1])
        )
    else:
        final_diag = {}
        final_valid = False
        final_passed = False

    return AutoFitResult(
        curves=best_curves,
        poles=best_poles,
        degree=cfg.degree,
        continuity=cfg.continuity,
        status=status,
        passed_target=final_passed,
        valid_geometry=final_valid,
        noise_estimate=noise,
        effective_max_ppm=eff_max,
        effective_rms_ppm=eff_rms,
        metrics=final_diag,
        seconds=float(time.perf_counter() - tic),
        history=history,
    )
