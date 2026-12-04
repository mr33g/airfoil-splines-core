"""Single-stage adaptive automatic B-spline fitter.

Starts at the most compact representation (single-span Bezier: n = degree + 1)
and increases poles only on the surface(s) where coherent positional error
exceeds the adaptive tolerance, warm-starting from the previous fit and
stopping early if the input noise floor or curvature-oscillation guard is met.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import time

import numpy as np
from scipy.interpolate import BSpline

from .. import config as core_config
from .diagnostics import estimate_input_noise, evaluate_fit_diagnostics
from .solver import CompactAirfoilModel


@dataclass(frozen=True)
class AutoFitConfig:
    degree: int = core_config.AUTO_FIT_DEGREE
    continuity: int = core_config.AUTO_FIT_CONTINUITY
    residual_mode: str = "normal"
    target_max_ppm: float = core_config.AUTO_FIT_TARGET_MAX_PPM
    target_rms_ppm: float = core_config.AUTO_FIT_TARGET_RMS_PPM
    min_poles: int | None = None
    max_poles: int = core_config.AUTO_FIT_MAX_POLES
    allow_asymmetric: bool = core_config.AUTO_FIT_ALLOW_ASYMMETRIC
    noise_max_multiplier: float = core_config.AUTO_FIT_NOISE_MAX_MULTIPLIER
    noise_rms_multiplier: float = core_config.AUTO_FIT_NOISE_RMS_MULTIPLIER
    min_relative_improvement: float = core_config.AUTO_FIT_MIN_RELATIVE_IMPROVEMENT
    aft_turn_prominence: float = core_config.AUTO_FIT_AFT_TURN_PROMINENCE
    max_tv_jump_ratio: float = core_config.AUTO_FIT_MAX_TV_JUMP_RATIO
    max_tv_jump_with_turns_ratio: float = core_config.AUTO_FIT_MAX_TV_JUMP_WITH_TURNS_RATIO
    max_extra_turns_tv_ratio: float = core_config.AUTO_FIT_MAX_EXTRA_TURNS_TV_RATIO
    guard_min_rms_drop: float = core_config.AUTO_FIT_GUARD_MIN_RMS_DROP
    max_te_curvature_jump: float = core_config.AUTO_FIT_MAX_TE_CURVATURE_JUMP
    guard_max_ref_multiplier: float = core_config.AUTO_FIT_GUARD_MAX_REF_MULTIPLIER
    fwd_x_min: float = core_config.AUTO_FIT_FWD_X_MIN
    fwd_x_max: float = core_config.AUTO_FIT_FWD_X_MAX
    max_fwd_asinh_excess_tv: float = core_config.AUTO_FIT_MAX_FWD_ASINH_EXCESS_TV
    fwd_asinh_min_jump: float = core_config.AUTO_FIT_FWD_ASINH_MIN_JUMP
    min_spacing_fraction: float = core_config.AUTO_FIT_MIN_SPACING_FRACTION
    x_spacing_reg_weight: float = 0.0
    max_pole_span: float | None = None
    max_nfev: int = 300

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 3:
            raise ValueError("AutoFitConfig.degree must be an integer >= 3.")
        if self.continuity not in (2, 3):
            raise ValueError("AutoFitConfig.continuity must be 2 (G2) or 3 (G3).")
        if self.residual_mode not in ("normal", "vertical"):
            raise ValueError("AutoFitConfig.residual_mode must be 'normal' or 'vertical'.")
        if not np.isfinite(self.target_max_ppm) or self.target_max_ppm <= 0:
            raise ValueError("AutoFitConfig.target_max_ppm must be finite and positive.")
        if not np.isfinite(self.target_rms_ppm) or self.target_rms_ppm <= 0:
            raise ValueError("AutoFitConfig.target_rms_ppm must be finite and positive.")
        if not np.isfinite(self.guard_max_ref_multiplier) or self.guard_max_ref_multiplier <= 0:
            raise ValueError("AutoFitConfig.guard_max_ref_multiplier must be finite and positive.")
        if not np.isfinite(self.x_spacing_reg_weight) or self.x_spacing_reg_weight < 0:
            raise ValueError("AutoFitConfig.x_spacing_reg_weight must be finite and >= 0.")
        if self.max_pole_span is not None and (
            not np.isfinite(self.max_pole_span) or self.max_pole_span <= 0.0 or self.max_pole_span > 1.0
        ):
            raise ValueError("AutoFitConfig.max_pole_span must be None or in (0, 1].")
        start_n = self.degree + 1 if self.min_poles is None else self.min_poles
        if isinstance(self.max_poles, bool) or not isinstance(self.max_poles, int) or self.max_poles < start_n:
            raise ValueError("AutoFitConfig.max_poles must be >= max(min_poles, degree + 1).")


def auto_fit_config_for_bias(
    bias: float, base: AutoFitConfig | None = None
) -> AutoFitConfig:
    """Scale AutoFitConfig smoothly between -1.0 (Smooth) and +1.0 (Accurate)."""
    if not np.isfinite(bias):
        raise ValueError("Fit balance bias must be finite.")
    cfg = base or AutoFitConfig()
    b = float(np.clip(bias, -1.0, 1.0))
    if abs(b) <= 1e-12:
        return cfg

    target_scale = 3.0 ** (-b)
    noise_scale = 2.0 ** (-b)
    guard_excess_scale = 2.2 ** b
    min_poles = cfg.degree + 1 if cfg.min_poles is None else max(cfg.min_poles, cfg.degree + 1)
    scaled_max_poles = max(min_poles, int(round(cfg.max_poles + 4.0 * b)))
    base_msf = float(np.clip(cfg.min_spacing_fraction, 0.0, 0.50))
    if b < 0.0:
        scaled_msf = base_msf + (-b) * max(0.0, 0.50 - base_msf)
    else:
        msf_floor = min(base_msf, 0.15)
        scaled_msf = base_msf - b * (base_msf - msf_floor)

    return replace(
        cfg,
        target_max_ppm=cfg.target_max_ppm * target_scale,
        target_rms_ppm=cfg.target_rms_ppm * target_scale,
        max_poles=scaled_max_poles,
        noise_max_multiplier=cfg.noise_max_multiplier * noise_scale,
        noise_rms_multiplier=cfg.noise_rms_multiplier * noise_scale,
        min_relative_improvement=cfg.min_relative_improvement * noise_scale,
        aft_turn_prominence=cfg.aft_turn_prominence * (1.8 ** b),
        max_tv_jump_ratio=1.0 + max(0.05, (cfg.max_tv_jump_ratio - 1.0) * guard_excess_scale),
        max_tv_jump_with_turns_ratio=1.0
        + max(0.05, (cfg.max_tv_jump_with_turns_ratio - 1.0) * guard_excess_scale),
        max_extra_turns_tv_ratio=1.0
        + max(0.05, (cfg.max_extra_turns_tv_ratio - 1.0) * guard_excess_scale),
        guard_min_rms_drop=min(0.60, cfg.guard_min_rms_drop * (1.7 ** (-b))),
        max_te_curvature_jump=1.0
        + max(0.25, (cfg.max_te_curvature_jump - 1.0) * guard_excess_scale),
        max_fwd_asinh_excess_tv=cfg.max_fwd_asinh_excess_tv * (2.5 ** b),
        fwd_asinh_min_jump=cfg.fwd_asinh_min_jump * (2.0 ** b),
        min_spacing_fraction=float(np.clip(scaled_msf, 0.0, 0.50)),
    )


def auto_fit_config_for_pso(
    base: AutoFitConfig | None = None,
    *,
    max_pole_span: float = 0.34,
    x_spacing_reg_weight: float = 0.20,
    min_spacing_fraction: float = 0.25,
) -> AutoFitConfig:
    """Return an AutoFitConfig tuned for fixed-x PSO optimization seeds.

    Leaves the default CAD AutoFitConfig untouched while adding gentle Marsden
    x-logit regularization and a maximum chordwise control-point span cap so
    fixed-x optimizers retain mid-chord shaping authority.
    """
    cfg = base or AutoFitConfig()
    return replace(
        cfg,
        min_spacing_fraction=float(np.clip(min_spacing_fraction, 0.0, 0.50)),
        x_spacing_reg_weight=float(max(0.0, x_spacing_reg_weight)),
        max_pole_span=float(max_pole_span) if max_pole_span is not None else None,
    )


def _validate_surface_pair(
    upper_data: np.ndarray, lower_data: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    validated = []
    for name, surface in (("upper", upper_data), ("lower", lower_data)):
        pts = np.asarray(surface, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 5 or not np.all(np.isfinite(pts)):
            raise ValueError(f"Expected finite (N, 2) {name} surface coordinates with at least 5 points.")
        if np.any(np.diff(pts[:, 0]) <= 0.0):
            raise ValueError(f"Expected strictly increasing chord x coordinates on {name} surface.")
        if not np.allclose(pts[0], [0.0, 0.0], atol=1e-8, rtol=0.0) or abs(float(pts[-1, 0]) - 1.0) > 1e-8:
            raise ValueError(
                f"Expected normalized LE-to-TE {name} coordinates from (0, 0) to x = 1."
            )
        pts = pts.copy()
        pts[0] = [0.0, 0.0]
        pts[-1, 0] = 1.0
        validated.append(pts)
    return validated[0], validated[1]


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

    def is_fitted(self) -> bool:
        return self.curves is not None and self.valid_geometry

    @property
    def upper_curve(self) -> BSpline | None:
        return None if self.curves is None else self.curves[0]

    @property
    def lower_curve(self) -> BSpline | None:
        return None if self.curves is None else self.curves[1]

    @property
    def upper_control_points(self) -> np.ndarray | None:
        return None if self.curves is None else self.curves[0].c

    @property
    def lower_control_points(self) -> np.ndarray | None:
        return None if self.curves is None else self.curves[1].c

    @property
    def upper_knot_vector(self) -> np.ndarray | None:
        return None if self.curves is None else self.curves[0].t

    @property
    def lower_knot_vector(self) -> np.ndarray | None:
        return None if self.curves is None else self.curves[1].t

    @property
    def degree_upper(self) -> int:
        return int(self.degree)

    @property
    def degree_lower(self) -> int:
        return int(self.degree)

    @property
    def num_cp_upper(self) -> int:
        return int(self.poles[0]) if self.curves is not None else 0

    @property
    def num_cp_lower(self) -> int:
        return int(self.poles[1]) if self.curves is not None else 0

    @property
    def is_sharp_te(self) -> bool:
        if self.curves is None:
            return False
        return bool(np.linalg.norm(self.curves[0].c[-1] - self.curves[1].c[-1]) <= 1e-8)

    def calculate_curvature_comb_data(self, num_points_per_segment: int = 200, scale_factor: float = 0.050):
        if self.curves is None:
            return None
        from .. import bspline_helper
        return bspline_helper.calculate_curvature_comb_data(
            self.curves[0], self.curves[1], num_points_per_segment, scale_factor
        )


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


def _curvature_degraded_sides(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    eff_max: tuple[float, float],
    cfg: AutoFitConfig,
) -> tuple[bool, bool]:
    """Return per-side flags where extra poles introduced spurious curvature oscillations."""
    deg = [False, False]
    guard_cap = cfg.guard_max_ref_multiplier * cfg.target_max_ppm

    # Forward-zone (leading edge) scale-invariant non-monotonicity check across both
    # surfaces (G2/G3 nose coupling links upper and lower near x = 0).
    for side in (0, 1):
        prev_s = prev_diag["per_side"][side]
        curr_s = curr_diag["per_side"][side]
        prev_fwd = prev_s.get("fwd_asinh_excess_tv", 0.0)
        curr_fwd = curr_s.get("fwd_asinh_excess_tv", 0.0)
        if curr_fwd > cfg.max_fwd_asinh_excess_tv and curr_fwd > prev_fwd + cfg.fwd_asinh_min_jump:
            prev_err = max(prev_s["coherent_max_ppm"], prev_s["rms_ppm"])
            curr_err = max(curr_s["coherent_max_ppm"], curr_s["rms_ppm"])
            rel_drop = (prev_err - curr_err) / max(prev_err, 1e-9)
            exempt = prev_s["coherent_max_ppm"] > 2.5 * eff_max[side] and rel_drop >= 0.35
            if not exempt and eff_max[side] > guard_cap:
                exempt = (
                    prev_s["coherent_max_ppm"] > 2.5 * guard_cap
                    and rel_drop >= 0.35
                    and curr_fwd <= 1.2
                )
            if not exempt:
                if incremented_sides[side]:
                    deg[side] = True
                else:
                    deg[0] = deg[0] or incremented_sides[0]
                    deg[1] = deg[1] or incremented_sides[1]

    for side in (0, 1):
        if not incremented_sides[side]:
            continue
        prev_s = prev_diag["per_side"][side]
        curr_s = curr_diag["per_side"][side]
        prev_err = max(prev_s["coherent_max_ppm"], prev_s["rms_ppm"])
        curr_err = max(curr_s["coherent_max_ppm"], curr_s["rms_ppm"])
        rel_drop = (prev_err - curr_err) / max(prev_err, 1e-9)
        rms_drop = (prev_s["rms_ppm"] - curr_s["rms_ppm"]) / max(prev_s["rms_ppm"], 1e-9)

        # Do not block refinement when the previous curve is still far off-shape (> 2.5x target,
        # capped at guard_cap on coarse/noisy grids) and the extra pole makes genuine progress,
        # unless curvature literally explodes.
        tv_ratio = curr_s["aft_curvature_tv"] / max(prev_s["aft_curvature_tv"], 0.25)
        extra_turns_005 = curr_s["aft_turns_005"] - prev_s["aft_turns_005"]
        te_k_ratio = curr_s["te_curvature_max"] / max(prev_s["te_curvature_max"], 1.0)
        ref_target = min(eff_max[side], guard_cap)

        if prev_s["coherent_max_ppm"] > 2.5 * ref_target and rel_drop >= 0.20:
            if tv_ratio <= 6.0 or curr_s["aft_curvature_tv"] <= 60.0:
                continue

        if tv_ratio > 4.0 and curr_s["aft_curvature_tv"] > 40.0:
            deg[side] = True
            continue

        if rel_drop < 0.35:
            if tv_ratio > cfg.max_tv_jump_ratio and extra_turns_005 >= 1:
                deg[side] = True
            elif (
                tv_ratio > cfg.max_tv_jump_with_turns_ratio
                and curr_s["aft_turns_005"] >= 2
                and rms_drop < cfg.guard_min_rms_drop
            ):
                deg[side] = True
            elif (
                extra_turns_005 >= 2
                and prev_s["coherent_max_ppm"] <= 2.0 * ref_target
                and (tv_ratio > cfg.max_extra_turns_tv_ratio or rms_drop < cfg.guard_min_rms_drop)
            ):
                deg[side] = True
            elif te_k_ratio > cfg.max_te_curvature_jump and curr_s["te_curvature_max"] > 5.0:
                deg[side] = True

    return (deg[0], deg[1])


def _curvature_degraded(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    eff_max: tuple[float, float],
    cfg: AutoFitConfig,
) -> bool:
    """Detect overfitting where extra poles introduce spurious curvature oscillations."""
    return any(_curvature_degraded_sides(prev_diag, curr_diag, incremented_sides, eff_max, cfg))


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

    data = _validate_surface_pair(upper_data, lower_data)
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
    frozen = [False, False]
    hit_guard = False

    while True:
        model = CompactAirfoilModel(
            data,
            (n_u, n_l),
            degree=cfg.degree,
            continuity=cfg.continuity,
            residual_mode=cfg.residual_mode,
            min_spacing_fraction=cfg.min_spacing_fraction,
            x_spacing_reg_weight=cfg.x_spacing_reg_weight,
        )
        curves, info = model.fit(warm_curves=None, max_nfev=cfg.max_nfev)
        diag = evaluate_fit_diagnostics(
            curves,
            data,
            independent_inversion=False,
            metric_mode=cfg.residual_mode,
            fwd_x_min=cfg.fwd_x_min,
            fwd_x_max=cfg.fwd_x_max,
            aft_turn_prominence=cfg.aft_turn_prominence,
        )

        # If fresh Marsden init landed worse than previous best, retry from warm_curves
        if (
            best_curves is not None
            and best_diag is not None
            and diag["rms_ppm"] > 0.98 * best_diag["rms_ppm"]
        ):
            warm_curves_out, warm_info = model.fit(warm_curves=best_curves, max_nfev=cfg.max_nfev)
            warm_diag = evaluate_fit_diagnostics(
                warm_curves_out,
                data,
                independent_inversion=False,
                metric_mode=cfg.residual_mode,
                fwd_x_min=cfg.fwd_x_min,
                fwd_x_max=cfg.fwd_x_max,
                aft_turn_prominence=cfg.aft_turn_prominence,
            )
            if warm_diag["rms_ppm"] < diag["rms_ppm"]:
                curves, info, diag = warm_curves_out, warm_info, warm_diag

        valid = _is_geometrically_valid(diag, cfg.continuity)
        span_u = float(np.max(np.diff(curves[0].c[1:, 0])))
        span_l = float(np.max(np.diff(curves[1].c[1:, 0])))
        span_ok_u = cfg.max_pole_span is None or span_u <= cfg.max_pole_span
        span_ok_l = cfg.max_pole_span is None or span_l <= cfg.max_pole_span
        passes_u = _side_passes(diag["per_side"][0], eff_max[0], eff_rms[0]) and span_ok_u
        passes_l = _side_passes(diag["per_side"][1], eff_max[1], eff_rms[1]) and span_ok_l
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
            deg_u, deg_l = _curvature_degraded_sides(best_diag, diag, prev_incremented, eff_max, cfg)
            if deg_u or deg_l:
                hit_guard = True
                # When both surfaces were incremented together and only one surface degraded,
                # freeze the degraded surface at best_poles and continue refining the other.
                if cfg.allow_asymmetric and prev_incremented == (True, True) and (deg_u != deg_l):
                    if deg_u:
                        frozen[0] = True
                        best_passes_l = _side_passes(best_diag["per_side"][1], eff_max[1], eff_rms[1])
                        if not frozen[1] and not best_passes_l and best_poles[1] < cfg.max_poles:
                            step_record["decision"] = "freeze_upper_curvature_guard"
                            history.append(step_record)
                            n_u, n_l = best_poles[0], best_poles[1] + 1
                            prev_incremented = (False, True)
                            continue
                    else:
                        frozen[1] = True
                        best_passes_u = _side_passes(best_diag["per_side"][0], eff_max[0], eff_rms[0])
                        if not frozen[0] and not best_passes_u and best_poles[0] < cfg.max_poles:
                            step_record["decision"] = "freeze_lower_curvature_guard"
                            history.append(step_record)
                            n_u, n_l = best_poles[0] + 1, best_poles[1]
                            prev_incremented = (True, False)
                            continue

                step_record["decision"] = "rejected_curvature_guard"
                history.append(step_record)
                status = "curvature_guard"
                break

            span_violated = (not span_ok_u) or (not span_ok_l)
            if not passes_both and not span_violated and _diminishing_returns(best_diag, diag, prev_incremented, cfg):
                # If a single-side asymmetric bump stalled, the other surface may be
                # pinning the shared G2/G3 leading edge. Try bumping the other side once.
                single_side = prev_incremented[0] != prev_incremented[1]
                other_can_bump = (
                    (not prev_incremented[0] and not frozen[0] and n_u < cfg.max_poles)
                    or (not prev_incremented[1] and not frozen[1] and n_l < cfg.max_poles)
                )
                if single_side and other_can_bump and stall_count == 0:
                    stall_count += 1
                    if not prev_incremented[0]:
                        n_u = min(n_u + 1, cfg.max_poles)
                    else:
                        n_l = min(n_l + 1, cfg.max_poles)
                    prev_incremented = (True, True)
                    step_record["decision"] = "coupled_refine_other_side"
                    history.append(step_record)
                    continue

                # If error is still well above target & noise floor, allow one patience step
                # (sometimes an odd/even knot parity unlocks a sharp mid/aft feature).
                still_systematic = any(
                    prev_incremented[s] and diag["per_side"][s]["coherent_max_ppm"] > 2.0 * eff_max[s]
                    for s in (0, 1)
                )
                if still_systematic and stall_count == 0 and (
                    (not frozen[0] and n_u < cfg.max_poles) or (not frozen[1] and n_l < cfg.max_poles)
                ):
                    stall_count += 1
                    # Keep best_curves if strictly better, otherwise advance
                    if diag["rms_ppm"] < best_diag["rms_ppm"]:
                        best_curves, best_diag, best_poles = curves, diag, (n_u, n_l)
                else:
                    step_record["decision"] = "stopped_diminishing_returns"
                    history.append(step_record)
                    status = "curvature_guard" if hit_guard else "noise_floor"
                    break
            else:
                if any(frozen) and not passes_both:
                    frozen_pulled = (
                        diag["rms_ppm"] > best_diag["rms_ppm"]
                        or any(
                            frozen[s]
                            and (
                                diag["per_side"][s]["max_ppm"]
                                > max(eff_max[s], 1.05 * best_diag["max_ppm"])
                                or diag["per_side"][s]["rms_ppm"]
                                > max(eff_rms[s], 1.10 * best_diag["per_side"][s]["rms_ppm"])
                            )
                            for s in (0, 1)
                        )
                    )
                    if frozen_pulled:
                        step_record["decision"] = "rejected_frozen_side_pull"
                        history.append(step_record)
                        status = "curvature_guard"
                        break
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

        need_u = (not passes_u) and (not frozen[0]) and n_u < cfg.max_poles
        need_l = (not passes_l) and (not frozen[1]) and n_l < cfg.max_poles
        if not cfg.allow_asymmetric and (need_u or need_l):
            need_u = (not frozen[0]) and n_u < cfg.max_poles
            need_l = (not frozen[1]) and n_l < cfg.max_poles

        if not need_u and not need_l:
            step_record["decision"] = "frozen_or_max_poles_reached" if hit_guard else "max_poles_reached"
            history.append(step_record)
            status = "curvature_guard" if hit_guard else "max_poles_reached"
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
        final_span_ok_u = (
            cfg.max_pole_span is None
            or float(np.max(np.diff(best_curves[0].c[1:, 0]))) <= cfg.max_pole_span
        )
        final_span_ok_l = (
            cfg.max_pole_span is None
            or float(np.max(np.diff(best_curves[1].c[1:, 0]))) <= cfg.max_pole_span
        )
        final_passed = (
            final_valid
            and final_span_ok_u
            and final_span_ok_l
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
