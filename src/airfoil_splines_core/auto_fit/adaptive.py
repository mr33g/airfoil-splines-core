"""Single-stage adaptive automatic B-spline fitter.

Starts at the most compact representation (single-span Bezier: n = degree + 1)
and increases poles only on the surface(s) where coherent positional error
exceeds the adaptive tolerance, warm-starting from the previous fit and
stopping early if the input noise floor or curvature-oscillation guard is met.
"""
from __future__ import annotations

from collections.abc import Sequence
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
    guard_min_rms_drop: float = core_config.AUTO_FIT_GUARD_MIN_RMS_DROP
    guard_max_ref_multiplier: float = core_config.AUTO_FIT_GUARD_MAX_REF_MULTIPLIER
    fwd_x_min: float = core_config.AUTO_FIT_FWD_X_MIN
    fwd_x_max: float = core_config.AUTO_FIT_FWD_X_MAX
    max_fwd_slope_rebound: float = core_config.AUTO_FIT_MAX_FWD_SLOPE_REBOUND
    min_spacing_fraction: float = core_config.AUTO_FIT_MIN_SPACING_FRACTION
    max_nfev: int = 300
    max_search_nfev: int = 1200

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
        for name in ("noise_max_multiplier", "noise_rms_multiplier"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"AutoFitConfig.{name} must be finite and positive.")
        for name in ("max_nfev", "max_search_nfev"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"AutoFitConfig.{name} must be a positive integer.")
        if not np.isfinite(self.min_spacing_fraction) or not 0 <= self.min_spacing_fraction <= 0.5:
            raise ValueError("AutoFitConfig.min_spacing_fraction must be in [0, 0.5].")
        start_n = self.degree + 1 if self.min_poles is None else self.min_poles
        if isinstance(self.max_poles, bool) or not isinstance(self.max_poles, int) or self.max_poles < start_n:
            raise ValueError("AutoFitConfig.max_poles must be >= max(min_poles, degree + 1).")


def auto_fit_config_for_bias(
    bias: float, base: AutoFitConfig | None = None
) -> AutoFitConfig:
    """Adjust quality requirements from Smooth (-1) to Accurate (+1).

    Input-noise multipliers and numerical search controls are independent of
    this preference: changing bias cannot make the input data more trustworthy.
    """
    if not np.isfinite(bias):
        raise ValueError("Fit balance bias must be finite.")
    cfg = base or AutoFitConfig()
    b = float(np.clip(bias, -1.0, 1.0))
    if abs(b) <= 1e-12:
        return cfg

    target_scale = 3.0 ** (-b)
    return replace(
        cfg,
        target_max_ppm=cfg.target_max_ppm * target_scale,
        target_rms_ppm=cfg.target_rms_ppm * target_scale,
        aft_turn_prominence=cfg.aft_turn_prominence * (2.5 ** b),
        guard_min_rms_drop=min(0.60, cfg.guard_min_rms_drop * (2.1 ** (-b))),
        max_fwd_slope_rebound=cfg.max_fwd_slope_rebound * (6.0 ** b),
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
    *,
    min_fwd_slope_seen: tuple[float, float] | None = None,
) -> tuple[bool, bool]:
    """Return per-side flags where extra poles introduced spurious curvature oscillations."""
    deg = [False, False]
    guard_cap = cfg.guard_max_ref_multiplier * cfg.target_max_ppm

    def _flag_side(side: int) -> None:
        if incremented_sides[side]:
            deg[side] = True
        else:
            deg[0] = deg[0] or incremented_sides[0]
            deg[1] = deg[1] or incremented_sides[1]

    for side in (0, 1):
        prev_s = prev_diag["per_side"][side]
        curr_s = curr_diag["per_side"][side]
        prev_err = max(prev_s["coherent_max_ppm"], prev_s["rms_ppm"])
        curr_err = max(curr_s["coherent_max_ppm"], curr_s["rms_ppm"])
        rel_drop = (prev_err - curr_err) / max(prev_err, 1e-9)
        rms_drop = (prev_s["rms_ppm"] - curr_s["rms_ppm"]) / max(prev_s["rms_ppm"], 1e-9)

        # Forward-zone curvature-slope rebound check across both surfaces
        # (G2/G3 nose coupling links upper and lower near x = 0).
        base_slope = prev_s.get("fwd_slope_rebound", 0.0)
        if min_fwd_slope_seen is not None:
            base_slope = min(base_slope, min_fwd_slope_seen[side])
        curr_slope = curr_s.get("fwd_slope_rebound", 0.0)
        if curr_slope > base_slope + cfg.max_fwd_slope_rebound:
            if not (prev_s["coherent_max_ppm"] > 2.5 * eff_max[side] and rel_drop >= 0.35):
                _flag_side(side)
                continue

        # Aft-zone prominent-turn guard.
        extra_turns = curr_s["aft_turns_005"] - prev_s["aft_turns_005"]
        if extra_turns < 2:
            continue

        if not incremented_sides[side]:
            # G2/G3 nose coupling can transfer ripples to the un-incremented surface.
            if rms_drop < cfg.guard_min_rms_drop:
                _flag_side(side)
            continue

        # Severe turn explosion is never exempt, even when refining from a coarse fit.
        if extra_turns >= 4 and curr_s["aft_turns_005"] >= 6:
            _flag_side(side)
            continue

        # Allow refinement from coarse off-shape curves making real progress.
        ref_target = min(eff_max[side], guard_cap)
        if prev_s["coherent_max_ppm"] > 2.5 * ref_target and rel_drop >= 0.20:
            continue

        if (
            curr_s["aft_turns_005"] >= 4
            and prev_s["coherent_max_ppm"] <= 1.5 * ref_target
        ) or (
            prev_s["coherent_max_ppm"] <= 2.0 * ref_target
            and rel_drop < 0.35
            and rms_drop < cfg.guard_min_rms_drop
        ):
            _flag_side(side)

    return (deg[0], deg[1])


def _curvature_degraded(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    eff_max: tuple[float, float],
    cfg: AutoFitConfig,
    *,
    min_fwd_slope_seen: tuple[float, float] | None = None,
) -> bool:
    """Detect overfitting where extra poles introduce spurious curvature oscillations."""
    return any(
        _curvature_degraded_sides(
            prev_diag,
            curr_diag,
            incremented_sides,
            eff_max,
            cfg,
            min_fwd_slope_seen=min_fwd_slope_seen,
        )
    )


def _side_improved(prev_s: dict, curr_s: dict, min_relative_improvement: float) -> bool:
    """Return True if a surface reduced RMS, coherent max, or max error by the threshold."""
    rms_drop = (prev_s["rms_ppm"] - curr_s["rms_ppm"]) / max(prev_s["rms_ppm"], 1e-9)
    coh_drop = (prev_s["coherent_max_ppm"] - curr_s["coherent_max_ppm"]) / max(
        prev_s["coherent_max_ppm"], 1e-9
    )
    max_drop = (prev_s["max_ppm"] - curr_s["max_ppm"]) / max(prev_s["max_ppm"], 1e-9)
    return max(rms_drop, coh_drop, max_drop) >= min_relative_improvement


def _active_eval_sides(
    prev_diag: dict,
    incremented_sides: tuple[bool, bool],
    eff_max: tuple[float, float],
    eff_rms: tuple[float, float],
) -> tuple[bool, bool]:
    """Focus stall detection on incremented sides that had not already passed."""
    prev_passed = (
        _side_passes(prev_diag["per_side"][0], eff_max[0], eff_rms[0]),
        _side_passes(prev_diag["per_side"][1], eff_max[1], eff_rms[1]),
    )
    eval_sides = (
        incremented_sides[0] and not prev_passed[0],
        incremented_sides[1] and not prev_passed[1],
    )
    return eval_sides if any(eval_sides) else incremented_sides


def _diminishing_returns(
    prev_diag: dict,
    curr_diag: dict,
    incremented_sides: tuple[bool, bool],
    cfg: AutoFitConfig,
) -> bool:
    """Return True if incrementing poles gave negligible positional gain on every bumped side."""
    return not any(
        incremented_sides[side]
        and _side_improved(
            prev_diag["per_side"][side], curr_diag["per_side"][side], cfg.min_relative_improvement
        )
        for side in (0, 1)
    )


def _can_refine_more(
    diag: dict,
    poles: tuple[int, int],
    frozen: Sequence[bool],
    cfg: AutoFitConfig,
    eff_max: tuple[float, float],
    eff_rms: tuple[float, float],
) -> bool:
    """Return True if at least one non-frozen side can add another pole."""
    n_u, n_l = poles
    passes_u = _side_passes(diag["per_side"][0], eff_max[0], eff_rms[0])
    passes_l = _side_passes(diag["per_side"][1], eff_max[1], eff_rms[1])
    need_u = (not passes_u) and (not frozen[0]) and n_u < cfg.max_poles
    need_l = (not passes_l) and (not frozen[1]) and n_l < cfg.max_poles
    if not cfg.allow_asymmetric and (need_u or need_l):
        need_u = (not frozen[0]) and n_u < cfg.max_poles
        need_l = (not frozen[1]) and n_l < cfg.max_poles
    return need_u or need_l


def _meaningfully_better(ref_diag: dict, cand_diag: dict, cfg: AutoFitConfig) -> bool:
    """Return True if cand_diag materially improves over ref_diag without regressing RMS."""
    if cand_diag["rms_ppm"] > 1.02 * ref_diag["rms_ppm"]:
        return False
    rms_drop = (ref_diag["rms_ppm"] - cand_diag["rms_ppm"]) / max(ref_diag["rms_ppm"], 1e-9)
    coh_drop = (ref_diag["coherent_max_ppm"] - cand_diag["coherent_max_ppm"]) / max(
        ref_diag["coherent_max_ppm"], 1e-9
    )
    max_drop = (ref_diag["max_ppm"] - cand_diag["max_ppm"]) / max(ref_diag["max_ppm"], 1e-9)
    return max(rms_drop, coh_drop, max_drop) >= cfg.min_relative_improvement


def _search_at_poles(
    data,
    poles,
    cfg,
    eff_max,
    eff_rms,
    previous_curves,
    previous_diag,
    incremented,
    *,
    frozen: tuple[bool, bool] = (False, False),
    min_fwd_slope_seen: tuple[float, float] | None = None,
):
    """Bounded deterministic search before adding geometric degrees of freedom.

    Try the configured spacing first, then relax it. Compare cold Marsden and
    projected warm starts when necessary. Continue unfinished solves only while
    their objective is improving; every start shares one per-pole-pair budget.
    """
    candidates = []
    remaining = cfg.max_search_nfev
    eval_sides = (
        _active_eval_sides(previous_diag, incremented, eff_max, eff_rms)
        if previous_diag is not None
        else incremented
    )
    spacing_values = list(dict.fromkeys((
        cfg.min_spacing_fraction, min(cfg.min_spacing_fraction, 0.15),
        min(cfg.min_spacing_fraction, 0.05),
    )))
    is_single_span = all(p == cfg.degree + 1 for p in poles)
    stage0_skip_err = 6.0 if is_single_span else 2.5

    def diagnose(curves):
        return evaluate_fit_diagnostics(
            curves, data, independent_inversion=False, metric_mode=cfg.residual_mode,
            fwd_x_min=cfg.fwd_x_min, fwd_x_max=cfg.fwd_x_max,
            aft_turn_prominence=cfg.aft_turn_prominence,
        )

    def passes(candidate):
        diag = candidate["diag"]
        return _is_geometrically_valid(diag, cfg.continuity) and all(
            _side_passes(diag["per_side"][s], eff_max[s], eff_rms[s])
            for s in (0, 1)
        )

    def safe(candidate):
        diag = candidate["diag"]
        if previous_diag is not None and _curvature_degraded(
            previous_diag,
            diag,
            incremented,
            eff_max,
            cfg,
            min_fwd_slope_seen=min_fwd_slope_seen,
        ):
            return False
        # Relaxing a parameter bound must pass the same curvature checks as
        # increasing complexity. Keep the first valid restrictive fit as reference.
        reference = next((c for c in candidates
                          if _is_geometrically_valid(c["diag"], cfg.continuity)), None)
        return reference is None or reference is candidate or not _curvature_degraded(
            reference["diag"], diag, (True, True), eff_max, cfg
        )

    def error_ratio(diag):
        return max(max(s["rms_ppm"] / eff_rms[i],
                       s["coherent_max_ppm"] / eff_max[i])
                   for i, s in enumerate(diag["per_side"]))

    def search_rank(candidate):
        diag = candidate["diag"]
        return (not _is_geometrically_valid(diag, cfg.continuity),
                not safe(candidate), not passes(candidate),
                error_ratio(diag), diag["rms_ppm"])

    def advance(candidate, allowance):
        nonlocal remaining
        model = candidate["model"]
        z = candidate["info"]["parameters"] if candidate["info"] else model.initial_parameters(
            warm_curves=candidate["warm_curves"])
        residual = (
            model.evaluate_residuals(z)
            if hasattr(model, "evaluate_residuals")
            else model.evaluate(z)[0]
        )
        old_cost = float(np.dot(residual, residual) / 2.0)
        curves, info = model.fit(initial_z=z, max_nfev=min(allowance, remaining))
        remaining -= info["nfev"]
        candidate["nfev"] += info["nfev"]
        candidate["solver_calls"] += 1
        candidate["seconds"] += info["seconds"]
        candidate.update(curves=curves, info=info, diag=diagnose(curves),
                         progress=(old_cost - info["cost"]) / max(old_cost, 1e-15))

    def acceptable(candidate):
        return passes(candidate) and safe(candidate)

    def run_start(spacing, start, seed):
        model = CompactAirfoilModel(
            data, poles, degree=cfg.degree, continuity=cfg.continuity,
            residual_mode=cfg.residual_mode, min_spacing_fraction=spacing,
        )
        candidate = dict(model=model, spacing=spacing, start=start,
                         warm_curves=seed, info=None, nfev=0, seconds=0.0,
                         solver_calls=0)
        advance(candidate, cfg.max_nfev)
        candidates.append(candidate)
        return candidate

    found = False
    stage0_need_relaxed = False
    for spacing_idx, spacing in enumerate(spacing_values):
        if remaining <= 0:
            break
        warm_source = min(candidates, key=search_rank) if candidates else None
        warm_curves = warm_source["curves"] if warm_source is not None else previous_curves
        warm_ref_diag = warm_source["diag"] if warm_source is not None else previous_diag

        marsden_cand = run_start(spacing, "marsden", None)
        if acceptable(marsden_cand):
            found = True
            break

        m_valid = _is_geometrically_valid(marsden_cand["diag"], cfg.continuity)
        m_err = error_ratio(marsden_cand["diag"])
        if spacing_idx == 0:
            need_warm = (
                remaining > 0
                and warm_curves is not None
                and (
                    not m_valid
                    or not safe(marsden_cand)
                    or (warm_ref_diag is not None
                        and marsden_cand["diag"]["rms_ppm"] > 0.98 * warm_ref_diag["rms_ppm"])
                    or m_err <= 1.8
                    or (marsden_cand["info"]["status"] == 0 and m_err <= stage0_skip_err)
                )
            )
        else:
            need_warm = (
                remaining > 0
                and warm_curves is not None
                and (
                    not m_valid
                    or not safe(marsden_cand)
                    or m_err <= 1.8
                    or (stage0_need_relaxed and (
                        marsden_cand["info"]["status"] == 0
                        or (warm_ref_diag is not None
                            and marsden_cand["diag"]["rms_ppm"] > 0.98 * warm_ref_diag["rms_ppm"])
                    ))
                )
            )
        if need_warm:
            warm_cand = run_start(spacing, "warm", warm_curves)
            if acceptable(warm_cand):
                found = True
                break

        stage = [c for c in candidates if c["spacing"] == spacing]
        valid_stage = [c for c in stage
                       if _is_geometrically_valid(c["diag"], cfg.continuity)]
        if spacing_idx == 0 and valid_stage:
            best_curr = min(valid_stage,
                            key=lambda c: (error_ratio(c["diag"]), c["diag"]["rms_ppm"]))
            base_stalled = (
                previous_diag is not None
                and any(incremented)
                and _diminishing_returns(previous_diag, best_curr["diag"], eval_sides, cfg)
            )
            stage0_need_relaxed = base_stalled or not _can_refine_more(
                best_curr["diag"], poles, frozen, cfg, eff_max, eff_rms
            )

        if not found and spacing_idx + 1 < len(spacing_values) and valid_stage:
            best_curr = min(valid_stage,
                            key=lambda c: (error_ratio(c["diag"]), c["diag"]["rms_ppm"]))
            curr_err = error_ratio(best_curr["diag"])
            if any(passes(c) and not safe(c) for c in valid_stage):
                break
            if spacing_idx == 0 and curr_err > stage0_skip_err and not stage0_need_relaxed:
                break
            if spacing_idx >= 1:
                if all(c["info"]["status"] > 0 for c in stage):
                    prev_valid = [
                        c for c in candidates
                        if c["spacing"] == spacing_values[spacing_idx - 1]
                        and _is_geometrically_valid(c["diag"], cfg.continuity)
                    ]
                    if prev_valid:
                        best_prev = min(prev_valid,
                                        key=lambda c: (error_ratio(c["diag"]), c["diag"]["rms_ppm"]))
                        prev_err = error_ratio(best_prev["diag"])
                        prev_rms = best_prev["diag"]["rms_ppm"]
                        err_drop = (prev_err - curr_err) / max(prev_err, 1e-9)
                        rms_drop = (prev_rms - best_curr["diag"]["rms_ppm"]) / max(prev_rms, 1e-9)
                        if max(err_drop, rms_drop) < 0.20 or (curr_err > 2.2 and not stage0_need_relaxed):
                            break
                elif curr_err > 2.2 and not stage0_need_relaxed:
                    break

    # More iterations cannot improve a converged local optimum. Allocate the
    # remainder only to unfinished, still-improving candidates close to passing
    # or when no further pole refinement is available.
    while not found and remaining > 0:
        pending = [
            c for c in candidates
            if c["info"]["status"] == 0
            and c["progress"] >= 0.02
            and (stage0_need_relaxed or error_ratio(c["diag"]) <= 1.8)
        ]
        if not pending:
            break
        candidate = min(pending, key=search_rank)
        advance(candidate, cfg.max_nfev)
        found = acceptable(candidate)

    def _spacing_pref_key(candidate):
        diag = candidate["diag"]
        return (-candidate["spacing"], error_ratio(diag), diag["rms_ppm"])

    acceptable_cands = [c for c in candidates if acceptable(c)]
    if acceptable_cands:
        selected = min(acceptable_cands, key=_spacing_pref_key)
    else:
        valid_safe = [
            c for c in candidates
            if _is_geometrically_valid(c["diag"], cfg.continuity) and safe(c)
        ]
        if valid_safe:
            base = min(valid_safe, key=_spacing_pref_key)
            base_stalled = (
                previous_diag is not None
                and any(incremented)
                and _diminishing_returns(previous_diag, base["diag"], eval_sides, cfg)
            )
            can_refine = _can_refine_more(base["diag"], poles, frozen, cfg, eff_max, eff_rms)

            def _best_relaxed():
                best_err = min(
                    valid_safe,
                    key=lambda c: (error_ratio(c["diag"]), c["diag"]["rms_ppm"], -c["spacing"]),
                )
                if best_err is not base and _meaningfully_better(
                    base["diag"], best_err["diag"], cfg
                ):
                    qualifying = [
                        c for c in valid_safe
                        if _meaningfully_better(base["diag"], c["diag"], cfg)
                        and not _meaningfully_better(c["diag"], best_err["diag"], cfg)
                    ]
                    return min(qualifying or [best_err], key=_spacing_pref_key)
                return base

            if base_stalled:
                breaking = [
                    c for c in valid_safe
                    if not _diminishing_returns(previous_diag, c["diag"], eval_sides, cfg)
                ]
                if breaking:
                    selected = min(breaking, key=_spacing_pref_key)
                elif not can_refine:
                    selected = _best_relaxed()
                else:
                    selected = base
            elif not can_refine:
                selected = _best_relaxed()
            else:
                selected = base
        else:
            selected = min(candidates, key=search_rank)

    attempts = [dict(min_spacing_fraction=c["spacing"], initialization=c["start"],
                     nfev=c["nfev"], seconds=c["seconds"],
                     solver_calls=c["solver_calls"],
                     solver_success=c["info"]["success"],
                     rms_ppm=c["diag"]["rms_ppm"], max_ppm=c["diag"]["max_ppm"],
                     passed_target=passes(c), curvature_safe=safe(c),
                     selected=c is selected) for c in candidates]
    info = dict(selected["info"],
                nfev=cfg.max_search_nfev - remaining,
                seconds=sum(c["seconds"] for c in candidates),
                min_spacing_fraction=selected["spacing"],
                initialization=selected["start"], attempts=attempts)
    return selected["curves"], info, selected["diag"]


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
    min_fwd_slope_seen = [float("inf"), float("inf")]

    def _record_best(new_curves, new_diag, new_poles):
        nonlocal best_curves, best_diag, best_poles
        best_curves, best_diag, best_poles = new_curves, new_diag, new_poles
        for side in (0, 1):
            min_fwd_slope_seen[side] = min(
                min_fwd_slope_seen[side], new_diag["per_side"][side].get("fwd_slope_rebound", 0.0)
            )

    while True:
        fwd_slope_seen_arg = (
            None if best_diag is None else (min_fwd_slope_seen[0], min_fwd_slope_seen[1])
        )
        curves, info, diag = _search_at_poles(
            data, (n_u, n_l), cfg, eff_max, eff_rms,
            best_curves, best_diag, prev_incremented,
            frozen=tuple(frozen),
            min_fwd_slope_seen=fwd_slope_seen_arg,
        )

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
            "per_side_fwd_slope": [
                diag["per_side"][0].get("fwd_slope_rebound", 0.0),
                diag["per_side"][1].get("fwd_slope_rebound", 0.0),
            ],
            "min_thickness": diag["min_thickness"],
            "nfev": info["nfev"],
            "seconds": info["seconds"],
            "search": info["attempts"],
            "min_spacing_fraction": info["min_spacing_fraction"],
            "initialization": info["initialization"],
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
            deg_u, deg_l = _curvature_degraded_sides(
                best_diag,
                diag,
                prev_incremented,
                eff_max,
                cfg,
                min_fwd_slope_seen=fwd_slope_seen_arg,
            )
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

            eval_sides = _active_eval_sides(best_diag, prev_incremented, eff_max, eff_rms)
            if not passes_both and _diminishing_returns(best_diag, diag, eval_sides, cfg):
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
                    eval_sides[s] and diag["per_side"][s]["coherent_max_ppm"] > 2.0 * eff_max[s]
                    for s in (0, 1)
                )
                if still_systematic and stall_count == 0 and (
                    (not frozen[0] and n_u < cfg.max_poles) or (not frozen[1] and n_l < cfg.max_poles)
                ):
                    stall_count += 1
                    if diag["rms_ppm"] < best_diag["rms_ppm"]:
                        _record_best(curves, diag, (n_u, n_l))
                else:
                    step_record["decision"] = "stopped_diminishing_returns"
                    history.append(step_record)
                    search_hit_guard = any(
                        a["passed_target"] and not a["curvature_safe"]
                        for a in info.get("attempts", [])
                    )
                    status = "curvature_guard" if (hit_guard or search_hit_guard) else "noise_floor"
                    break
            else:
                stall_count = 0
                _record_best(curves, diag, (n_u, n_l))
        else:
            _record_best(curves, diag, (n_u, n_l))

        if passes_both:
            _record_best(curves, diag, (n_u, n_l))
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
            if hit_guard:
                step_record["decision"] = "frozen_or_max_poles_reached"
                status = "curvature_guard"
            else:
                step_record["decision"] = "max_poles_reached"
                status = "max_poles_reached"
            history.append(step_record)
            break

        step_record["decision"] = f"refine({'U' if need_u else ''}{'L' if need_l else ''})"
        history.append(step_record)
        n_u += 1 if need_u else 0
        n_l += 1 if need_l else 0
        prev_incremented = (need_u, need_l)

    if best_curves is not None:
        final_diag = evaluate_fit_diagnostics(
            best_curves, data, independent_inversion=True, metric_mode=cfg.residual_mode,
            fwd_x_min=cfg.fwd_x_min, fwd_x_max=cfg.fwd_x_max,
            aft_turn_prominence=cfg.aft_turn_prominence,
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
