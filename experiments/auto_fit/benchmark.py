"""Benchmark adaptive exact-G2/G3 degree-4/5 fitting vs. legacy 4/8/G2/0.0007.

Focuses on ModernRC profiles and popular modern NACA examples. Exports summary
tables, JSON reports, and BSP+DAT pairs for visual curvature-comb inspection.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from airfoil_splines_core import AirfoilProcessor, BSplineProcessor
from airfoil_splines_core.auto_fit import (
    AutoFitConfig,
    auto_fit_airfoil,
    evaluate_fit_diagnostics,
)
from auto_fit.diagnostics import save_bsp

DATA_ROOT = ROOT.parent / "airfoil-splines-tests" / "data"
MODERN_RC_ROOT = DATA_ROOT / "ModernRC"
BIGFOIL_ROOT = DATA_ROOT / "BIGFOIL_DAT"

POPULAR_NACAS = [
    "NACA0009.DAT",
    "NACA0012.DAT",
    "NACA0015.DAT",
    "NACA2412.DAT",
    "NACA2415.DAT",
    "NACA4412.DAT",
    "NACA23012.DAT",
    "NACA64A010.DAT",
    "NACA64A210.DAT",
    "NACA0012-64.DAT",
]

ANCHOR_REL_PATHS = [
    "ModernRC/jxjo-Airfoils/JX-GP/JX-GP3-30.dat",
    "ModernRC/jxjo-Airfoils/JX-GT/JX-GT3-30.dat",
    "ModernRC/drela-airfoil-shop/ag36.dat",
    "ModernRC/mh-aerotools/mh32.dat",
    "ModernRC/genoma2-f5j/GENOMAF5J1.dat",
]


def collect_profiles(per_family: int = 12, include_all_modernrc: bool = False) -> list[tuple[str, str, Path]]:
    """Return list of (cohort, label, path) tuples."""
    selected: list[tuple[str, str, Path]] = []
    seen: set[Path] = set()

    # 1. Anchor profiles first
    for rel in ANCHOR_REL_PATHS:
        p = DATA_ROOT / rel
        if p.is_file():
            family = Path(rel).parts[1]
            selected.append((f"ModernRC/{family}", p.stem, p))
            seen.add(p.resolve())

    # 2. Stratified ModernRC across all 7 families
    if MODERN_RC_ROOT.is_dir():
        for family_dir in sorted(d for d in MODERN_RC_ROOT.iterdir() if d.is_dir()):
            files = sorted(family_dir.rglob("*.dat"))
            if not files:
                continue
            if include_all_modernrc or len(files) <= per_family:
                chosen = files
            else:
                idx = np.linspace(0, len(files) - 1, per_family, dtype=int)
                chosen = [files[int(i)] for i in np.unique(idx)]
            for p in chosen:
                rp = p.resolve()
                if rp not in seen:
                    selected.append((f"ModernRC/{family_dir.name}", p.stem, p))
                    seen.add(rp)

    # 3. Popular NACA profiles
    for name in POPULAR_NACAS:
        p = BIGFOIL_ROOT / name
        if p.is_file() and p.resolve() not in seen:
            selected.append(("NACA", p.stem, p))
            seen.add(p.resolve())

    return selected


def run_legacy_baseline(proc: AirfoilProcessor) -> dict:
    """Run current default: degree 4, 8 poles, G2, smoothing=0.0007 on prepared points."""
    ref_u, ref_l = proc.error_reference_data()
    fitter = BSplineProcessor(degree=4)
    tic = time.perf_counter()
    res = fitter.fit_bspline(
        proc.upper_data,
        proc.lower_data,
        8,
        continuity=2,
        smoothing_weight=0.0007,
        upper_te_tangent_vector=proc.upper_te_tangent_vector,
        lower_te_tangent_vector=proc.lower_te_tangent_vector,
    )
    elapsed = time.perf_counter() - tic
    if not res:
        return {
            "curves": None,
            "valid": False,
            "status": "failed",
            "poles": (8, 8),
            "seconds": float(elapsed),
            "metrics": {},
        }
    curves = (fitter.upper_curve, fitter.lower_curve)
    diag = evaluate_fit_diagnostics(curves, (ref_u, ref_l), independent_inversion=True, metric_mode="normal")
    valid = bool(
        np.isfinite(diag["max_normal_ppm"])
        and diag["min_thickness"] >= -1e-6
        and diag["nose"]["relative_g2_mismatch"] <= 1e-4
    )
    return {
        "curves": curves,
        "valid": valid,
        "status": "converged" if valid else "invalid_geometry",
        "poles": (8, 8),
        "seconds": float(elapsed),
        "metrics": diag,
    }


def _summarize_method(rows: list[dict], method_key: str) -> dict:
    total = len(rows)
    valid_rows = [r[method_key] for r in rows if r[method_key]["valid"]]
    n_valid = len(valid_rows)
    if n_valid == 0:
        return {"total": total, "valid": 0}

    max_err = np.array([r["metrics"]["max_normal_ppm"] for r in valid_rows])
    rms_err = np.array([r["metrics"]["rms_normal_ppm"] for r in valid_rows])
    max_vert = np.array([r["metrics"]["max_vertical_ppm"] for r in valid_rows])
    coh_err = np.array([r["metrics"]["coherent_max_ppm"] for r in valid_rows])
    poles_sum = np.array([sum(r["poles"]) / 2.0 for r in valid_rows])
    turns_002 = np.array([r["metrics"]["total_aft_turns_002"] for r in valid_rows])
    turns_005 = np.array([r["metrics"]["total_aft_turns_005"] for r in valid_rows])
    aft_tv = np.array([r["metrics"]["total_aft_curvature_tv"] for r in valid_rows])
    g3_mis = np.array([r["metrics"]["nose"]["relative_g3_mismatch"] for r in valid_rows])
    secs = np.array([r["seconds"] for r in valid_rows])

    statuses: dict[str, int] = {}
    for r in rows:
        st = r[method_key]["status"]
        statuses[st] = statuses.get(st, 0) + 1

    single_span = sum(
        1 for r in valid_rows
        if r["metrics"]["per_side"][0]["poles"] == r["metrics"]["per_side"][0]["degree"] + 1
        and r["metrics"]["per_side"][1]["poles"] == r["metrics"]["per_side"][1]["degree"] + 1
    )

    return {
        "total": total,
        "valid": n_valid,
        "pass_max_100ppm": int(np.sum(max_err <= 100.0)),
        "pass_rms_25ppm": int(np.sum(rms_err <= 25.0)),
        "pass_coh_100ppm": int(np.sum(coh_err <= 100.0)),
        "median_max_ppm": float(np.median(max_err)),
        "p90_max_ppm": float(np.percentile(max_err, 90)),
        "worst_max_ppm": float(np.max(max_err)),
        "median_max_vert_ppm": float(np.median(max_vert)),
        "median_rms_ppm": float(np.median(rms_err)),
        "p90_rms_ppm": float(np.percentile(rms_err, 90)),
        "mean_poles_per_side": float(np.mean(poles_sum)),
        "median_poles_per_side": float(np.median(poles_sum)),
        "single_span_both_sides": int(single_span),
        "median_turns_002": float(np.median(turns_002)),
        "mean_turns_002": float(np.mean(turns_002)),
        "median_turns_005": float(np.median(turns_005)),
        "mean_turns_005": float(np.mean(turns_005)),
        "median_aft_tv": float(np.median(aft_tv)),
        "median_g3_mismatch": float(np.median(g3_mis)),
        "median_seconds": float(np.median(secs)),
        "mean_seconds": float(np.mean(secs)),
        "statuses": statuses,
    }


def _strip_curves(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if k != "curves"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark auto_fit on ModernRC + popular NACAs")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for report and BSPs")
    parser.add_argument("--per-family", type=int, default=10, help="Stratified profiles per ModernRC family")
    parser.add_argument("--all-modernrc", action="store_true", help="Run all 766 ModernRC profiles")
    parser.add_argument("--target-max-ppm", type=float, default=100.0)
    parser.add_argument("--target-rms-ppm", type=float, default=25.0)
    parser.add_argument("--max-poles", type=int, default=12)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    bsp_dir = args.output / "bsp_samples"
    bsp_dir.mkdir(exist_ok=True)

    profiles = collect_profiles(per_family=args.per_family, include_all_modernrc=args.all_modernrc)
    print(f"Loaded {len(profiles)} profiles for benchmark.", flush=True)

    configs = {
        "d5_g3_vert": AutoFitConfig(
            degree=5, continuity=3, residual_mode="vertical",
            target_max_ppm=args.target_max_ppm, target_rms_ppm=args.target_rms_ppm,
            max_poles=args.max_poles,
        ),
        "d4_g3_norm": AutoFitConfig(
            degree=4, continuity=3, residual_mode="normal",
            target_max_ppm=args.target_max_ppm, target_rms_ppm=args.target_rms_ppm,
            max_poles=args.max_poles,
        ),
        "d5_g2_norm": AutoFitConfig(
            degree=5, continuity=2, residual_mode="normal",
            target_max_ppm=args.target_max_ppm, target_rms_ppm=args.target_rms_ppm,
            max_poles=args.max_poles,
        ),
        "d5_g3_norm": AutoFitConfig(
            degree=5, continuity=3, residual_mode="normal",
            target_max_ppm=args.target_max_ppm, target_rms_ppm=args.target_rms_ppm,
            max_poles=args.max_poles,
        ),
    }

    anchor_stems = {Path(p).stem for p in ANCHOR_REL_PATHS} | {"NACA2412", "NACA4412", "NACA0012", "NACA64A210"}
    records = []
    skipped = []

    for idx, (cohort, label, path) in enumerate(profiles, 1):
        proc = AirfoilProcessor(logger_func=lambda _m: None)
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            ok = proc.load_text(text)
        except Exception as exc:
            skipped.append({"path": str(path), "error": str(exc)})
            continue
        if not ok:
            skipped.append({"path": str(path), "error": "load_text returned False"})
            continue

        ref_u, ref_l = proc.error_reference_data()
        # Basic sanity check for strictly increasing x
        if np.any(np.diff(ref_u[:, 0]) <= 0) or np.any(np.diff(ref_l[:, 0]) <= 0):
            skipped.append({"path": str(path), "error": "non-monotone reference x"})
            continue

        row: dict = {
            "cohort": cohort,
            "name": label,
            "path": str(path),
            "n_points": [len(ref_u), len(ref_l)],
        }
        legacy = run_legacy_baseline(proc)
        row["legacy_4_8_g2"] = _strip_curves(legacy)

        saved_curves = {}
        if legacy["curves"] is not None:
            saved_curves["legacy_4_8_g2"] = legacy["curves"]

        for key, cfg in configs.items():
            res = auto_fit_airfoil(ref_u, ref_l, cfg)
            row[key] = {
                "valid": res.valid_geometry,
                "passed_target": res.passed_target,
                "status": res.status,
                "poles": list(res.poles),
                "seconds": res.seconds,
                "noise_sigma_ppm": res.noise_estimate["max_sigma_ppm"],
                "effective_max_ppm": list(res.effective_max_ppm),
                "metrics": res.metrics,
                "steps": len(res.history),
            }
            if res.curves is not None:
                saved_curves[key] = res.curves

        records.append(row)

        # Export BSP + DAT for anchors so user can inspect curvature combs directly
        if label in anchor_stems:
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
            for key, crv in saved_curves.items():
                sub = bsp_dir / key
                sub.mkdir(exist_ok=True)
                save_bsp(sub / f"{safe_name}.bsp", crv, f"{label} ({key})")
                shutil.copy2(path, sub / f"{safe_name}.dat")

        if idx % 10 == 0 or idx == len(profiles):
            d5g3 = row["d5_g3_norm"]
            mx = d5g3["metrics"].get("max_normal_ppm", float("nan"))
            print(
                f"[{idx:3d}/{len(profiles)}] {cohort:28s} {label:22s} | "
                f"d5g3_n poles={d5g3['poles']} norm={mx:6.1f}ppm status={d5g3['status']} ({d5g3['seconds']:.2f}s)",
                flush=True,
            )

    methods = ["legacy_4_8_g2", "d5_g3_vert", "d4_g3_norm", "d5_g2_norm", "d5_g3_norm"]
    modern_rows = [r for r in records if r["cohort"].startswith("ModernRC")]
    naca_rows = [r for r in records if r["cohort"] == "NACA"]

    summary = {
        "all": {m: _summarize_method(records, m) for m in methods},
        "ModernRC": {m: _summarize_method(modern_rows, m) for m in methods},
        "NACA": {m: _summarize_method(naca_rows, m) for m in methods},
        "skipped": skipped,
        "configs": {k: asdict(v) for k, v in configs.items()},
    }

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    # Print readable comparison table
    for group_name, group_summary in (("ALL", summary["all"]), ("ModernRC", summary["ModernRC"]), ("NACA", summary["NACA"])):
        print(f"\n=== {group_name} ({group_summary['legacy_4_8_g2']['total']} profiles) ===")
        header = (
            f"{'Method':14s} | {'Valid':>5s} | {'<=100m':>6s} | {'<=25r':>5s} | "
            f"{'MedMax':>6s} | {'P90Max':>6s} | {'MedRMS':>6s} | {'Poles':>5s} | "
            f"{'1Span':>5s} | {'Turns':>5s} | {'MedTV':>6s} | {'G3mis':>8s} | {'MedSec':>6s}"
        )
        print(header)
        print("-" * len(header))
        for m in methods:
            s = group_summary[m]
            if s.get("valid", 0) == 0:
                continue
            print(
                f"{m:14s} | {s['valid']:5d} | {s['pass_max_100ppm']:6d} | {s['pass_rms_25ppm']:5d} | "
                f"{s['median_max_ppm']:6.1f} | {s['p90_max_ppm']:6.1f} | {s['median_rms_ppm']:6.1f} | "
                f"{s['mean_poles_per_side']:5.1f} | {s['single_span_both_sides']:5d} | "
                f"{s['mean_turns_005']:5.2f} | {s['median_aft_tv']:6.2f} | "
                f"{s['median_g3_mismatch']:8.1e} | {s['median_seconds']:6.2f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
