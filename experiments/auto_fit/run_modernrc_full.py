"""Parallel full ModernRC benchmark: promoted auto_fit_airfoil (d5_g3_norm) vs legacy_4_8_g2."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DATA_ROOT = ROOT.parent / "airfoil-splines-tests" / "data"
MODERN_RC_ROOT = DATA_ROOT / "ModernRC"


def _init_worker() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _save_bsp(path: Path, curves, name: str) -> None:
    payload = {"name": str(name)}
    for side_name, curve in zip(("upper", "lower"), curves):
        payload[side_name] = {
            "px": [float(v) for v in curve.c[:, 0]],
            "py": [float(v) for v in curve.c[:, 1]],
            "knots": [float(v) for v in curve.t],
            "degree": int(curve.k),
        }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _process_one(item: tuple[str, str, str]) -> dict:
    family, label, path_str = item
    path = Path(path_str)

    from airfoil_splines_core import AirfoilProcessor, AutoFitConfig, BSplineProcessor, auto_fit_airfoil
    from airfoil_splines_core.auto_fit import evaluate_fit_diagnostics

    proc = AirfoilProcessor(logger_func=lambda _m: None)
    try:
        ok = proc.load_text(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception as exc:
        return {"skipped": True, "family": family, "name": label, "path": path_str, "error": str(exc)}
    if not ok:
        return {"skipped": True, "family": family, "name": label, "path": path_str, "error": "load_text failed"}

    ref_u, ref_l = proc.error_reference_data()
    if len(ref_u) < 5 or len(ref_l) < 5 or np.any(np.diff(ref_u[:, 0]) <= 0) or np.any(np.diff(ref_l[:, 0]) <= 0):
        return {"skipped": True, "family": family, "name": label, "path": path_str, "error": "non-monotone or short x"}

    # Legacy 4 / 8 / G2 / 0.0007
    fitter = BSplineProcessor(degree=4)
    tic = time.perf_counter()
    leg_ok = fitter.fit_bspline(
        proc.upper_data, proc.lower_data, 8,
        continuity=2, smoothing_weight=0.0007,
        upper_te_tangent_vector=proc.upper_te_tangent_vector,
        lower_te_tangent_vector=proc.lower_te_tangent_vector,
    )
    leg_sec = float(time.perf_counter() - tic)
    if leg_ok:
        leg_diag = evaluate_fit_diagnostics(
            (fitter.upper_curve, fitter.lower_curve), (ref_u, ref_l),
            independent_inversion=True, metric_mode="normal",
        )
        leg_valid = bool(
            np.isfinite(leg_diag["max_normal_ppm"])
            and leg_diag["min_thickness"] >= -1e-6
            and leg_diag["nose"]["relative_g2_mismatch"] <= 1e-4
        )
        legacy = {
            "valid": leg_valid,
            "status": "converged" if leg_valid else "invalid_geometry",
            "poles": [8, 8],
            "seconds": leg_sec,
            "metrics": leg_diag,
        }
    else:
        legacy = {"valid": False, "status": "failed", "poles": [8, 8], "seconds": leg_sec, "metrics": {}}

    # Promoted auto_fit_airfoil (degree=5, continuity=3, residual_mode="normal")
    try:
        res = auto_fit_airfoil(ref_u, ref_l, AutoFitConfig())
        auto = {
            "valid": bool(res.valid_geometry),
            "passed_target": bool(res.passed_target),
            "status": str(res.status),
            "poles": list(res.poles),
            "seconds": float(res.seconds),
            "noise_sigma_ppm": float(res.noise_estimate["max_sigma_ppm"]),
            "metrics": res.metrics,
            "steps": len(res.history),
        }
    except Exception as exc:
        auto = {
            "valid": False,
            "passed_target": False,
            "status": f"exception: {exc}",
            "poles": [0, 0],
            "seconds": 0.0,
            "noise_sigma_ppm": 0.0,
            "metrics": {},
            "steps": 0,
        }

    return {
        "skipped": False,
        "family": family,
        "name": label,
        "path": path_str,
        "n_points": [len(ref_u), len(ref_l)],
        "legacy_4_8_g2": legacy,
        "auto_d5_g3_norm": auto,
    }


def _summarize(rows: list[dict], key: str) -> dict:
    total = len(rows)
    valid = [r[key] for r in rows if r[key]["valid"]]
    nv = len(valid)
    if nv == 0:
        return {"total": total, "valid": 0}

    max_n = np.array([r["metrics"]["max_normal_ppm"] for r in valid])
    rms_n = np.array([r["metrics"]["rms_normal_ppm"] for r in valid])
    poles = np.array([sum(r["poles"]) / 2.0 for r in valid])
    turns = np.array([r["metrics"]["total_aft_turns_005"] for r in valid])
    tv = np.array([r["metrics"]["total_aft_curvature_tv"] for r in valid])
    g3 = np.array([r["metrics"]["nose"]["relative_g3_mismatch"] for r in valid])
    secs = np.array([r["seconds"] for r in valid])
    one_span = sum(
        1 for r in valid
        if r["metrics"]["per_side"][0]["poles"] == r["metrics"]["per_side"][0]["degree"] + 1
        and r["metrics"]["per_side"][1]["poles"] == r["metrics"]["per_side"][1]["degree"] + 1
    )
    statuses: dict[str, int] = {}
    for r in rows:
        st = r[key]["status"]
        statuses[st] = statuses.get(st, 0) + 1

    return {
        "total": total,
        "valid": nv,
        "pass_max_100": int(np.sum(max_n <= 100.0)),
        "pass_max_150": int(np.sum(max_n <= 150.0)),
        "pass_rms_25": int(np.sum(rms_n <= 25.0)),
        "med_max": float(np.median(max_n)),
        "p90_max": float(np.percentile(max_n, 90)),
        "p95_max": float(np.percentile(max_n, 95)),
        "worst_max": float(np.max(max_n)),
        "med_rms": float(np.median(rms_n)),
        "p90_rms": float(np.percentile(rms_n, 90)),
        "mean_poles": float(np.mean(poles)),
        "one_span": int(one_span),
        "mean_turns_005": float(np.mean(turns)),
        "med_tv": float(np.median(tv)),
        "p95_tv": float(np.percentile(tv, 95)),
        "med_g3": float(np.median(g3)),
        "med_sec": float(np.median(secs)),
        "mean_sec": float(np.mean(secs)),
        "statuses": statuses,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run full ModernRC benchmark in parallel")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    items = []
    for fam_dir in sorted(d for d in MODERN_RC_ROOT.iterdir() if d.is_dir()):
        for p in sorted(fam_dir.rglob("*.dat")):
            items.append((fam_dir.name, p.stem, str(p)))

    print(f"Starting full ModernRC sweep: {len(items)} files across {args.workers} workers...", flush=True)
    tic = time.perf_counter()
    records = []
    skipped = []
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_process_one, it) for it in items]
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if res["skipped"]:
                skipped.append(res)
            else:
                records.append(res)
            if done % 100 == 0 or done == len(items):
                elapsed = time.perf_counter() - tic
                print(
                    f"[{done:3d}/{len(items)}] valid_loaded={len(records)} skipped={len(skipped)} ({elapsed:.1f}s elapsed)",
                    flush=True,
                )

    records.sort(key=lambda r: (r["family"], r["name"]))
    wall_seconds = float(time.perf_counter() - tic)

    families = sorted({r["family"] for r in records})
    summary = {
        "wall_seconds": wall_seconds,
        "workers": args.workers,
        "total_files": len(items),
        "evaluated": len(records),
        "skipped_count": len(skipped),
        "skipped": skipped,
        "overall": {
            "legacy_4_8_g2": _summarize(records, "legacy_4_8_g2"),
            "auto_d5_g3_norm": _summarize(records, "auto_d5_g3_norm"),
        },
        "by_family": {
            fam: {
                "legacy_4_8_g2": _summarize([r for r in records if r["family"] == fam], "legacy_4_8_g2"),
                "auto_d5_g3_norm": _summarize([r for r in records if r["family"] == fam], "auto_d5_g3_norm"),
            }
            for fam in families
        },
    }

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    # Export worst 20 valid auto_fit cases as BSP+DAT for inspection
    from airfoil_splines_core import AirfoilProcessor, AutoFitConfig, auto_fit_airfoil
    worst_dir = args.output / "worst_20_bsp"
    worst_dir.mkdir(exist_ok=True)
    valid_auto = sorted(
        [r for r in records if r["auto_d5_g3_norm"]["valid"]],
        key=lambda r: r["auto_d5_g3_norm"]["metrics"]["max_normal_ppm"],
        reverse=True,
    )
    for rank, r in enumerate(valid_auto[:20], 1):
        p = Path(r["path"])
        proc = AirfoilProcessor(logger_func=lambda _m: None)
        proc.load_text(p.read_text(encoding="utf-8-sig", errors="replace"))
        ref_u, ref_l = proc.error_reference_data()
        fit = auto_fit_airfoil(ref_u, ref_l, AutoFitConfig())
        if fit.curves is not None:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in r["name"])
            _save_bsp(worst_dir / f"{rank:02d}_{safe}.bsp", fit.curves, f"{r['name']} (auto_d5_g3_norm)")
            shutil.copy2(p, worst_dir / f"{rank:02d}_{safe}.dat")

    print(f"\n=== FULL ModernRC SUMMARY ({len(records)} evaluated, {len(skipped)} skipped, {wall_seconds:.1f}s wall) ===")
    header = (
        f"{'Group / Method':30s} | {'Val':>4s} | {'<=100':>5s} | {'<=150':>5s} | {'<=25r':>5s} | "
        f"{'MedMax':>6s} | {'P90Max':>6s} | {'MedRMS':>6s} | {'Poles':>5s} | {'1Spn':>4s} | {'MedTV':>5s} | {'G3mis':>7s}"
    )
    print(header)
    print("-" * len(header))
    for m in ("legacy_4_8_g2", "auto_d5_g3_norm"):
        s = summary["overall"][m]
        print(
            f"{'ALL ' + m:30s} | {s['valid']:4d} | {s['pass_max_100']:5d} | {s['pass_max_150']:5d} | {s['pass_rms_25']:5d} | "
            f"{s['med_max']:6.1f} | {s['p90_max']:6.1f} | {s['med_rms']:6.1f} | {s['mean_poles']:5.1f} | {s['one_span']:4d} | "
            f"{s['med_tv']:5.1f} | {s['med_g3']:7.1e}"
        )
    print("-" * len(header))
    for fam in families:
        s = summary["by_family"][fam]["auto_d5_g3_norm"]
        if s.get("valid", 0) == 0:
            continue
        print(
            f"{fam:30s} | {s['valid']:4d} | {s['pass_max_100']:5d} | {s['pass_max_150']:5d} | {s['pass_rms_25']:5d} | "
            f"{s['med_max']:6.1f} | {s['p90_max']:6.1f} | {s['med_rms']:6.1f} | {s['mean_poles']:5.1f} | {s['one_span']:4d} | "
            f"{s['med_tv']:5.1f} | {s['med_g3']:7.1e}"
        )

    print("\n=== STATUSES (auto_d5_g3_norm) ===")
    print(summary["overall"]["auto_d5_g3_norm"]["statuses"])
    invalid_auto = [r for r in records if not r["auto_d5_g3_norm"]["valid"]]
    print(f"Invalid auto_d5_g3_norm: {len(invalid_auto)}")
    for r in invalid_auto[:15]:
        print("  INVALID:", r["family"], r["name"], r["auto_d5_g3_norm"]["status"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
