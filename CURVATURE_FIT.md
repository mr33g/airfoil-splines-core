# Experimental curvature-preserving first-stage fitter

This opt-in feature consolidates the November 2026 first-stage experiments. It
does not replace `BSplineProcessor`, the desktop fitter, or the fixed-x converter.
It is not a new legacy-settings auto-mode. No changes to G3 are included.

## Python API

```python
from airfoil_splines_core import AirfoilProcessor
from airfoil_splines_core.curvature_fit import fit_curvature_preserving

source = AirfoilProcessor(logger_func=lambda message: None)
assert source.load_text(dat_text)
result = fit_curvature_preserving(source)
upper, lower = result.selected_curves
print(result.status, result.candidate_metrics)
```

The fixed default seed recipe is degree four, eight poles per side, G2, and
smoothing weight 0.0007. It uses the loaded processor's prepared fit arrays and
TE tangent vectors. Refinement and reported deviation use the separate original
normalized error-reference points. Loading/preparation therefore follows the
installed core version; historical preparation snapshots are not installed.

`CurvatureFitOptions` exposes one explicit seed pole count/smoothing choice,
target deviation (100 ppm by default), and bounded stage iteration limits
(200 trust-constr, 1000 SLSQP, 12 Newton). There is no automatic settings search,
pole insertion, continuity fallback, or input-density adjustment.

`refine_reference((upper_curve, lower_curve), upper_points, lower_points,
options=...)` accepts an explicit reference for reproduction and inspection.
Curves must be degree four, paired with equal pole counts and the uniform
clamped seed knot vector, ordered x poles, vertical nose handles, a G2 nose,
and endpoints matching normalized LE-to-TE observations. Unsupported references
are rejected. This API does not load or prepare the observations again.

## Results and fallback

`CurvatureFitResult` retains the seed and diagnostic candidate as separate curve
pairs, their maximum/RMS original-point vertical errors in ppm, sampled
thickness and nose metrics, status, and stage diagnostics. There is deliberately
no blanket `success` or curvature-acceptance boolean.

* `position_pass` measures the candidate against the requested positional target.
* `geometry_pass` checks model bounds, geometric guards and sampled thickness.
* `local_optimum_checks_pass` reports the independent numerical KKT checks.
* `curvature_acceptance` explicitly requires inspection. None of these numerical
  checks proves aesthetic curvature quality or a global optimum.

`selected_curves` retains a seed already within the target; otherwise it selects
the refinement only when positional, geometry and local-optimum checks pass.
All other cases retain the seed. The candidate remains available for inspection
(for example the useful but uncertified 161 ppm manually seeded HQ3 result).
Retaining a seed does not claim that its positional target or curvature quality
has been met. Check the reported status and metrics.

Statuses include `seed_within_target`, `seed_outside_domain`,
`target_not_reached`, `sqp_rejected`, `polish_prerequisites_failed`,
`uncertified`, and `converged`. Invalid input raises `ValueError`; failure to
generate the one requested legacy seed raises `RuntimeError`. No settings retry
is made after a failed seed. Unexpected numerical errors are not silently
translated into accepted geometry.

## Numerical implementation and safeguards

The objective preserves reference curvature using the integral of squared
curvature difference with reference arc-length weighting. The free-x model uses
ordered poles and one shared nose radius for exact G2. Positional constraints
have a 0.5 ppm internal margin. Reference TE tangents extend data-derived tangent
bounds so the reference is not excluded merely by its smooth endpoint tangent.

The implementation retains analytical derivatives, exact local Hessians,
bounded exact-key caches, and safeguarded Newton x-inversion. Independent final
checks use bisection and quadrature orders 128, 256, and 512. Inversion selection
and caches are owned by each problem; imports have no filesystem side effects
and fitting does not monkeypatch global functions. Only NumPy and SciPy are
required. No scratch paths, study data directories or plotting imports remain.

Existing geometry/thickness guards and bounds are kept feasible during the
trust-constr stage. An infeasible terminal point cannot proceed to polishing.
SLSQP does not guarantee feasible intermediate iterates: its terminal point is
checked, and rejected results revert to the validated preceding stage. Newton
requires positional/geometric feasibility and independent active constraints;
a singular KKT solve stops explicitly. No pseudoinverse or constraint relaxation
is used. These gates intentionally change failure behavior compared with the
old scratch runner, which could pass invalid geometry into later stages.

## Command-line inspection

```text
python -m airfoil_splines_core.curvature_fit --source profile.dat --output new-run
```

The output directory must be new. The command writes captured original/prepared
arrays and tangents, a JSON report with versions/settings/source hash, and
separate `seed`, `candidate`, and `selected` folders. Each folder contains its
BSP and the matching source DAT with the same basename. A saved BSP is not an
acceptance decision. A completed diagnostic run returns zero even if its target
is unmet; input/seed/numerical errors return a nonzero exit code and, after
output creation, a `failure.json` where handled.

For reproducible comparisons set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` before starting Python.

## Scope and evidence

The kernels were extracted from `automatic.py`, `exact_cache.py`,
`analytic_derivatives.py`, `local_hessian.py`, `reference_tangent.py`,
`fast_inverse.py`, and `from_dat_complete.py`, together with the compact G2
model and geometric diagnostics, from the November 2026 experiments. The
mathematical objective is unchanged. The packaging adds public inputs/results,
validation, per-problem state, explicit stage gates and fallback selection.

The standard eight-pole HQ3 regression reproduces 423.392 ppm for the seed and
approximately 374.906 ppm after the bounded guarded stage. It deliberately
fails the target and selects the seed. This is a failure-handling regression,
not an accepted HQ3 fit or a proof of the best possible eight-pole result.

The later 0.025 curvature-budget/minimax trial (355 ppm maximum, worse RMS),
intrinsic-bending trials, repaneling studies and sparse factorization are not
feature modes or defaults. The G3 derivative issue remains separate, documented
in `G3_AGENT_BRIEFING_2026-11-26.txt` in the working checkout. No claim of general
curvature acceptance, automated HQ3 resolution or runtime improvement is made.

The current feature is a headless API/CLI. Desktop and wing-generator integration
remain separate work.

## Consolidation validation (26 November 2026)

Base commit: `a2e0e2bb6f73abe70ee8e0d4cfb9db7d27c303ea`.

* All eight new tests pass: exact seed recipe/preparation separation, HQ3
  guarded replay/fallback, independent inversion and directional derivative
  checks, no-op quick path, invalid inputs, rejected SLSQP geometry,
  rank-deficient polishing gate, and the feasible three-stage path.
* Full checkout suite: 59 tests, 58 passed. The existing
  `test_core.CoreTests.test_fusion_baseline_continuity_modes` G3 subtest fails
  with a physical-curve delta `9.231319377942665e-6` against its `1e-6` threshold.
  The identical failure reproduces in a separate process running only that
  legacy test, without importing this feature. Its cause is not diagnosed or
  fixed here; it is not assumed to be the same as the derivative issue in the
  G3 briefing. Existing input-preparation edits and their test were preserved.
* CLI smoke: JX-ST-150 retains the standard seed at 39.560 ppm and writes all
  three BSP/DAT pairs and the report successfully. This uses the current
  working-tree loader, unlike the captured historical HQ3 regression arrays.
* A wheel built from a clean source-only copy (no experiments or scratch
  modules) imports every new module in isolated Python mode, with no plotting
  imports. No dependency additions or installed-environment changes were needed.
