# First-stage tolerance-controlled fairing experiment

This is an isolated research harness, not an application feature or a proposed
default. It does not modify the production fitter or second-stage converter.

Question: can separating positional feasibility from geometric fairing remove a
user-selected smoothing weight? Four fixed cases, one basis, no parameter sweep:

1. An analytic, cambered airfoil with known derivatives and a finite TE gap.
2. The same observations with deterministic bounded 6 ppm ordinate noise.
3. The same observations with deterministic bounded 30 ppm ordinate noise.
4. JX-GT3-30 from the existing test repository.

The analytic contour is x(t)=t^2 and
y(t)=0.155*t*(1-t^2)+0.001*t+0.04*t^2*(1-t^2), -1<=t<=1.
It deliberately belongs to the experimental space, providing a recoverable
control, not a representative accuracy benchmark. Negative t is the lower side.
Noise is suppressed near the nose and at the endpoints, so this initial test
does not exercise uncertain LE location, coordinate noise or outlier inference.

## Fixed experimental choices

- Degree five, 20 uniform spans in signed sqrt(x), one contour through the LE:
  25 ordinate coefficients, 22 free after fixing both TE ordinates and the LE.
  x(t)=t^2 is exact. C4 continuity at simple knots implies geometric G3 where
  the contour is regular. This mapping is an experimental restriction, unrelated
  to any decision about the production second-stage converter.
- Ordinary equal-observation least squares is the unregularized control.
- Linear programming establishes the best maximum **vertical** error attainable
  at the supplied observations within this basis and endpoint conditions.
  It is a basis-specific feasibility result, not a universal impossibility test.
- If 10 ppm is feasible, minimize integral (d kappa / ds)^2 ds, using actual
  arc length and signed curvature, within the same observation bounds. No pole
  smoothing is used. Fairing is nonlinear; convergence is not global optimality.
- A positive LE speed and sampled nonnegative thickness are numerical guards.
- The current-fitter reference is degree four, eight poles per side, G2,
  smoothing zero, with its normal soft TE-handle term. It is one existing
  configuration, not a search for the best current fit. JX additionally compares
  current fitting on prepared points with current fitting on original normalized
  observations, to distinguish preparation effects.

Ten ppm and vertical errors are provisional experiment settings, not newly
agreed release criteria. A source-point pass is not a continuous Hausdorff
certificate. The synthetic cases additionally test independent dense positions
against known truth. JX has no trusted continuous truth or accepted curvature
reference; no JX curvature pass is inferred from an attractive plot or low energy.
The fairing energy can favor distortion of a real nose or feature; measuring
that effect is part of the experiment.

## Run

From the core checkout, with NumPy, SciPy and Matplotlib available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
../airfoil-splines-tests/.venv/Scripts/python.exe experiments/tolerance_fairing/run.py --output PATH_TO_NEW_DIRECTORY
```

Outputs include settings, input arrays, source hash, versions, solver results,
curves, BSP exports, independent diagnostics and plots. Output directories must
be new. The script imports the local core source explicitly.

The bounded follow-up `diagnose_le.py --initial PATH_TO_FIRST_RUN --output
PATH_TO_NEW_DIRECTORY` adds only two or three copies of the LE knot. This
releases the excess nose parameter-continuity constraints while preserving G3
or G2 respectively. It does not change degree, other knot locations, source
points, tolerance or objective, and is not an automatic continuity fallback.
See [RESULTS.md](RESULTS.md) for the completed experiment and its limitations.
