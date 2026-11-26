# Compact recovery: results and revised target

The intended aspirational tolerance is **1e-4 chord = 100 ppm**, as corrected
by the user during this round. The initial run and round-one reports used
10 ppm; those are retained as historical stricter diagnostics. All acceptance
discussion here uses 100 ppm. No production fitter or second-stage code changed.

## Outcome

The exact-G2, residual-only formulation is a useful research baseline. It
recovers a known compact curve without a smoothing weight, and its eight-pole
fits give good positional results and sampling stability for both JX examples.
It is not yet a general one-click solution: some real profiles fail the
positional target, and better positional agreement can introduce extra curvature
features. This round does not justify production replacement or a universal G2
versus G3 rule.

## Data and method

Five real RC profiles were selected before fitting: JX-GP3-30, JX-GT3-30, AG36
and MH32 from ModernRC, plus MH17 from Short. This uses the existing curated
collections but is not a representative statistical sample. The supplied
NACA-66-09-210-A is a separate legacy robustness control. Two additional cases
use a known degree-four, five-pole G2 curve with a real lower-surface inflection:
full precision and ordinates rounded to three decimals. No random noise was
introduced; the latter isolates quantization, preserving x coordinates, LE and
TE endpoints. The legacy NACA file prints six decimals, mostly with trailing
zeros; no specific uncertainty is inferred from its formatting.

The prototype retains ordinary degree-four B-splines, with five or eight poles
per side. It enforces a common LE radius by construction, fixes endpoints,
represents x poles by ordered positive spacings, and fits free x and ordinates
to the original normalized observations using nonlinear least squares. There
is no smoothing weight, curvature penalty or TE-handle penalty. The initialization
is deterministic and does not use the known truth or a previous successful fit.
The existing preparation is retained for separate current-fitter comparisons.

This changes several things together: parameterization, optimizer, scaling,
penalties and (against the prepared reference) fitting observations. It does
not identify which single change explains every improvement. Ordered x poles
also restrict the family compared with all possible monotone B-spline curves.
See README and script for exact bounds and numerical settings.

## Positional results

Maximum vertical deviation from the original normalized source observations,
in ppm of chord. All current references use degree 4, eight poles, G2 and zero
smoothing, with the existing soft TE-handle term. They are fixed reference
configurations, not searches for the best current fit.

| Profile | Current, prepared input | Current, original observations | Prototype, 5 poles | Prototype, 8 poles | Eight-pole positional result at 100 ppm |
|---|---:|---:|---:|---:|---|
| JX-GP3-30 | 71.26 | 14.14 | 167.19 | **14.78** | Pass |
| JX-GT3-30 | 14.84 | 15.34 | 259.06 | **12.98** | Pass |
| AG36 | 428.10 | 436.75 | 745.77 | 436.11 | Fail |
| MH32 | 138.45 | 129.35 | 757.13* | **48.69** | Pass; curvature concern |
| MH17 | 204.56 | 228.64 | 1323.35 | 186.62 | Fail |
| Legacy NACA66 | 695.22 | 745.12 | 1957.50 | 757.36 | Fail |

\* The five-pole MH32 solve exhausted its evaluation limit and crossed the two
sides locally; it must be rejected, independently of its error. The five-pole
and eight-pole choices are two diagnostic capacities, not an automatic search.
No selected real profile passed at five poles, which does not contradict the
user's observation that other JX profiles can be represented with five poles.

The supplied JX-GP3-30 recipe, **4/8/G3/0.007**, produced **81.60 ppm** and thus
reproduced a positional pass at the corrected 100 ppm target. Its success should
not be confused with the earlier, mistaken 10 ppm requirement. The ModernRC GP3
file is byte-identical to the GP3-30 copies in the local VJX examples.

## Shape and sampling checks

The eight-pole JX results are promising candidates for inspection. Their aft
curvature-turn counts match the current reference under the recorded diagnostic:
GP3 has zero on both sides, GT3 zero upper and one lower. This is not proof of
identical curvature or a full quality certificate.

Removing alternating interior observations while retaining endpoints and the
first two nose neighbors gave these maximum changes from the full-data fit,
evaluated at 8,003 independent cosine-x positions per side:

| Profile | Shape change after thinning | Maximum residual to all original points after thinning |
|---|---:|---:|
| JX-GP3-30 | 1.73 ppm | 14.61 ppm |
| JX-GT3-30 | 1.19 ppm | 12.78 ppm |
| AG36 | 28.70 ppm | 437.32 ppm |
| MH32 | 3.59 ppm | 48.91 ppm |
| MH17 | 24.17 ppm | 188.18 ppm |
| Legacy NACA66 | 2880.50 ppm | 3074.20 ppm |

MH32 introduces two detected upper-surface curvature turns relative to the
current prepared reference, despite its lower positional error. Without an
accepted smooth reference, these cannot simply be declared defects or legitimate
features. The inspected plot also shows a substantially steeper upper-surface
curvature rise immediately before the TE. Hold it for inspection; positional
success alone is insufficient.
The diagnostic counts use prominence 0.02 aft of x/c=0.01 and do not measure
all possible curvature problems. LE radius and plots are also recorded.

The largest eight-pole residuals occur at the upper nose for both JX cases,
upper x/c about 0.883 for AG36, near the TE for MH17, and lower x/c about 0.950
for the legacy NACA. There is no evidence that all these failures share one
cause. In particular, AG36 and MH17 are not labeled noisy or corrupt.

The legacy eight-pole solve reached the imposed maximum LE radius bound of
0.2 chord; the MH17 fit reached one spacing bound. These are further reasons
to diagnose the representation/solver, not declare the source impossible to fit.

## Known geometry and coarse precision

The five-pole fit recovered the known compact control to about 6e-11 ppm on
the dense independent grid, with its lower-surface inflection preserved. The
eight-pole fit recovered it to about 0.018 ppm. This verifies that compact-curve
recovery without smoothing is possible in a controlled case, not universally.

For the rounded-ordinate control:

| Fit | Maximum error to rounded observations | Maximum error to known underlying curve |
|---|---:|---:|
| Five poles | 536.63 ppm | **131.20 ppm** |
| Eight poles | 521.87 ppm | **477.05 ppm** |

The eight-pole rounded-data solve also exhausted its evaluation limit and
introduced additional curvature turns. It must not be accepted. The five-pole
fit is closer to the underlying geometry despite worse agreement with rounded
coordinates, but still does not meet 100 ppm truth accuracy. This supports a
separate reconstruction policy for coarse observations; it does not establish
that this prototype already handles old files acceptably.

## Maximum-error envelope check

A separate bounded diagnostic froze each eight-pole fit's x poles and solved
a linear minimax ordinate problem with the exact G2 handle relationship. The
best possible errors in these fixed-x subspaces were 13.08 ppm (GP3), 11.19
(GT3), 388.48 (AG36), 44.93 (MH32), 165.24 (MH17), and 673.40 (legacy NACA).
At 100 ppm, passing least-squares curves were left unchanged; no failing real
profile could be repaired in that restricted subspace. Thus a mere change from
RMS to maximum-error fitting does not resolve the outstanding cases. These
bounds are not global limits on free-x fitting.

## Continuity audit

The shared-radius parameterization meets geometric G2 to numerical precision.
As already identified in the earlier review, the current production G3
constraint matches d curvature/du rather than d curvature/ds. For the manual
GP3 recipe the two arc-length derivatives at the LE are approximately 110287
and 236935 in normalized coordinates, despite solver satisfaction of its G3
constraint. The recipe is a valid reference for observed application behavior,
but not a certificate of geometric G3. This round did not modify that code.

## Recommended next step

Keep the high-quality RC objective primary. The next decision should be whether
the JX candidates are acceptable on direct curvature/pole inspection, while
diagnosing MH32's added features and the structured residuals of AG36/MH17.
Then test a bounded complexity-selection policy against accepted reference
curves. Do not spend the full 100 ppm just to lower a smoothness energy, and do
not silently relax accuracy or continuity for coarse files.

The immediate software requirements are becoming clearer: distinguish raw and
prepared observations; expose solver failure separately from insufficient
representation; use a positional ceiling plus independent geometric checks;
and preserve trustworthy features rather than optimizing polygon appearance.
Automatic smoothing/model selection is still unvalidated, not completed.

## Reproducibility and artifacts

Source hashes, exact prepared/original arrays, solver statuses, parameter bounds,
Jacobians, BSP outputs and plots are saved. The original run retains 10 ppm
flags. The 100 ppm reassessment reuses the identical curves; no fitting was
rerun or tuned after the target correction. Original runtimes are diagnostic
only, not reliable comparative benchmarks (one wall-clock duration was anomalous).
Three focused numerical tests passed: known-curve/inflection recovery, leaving
an already adequate curve unchanged, and an exact-G2 ordinate correction with
fixed x poles. Updated comparison plots omit nonconverged or crossing candidates
so their extreme curvature does not conceal the other curves; their failures
and BSPs remain in the original report and run.

- [Original numerical results](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/compact-recovery-01/summary.json)
- [100 ppm positional reassessment](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/compact-envelope-100ppm/acceptance_100ppm.json)
- [Envelope diagnostic](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/compact-envelope-100ppm/summary.json)
- [JX-GP3-30 plots](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/compact-envelope-100ppm/JX-GP3-30/diagnostics.png)
- [MH32 plots](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/compact-envelope-100ppm/MH32/diagnostics.png)

Only experimental files were added on `codex/experimental-airfoil-fitting`.
Production source and defaults remain unchanged; nothing was committed or pushed.
