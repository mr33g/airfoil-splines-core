# First bounded experiment: 17 November 2026

**Subsequent clarification:** the user corrected the intended aspirational
target to **1e-4 chord (100 ppm)** during round two. The 10 ppm tests below are
historical, stricter diagnostics, not the current requirement. See the
[compact-recovery results](../compact_recovery/RESULTS.md) for the reassessment.

The experiment supports separating positional feasibility from shape quality.
It does **not** support adopting minimum integrated curvature variation as the
sole fitting objective. No production code, application defaults or converter
were changed. The research harness is on `codex/experimental-airfoil-fitting`,
based on core commit `a2e0e2b`.

## What was tested

Four cases: an exactly known analytic cambered airfoil, the same observations
with bounded 6 ppm noise, the same with bounded 30 ppm noise, and JX-GT3-30.
Synthetic noise was deterministic and ordinate-only, with endpoints and nose
observations protected. The analytic control is deliberately representable by
the experimental spline; this is a recovery test, not a broad benchmark.

The existing-fitter reference uses degree 4, eight poles per side, G2 and zero
smoothing, including its normal soft TE-handle term. This is one configuration,
not the best obtainable result from the current software. Synthetic cases use
original observations directly; JX tests both those observations and the usual
51-point-per-side preparation.

The experimental contour initially uses degree 5, 25 ordinate coefficients,
uniform signed-sqrt(x) spans and exact x(t)=t^2. Endpoints and the LE are fixed.
We compare ordinary least squares, a linear-programming minimax solution, and
nonlinear minimization of integral (d curvature / d arc length)^2 ds subject
to a 10 ppm maximum vertical residual at the observations.

All errors below are fractions of chord expressed in ppm. They are **vertical
errors**, not a certified continuous Hausdorff distance. Ten ppm is a provisional
experiment setting, not an agreed product acceptance definition.

## Results against known truth

| Case | Current fitter: maximum source / truth error | Experimental least squares: maximum source / truth error | Tolerance-constrained fairing: maximum source / truth error |
|---|---:|---:|---:|
| Clean analytic | 3.20 / 3.20 | <0.001 / <0.001 | 10.00 / 10.32 |
| Bounded 6 ppm noise | 9.58 / 4.47 | 7.13 / 3.23 | 10.00 / 10.40 |
| Bounded 30 ppm noise | 34.63 / 11.86 | 35.63 / 16.17 | Not run: basis infeasible at 10 ppm |

Truth errors use 8,003 independent cosine-x positions per side. Source errors
use the supplied observations. On the noisy cases the minimax source errors
were 5.79 and 28.97 ppm; their truth errors were 5.85 and 29.24 ppm respectively.
This illustrates why optimizing agreement with noisy observations alone does
not necessarily recover the intended geometry.

On clean input, fairing reduced the integrated curvature-variation energy by
about 1.12%, increased the LE radius by about 0.304%, and produced oscillatory
residuals that repeatedly reached the permitted envelope. It introduced one
detectable aft curvature turn per side, while truth had none under the same
diagnostic. The maximum error between observations exceeded the source-point
bound. A lower smoothness energy therefore did not mean a better reconstruction.

This was not an apparent solver failure: SLSQP converged, the independent
constraints passed, gradient checks passed, and doubling quadrature order
changed the energy by less than 1e-12 relative. The objective rewards a different
shape from the known true shape. Fairing must not automatically spend the entire
user tolerance on otherwise clean data.

## JX and the representation diagnostic

Current fitting gave 15.34 ppm on the original normalized observations and
14.84 ppm after the usual preparation. The initial experimental basis gave a
best achievable maximum source error of 158.11 ppm, with the large errors near
the nose. This warranted one targeted follow-up, not a parameter sweep.

The initial spline imposed C4 parameter continuity at the nose, which is more
than geometric G2 or G3 requires. For x=t^2 and y'(0)>0,

    curvature(0) = -2 / y'(0)^2
    d curvature / ds (0) = 6*y''(0) / y'(0)^4

Thus continuity of y and y' is enough for G2 at this point; additionally matching
y'' gives G3. Adding repeated knots only at zero releases the extra conditions.
Degree, all other knot positions, observations and tolerance remained fixed.

| Nose conditions in this experimental representation | Ordinate coefficients | Best maximum source error |
|---|---:|---:|
| C4 parameter continuity | 25 | 158.11 ppm |
| C2 parameter continuity, sufficient for geometric G3 here | 27 | 46.56 ppm |
| C1 parameter continuity, sufficient for geometric G2 here | 28 | **7.61 ppm** |

The G2 representation's ordinary least-squares fit gave 11.36 ppm. Fairing
within the 10 ppm envelope converged and met the positional constraints, but
added an upper-surface curvature turn relative to the current-fit reference.
There is no independently accepted JX curvature truth, so **none of these
experimental JX curves is declared a complete quality pass**.

The 46.56 ppm G3 bound applies only to this finite basis and mapping. It does
not establish that geometric G3 is incompatible with the JX observations in
general, nor that G2 should always be selected. Likewise, rejection of the
30 ppm noise case is basis-specific, not proof that no curve could interpolate
the noisy data. The diagnostic variants are not an automatic fallback sequence.

## Consequences for the next design

1. Retain an explicit maximum-deviation feasibility check and a clear rejection
   reason. It separates lack of representational freedom from failure to solve
   an optimization problem.
2. Treat the tolerance as a ceiling, not a target residual. A reconstruction
   policy must distinguish clean data from noise and preserve supported features.
   Cross-validation or a noise discrepancy rule could be tested next, but was
   not validated here.
3. Do not use a single global curvature-variation integral as the acceptance
   criterion. Assess local curvature changes, LE radius and introduced features
   independently; do not use control-polygon appearance as their substitute.
4. Audit the representation and parameter continuity before adopting a solver.
   A continuous contour is useful only if it avoids unnecessary restrictions.
   This experiment has not selected a production mapping, degree or pole count.
5. Include checks between observations. For real DAT data, the meaning of that
   continuous reference and the policy for uncertain/noisy points still need
   to be defined; interpolating the DAT is not automatically ground truth.

The next useful experiment would isolate automatic noise-aware selection on
known-truth cases, including a real designed curvature feature that must survive.
It should be judged on truth recovery and feature preservation, rather than
on smoothness energy alone. No further campaign was run in this round.

## Verification and artifacts

Verified circle curvature, invariance under a change of parameter speed, exact
polynomial reproduction, exact splitting of the contour into two BSP surfaces,
finite-difference agreement with the fairness gradient, independent bracketed
x inversion, dense truth comparisons, positivity/regularity diagnostics and
independent higher-order quadrature. Curvature-turn counts are sampled diagnostics
with prominence 0.02 aft of x/c=0.01; they are not full curvature certificates.
The run used NumPy 2.5.4 and SciPy 1.18.1 with one BLAS/OMP thread. The first run's
endpoint-inversion roundoff (under 0.001 ppm) was subsequently removed from the
harness; it has no bearing on the reported rounded results. Production tests
were not rerun because production source was untouched.

Full inputs, versions, source hash, solver records, BSP curves and PNG/SVG plots:

- [Initial four cases](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/fairing-run-01/summary.json)
- [Nose-continuity diagnostic](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/fairing-le-diagnostic-01/summary.json)
- [Clean-case plots](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/fairing-run-01/analytic_clean/diagnostics.png)
- [JX G2 diagnostic plots](C:/Users/micha/.codex/visualizations/2026/11/17/01a1e855-3a13-7692-9a10-28580ec39229/fairing-le-diagnostic-01/G2_at_LE/diagnostics.png)

Only the experimental scripts and documentation were added to the core checkout;
generated runs live outside Git. No commit or push was made.
