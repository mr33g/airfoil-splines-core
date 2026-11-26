# Compact first-stage recovery, round two

Priority: high-quality competition-RC DAT data, not generic noise removal.
This bounded diagnostic retains degree-four B-splines and tests five and eight
poles per side, without smoothing-weight searches or automatic continuity
fallbacks. Five poles is the single-span member of the existing B-spline family,
not a proposal to change application formats to Bezier curves.

Selected before fitting: JX-GP3-30, JX-GT3-30, AG36 and MH32 from ModernRC;
MH17 from Short; the supplied NACA-66-09-210-A as a separate legacy control.
Additional controls are a known five-pole G2 curve with a lower-surface
inflection, and the same curve with ordinates rounded to three decimals.
This is eight profiles, not a representative population benchmark. No random
noise is added. Rounded synthetic x coordinates are not tested in this round.

The prototype changes the numerical formulation:

- A shared LE radius determines the first ordinate handles, enforcing exact
  geometric G2 through parameterization rather than an optimizer constraint.
- Ordered x poles are parameterized by positive spacings, allowing free x while
  guaranteeing monotonic x. This restricts the family to ordered x polygons;
  some monotone curves with nonmonotone x polygons are excluded.
- Endpoints are fixed. Free ordinates and logarithmic spacing/radius variables
  are fitted by scaled nonlinear least squares with an analytic implicit-x
  residual Jacobian. There is no pole penalty, TE-handle penalty or curvature
  objective. This is a local solver, not a global optimum certificate.
- Initial x poles represent x=u^2; subsequent x poles are free. The initial
  radius comes from nearby source observations and remaining ordinates from
  a linear solve. No current-fitter output or known truth initializes this fit.
- Original normalized observations are the fitting target. Current-fitter
  references use both these observations and the existing preparation.

The current references are degree 4 / eight poles / G2 / zero smoothing.
JX-GP3-30 additionally uses the user's exact 4/8/G3/0.007 recipe on prepared
points. The prototype does not claim to reproduce that mode: it enforces G2.
We independently measure both curvature and arc-length curvature derivatives;
the existing G3 label must not substitute for this check.

An eight-pole repeat removes alternating interior observations (retaining LE,
the first two nose neighbors and TE), then measures reconstruction of withheld
points and changes relative to the full-data fit. This probes sampling
sensitivity, not noise statistics or an automatic acceptance rule.

The user corrected the aspirational target to 1e-4 chord (100 ppm) during this
round. The original run's 10 ppm flags/plots are historical diagnostics; the
100 ppm reassessment uses the same fitted curves, without retuning. Future
runs default to 100 ppm. The source-point flag is positional only. Curvature diagnostics and
stability are reported separately. Coarse legacy failures are not assigned a
looser tolerance silently. Printed decimal precision is not treated as proven
accuracy, and the supplied NACA file is not assumed to be a three-decimal file.

Run with the existing tests environment (NumPy, SciPy, Matplotlib):

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
../airfoil-splines-tests/.venv/Scripts/python.exe experiments/compact_recovery/run.py --output NEW_DIRECTORY
```

Solver reference: [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).
The prototype uses the trust-region reflective method, linear loss and Jacobian
variable scaling. No production dependency or code is changed.

`check_envelope.py --initial RUN_DIRECTORY --output NEW_DIRECTORY
--tolerance-ppm 100` checks whether changing only ordinates with the fitted
x poles held fixed can satisfy the tolerance. Already passing curves are left
unchanged. In this round, it did not produce any additional accepted fits.
Its infeasibility result applies only to that fixed-x subspace, not every
possible fit with the same number of poles.
