# airfoil-splines-core

`airfoil-splines-core` is a Python library for loading two-dimensional airfoil
coordinates and automatically fitting smooth upper and lower non-rational
B-spline curves. It uses NumPy and SciPy with no GUI or CAD-kernel dependencies.

The library provides coordinate preparation, single-stage automatic degree-5
exact-G3 B-spline fitting, fixed-x loft-compatible conversion, exact normal
error measurement, trailing-edge thickening, and `.bsp`/`.dat` I/O. It does not
analyze aerodynamic performance.

## Installation

Python 3.10 or newer is required. Runtime dependencies are `numpy` and `scipy`.

From a source checkout:

```sh
git clone https://github.com/mr33g/airfoil-splines-core.git
cd airfoil-splines-core
python -m pip install .
```

The distribution name is `airfoil-splines-core`; the import name is
`airfoil_splines_core`.

## Quick start: load, fit, evaluate, export

```python
import numpy as np
from airfoil_splines_core import (
    AutoFitConfig,
    auto_fit_airfoil,
    export_bspline_to_bsp,
    load_airfoil_data,
)

data = load_airfoil_data("profile.dat", repanel_input=False)
result = auto_fit_airfoil(data.upper, data.lower, AutoFitConfig())
if not result.is_fitted():
    raise RuntimeError(f"Auto fit failed: {result.status}")

u = np.linspace(0.0, 1.0, 201)
upper_points = result.upper_curve(u)  # shape (201, 2)
lower_points = result.lower_curve(u)
upper_derivatives = result.upper_curve.derivative(1)(u)

print(result.status, result.poles, result.metrics["max_normal_ppm"])

if not export_bspline_to_bsp(result, data.name, "profile.bsp"):
    raise RuntimeError("BSP export failed")
```

`upper_curve` and `lower_curve` are `scipy.interpolate.BSpline` objects with
parameter domain `[0, 1]` running from leading edge `(0, 0)` to trailing edge
`x = 1`. The parameter `u` is not the chord coordinate `x/c`.

## Coordinate loading and conventions

`load_airfoil_data(path, ...)` reads a `.dat` file and `parse_airfoil_data(text, ...)`
parses an in-memory string. Both return an `AirfoilData` named tuple:

| Field | Meaning |
| --- | --- |
| `upper`, `lower` | Floating-point coordinate arrays, shape `(N, 2)`, ordered leading edge to trailing edge |
| `name` | Airfoil name from the input |
| `blunt_te` | Whether the prepared input has a finite trailing-edge gap |
| `te_thickness` | Trailing-edge gap divided by chord length |

The parser accepts Selig contour ordering and Lednicer surface blocks. It locates
the leading edge with a temporary cubic contour spline, translates and rotates
the coordinates, and scales them to unit chord. Both surfaces start at `(0, 0)`
and end at `x = 1`. Input repaneling is disabled by default (`repanel_input=False`)
so `auto_fit_airfoil` fits the normalized original coordinates directly.

`AirfoilProcessor` is a stateful wrapper around `parse_airfoil_data`:

```python
from airfoil_splines_core import AirfoilProcessor

source = AirfoilProcessor(logger_func=lambda message: None)
if not source.load_airfoil_data_and_initialize_model("profile.dat"):
    raise ValueError("Could not prepare airfoil data")
upper, lower = source.error_reference_data()
```

## Automatic exact-G2/G3 fitter

`auto_fit_airfoil(upper, lower, config=None)` fits both surfaces jointly with no
smoothing-weight slider:

- **Default representation**: degree-5 B-splines ($C^4$ across simple interior
  knots) with closed-form exact geometric **G3** continuity at the leading edge
  (or **G2** when `continuity=2`), ordered $x$-poles, and an exact closest-point
  **normal-distance** objective.
- **Adaptive complexity**: starts at a single-span Bézier ($n = p + 1$) and adds
  poles per surface only while coherent normal error exceeds the noise-adjusted
  target (including a coupled-side fallback if a single-side bump stalls at the
  shared leading edge).
- **Automatic stopping**: stops when both surfaces meet the target, reach the
  auto-estimated input coordinate noise floor, or trigger a curvature guard
  (including per-surface guard freezing when `allow_asymmetric=True` via the
  forward-zone curvature-slope rebound check `fwd_slope_rebound` and the aft
  prominent-turn guard `aft_turns_005`).

### `AutoFitConfig` and `config.py`

All defaults live in `src/airfoil_splines_core/config.py` (`AUTO_FIT_*`, plus
coordinate preparation constants `INPUT_LE_MIN_DISTANCE` and optional
`ENABLE_INPUT_REPANELING` / `INPUT_REPANEL_*`) and can be overridden per call
via `AutoFitConfig`:

| Field | Default | Role |
| --- | ---: | --- |
| `degree` / `continuity` | `5` / `3` | B-spline degree (`>= 3`) and LE continuity (`2` or `3`) |
| `target_max_ppm` / `target_rms_ppm` | `100.0` / `25.0` | Normal-distance accuracy targets (ppm of chord) |
| `min_poles` / `max_poles` | `None` / `15` | Starting (`degree + 1`) and maximum poles per surface |
| `allow_asymmetric` | `True` | Independent upper/lower pole counts and per-side guard freezing |
| `noise_max_multiplier` / `noise_rms_multiplier` | `3.5` / `1.25` | Noise-floor relaxation multipliers |
| `min_relative_improvement` | `0.15` | Diminishing-returns stopping threshold |
| `aft_turn_prominence` | `0.035` | Prominence threshold for aft curvature turns (`aft_turns_005`) |
| `guard_min_rms_drop` | `0.32` | Minimum RMS drop required to accept extra aft curvature turns |
| `guard_max_ref_multiplier` | `4.0` | Coarse-grid cap (`multiplier * target_max_ppm`) on off-shape guard reference |
| `fwd_x_min` / `fwd_x_max` | `0.0005` / `0.15` | Forward-zone chord interval for curvature-slope rebound guard |
| `max_fwd_slope_rebound` | `0.50` | Maximum allowed increase in `fwd_slope_rebound` over baseline |
| `min_spacing_fraction` | `0.4` | Starting spacing floor, relative to Marsden reference intervals |
| `max_nfev` | `300` | Maximum solver evaluations per call (also continuation chunk size) |
| `max_search_nfev` | `1200` | Shared solver-evaluation budget per attempted pole pair |

### Quality bias and input noise

`auto_fit_config_for_bias(bias, base=None)` adjusts geometric tolerances and
curvature guards between Smooth (`-1`) and Accurate (`+1`). It preserves the
noise multipliers, minimum spacing, pole limit, solver budgets and
`min_relative_improvement`. These describe the data or numerical search, not
the requested quality tradeoff.

The effective tolerance per surface remains
`max(target_ppm, noise_multiplier * estimated_sigma_ppm)`. In particular,
requesting higher accuracy cannot lower the input-noise floor. Existing explicit
noise-multiplier overrides in `AutoFitConfig` are respected.

### Automatic numerical search

At each pole count, `auto_fit_airfoil` runs a deterministic spacing/start search
before increasing complexity. The configured spacing is tried
first, followed by floors of at most `0.15` and `0.05`. Cold Marsden starts and
projected warm starts compete using the same positional and curvature criteria.
An acceptable candidate stops the search early. Unfinished solver runs can
continue from their actual parameter vectors while their objective improves by
at least 2% per chunk, within the shared `max_search_nfev` budget. Converged
local optima are not repeatedly restarted with a larger iteration allowance.

Relaxed spacing floors (`0.15`, `0.05`) are adopted only when they satisfy the
fit target and curvature guards at the current pole count (or materially
improve a stalled / non-refinable candidate). If no candidate at a
pole count meets the target, `min_spacing_fraction` is retained as the
intermediate refinement baseline for warm-starting and curvature checks, and
coarse steps that are far from the target skip futile spacing relaxation.

Every attempted pole pair records a `search` list in `result.history`, including
spacing, initialization, total solver evaluations, solver-call count, errors,
target/curvature checks, and the selected candidate. The step's `nfev` and
`seconds` include all search attempts, not just the selected solve. A solver
need not reach its numerical convergence criterion if the geometric quality
target is already met.

For PSO optimization seeds, use `convert_for_pso` / `refine_curve_for_pso` after
fitting to insert knots cleanly without altering the fitted geometry.

### `AutoFitResult`

`auto_fit_airfoil` returns an `AutoFitResult` with:
- `curves`: `(upper_curve, lower_curve)` tuple of `scipy.interpolate.BSpline` objects (or `None` on failure)
- `poles`, `degree`, `continuity`, `status`, `passed_target`, `valid_geometry`, `noise_estimate`, `metrics`, `seconds`, `history`
- CAD/exporter convenience properties: `upper_curve`, `lower_curve`, `upper_control_points`, `lower_control_points`, `upper_knot_vector`, `lower_knot_vector`, `degree_upper`, `degree_lower`, `num_cp_upper`, `num_cp_lower`, `is_sharp_te`, `is_fitted()`, and `calculate_curvature_comb_data(...)`.

## Fixed-x CAD conversion

`convert_to_fixed_x(upper_curve, lower_curve)` derives a loft-compatible second
representation without modifying the fitted reference curves. Both output
surfaces share exact normalized `x(u) = u**2`, preserve their endpoints, and are
coupled for G2 at the leading edge.

The default is degree 4 with 35 control points per surface and clamped,
uniformly spaced simple interior knots in parameter `u` (`i / 31` for `i = 1..30`).

```python
from airfoil_splines_core import convert_to_fixed_x

converted = convert_to_fixed_x(result.upper_curve, result.lower_curve)
print(converted.max_error_over_chord)
```

## Error measurement and trailing-edge thickness

```python
from airfoil_splines_core import normal_error_metrics
from airfoil_splines_core.bspline_helper import apply_te_thickness_to_reference

metrics = normal_error_metrics(result.upper_curve, data.upper)
print(metrics["rms"], metrics["max_error"])

thick_u, thick_l = apply_te_thickness_to_reference(data.upper, data.lower, 0.2 / 200.0)
```

`normal_error_metrics` computes exact closest-point signed perpendicular
distance and returns `signed_residuals`, `abs_residuals`, `sum_sq`, `rms`,
`max_error`, `max_error_idx`, `u_at_max_error`, and `parameters`.

`apply_te_thickness_to_reference` adjusts copies of normalized surfaces to a
target normalized trailing-edge gap using an exponential chordwise blend while
leaving the leading edge fixed. `unit_te_thickness_pole_offsets` computes the
matching unit-gap vertical pole displacement profile on a fitted `BSpline` for
zero-refit interactive preview while preserving exact leading-edge G2/G3 poles.

## Export and integration

- `export_bspline_to_bsp(model, name, path, logger_func=print)` writes a UTF-8
  JSON `.bsp` file and returns a Boolean.
- `load_bspline_from_bsp(path)` validates `.bsp` files and returns a `BSPModelData`
  instance.
- `data_loader.export_airfoil_to_selig_format(upper, lower, name, path)` writes
  sampled coordinates in Selig `.dat` order.
- `bspline_helper.calculate_curvature_comb_data(...)` computes curvature-comb
  hair segments for visualization without any GUI dependency.

## Development and tests

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . --wheel-dir dist
```

## License

MIT. See [LICENSE](LICENSE).
