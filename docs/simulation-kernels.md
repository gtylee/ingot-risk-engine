# Simulation kernels

INGOT's independent simulation kernel lives in `ingot.simulation`. It uses
PythonORE commit `e2dff507c`, particularly
`src/pythonore/compute/lgm.py` and `src/pythonore/compute/lgm_fx_hybrid.py`, as
a formula and test reference. Runtime code imports neither PythonORE nor ORE
and reads no reference outputs.

## Basic simulator: supported dynamics

The simulator supports single-currency one-factor LGM under that currency's
LGM measure, and one FX pair when both rate curves are deterministic. FX is
quoted as quote currency per base currency and simulated under the quote
currency measure; the configured reporting/base currency must also be that
quote currency. Its zero-volatility spot drift is `f_quote - f_base`, and
piecewise FX volatility applies the `-0.5 * sigma**2` log drift correction.
Every volatility knot inside an output interval creates an internal transition
boundary.

This basic simulator fails closed on stochastic multi-currency LGM and stochastic IR/FX hybrid dynamics. Separate [calibrated multi-currency](stochastic-multicurrency.md) and [domestic-measure](domestic-simulation.md) kernels implement broader, explicitly selected configurations.
The generic integrated cross-variance helper computes
`rho * integral(alpha_i * alpha_j)` over the union of both factors' volatility
knots, which is not in general the product of marginal standard deviations.
This basic entrypoint is not the general multi-currency transition.

## Clocks, measures, and output

`SimulationGrid` holds calendar dates and model times as separate,
strictly-increasing axes. It records the named `model_clock`; model times start
at zero and are never inferred from, or snapped to, calendar dates.
`build_process_time_grid` refines mandatory model times without removing their
boundaries. `SimulationConfig` explicitly records base currency, measure
currency, measure, seed, and RNG. `ScenarioPaths` repeats the base/measure
metadata and provides stable path IDs. All path arrays use `[date, path]`
ordering. Numeraires are normalized pathwise so `N(0) = 1`. Each path bundle
also fingerprints the model specification, per-currency parameters, curve
metadata and values on the grid, and grid coordinates. Pathwise valuation
rejects curves or model parameters that do not match those fingerprints.

The curve interface requires `discount(model_time)` and
`instantaneous_forward(model_time)` plus reference date, clock, interpolation,
horizon and non-empty provenance metadata for fingerprinting. Pass a
`ContinuousCurveView` directly when its date clock matches the grid; a wrapper
with only the two numerical methods is not enough. Its day-counter aliases are
canonicalized before comparison with the grid, and any bound model reference
date/day counter must match the grid identity. `ContinuousCurveView` estimates
the instantaneous forward with an in-horizon finite difference of `-log(P)`;
the date clock is explicit and is not snapped to calendar dates. For raw market
curves, `build_continuous_curve_view` preserves the source curve's original
interpolation knots and horizon; adding scenario event dates does not change
the curve or its provenance. LGM supplies its
exact piecewise variance clock, H loading, conditional discount bond, and
numeraire identities.

Supported RNGs are NumPy `PCG64` and `MT19937`; optional antithetic paths are
available. The kernel does not claim parity with PythonORE's custom
Mersenne-Twister or Sobol sequences. Factor paths are not scenario discount
curves or a market cube. The basic EUR swap valuation and numeraire-to-exposure adapter are described separately. Calibrated market paths and supported source-bound scenario revaluation/XVA are assembled by higher-level adapters; see [current status](current-status.md).

## Validation

Reference source paths at `e2dff507c` are
`src/pythonore/compute/lgm.py` and `src/pythonore/compute/lgm_fx_hybrid.py`;
reference tests include `tests/test_lgm.py` and
`tests/test_lgm_fx_hybrid.py`. An independent comparison matched LGM `zeta`,
`H`, and seeded PCG64 paths exactly for 128 paths over five times. INGOT's
local tests are in `tests/unit/simulation/test_simulation_kernels.py` and cover analytic
transition moments, non-proportional and disjoint volatility covariance,
reference draw order, RNG reproducibility, FX carry and volatility knots,
measure restrictions, normalized numeraires, path axes, grid validation, and
invalid correlations. Separate native-coordinate coverage is in `test_sobol_bridge.py` and `test_cross_asset_lgm.py` in the same directory. The ordinary source path can use its explicitly configured Sobol bridge; the basic PCG64/MT19937 kernel is not that implementation.
