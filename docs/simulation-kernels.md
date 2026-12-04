# Simulation kernels

INGOT provides a self-contained Gaussian LGM and multi-currency IR/FX scenario
kernel in `ingot.simulation`. PythonORE commit `e2dff507c`, files
`src/pythonore/compute/lgm.py` and `src/pythonore/compute/lgm_fx_hybrid.py`, was
used as an independent formula and test reference. The runtime imports neither
PythonORE nor ORE and does not read reference outputs.

`SimulationGrid` holds strictly increasing calendar dates and strictly
increasing model times in separate coordinates. The first model time is zero;
users supply the clock conversion and the kernel never snaps times to dates.
`build_process_time_grid` optionally refines mandatory model times while
preserving every mandatory boundary.
`LGMParams` carries piecewise-constant alpha and kappa, `LGM1F` implements the
exact integrated variance clock, H loading, conditional discount bond and
LGM-measure numeraire. `MultiCcyLgmParams` labels factors as `IR:<CCY>` then
`FX:<BASE>/<QUOTE>` in sorted order and validates correlation as finite,
symmetric, unit diagonal and PSD (minimum eigenvalue tolerance `1e-12`). It
rejects material negative eigenvalues instead of clipping them.

The curve interface is explicit: `discount(model_time)` and
`instantaneous_forward(model_time)`. No date-mapped finite difference is used.
For spot quoted as quote currency per base currency, zero-volatility log spot
drift is `f_quote - f_base`; positive volatility adds the standard
`-0.5 * sigma**2` correction. FX volatility is piecewise constant and
correlation applies to standardized factor shocks. The simulator returns
immutable arrays of LGM rate states, FX spots, and per-currency numeraires.
These are factor paths only, not scenario discount curves or a scenario market
cube, and are not wired into calibration, valuation, exposure or XVA.

Supported generators are NumPy `PCG64` (default) and `MT19937`, both seeded
through `SimulationConfig`; optional antithetic paths are supported. The
implementation does not claim ORE's custom Mersenne-Twister/Sobol sequence
parity. Unit tests cover analytic Gaussian moments and covariance, seeded
reproducibility, antithetic pairing, bond/numeraire identities, zero-vol FX
carry, invalid correlation and independent clocks.

At pin `e2dff507c`, the relevant independent reference coverage is
`tests/test_lgm.py` (LGM transitions, bridge and measure identities) and
`tests/test_lgm_fx_hybrid.py` (cross-factor and FX transitions). A standalone
comparison against `pythonore.compute.lgm` at that pin matched `zeta`, `H`,
and the seeded PCG64 state path exactly for 128 paths over five observation
times. INGOT's local coverage is `tests/unit/simulation/test_kernels.py`; its
PCG64 transition order is also checked against direct NumPy draws there.
