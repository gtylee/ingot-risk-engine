# First EUR swap path valuation

`ingot.scenario_pricing.price_swap_paths` is a narrow research slice: one EUR
fixed/6M floating swap, one EUR curve used for projection and discounting,
single currency LGM measure, zero initial state, and event grids containing
active future accrual, fixing and payment dates. It accepts one trade's compiled
`CashflowSpec` values, explicit `ScenarioPaths`, matching LGM parameters, and a
curve mapping containing the continuous EUR curve view whose model/curve
fingerprints match the scenario run. Floating coupons require the explicit
`CONTRACTUAL_PERIOD_FORWARD` convention. It does not load files or alter
QuantLib global settings. This retained component example is not the full scenario-pricing layer; see [current status](current-status.md) for calibrated multi-currency, mixed-product and exercise-aware source routes.

Floating coupons are projected from conditional LGM bonds until fixing, using
the raw index rate before spread. Fixings are keyed by
`(trade_id, leg_no, cashflow_no)`; active coupons already fixed at as-of require
explicit historical fixings. At the fixing event the pathwise rate is stored
and reused through payment. The supported index is EURIBOR 6M; payment must be
on accrual end and payment accrual must equal the Actual/360 index accrual.
Delayed payments and other pairings fail closed. Marks are ex-dividend and
payments appear in the signed paid-cashflow ledger.
`to_trade_mark_cube` preserves trade and scenario identity into exposure.

`price_raw_eur_swap_scenarios` is the raw-file orchestration entry point for
one explicitly configured single-curve EUR swap. It copies neither reference
reports nor output data: it parses the raw inputs, requires observed fixings,
compiles the contract schedule, unions caller dates with fixing/accrual/payment
events, preserves the market curve's original interpolation knots, and runs
with caller-supplied LGM parameters, seed, path count and run ID. It does not
calibrate those parameters. The source event grid is not used to rebuild the
curve. Irregular index-maturity dates are returned as explicit mismatch
metadata while the projection remains on the declared contractual accrual
period.

The tests check the zero-vol deterministic value, source-knot/grid invariance,
raw fixing provenance, coupon/fixing/payment events, missing historical
fixing, zero ex-dividend value at maturity, and a seeded 40,000-path
cum-dividend numeraire gain against five estimated standard errors.
The same test passes marks through the identity-checked exposure adapter and
deterministic CVA/DVA kernels. This is an analytic and statistical kernel check,
not native ORE pathwise parity. No calibration, collateral, MPOR or FX scenario
valuation is claimed.
