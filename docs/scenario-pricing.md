# First EUR swap path valuation

`ingot.scenario_pricing.price_swap_paths` is a narrow research slice: one EUR
fixed/6M floating swap, one EUR curve used for projection and discounting,
single currency LGM measure, zero initial state, and event grids containing
accrual, fixing and payment dates. It accepts only compiled `CashflowSpec`
values, explicit `ScenarioPaths`, and an explicit continuous curve view. It
does not load files or alter QuantLib global settings.

Floating coupons are projected from conditional LGM bonds until fixing. At the
fixing event the pathwise rate is stored and reused through payment. Payment
accrual must equal the supported Actual/360 index accrual; other pairings fail
closed. Marks are ex-dividend and payments appear in the signed paid-cashflow
ledger. `to_trade_mark_cube` preserves scenario identity into exposure.

The tests check the zero-vol deterministic value, coupon/fixing/payment events,
missing historical fixing, zero ex-dividend value at maturity, and a seeded
40,000-path cum-dividend numeraire gain against five estimated standard errors.
The same test passes marks through the identity-checked exposure adapter and
deterministic CVA/DVA kernels. This is an analytic and statistical kernel check,
not native ORE pathwise parity. No calibration, collateral, MPOR or FX scenario
valuation is claimed.
