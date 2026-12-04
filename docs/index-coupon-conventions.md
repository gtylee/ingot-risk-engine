# Index and coupon conventions

`ingot.conventions.indices` resolves the bounded EUR-EURIBOR and GBP-LIBOR
3M/6M index names against QuantLib 1.44. It records the index fixing calendar
and lag, then computes the index value date, maturity date, and index accrual
from a valid fixing date. Unsupported names and non-business-day fixings fail
explicitly.

`ingot.cashflows.ibor` adapts an existing `CashflowSpec` without changing its
contract. It verifies the index fixing date and optional index maturity date,
while retaining the coupon accrual start/end, day count, payment date,
notional, payer direction, and spread. A short or long coupon stub keeps its
own payment accrual; the raw forward uses the index value/maturity dates and
index day count. The forward discount callback is queried at exactly those
two index dates.

For a fixing before as-of, `raw_fixing` requires history keyed by
`(index_name, fixing_date)`. On as-of it requires history by default; the
explicit `today_policy="project"` permits a forward projection. Later fixing
dates are projected. `signed_coupon_amount` adds spread to the raw rate only
when calculating the signed payment amount.

The adapter is typed for later orchestration and does not mutate QuantLib
settings or index history. It supports only the four named IBOR indices and
ACT/360 or ACT/365F coupon day counts.
