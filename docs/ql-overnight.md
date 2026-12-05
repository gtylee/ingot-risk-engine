# QuantLib overnight coupon adapter

`ingot.cashflows.ql_overnight` uses the QuantLib 1.44 `OvernightLeg` and
`OvernightIndexedCoupon` bindings for one explicit USD SOFR, GBP SONIA, or EUR
ESTR coupon. The input carries exact accrual and valuation dates, a flat
forecast zero rate, historical fixings, averaging method, lookback business
days, observation shift, lockout, spread treatment, and payment lag business
days. The result exposes QuantLib's fixing dates, value dates, index fixings,
amount, accrued amount, and payment date. Each valuation runs in a child
process, isolating QuantLib's global evaluation date and fixing histories.

The adapter maps the bounded terms in pinned ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`: `legbuilders.cpp` dispatches
OIS legs to `makeOISLeg` in `legdata.cpp`, where averaging, lookback, cutoff,
payment lag, and spread inclusion are selected. QuantLib's `lookbackDays` and
`lockoutDays` are business-day counts on the index calendar. This adapter
rejects ORE rate cutoff, telescopic value dates, caps/floors, nonflat forecast
curves, custom payment schedules, and unrepresented index/leg terms.

For a nonzero daily compounded spread, the QuantLib 1.44 Python coupon binding
omits the spread from its returned amount. The adapter uses QuantLib's resolved
daily rates and day fractions to apply the declared product explicitly. Partial
accrual of that specific mode is rejected. Its accrued amount is the full
product from accrual end through the QuantLib-adjusted payment date inclusive,
and zero after payment; payment lag and Following adjustment are respected.
The existing pure overnight kernel
provides an independent arithmetic check for ordinary additive-spread coupons;
neither route claims full ORE leg equivalence.
