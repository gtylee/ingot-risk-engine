# Example51 leg-specific fixings and dated cashflows

`parse_example51_portfolio` accepts the bounded fixed, EURIBOR6M, and EONIA
legs in the raw Example51 portfolio. `HistoricalFixings` under
`FloatingLegData` belongs to that leg. The parser keeps each override separate
from global history and rejects duplicate dates. During valuation, the
leg-local override shadows the global fixing for that leg alone. This matches
the pinned ORE `legbuilders.cpp` use of `IborIndexWithFixingOverride` and
`OvernightIndexWithFixingOverride` before building each leg.

`evaluate_example51_leg` compiles ORE schedule and payment conventions, then
values selected dated coupons. EURIBOR6M uses the isolated QuantLib IBOR
evaluator. EONIA uses an isolated QuantLib `OvernightIndexedCoupon`, with
actual daily fixing dates, compounded weekend weights, and partial accrued
amount at valuation. Paid coupons retain their signed amount and dates while
their NPV is zero. Fixed amounts and accrued amounts use QuantLib's
`FixedRateCoupon`, using the existing `day_counter()` resolver for every
accepted fixed-leg alias. Unsupported day counts fail; none default to A365.

Each coupon result retains its QuantLib coupon rate, accrual fraction,
notional, and the discount factor used for an unsettled payment. IBOR rows
retain the applied fixing date and value. An overnight coupon retains its
daily fixing dates and values. Its report fixing date is the coupon's final
fixing date, and its report fixing value is the effective compounded rate
`(coupon.rate() - spread) / gearing`, as in pinned ORE `cashflowutils.cpp`.
Fixed rows have null fixing fields. `InterestProjected` applies only when
the report fixing date is strictly later than asof. Settled rows have a null discount
factor and a computed zero NPV. Currency and projected-interest status are
carried for the cashflow report; report-only option fields and base-currency
conversion remain outside this evaluator.

For EONIA, ORE's QuantExt overnight coupon inherits `FloatingRateCoupon`'s
accrued calculation: full coupon rate times elapsed day-count fraction times
notional. QuantLib's native overnight coupon instead compounds the already
observed subperiod. The result exposes the ORE-style signed
`signed_accrued_amount` for the report and retains the native QuantLib value
as `native_overnight_accrued_amount` for reconciliation. The two values can
differ during a partially accrued coupon; coupon amounts and NPVs use the
native QuantLib pricing calculation.

The evaluator takes dated log-linear EUR1D discount/EONIA and EUR6M forward
views with source identities, curve day count, extrapolation policy, and
actual discount-factor knots. The isolated QuantLib worker reconstructs both
curves from those knots. `dated_inputs_from_closure` accepts the parallel
Example51 EUR curve snapshot shape and binds its graph and raw source hashes
into both view identities. No curve calibration is performed in this module.
The tests read unchanged Example51 input portfolio and
global fixing text, not native output. They check dates, the EURIBOR override
amount, a second identical leg with a conflicting override, global fallback,
settled payment exclusion, an independent EONIA partial compound amount, and
all 320 coupons (12 settled and 308 payable). The curve-view tests use
synthetic dated knots; calibrated market closure is a separate workstream.
