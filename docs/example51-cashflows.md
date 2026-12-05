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
`FixedRateCoupon`, including the exact 30/360 convention.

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
