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
their NPV is zero. Fixed amounts use the existing schedule day count.

The evaluator accepts **explicit flat forward and discount rates** for its
bounded cashflow tests. It does not build Example51's raw configured market
curves or claim a full calibrated trade NPV. The market curve builder is a
separate workstream. The tests read unchanged Example51 input portfolio and
global fixing text, not native output. They check dates, the EURIBOR override
amount, a second identical leg with a conflicting override, global fallback,
settled payment exclusion, and an independent EONIA partial compound amount.
