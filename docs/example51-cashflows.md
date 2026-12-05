# Configured ORE swap cashflows

The production code is organized around ORE input roles and swap contracts,
not a particular example name. `parse_ore_swap_portfolio` accepts the bounded
fixed, EURIBOR 6M, and EONIA legs in a raw portfolio. A `HistoricalFixings`
block under `FloatingLegData` belongs to that leg; the parser keeps this
override separate from global history, rejects duplicate dates, and applies a
leg-local override only to that leg. This follows the pinned ORE
`legbuilders.cpp` use of `IborIndexWithFixingOverride` and
`OvernightIndexWithFixingOverride`.

`evaluate_ore_swap_leg` compiles source schedule and payment conventions, then
values dated coupons. EURIBOR 6M uses the isolated QuantLib IBOR evaluator.
EONIA uses an isolated QuantLib `OvernightIndexedCoupon`, with actual daily
fixing dates, compounded weekend weights, and partial accrued amount at
valuation. Paid coupons retain their signed amount and dates while their NPV
is zero. Fixed amounts and accrued amounts use QuantLib's `FixedRateCoupon`
and the shared day-counter resolver. Unsupported day counts fail; none default
to A365.

Each coupon result retains its QuantLib coupon rate, accrual fraction, notional,
and the discount factor used for an unsettled payment. IBOR rows retain the
applied fixing date and value. An overnight coupon retains its daily fixing
dates and values. Its report fixing date is the coupon's final fixing date,
and its report fixing value is the effective compounded rate
`(coupon.rate() - spread) / gearing`, as in pinned ORE `cashflowutils.cpp`.
Fixed rows have null fixing fields. `InterestProjected` applies only when the
report fixing date is strictly later than asof. Settled rows have a null
discount factor and computed zero NPV. Report-only option fields and
base-currency conversion remain outside this evaluator.

For EONIA, ORE's QuantExt overnight coupon inherits
`FloatingRateCoupon`'s accrued calculation: full coupon rate times elapsed
day-count fraction times notional. QuantLib's native overnight coupon instead
compounds the already observed subperiod. The result exposes the ORE-style
signed `signed_accrued_amount` for the report and retains the native QuantLib
value as `native_overnight_accrued_amount` for reconciliation. These can
differ during a partially accrued coupon; coupon amounts and NPVs use the
native QuantLib pricing calculation.

The evaluator takes dated log-linear EUR discount/EONIA and EURIBOR 6M
projection views with source identities, curve day count, extrapolation
policy, and actual discount-factor knots. `dated_inputs_from_market_closure`
binds the resolved market graph and raw source hashes into the view
identities. The isolated QuantLib worker reconstructs both curves from those
knots; the evaluator does not reload files or calibrate curves.

The regression tests use unchanged original Example 51 inputs and pinned
recorded reports to check the historical baseline. They also build an
alternate raw pricing configuration with different curve and section IDs and
confirm byte-identical NPVs and cashflow reports, plus fail-closed behavior
for unsupported curve topology. These named fixtures remain test evidence;
the source API is reusable for other inputs within its explicitly supported
EUR swap conventions.
