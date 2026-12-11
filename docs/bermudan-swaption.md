# Bermudan swaption pricing scope

The bounded ORE adapter resolves a simple `CallableSwapData` into explicit
QuantLib schedules, coupon day counters, rates, notionals, an Ibor index, notice
terms, and exercise fees. Calendar, day-counter, and index construction are
provided by caller-supplied resolvers. The pricing kernel uses
`Gaussian1dNonstandardSwaptionEngine` and prices whole coupons from the
notification date.

The regression fixture is based on the raw ORE
`Examples/Products/Example_Trades/IR_Callable_Swap_Bermudan.xml` input at ORE
source revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`. It exercises a 1Y
fixed / 3M EUR Ibor callable swap, step-down notionals from 10m to 1m, six
exercise dates, a two-day notice, percentage and absolute fees, and a five-day
fee settlement period.

## ORE conventions represented

- `ExerciseBuilder` creates notice dates from contractual exercise dates and
  resolves exercise-fee settlement from the contractual exercise date.
- `NumericLgmMultiLegOptionEngine` selects whole Bermudan coupons at the
  notification time using coupon accrual start dates. The QL exercise grid uses
  those notice dates; percentage-fee notionals are selected from the next
  coupon whose accrual start is on or after the contractual exercise date.
- ORE schedules fee values positionally when no `startDate` attributes are
  given, extending the last value. A dated fee schedule needs an undated base
  node followed by dated changes. `Percentage` is converted using the selected
  nominal. In the pinned native ORE source, fee types are `Absolute` and
  `Percentage`; the native builder rejects other nonempty types. The bounded
  pricing adapter's `Relative` branch therefore is not native ORE coverage.
- Notional, fixed-rate, gearing, and spread values can be positional or
  effective-dated. The adapter adjusts their `startDate` with the coupon
  schedule calendar and business-day convention, as ORE does.
- ORE's absent physical settlement method defaults to `PhysicalOTC`.

These mappings are sourced from ORE `OREData/ored/portfolio/optiondata.cpp`,
`OREData/ored/portfolio/schedule.cpp`, and
`QuantExt/qle/pricingengines/numericlgmmultilegoptionengine.cpp` at the revision
above. Exercise-fee fields are defined in `xsd/instruments.xsd`.

## Deliberate limits

ORE's `optionData` schema has no fractional exercise field. The kernel rejects
`exercise_fraction != 1`; partial exercise would need a separately defined
contract. Amortizing or partially redeemed underlying swaps are supported
through their actual coupon notional schedules.

This adapter accepts only one fixed leg and one Ibor floating leg, explicit
`ExerciseDates`, rules-based forward or backward schedules, and whole-coupon
physical OTC exercise. It rejects cash settlement, mid-coupon exercise,
unsupported leg features, non-day notice/fee periods, and unresolved
conventions. It does not infer currency or index from the example name.

QuantLib's Python `RebatedExercise` accepts one business-day settlement lag
from each exercise event. ORE's `QuantExt::RebatedExercise` applies a period to
the separate contractual exercise dates. The adapter maps ORE fee payment
dates onto notice events only when one common QuantLib lag reproduces all
dates. The full six-date fixture needs lags `(6, 7, 7, 7, 7, 6)` from notice to
fee payment, so pricing that complete fee schedule fails closed. Its first
exercise date has a single exact lag and is independently repriced in the
tests. Supporting the full basket requires a QL interface that carries
per-exercise rebate payment dates or periods; this limitation is not hidden by
approximating the fee dates.

## Contract pricing versus observation rollback

`price_bermudan_swaption` prices the contractual physical option with
QuantLib's `Gaussian1dNonstandardSwaptionEngine`. It supports scheduled fixed
rates, Ibor gearings and spreads, amortization, and resolved stub schedules.
QuantLib's Python `NonstandardSwaption` interface has no ORE payment-lag
argument, so this contractual pricing route rejects nonzero leg payment lags
and explicitly selected payment calendars.

The source-calibrated exposure route uses `native_lgm_option_continuation` for
the unexercised option and applies exercise on the first configured observation
on or after each contractual notice. Its term-index residual delivered-swap
marks retain the full coupon contract. It resolves ORE day/week `PaymentLag`
values and an optional `PaymentCalendar` for those observation cashflows. This
observation policy is separate from the contractual exercise and post-exercise
settlement lifecycle; it does not rewrite contractual dates.

The local Bermudan rollback accepts a separate `BermudanOvernightCouponBinding`
for simple compounded overnight coupons. It reuses `OvernightPathCoupon` daily
fixing/value-date/weight geometry, requires the binding's `ScenarioIdentity` to
match the selected LGM path set, resolves fixings in each source scenario-update
interval into the known prefix, then values the entire unresolved suffix with
one local LGM displacement and the date-based original-curve correction.
The LGM model may use a different clock from the selected projection curve.
ScenarioSimMarket fixes interpolation knots at the original as-of date,
while reference dates and node quotes move; the rollback and residual marks
share that fixed geometry. This typed geometry is the
shared contract for future ON coupon consumers; cap/floor and Bermudan rollback
must agree on index name, dates, weights, rate denominator, gearing, and spread
placement.

This Bermudan slice accepts only uncapped compounded ON with zero lookback,
zero rate cutoff, no averaged mode, and no spread compounding. It fails closed
on averaged, capped/floored, lookback, cutoff, or irregular last-recent-period
terms. The native FixingManager assigns one current valid index fixing to all
required dates in the half-open interval `[previous, current)`, retaining the
realized history across observations. Today’s unpublished fixing and the
remaining suffix stay forecast. Physical residual ON marks use this same
policy. This does not broaden the daily-grid ON swap-mark route.

## Numerical evidence

The first raw exercise date, with GSR volatility `1e-7`, reprices against an
independent QL cashflow sum filtered at the notice date and exact fee payment
date. Its absolute difference is about `1.35e-6` currency units (gate `2e-6`).
The complete ORE fee schedule is checked for exact fee/notional mapping and
rejected by the nonuniform-lag gate.

For the observation rollback audit, a copied raw `Examples/Exposure` case was
reduced to one Bermudan trade and run through native ORE at revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with 128 paths. The trade used a
fixed-rate step, floating gearing and spread steps, and two-business-day leg
payment lags. Native ORE's first raw cube mark was EUR `1,324,027.2500`; the
INGOT source observation entrypoint returned EUR `1,324,027.245846`, a EUR
`0.004154` difference within the route's existing EUR `0.15` tolerance. The
maximum LGM calibration price residual was `2.8e-17`. Inputs and outputs stayed
in `/tmp`; no oracle records were changed. Tests use QuantLib 1.44.

A copied native ORE Bermudan with an EUR-EONIA underlying, quarterly compounded
daily observations, and a source gearing step was run at the same native
revision. ORE's first raw cube value was EUR `1,366,430.6250`; the INGOT source
entrypoint, run with four paths, returned EUR `1,366,430.625143` on every path
(difference `0.000143`). The four-path run completed rollback through all 82
observations with no source trade exclusions. This validates the first mark and
ON continuation path. The independent four-path native comparison now also
checks the entire 325-cell raw cube, including delivered ON residuals after
exercise, against the existing EUR `0.15` absolute gate; it checks raw-cube
1-based sample keys, scenario receipt 0-based numeraire keys and single
deflation separately. The maximum pre-storage deflated-mark error is EUR
`0.062437` and the maximum numeraire error is `3.061e-11`. Comparing the
undeflated marks to the native deflated cube would instead produce a spurious
EUR `253,563.67` maximum error. The pinned native path selected exercise ordinal 3 on
local path 2. This is bounded source evidence, not a broader ON support claim.
No fitting adjustment or tolerance change was added.
