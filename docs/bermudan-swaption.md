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

## Numerical evidence

The first raw exercise date, with GSR volatility `1e-7`, reprices against an
independent QL cashflow sum filtered at the notice date and the exact fee
payment date. The absolute price difference is about `1.35e-6` currency units
and the regression gate is `2e-6`. The complete ORE fee schedule is checked
for its exact fee/notional mapping and rejected by the nonuniform-lag gate.
The tests use QuantLib 1.44; no native ORE executable was run for this change.
