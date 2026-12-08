# Exercise-aware callable swaption pricing slice

`price_exercise_aware_swaption()` accepts the typed `ExerciseLifecycleTerms`
contract and prices eligible physical European or Bermudan fixed/Ibor callable
swaps through the existing QuantLib 1.44 Gaussian GSR engine. A European
exercise date is represented by a one-event Bermudan engine. The result
contains the signed option value, contractual notice and fee-payment dates,
and the fixed and floating coupon accrual starts retained at every notice.

`mark_exercised_swaption()` covers the separate deterministic post-exercise
mark. It prices unpaid fixed and floating coupons from the resolved schedules,
uses the supplied forwarding and discount curves for future coupons, and
requires explicit rates for any unpaid coupon whose Ibor fixing date is on or
before valuation. It also drops coupons whose accrual start precedes the
exercise notice, matching the whole-coupon cutoff used for option valuation.
An unpaid exercise fee is included on its contractual fee payment date with
the option position sign. QuantLib's evaluation date is restored after
forecasting fixings.

## Native conventions represented

The adapter and pricing tests are grounded in ORE Engine revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab`:

- `OREData/ored/portfolio/optiondata.cpp` sorts and filters exercise dates,
  builds notice dates, expands scheduled fee nodes, converts percentage fees
  using the first coupon nominal whose accrual starts on or after exercise,
  and settles non-American fees from the contractual exercise date.
- `OREData/ored/portfolio/swaption.cpp`, in `buildUnderlyingSwaps()`, builds
  one residual swap per notice event.
- `QuantExt/qle/pricingengines/numericlgmmultilegoptionengine.cpp`, in
  `buildCashflowInfo()`, applies whole-coupon exercise to Bermudan/European
  events when `midCouponExercise` is false, using accrual start dates.

The adapter uses those notice dates and coupon cutoffs. Fees and settlement
periods pass through the existing QL rebate interface only when its single
notice-relative lag reproduces every contractual fee date; variable lags
fail closed. The six-event pinned callable fee fixture has notice-to-payment
lags `(6, 7, 7, 7, 7, 6)` and remains rejected as a full basket. Its first
event has a single-event representation and is covered by the focused
pricing tests.

## Evidence and boundary

The raw original Exposure input is fixture
`tests/fixtures/ore_exposure_portfolio_swaptions.xml`, SHA-256
`fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66`. It has
one `CallableSwap` trade: short, physical European exercise on 2017-10-01,
zero notice, and no exercise fee nodes. The regression resolves and prices
that raw trade on explicit synthetic flat curves, checks the one-event dates
and signs, and verifies 21 fixed plus 84 floating residual accrual periods
beginning on 2017-10-02. This is one callable input trade resolved and priced;
it is not a whole-portfolio market or report gate.

Notice and fee mapping is tested separately using the pinned six-date input
`tests/fixtures/ore_pinned_callable_swap_bermudan.xml` (SHA-256
`0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0`), trimmed
to one event for the exact QL rebate representation. The test checks the
percentage fee's selected EUR 10m notional, its contractual settlement date,
its impact on option value, and its unpaid post-exercise cashflow. It does not
assert native-price parity. No comparable saved native NPV/cashflow row for
the raw Exposure `CallableSwap` was found; the values in these pricing tests
use synthetic curves and volatility.

This slice rejects American exercise, cash settlement, partial exercise,
mid-coupon exercise, custom option payment dates, non-day notice or fee
settlement periods, and fee schedules whose payment dates cannot be carried
by the QL rebate interface. Post-exercise marks require explicit historical
fixings and cover the represented fixed/Ibor coupon obligations; they do not
replay exercise decisions or unrepresented principal, collateral, or
contingent cashflows.

It does not add simulation, exposure profiles, CVA/DVA/FVA, CSA/MPOR, or a
whole-portfolio ORE report. No native ORE executable is run by this slice.
Focused validation uses QuantLib 1.44 and the dedicated product and input
adapter tests.
