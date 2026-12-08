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
- `QuantExt/qle/instruments/rebatedexercise.hpp` keeps contractual exercise
  dates separate from notification dates and supports the ORE settlement
  period. The standard QuantLib wrapper has only one notice-relative day lag.
- The event-specific fallback follows
  `QuantLib/ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.cpp`
  for its state-grid recursion and conditional coupon valuation, and
  `QuantLib/ql/models/shortrate/onefactormodels/gaussian1dmodel.cpp` for the
  conditional Gaussian grid and cubic interpolation integration. It uses the
  same 60-year GSR terminal-measure horizon as the existing product engine.

The adapter uses those notice dates and coupon cutoffs. A common notice-relative
fee lag continues through QuantLib's built-in `RebatedExercise` engine. When
contractual event dates require different lags, `gsr_event_fee_engine.py`
applies the same Gaussian1d state grid, conditional transition, cubic spline
interpolation, and backward exercise recursion. At each notice state it adds
the ORE fee rebate multiplied by the GSR zero-coupon bond to that event's
actual fee payment date. It does not replace that state-dependent discounting
with a deterministic date adjustment. The six-event pinned callable fee
fixture has notice-to-payment lags `(6, 7, 7, 7, 7, 6)` and now uses this
per-event path. The ordinary single-event case stays on the existing
QuantLib engine.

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
`0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0`). The
full six-event schedule checks all six notice dates, fee dates, fee amounts,
and selected notionals, and marks the post-exercise fee for each event. The
GSR result is checked against an independent deterministic cashflow recursion
using flat synthetic curves and a near-zero volatility; the per-event fee is
discounted directly from notice to its contractual payment date. A second
synthetic test aligns dates so the event-specific path can be compared against
the standard QuantLib engine; the prices agree within numerical precision.
No comparable saved native NPV/cashflow row for the raw Exposure `CallableSwap`
was found; its valuation and the Bermudan checks use synthetic curves and
volatility, and do not claim native-price parity.

This slice rejects American exercise, cash settlement, partial exercise,
mid-coupon exercise, custom option payment dates, non-day notice or fee
settlement periods, and fee dates that do not match the resolved exercise
terms. Post-exercise marks require explicit historical fixings and cover the
represented fixed/Ibor coupon obligations; they do not replay exercise
decisions or unrepresented principal, collateral, or contingent cashflows.

## Independently trained stochastic policy and controlled XVA bridge

`price_lgm_exercise_paths(..., training_market=...)` now fits the continuation
on independent same-model/same-market LGM training paths, using realized
stopping payoffs in deflated units. It applies this policy to a separately
identified evaluation run without refitting on those paths. Exact repeated
training/evaluation path columns are rejected. Omitting the training market
remains an explicitly labelled in-sample diagnostic; this cannot enter the
integrated exposure adapter.

Exercise requires strictly positive intrinsic and nonnegative continuation.
After exercise, signed unpaid coupons and fees replace the option mark, with
paid coupon and fee matrices recorded separately. Selected stopping payoff
values reconcile with the exercise-day mark and contemporaneous payments.

`exercise_exposure_xva()` consumes these held-out results with explicit netting
assignments and survival curves. It emits raw EPE/ENE/PFE, deflated EPE/ENE/PFE,
unilateral CVA/DVA, and the common paid-cashflow ledger. This ledger is also
exercised through the existing selected-CSA closeout and bound-credit kernels
with an explicit controlled numeraire-ratio gap rule; this is not native CSA
remuneration or MPOR evidence.

The stochastic regression uses a synthetic GBP single-factor, flat-curve,
two-notice physical Bermudan with a contractual exercise fee, zero reversion
and constant 1% volatility (an exact LGM/GSR parameter match in this case).
The independent training and test samples contain 16,384 paths apiece. Results:

| Metric | GBP |
|---|---:|
| QuantLib Gaussian1d reference | 140,271.745507 |
| Held-out stopping-policy mean payoff | 140,066.907807 |
| Held-out standard error | 1,302.143017 |
| Training-fitted time-zero mark | 141,423.312770 |

An additional held-out 512-path check verifies opposite positions' signed
coupon and fee ledgers, nonzero standalone long CVA/DVA, exact zero netted
opposite-position exposure and XVA, and independent cashflow accumulation and
survival-decrement checks through the common closeout route.

The independently trained one-state slice requires no future stochastic
fixing before notice for a retained coupon; such configurations need a
fixing-state-aware conditional regression or another exercise engine. Partial
exercise, cash settlement, American exercise, nonrepresented lifecycle terms,
whole CallableSwap live-leg integration, original source-calibrated swaption
portfolio and native report parity remain outside this validated slice. No
native ORE executable is invoked.
