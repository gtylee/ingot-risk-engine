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

The regression now adds one observed pre-notice coupon fixing to the state
when it is already known and retained by one exercise choice. It never uses
a future fixing in a past regression. Multiple simultaneously retained
stochastic fixing state features remain outside the supported scope.

## Original Exposure swaption physical subset diagnostic

`build_source_exercise_exposure()` consumes the unchanged original
`ore_swaption.xml` portfolio and source market/calibration inputs. It first
fits the original full rates/FX marginal (79 source calibration parameters),
then uses the domestic single-factor LGM marginal on two independently seeded
PCG64 streams. It **preserves the 82 exact original quarterly observation
dates** and augments them to 349 contractual event dates for exercise, coupon
fixing, premium and payment chronology. The enriched dates can extend beyond
the final observation when contractual obligations mature later. The source
conditional moving-tenor curve recipe, currency, clocks and index bindings
are retained. This deliberately does not reproduce native Sobol path IDs.

The source result values eight trades: the five physical European/Bermudan
or callable option contracts and the three linear swaps. The ordinary physical
option does not reverse the source legs on long exercise; a `CallableSwap`
uses the source live swap plus its signed exercise option. The premium is
unconditional, paid on its own contractual date independently of exercise.
The five cash-settled or American options are returned as named exclusions.
CPTY_B is complete (the source swap and short swaption); CPTY_A is explicitly
a partial netting-set subset. The inactive-CSA credit calculation uses the
actual selected raw hazard quotes and recovery, not synthetic credit. DVA is
zero because only CVA is activated in this source entrypoint.

The API publishes raw and deflated EPE/ENE/PFE and unilateral CVA on the
original observation dates, with the signed cashflow ledger kept on the
explicit enriched event dates. Payment IDs and a separate enriched-date
numeraire are carried for downstream reconciliation. This is an API diagnostic,
not a completed ORE XML CLI/report gate.

The native `OptionWrapper::initialise` maps each contractual exercise date to
the next available valuation date via `lower_bound`, then compares live
underlying value with the native continuation at that effective observation.
The independent diagnostic instead exercises on the exact contractual date.
It also uses a source-calibrated frozen policy, not the native per-scenario
instrument engine. Consequently, native simulation/exercise cube equality
must not be claimed even when the independent calculation is economical.

Partial exercise, cash settlement, American exercise, exact native effective
exercise timing/fixing replay, and complete original portfolio/report parity
remain open. No reference output is consumed at runtime.

### Recorded independent comparison, 8 December 2026

Two fresh native executable runs in separate raw-only scratch trees were
performed: unchanged market and portfolio inputs with NPV/cashflow enabled
only (0.30 seconds), and simulation/XVA enabled only with `Samples` reduced
from 1,000 to 128 (21.56 seconds). These are comparison outputs only, never
construction inputs. The independent enriched-event run used 2,048 training
and 2,048 evaluation paths and took 96.89 seconds, including source
calibration. Comparison in EUR:

| Trade | Fresh native deterministic NPV | Fresh native simulation t0 signed mark | Independent fitted t0 |
|---|---:|---:|---:|
| ForwardSwap | 383,319 | 382,901 | 382,895 |
| EuropeanSwaptionPhysical | 1,058,929 | 1,058,683 | 1,085,109 |
| EuropeanSwaptionPhysicalPremium | 12,544 | 12,299 | 38,725 |
| BermudanSwaptionPhysical | 1,156,635 | 1,156,405 | 1,172,347 |
| Swap | 8,418,073 | 8,393,642 | 8,393,388 |
| Swaption | -7,381,161 | -7,356,565 | -7,462,131 |
| ShortSwap | 1,036,946 | 1,037,111 | 1,037,111 |
| CallableSwap | 1,036,913 | 1,037,077 | 931,257 |

Held-out stopping-payoff means (standard error) were EUR 982,040 (48,750)
for the physical European, EUR 1,065,284 (48,919) for the physical Bermudan,
and -EUR 7,399,559 (63,712) for the short European. All five original
Bermudan exercise choices were selected on some held-out paths. The
complete CPTY_B netting-set CVA was EUR 5,622.45 versus native EUR 6,149.53;
a separate 128/128 independent run produced EUR 7,731.75. The CPTY_A
subset CVA was EUR 309,905.39 and cannot be compared to the full native
CPTY_A netting result. The sample variability and native effective-date
exercise and pricing-engine differences remain material; these observations
are not an economic or strict acceptance. No output-driven fitting was done.

Reproduction of the original-input path route is opt-in:
`INGOT_EXERCISE_SOURCE=1 pytest tests/integration/test_source_exercise_exposure.py`.
Set `INGOT_ORE_EXAMPLES` to the original ORE Examples directory if it is not
at the developer default. The independent diagnostic does not read native
Outputs or ExpectedOutput; the native comparison is a separate external run.
