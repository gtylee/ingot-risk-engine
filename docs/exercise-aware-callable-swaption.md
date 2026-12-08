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

### Native observation-grid European/Callable comparison

A distinct raw-input API, `build_observation_exercise_exposure()`, uses the
source calibrated cross-asset scenario stream (including the original
Sobol dimension and full observation grid), not the independent
contractual-event stopping policy above. It handles the ordinary domestic
fixed/Ibor swaps, physical normal European options, an unconditional
premium and the signed callable-swap decomposition. The source
`OptionWrapper::initialise` lower-bound maps each notice to its next
valuation date. `Swaption::buildUnderlyingSwaps` retains the preceding
coupon on each delivered residual leg. The pre-exercise Black/Bachelier
engine is reproduced using the original unsimulated normal ATM volatility
surface and DynamicSwaptionVolatilityMatrix's configured forward-variance
roll (including the source variance floor). The common scenario swap
valuer supplies actual source index fixing backfills and selected
moving-tenor curves. Contractual notice dates and evaluation dates are
separate fields; the alternative exact-date route is unchanged.

Comparison to the independently fresh 128-path native simulation above,
using **10,368 future-date/path deflated marks per trade**:

| Trade | INGOT t0 | Native t0 | Path RMSE | Maximum absolute path difference |
|---|---:|---:|---:|---:|
| ForwardSwap | 382,900.9488 | 382,900.9375 | 0.0427 | 0.733 |
| EuropeanSwaptionPhysical | 1,058,682.5351 | 1,058,682.5000 | 0.0412 | 0.733 |
| EuropeanSwaptionPhysicalPremium | 12,298.7789 | 12,298.7793 | 0.0348 | 0.733 |
| Swap | 8,393,641.9549 | 8,393,642.0000 | 0.1560 | 1.950 |
| Swaption | -7,356,564.9583 | -7,356,565.0000 | 0.1534 | 1.950 |
| ShortSwap | 1,037,111.4246 | 1,037,111.4375 | 0.0053 | 0.062 |
| CallableSwap | 1,037,076.9966 | 1,037,077.0000 | 0.0052 | 0.062 |

All path correlations exceed 0.99999999999999. The complete CPTY_B
CVA is **EUR 6,149.52514856**, matching the native report's EUR 6,149.53
to reporting precision. CPTY_A is still a partial subset. Both physical
10-year European notices (1 March 2026) map to the 5 May 2026
observation; 54 of 128 paths exercise there. The short physical option
and callable swap exercise on all 128 paths at the applicable effective
observation. The comparison is rounding-level economic evidence for
these seven trades, not a strict gate for the complete original portfolio.

At the preceding European-only checkpoint, the native Bermudan continuation
required a separate trade-specific
`LGMGridSwaptionEngineBuilder` model (coterminal ATM bootstrap,
trade-specific horizon shift, NumericLgmMultiLegOptionEngine convolution
grid), not the cross-asset path generator's IR alpha schedule. Exact
native Bermudan continuation was excluded until that model
and its scenario rolling semantics could be demonstrated. Source
`MidCouponExercise` is a broken-coupon proration convention, not
arbitrary exercise fractions of the outstanding notional; allowing the
former requires consistent accrual/reference dates, fixing and delivery
semantics. Source exercise rebates enter the numerical continuation
engine while the native physical wrapper's residual swap excludes them.
At this checkpoint the native observation API rejected exercise penalties
and mid-coupon exercise rather than silently losing their economic effects;
the independent exact-date policy above handled its validated whole-coupon
fee-bearing scope. Later sections describe the separately validated native
compatibility path and cash/American extensions.
Multiple notices mapping to one observation also reject explicitly.

To run the native observation-grid raw-input regression:
`INGOT_EXERCISE_SOURCE=1 pytest tests/integration/test_observation_exercise_exposure.py`.
No reference output is used by the source route.

### Native physical Bermudan local-model continuation

The observation-grid lane now also compiles the original physical Bermudan
option and its five separate delivered residual swaps. The local pricing
engine is distinct from the cross-asset scenario generator:

1. Resolve the selected `BermudanSwaption` Bootstrap/CoterminalATM
   Hagan-volatility/HullWhite-reversion model and Grid parameters from the
   pricing-engine configuration. Select the scenario market's long/short
   swap indices and exact expiry/maturity dates as the native
   `IrModelBuilder` does. Fit five co-terminal targets on the initial
   sampled scenario market, including exact-date short final stubs.
2. The shared proRata reduction now follows QuantExt
   `AnalyticLgmSwaptionEngine`'s rounded ratio and incomplete final
   floating-coupon group rather than requiring a rectangular schedule.
   An unsupported excess coupon group rejects rather than dropping
   corrections. An independent QL exact-date stub test verifies the
   mapped floating PV.
3. Freeze this initial trade-specific alpha grid and apply the source
   maturity-times-shift-horizon transform. Each observation provides the
   separate moved pricing discount and named forwarding curves, on which
   the local pricing model values remaining future contractual notices.
   The configured triangular Gaussian convolution grid replicates
   `LgmConvolutionSolver2` weights, interpolation and flat tails;
   cashflows roll back with the option and the optimal exercise comparison
   takes place at each notice. The observation wrapper then makes its
   distinct next-grid physical delivery decision.

A selective fresh native 4-path run of the same input (debug logging enabled)
reports source local alphas 0.0117041, 0.0137791, 0.0143446, 0.0151430,
0.0120017 and shift -8.6667. Independent INGOT calibration produces
0.011704079807, 0.013779117744, 0.014344583199, 0.015142997722,
0.012001726255; maximum unit-notional premium residual 1.39e-16.
The five exact native expiry knots use ACT/365F, distinct from the
cross-asset process clock. No native outputs enter this fit.

The unchanged original 128-path observation benchmark now covers eight
trades. The physical Bermudan t0 is **EUR 1,156,405.3180**, versus native
EUR 1,156,405.3750. Across 10,368 future deflated marks, RMSE is
EUR 110.03 and maximum difference EUR 3,557.45, with correlation
0.99999999714. Some observations reconcile at float32 rounding, while
other dates retain a small systematic continuation difference. All five
exercise events are used (30, 5, 5, 3, 4 paths respectively, 81 lapse).
This is close economic evidence but not rounding-only full-path parity.
The preceding seven trade marks and complete CPTY_B CVA are unchanged.
CPTY_A remains partial because cash-settled and American options are
excluded. The full source run took about 51 seconds.

The numerical continuation kernel also handles the native
`CashflowInfo::couponRatio` broken-coupon proration with explicit day
notice lag and signed dated exercise rebates. A deterministic zero-rate,
zero-volatility test independently verifies the fraction, the fee's
reduction of option value and a sufficiently punitive fee causing lapse.
This checkpoint proved the option continuation mechanics only. The native
source wrapper initially refused observation delivery with broken coupons or
exercise fees: the native delivered residual swap retains whole previous
coupons and does not carry the fee ledger, so it is not an economic
replacement for the contractual-date path ledger. The later native
compatibility section documents explicit support for that source behaviour. Arbitrary partial
notional exercise is not the ORE `MidCouponExercise` feature.
The existing exact-date whole-coupon fee-aware policy remains available.

After allowing the final helper stub, the original CCS 55 IR / 24 FX
target regression passed. With 16 prefix paths against the independently
captured native 243-date states, RMSE remained 5.24e-13 (EUR),
1.93e-14 (USD), 7.06e-15 (GBP), 1.46e-13 (CHF), 1.55e-13 (JPY);
maximum state difference 1.11e-12. IR/FX fit residuals remain at
1.11e-16/4.44e-16, with regular non-stub calibration unaffected.

For the comparable supported subset, the Bermudan standalone CVA is
EUR 96,169.36 versus native EUR 96,168.00 (EUR 1.36, 0.00142%).
CPTY_A's six-trade partial netting CVA is EUR 298,649.52 versus
EUR 298,648.55 on the exact same native rawcube subset (EUR 0.965,
0.00032%). Both calculations use the selected raw source hazard/recovery
and native right-endpoint deflated EPE convention. Maximum aggregate
Bermudan deflated EPE difference is EUR 139.21. This supports economic
acceptance of the whole-coupon physical Bermudan slice, not strict path
rounding or acceptance of the full original swaption portfolio.

### Contractual-date broken-coupon and exercise-fee payments

The separate contractual-date independent path route now accepts parsed
source `MidCouponExercise=true` terms for the physical fixed/Ibor
European/Bermudan slice. The same explicit QuantExt broken-coupon rule
is used by both engines: move the eligible end cutoff backwards by
the configured business-day notice period, then clip
`(couponEnd - notice - noticeDays/365.25)/(couponEnd - couponStart)`
on the declared model clock. Preserve the original QL coupon accrual
(including reference-period stubs), fixing and payment dates; multiply
its original amount by the participation ratio rather than creating
a new index fixing at the exercise date. All retained stochastic
fixings must be represented on the event grid. If a retained fixing
precedes the notice it is included in the policy information state
(one stochastic known fixing per event is currently supported).

Both the exercise comparison and delivered coupon ledger use that
same participation per event. A signed delayed exercise rebate is
included in the exercise comparison, tracked as a pending amount
after exercise, paid once on its own fee settlement date, then
removed from marks. This avoids treating an exercise penalty as a
continuing fee or losing it in the delivered swap. The common source
exposure ledger already consumes the resulting paid coupon and fee
arrays. A callable's unmodified live swap plus signed option also
preserves the unexercised coupon portion.

Independent parsed-contract tests move a notice into a live coupon,
verify the prorated amount using the original named-index fixing and
explicit day-count formula, check the short option's EUR 10,000 fee
receipt appears exactly once, and verify that a high first penalty
forces a two-notice broken-coupon Bermudan to exercise at the second
notice with only the second fee and its retained payments.
These prove contractual-date policy and ledger mechanics, not exact
native observation wrapper delivery (which lacks these prorated
coupon/fee ledger semantics). The old deterministic Gaussian1d
whole-coupon API continues to reject mid-coupon terms. Cash-settled,
American and arbitrary partial-notional exercise remain outside scope.

A further fresh selective 4-path native ORE run on the raw original
source, changing only the physical Bermudan's five exercise dates to
15 April in the same exercise years, selecting `MidCouponExercise=true`,
two TARGET business-day notices, and an absolute EUR 50,000 fee paid
three TARGET business days after exercise, verifies native option
valuation for this bounded contract. The effective contractual notices
are 13 April 2026, 13 April 2027, 12 April 2028, 12 April 2029 and
11 April 2030; fee settlements are 20 April 2026–28 and 18 April 2029–30.
Using the independently rebuilt raw coterminal basket (maximum premium
residual 4.86e-17), the numerical continuation t0 is
**EUR 1,117,845.420444** versus native cube EUR 1,117,845.3750,
an absolute EUR 0.0454 difference within native float32 rounding.
This is a source-based option-pricing comparison; it does not assert
that native's post-exercise observation wrapper carries the same
prorated physical and penalty ledger as the contractual-date route.

### Native American numerical interval and two-endpoint observation delivery

The original American fixed/Ibor swaption source uses `LGM/FD` and
`CoterminalATM`: the source `ReferenceCalibrationGrid` is filtered to
`[first exercise, last exercise)`, and each expiry is calibrated to its
co-terminal swaption. This is independent of the path generator's LGM
calibration. The configured Douglas finite-difference solver uses a
fixed quantile mesh, interval-average Gaussian variance and native
zero-boundary second-derivative coefficients. Its final initial-state
value uses QuantLib monotonic cubic natural interpolation at zero.

The dense numerical exercise times are generated from the remaining
interval and configured `ExerciseTimeStepsPerYear`, rather than
rounding them to calendar dates. American exercise permits broken
coupon periods; each coupon uses the native clipped remaining-time
ratio. This is a valuation convention, not a claim that the observation
wrapper can exercise intra-observation. At the time of writing, ORE
`swaption.cpp` installs a **BermudanOptionWrapper with the original
two American endpoints**, even though its option is numerically priced
over the dense interval. INGOT reproduces that source policy: on each
endpoint's effective observation compare the retained previous-coupon
residual swap against continuation, with the physical delivery retained
after exercise or immediate cash delivery reducing exposure to zero.
Native ParYieldCurve settlement for non-European swaptions is itself
approximated by CollateralizedCashPrice, as noted in the native log.

A fresh native 16-path isolated original American cash/physical pair
on all 82 source dates gave a native simulated t0 of 1,168,420 (float32)
versus INGOT 1,168,419.988. Across both cubes the maximum absolute
difference was 676.36 on a 6.59m absolute exposure scale, RMSE 84.44,
relative RMSE 8.21e-5 cash and 7.62e-5 physical. Combined CVA
146,847.917 versus native 146,845.68, a 0.00152% difference, DVA zero.
Only economic agreement is established: this is not rounding-only
path parity. The deterministic pricing market's separate native
NPV 1,168,645.987626 is not used as a simulated t0 control.

Scope excludes prior exercise history, non-zero notice lag, fees,
non-immediate cash settlement, partial notional, nonstandard or non-fixed/Ibor
legs, and unrepresented calibration engines. No native files are read
at runtime. The opt-in test
`INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_american_exposure.py -q`
copies original inputs to two independent scratch trees.

### Native physical Bermudan compatibility with source fees and broken coupons

The ordinary pricing and observation-grid source adapters now share the
resolved physical Bermudan rollback terms: signed absolute or dated
percentage penalties, their independent payment dates, business-day notice
lag and `MidCouponExercise`. This is source compatibility with ORE's
`NumericLgmMultiLegOptionEngine`, `Swaption::buildUnderlyingSwaps` and
`BermudanOptionWrapper`, including the callable option-leg direction.
Before exercise, the numerical option rollback prorates the broken coupon
and takes the discounted dated rebate into account. After an effective
observation, the native wrapper delivers the separate notice-date residual
swap, retaining whole previous coupons without a pending exercise fee
ledger. The coverage report identifies any trades using that wrapper and
reports selected exercise events and lapses. This deliberately reproduces
the native observation-model convention, **not** the distinct
contractual-date economic ledger of the earlier section, which explicitly
settles each signed fee and prorated coupon.

A fresh raw-input-only comparison (8 paths, unchanged 81-date observation
schedule, seed 271) used two original-source-derived trades. The long
physical Bermudan had five 15 April exercise dates, two TARGET business-day
notices, mid-coupon exercise and a EUR 50,000 fee due three business days
after exercise; the long callable had the same dates and a 0.2% fee reducing
to 0.1% from 2028. Native and INGOT independently read identical raw source
trees; neither source tree changed and no native output was provided to
INGOT. Both completed the requested NPV, cashflow, simulation and XVA
reports. Results:

| Measure | Comparison |
|---|---|
| Ordinary NPV | Byte-identical, EUR 1,118,078.187500 and EUR 1,146,199.585213 |
| Cashflows | All 98 keys and non-PV fields exact; max PV difference EUR 2e-9 |
| Deflated cube | All 1,298 keys; t0 exactly equal at float32 precision |
| Physical option cube | Relative RMS 7.04e-5; max absolute mark difference EUR 277.63 |
| Callable cube | Relative RMS 1.45e-4; max absolute mark difference EUR 884.23 |
| Net CVA | EUR 119,566.59 versus native EUR 119,568.59 (−0.00167%) |
| DVA | Zero in both |

The physical option exercised on one path at the first notice, with seven
lapses; the callable exercised on seven paths across four notices (counts
3, 1, 2, 0, 1; one lapse). The comparison is economic agreement, **not**
rounding-only stochastic parity. The additional source terms are scoped to
physical Bermudans (including the embedded long callable exercise option)
and supported fixed/Ibor schedules. Arbitrary fractions of notional, prior
exercise history, cash or American fee/broken-coupon extensions remain
outside this lane. The regression is opt-in:

`INGOT_NATIVE_ORACLE=1 pytest tests/integration/novel_multicurrency/test_exercise_fee_book.py -q`

### Source fixing cutoff

Ordinary and scenario exercise paths consume the common source fixing loader,
and all source-calibrated rates/FX marginal runs preflight that same policy
before IR/FX calibration. With native implyTodaysFixings=Y, raw today and future
observations do not enter the historical index state. With N, a loaded today
fixing is rejected until the calibration graph represents its effect; explicit
future fixing cutoffs remain unsupported. The independent enriched-date
contractual diagnostic still requires genuine historical fixings where its
kernel demands a resolved fixing, rather than substituting raw ignored data.

A deliberately mutated raw native exercise book combines one physical European
swaption with a live swap whose actual first fixing occurs on the as-of date.
Native Y ignores injected raw .081 (today) and .093 (future) EURIBOR3M values.
INGOT and independently executed native ORE produce the same two NPV rows,
70 cashflow rows (maximum PV difference 2.01e-9), and 649 live swap
same-path marks (maximum difference 0.0001). Derived coupon fixing values
are -0.000123 and -0.001747 respectively, not the injected raw values.
The identical source with N fails closed before publishing requested outputs,
including direct ordinary pricing, rather than silently apply the wrong
calibration convention.
