# Original Exposure CCS XVA diagnostic

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

`ingot.adapters.report_inputs.exposure_ccs_xva.build_original_exposure_ccs_xva`
resolves the unchanged `ore_ccs.xml`, fits its configured IR and FX baskets,
uses the configured sample count, seed, factor order and monthly date grid, and
returns identity-bound raw marks plus a separate numeraire-deflated closeout
diagnostic. The source config generates 1,000 paths on 242 future dates plus
time zero. The run status remains `DIAGNOSTIC_NOT_NATIVE_PARITY`.

## Mechanics aligned to pinned ORE

Pinned `FxBsBuilder::optionExpiry` resolves an option period as `today + period`
without an FX calendar adjustment. The adapter previously advanced the option
date through the FX calendar. For this input's 2016-02-05 as-of and 1Y option,
that moved the date from 2017-02-05 (Sunday) to 2017-02-06. The adapter now uses
the exact source period date for the helper and sigma bucket, while querying the
calendar-adjusted volatility surface at that exact date. The source-basket test
checks all selected FX expiries against `as-of + configured period`.

Pinned ORE's exposure calculator aggregates the values stored in its
`NPVCube`. Despite the report filename `rawcube.csv`, those stored values are
NPV times FX divided by the numeraire, as established in the latest comparison
below. The report adapter now aggregates the explicitly numeraire-deflated,
float32-stored cube; the pre-deflation valuation marks remain separate. Both
future dates and t0 use the native cube's float32 storage precision. Basel
metrics divide the deflated EPE by the selected deterministic discount
factor. Earlier raw-mark comparisons in this document are superseded by the
source-confirmed deflated-cube comparison.

The model has two source-selected curve roles. Pinned ORE builds the LGM
calibration baskets from `lgmcalibration`, then `CrossAssetModelBuilder` does
the final model relink using `simulation` (`xvaanalytic.cpp:346`,
`crossassetmodelbuilder.cpp:898`). INGOT now preserves the calibration baskets
for parameter fitting and fit validation, but binds generated rate dynamics
and FX carry to the selected simulation discount curves. With fixed fitted
parameters and identical Sobol coordinates, IR states are bit-for-bit
unchanged. Against the saved native scenario file, the FX spot path RMSE fell
from 0.08266044977 to 0.00034738397 (maximum absolute error 0.00684677718).
This is a large reduction, not strict FX path parity.

ScenarioSimMarket also reconstructs its initial and conditional yield curves
from the configured tenor nodes (`scenariosimmarket.cpp:325-381`). INGOT now
resolves the source `Tenors`, `Interpolation` and `Extrapolation` fields and
samples each selected source curve at those dates. The original CCS input uses
`3M,6M,1Y,2Y,3Y,4Y,5Y,7Y,10Y,12Y,15Y,20Y`, `LogLinear`, and `Y` (ORE's pinned
legacy boolean maps to `FlatFwd`). The resulting log-linear discount curve is
used for conditional cashflow marks. It is kept separate from the full curve
used to generate calibrated stochastic paths.

The supported raw route has source-assigned netting sets, each bound to a single counterparty and an inactive CSA with zero MPOR (stored collateral currency and remuneration index are not consumed for unsecured books).
Default and closeout dates therefore coincide on the exact monthly grid, with
an empty paid-flow ledger. Off-grid payment dates remain handled in the
conditional marks: a payment contributes while its date is after valuation
and is excluded at the first later grid date. Active collateral, non-zero MPOR,
multiple netting sets, unsupported analytics and other source roles fail
closed.

## Fresh native comparison

One fresh pinned ORE run was performed for this diagnosis using Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, the unchanged 1,000-path input and
separate output directories. Its files are comparison evidence only and are
not read by INGOT at runtime. The saved artifacts are under
`ingot-ccs-native-diagnosis-20261207-a`, including the native
`rawcube.csv`, scenario data and INGOT's post-expiry-fix path arrays.

Native raw-cube sample numbers 1 through 1000 align with INGOT's 0-based path
IDs 0 through 999. The exact-expiry correction uses the source's unadjusted
`as-of + option period` date; it fixes a real source convention mismatch but
does not explain the remaining path divergence.

The earlier raw profile report comparison incorrectly treated ORE's stored
deflated cube as raw pre-deflation marks. After applying the
simulation-role relink and ScenarioSimMarket tenor reconstruction, maximum
absolute differences from the fresh native published trade profiles across
the 243 dates are:

| Trade | EPE (EUR) | ENE (EUR) | PFE (EUR) |
| --- | ---: | ---: | ---: |
| `CCSwap` | 1,023,791 | 186,733 | 6,887,394 |
| `XCCY_Swap_EUR_USD` | 1,104,470 | 438,260 | 7,039,212 |
| `XCCY_Swap_EUR_USD_RESET` | 104,751 | 345,592 | 670,634 |

The three time-zero values are now kept distinct in the run result and report:

| Trade | Ordinary pricing NPV (EUR) | ScenarioSimMarket cube NPV (EUR) | Saved native raw-cube NPV (EUR) | Local minus native (EUR) |
| --- | ---: | ---: | ---: | ---: |
| `CCSwap` | -1,066,940.135957 | -1,066,149.937349 | -1,066,149.8750 | -0.062349 |
| `XCCY_Swap_EUR_USD` | -20,880,020.288263 | -20,860,287.111686 | -20,860,288.0000 | 0.888314 |
| `XCCY_Swap_EUR_USD_RESET` | -19,582,998.606429 | -19,565,847.272545 | -19,565,848.0000 | 0.727455 |

The saved native raw-cube values are published to four decimal places. The
remaining differences are below EUR 0.89 at that output precision. Ordinary
deterministic pricing still agrees with INGOT's original path-mark T0 within
EUR `3.73e-9`; it is not the same valuation as the reconstructed ScenarioSimMarket
cube T0. The cube T0 now differs from the published native raw cube by less
than EUR 1 for all three trades. This fixes the prior EUR 790, EUR 19,733 and
EUR 17,151 first-date mismatches without a fitted adjustment.

After the final curve relink, saved pathwise comparisons still show domestic
numeraire RMSE 0.00365396185 (maximum absolute error 0.18560737548). The
index-mark RMSEs are 0.00086401062 for EUR-EONIA, 0.00064616719 for
EUR-EURIBOR-3M, and 0.00071566877 for USD-LIBOR-3M; their maximum absolute
errors are 0.0040639059, 0.0035846492, and 0.00346170056, respectively. The
three trade profile residuals in the table remain material. These are separate
from the now-corrected FX carry and initial ScenarioSimMarket cube T0. The
remaining covariance/measure, numeraire and product-path discrepancies are
unresolved. No tolerance was widened, no source output was fitted, and no
native output was used as a runtime input. CVA/DVA remain zero-MPOR diagnostics;
full native XVA parity is not established.

## Native domestic state inversion follow-up

The saved scenario file stores values by aggregation-key slot. Its key table has
slot 0 = EUR-EONIA fixing, slot 1 = EUR-EURIBOR-3M fixing, slot 2 = USD-LIBOR-3M
fixing, slot 3 = USD FX spot, and slot 4 = the numeraire. The state comparison
uses slot 4; treating slot 2 as the numeraire would instead read an index fixing.
The saved native samples 0 through 999 align with INGOT path IDs 0 through 999.

For each saved native numeraire `N(t,x)`, the EUR LGM state was inferred from
the pinned model identity
`N = exp(H(t) x + 0.5 H(t)^2 zeta(t)) / D(t)`:
`x = (ln(N D(t)) - 0.5 H(t)^2 zeta(t)) / H(t)`. `H` and `zeta` use the
independently source-fitted raw EUR swaption basket and its configured
piecewise-alpha model. The fit reprices the selected raw quotes with maximum
absolute residual `1.6443e-13`; its effective alpha knots are at years
`1.00548, 2.00274, 4.00274, 6.01096, 8.00548, 10.00822, 12.01370, 14.01096,
16.01096, 18.01644`, with eleven piecewise values from `0.01068383` through
`0.00916452` (including `0.01039084, 0.01073770, 0.01126845, 0.01213896,
0.01350322, 0.01403338, 0.01361931, 0.01565835, 0.01467918`). These are
INGOT's independently reconstructed fit values, not values read from the native
run.

The source clock distinction is material to interpreting the inversion. The
scenario grid has no explicit day counter, so pinned ORE defaults it to
Actual/Actual ISDA. The EUR curve itself uses Actual/365 Fixed, and ORE passes
the scenario process time directly to LGM `H`, `zeta`, and discount lookup.
For example, the first future grid date is 2016-03-07: process time is
`31/366 = 0.0846994536`, while the curve's calendar fraction is
`31/365 = 0.0849315068`. At 20 years the clock difference reaches `0.01416274`.
The primary inversion therefore uses the ACT/ACT process time for both LGM
coordinates and `D(t)`, matching the pinned call path. The stored INGOT
numeraire view instead uses the date-bound discount factor; its reconstruction
is exact against that view by construction.

| Grid point | Date | State RMSE | State max abs | Correlation | H(t) | zeta(t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Early (1) | 2016-03-07 | 0.00000364 | 0.00001180 | 1.00000000 | 0.084592 | 0.00000967 |
| Middle (120) | 2026-02-05 | 0.00002746 | 0.00009662 | 0.99999996 | 8.639587 | 0.00136566 |
| Late (242) | 2036-04-07 | 0.00030238 | 0.00093590 | 0.99998600 | 15.132344 | 0.00323586 |

Across all future dates and paths, inferred native state versus saved INGOT EUR
state has RMSE `0.00007552`, maximum absolute difference `0.00093590`, mean
`0.00000779`, correlation `0.99999824`, and standard-deviation ratio
`1.00053106` (native/INGOT). The EUR state and numeraire arrays in the original
and post-simulation-relink INGOT archives are bit-identical, so the simulation
curve relink did not create this domestic-state residual.

Alternative clock/carry evaluations were diagnostic only. Using ACT/ACT for
the model and date-bound `D(date)` gives state RMSE `0.000074996`; using
ACT/365F calendar time with process-time `D(t)` gives `0.000072902`; using
ACT/365F with date-bound `D(date)` gives `0.000075302`. Their corresponding
numeraire RMSEs are `0.00365396`, `0.00372726`, and `0.00380749`; the pinned
ACT/ACT process-time model with process-time discount has numeraire RMSE
`0.00369323`. The source-correct choice is not the numerically smallest
alternative, and none materially removes the residual. Date-bound versus
process-time discount factors differ by at most `0.00016580` on this grid.

This comparison does not demonstrate a random-coordinate or factor-order
error: the pathwise inferred states remain almost perfectly correlated, and
the early-date discrepancy is very small. The original saved native run did
not publish fitted LGM alpha/parameter rows, so attribution to calibration was
then open. The diagnostic follow-up below adds those rows. No model parameter
or path was adjusted to native output; native XVA parity is still not
established.

## Full-precision native calibration and state replay

A temporary diagnostic replay recovered the full-precision EUR LGM calibration
without rebuilding ORE. The pinned ORE 1.8.15 checkout is at source commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`; its existing executable and
QuantLib 1.41 libraries were reused. Only temporary copies of
`OREData/ored/model/utilities.cpp` and `irmodelbuilder.cpp` were instrumented
to emit delimited rows at precision 17, then those two translation units were
compiled and linked with the existing object files. The pinned checkout and
binary were not edited or overwritten.

The executable ran from a temporary copy of the Exposure inputs. The only
`ore_ccs.xml` edits enabled detailed logging (`logMask=63`) and selected a
separate output directory. The source simulation XML and referenced market,
curve, convention and fixing files were unchanged. Two 1,000-path diagnostic
runs took 34–36 seconds. Both produced the same `scenariodata.csv.gz` SHA-256
as the saved native reference:
`fec9268d8a2721031ed5119387932f9c9229856a97bbb7e6aa3a508c57fc269d`.
This confirms the logging instrumentation did not change the generated
scenarios.

The full-precision ORE rows evaluate alpha, H and zeta at each expiry minus
`1e-4` model years. INGOT’s independently resolved EUR basket under QuantLib
1.44 has the same 11 exercise, swap-start and swap-end dates and selected
index. Across all 11 helpers, the maximum native-versus-INGOT differences are
`8.68e-17` for forward, `3.56e-15` for annuity, zero for normal volatility,
and `4.58e-16` for market premium. Native model-price residual is at most
`2.27e-14`; INGOT’s fitted target-price residual is at most `1.65e-13`.
The raw helper and target inputs therefore agree to numerical precision.

| Expiry (ACT/365F years) | Native ORE alpha | INGOT QL 1.44 alpha | Native − INGOT |
| ---: | ---: | ---: | ---: |
| 1.005479452055 | 0.010696437125000102 | 0.010683834913061388 | +1.26022119387e-5 |
| 2.002739726027 | 0.010402243447878573 | 0.010390837129395852 | +1.14063184827e-5 |
| 4.002739726027 | 0.010747828833924517 | 0.010737695236661370 | +1.01335972631e-5 |
| 6.010958904110 | 0.011273748006666501 | 0.011268445771034030 | +5.30223563247e-6 |
| 8.005479452055 | 0.012142735313596519 | 0.012138960490567721 | +3.77482302880e-6 |
| 10.008219178082 | 0.013511173484148997 | 0.013503219666370041 | +7.95381777896e-6 |
| 12.013698630137 | 0.014044339065144028 | 0.014033380253717665 | +1.09588114264e-5 |
| 14.010958904110 | 0.013626446166579485 | 0.013619313317318586 | +7.13284926090e-6 |
| 16.010958904110 | 0.015666992844795637 | 0.015658345473763172 | +8.64737103247e-6 |
| 18.016438356164 | 0.014688330368925848 | 0.014679184899238329 | +9.14546968752e-6 |
| 19.013698630137 | 0.008959810567936535 | 0.009164519222681336 | −2.04708654745e-4 |

For the native alpha schedule, the native ORE calibration residual remains
below `2.27e-14`. Evaluating the same 11 instruments in INGOT’s QL 1.44
analytic calibration pricer with those native alphas instead gives a maximum
absolute target-price residual of `9.2389e-5`. This is the material
calibration boundary: source dates, helper values, curves and target prices
match, but the native and INGOT calibration pricing objectives do not. The
pinned `LgmBuilder` calls `calibrateVolatilitiesIterative()` with one helper
at a time (`OREData/ored/model/lgmbuilder.cpp:212`,
`QuantExt/qle/models/lgm.hpp:259`) and obtains prices from
`AnalyticLgmSwaptionEngine` (`lgmbuilder.cpp:296`). INGOT uses its own
cashflow quadrature and a coupled basket refinement in
`src/ingot/calibration/lgm/fit.py`. The evidence locates the discrepancy at
that pricing/calibration boundary; it does not establish whether the cause is
QuantLib 1.41 versus 1.44, an engine convention, or both.

The LGM state parameterization itself agrees. Reconstructing `LGM1F` with the
native alpha schedule, `kappa=0.03`, and evaluating at the same expiry-minus-
`1e-4` points gives maximum H difference `2.00e-15` and zeta difference
`8.68e-19`. Replaying the native alpha schedule through INGOT’s unchanged
QuantLib 1.44 path generator matches the saved direct native EUR states on the
exact 243-date grid and all 1,000 path IDs: RMSE `2.71e-16`, maximum absolute
difference `1.86e-15`. With INGOT’s independently fitted QL 1.44 alpha schedule,
the same replay has RMSE `7.42846e-5` and maximum difference `9.66972e-4`,
matching the observed state residual. No factor, clock, Sobol, H/zeta, or
state-transition correction is supported.

The raw native state capture remains outside the repository at
`ingot-native-state-capture-20261208/native-ir-states.bin` with
243 dates including time zero and 1,000 paths; its `.times` companion records
the exact process clock. No native output was added to INGOT runtime or test
fixtures. The native full-precision log and instrumented library are under
`ore-alpha-fullprec-20261208`.

The following source-configured `proRata` calibration follow-up supersedes the
independent-alpha comparison above. The rows above remain a record of the
previous calibration objective; they are not the result of the implementation
described below. Native XVA/report parity remains unclaimed.

## Source-configured `proRata` CCS calibration follow-up

The selected LGM model configuration carries `FloatSpreadMapping`. INGOT now
reads that setting from the resolved source model, includes it in calibration
provenance, and dispatches only the explicitly implemented `proRata` objective;
other mappings fail closed. Each helper is compiled against its own selected
projection curve (bound by curve digest), while the basket retains its selected
discount curve. The fitter therefore does not silently use one basket-wide
projection curve or substitute one index curve for another. The implementation
uses raw source targets only; it does not use native output as a runtime input.

On the original CCS input, the source mapping resolved to `proRata` for all five
IR factors. All 55 IR targets (11 per factor) fitted successfully; maximum
absolute price residuals were `4.16e-17` (EUR), `5.56e-17` (USD), `1.11e-16`
(GBP), and `6.94e-17` (CHF and JPY). The 24 dependent FX targets (six per pair)
were recalibrated successfully, with maximum absolute price residual no larger
than `4.45e-16`.

For the 11 EUR alpha values in the full-precision native table above, the new
source-derived fit differs by at most `2.53e-13`; no native alpha was supplied
to the fitter. A fresh 1,000-path INGOT generation with the recalibrated IR/FX
parameters was compared with the saved native EUR state capture on the exact
243-date grid and path IDs. EUR state RMSE was `4.30e-13`, maximum absolute
difference `1.97e-12`, and correlation `0.9999999999999971`. The QL 1.44 path
generator and state transition therefore reproduce the saved native state
under the raw-input calibration to numerical precision. The state capture was
read from its existing temporary file; no native run or rebuild was performed.

As a separate historical same-path check (before correcting the cube units),
the 1,000-path INGOT zero-MPOR diagnostic took
`33.1s` and its 242,000 future raw-cube rows per trade were compared to the
saved native raw cube (sample numbers 1–1000 map to INGOT path IDs 0–999).
Material cube residuals remain:

| Trade | Rows | RMSE | Max absolute difference | Correlation |
| --- | ---: | ---: | ---: | ---: |
| `CCSwap` | 242,000 | EUR 2.565m | EUR 42.625m | 0.8650 |
| `XCCY_Swap_EUR_USD` | 242,000 | EUR 3.655m | EUR 73.368m | 0.9817 |
| `XCCY_Swap_EUR_USD_RESET` | 242,000 | EUR 0.733m | EUR 18.008m | 0.9948 |

The maximum ordinary-pricing versus INGOT cube time-zero difference in this
run was EUR 19,733.18, reflecting the distinct market recipes. The comparison
above used inconsistent units; the material residuals are not evidence of a
valuation discrepancy. The calibration/domestic-state result remains valid.

## CCS conditional path and native cube reconciliation

The pinned ORE source makes four distinctions that remove the remaining
same-path differences:

* `NPVCalculator::npv` divides the converted trade NPV by the numeraire
  (`OREAnalytics/orea/engine/valuationcalculator.cpp:72-79`);
  `xvaanalytic.cpp:1216` publishes this stored cube directly as
  `rawcube.csv`. `CubeInterpretation::getDefaultNpv` and
  `ExposureCalculator::build` use these deflated values directly.
  `InMemoryCubeOpt<T>::setT0` and `set` have the same storage type.
* The native model's numeraire and FX transition carry use discounts queried
  by **numeric process time**, not the DateGrid calendar date. The process
  clock and initial term structure day counter may differ.
* `CrossAssetModelScenarioGenerator::nextPath` moves model discount curves
  by numeric process time and corrected index projection curves by date,
  sampling each at current scenario date plus tenor. Both model and
  projection term structures are evaluated at numeric times.
  `ScenarioSimMarket::addYieldCurve` and its index-curve branch create
  interpolation time vectors **once at initial as-of** from the configured
  tenor and source curve day counter. Later scenarios move the reference date
  and quotes, not the time vectors (`InterpolatedDiscountCurve2`).
  The implementation retains separate state/curve-role cache identities
  even when a discount and projection role share their source curve object.
* QuantLib's `IborCouponPricer::initializeCachedData`
  (`QuantLib/ql/cashflows/couponpricer.cpp:58-86`) advances the coupon forecast
  start on the **fixing calendar**, which can differ from the standalone
  index's `valueDate()` (e.g. US holidays on USD LIBOR's joint calendar).
  At-par projection ends on the next coupon's fixing-calendar value date;
  the spanning fraction is not simply presumed equal to contractual accrual.
  The model calibration and conditional coupon valuation now use these
  resolved periods, while FixingManager's stand-alone index backfill
  intentionally retains standalone index value/maturity dates.

All 55 raw-input IR and 24 dependent FX calibration targets were rebuilt.
Independent QuantLib 1.44 SwaptionHelper comparisons now reproduce the
original USD basket forward and market premium; the prior helper errors in
three USD targets accounted for its latent state residual. Against the
already-saved native full-state and scenario-data captures (243 dates and
1,000 path IDs), the corrected INGOT run gives:

| Coordinate | RMSE | Maximum absolute difference |
| --- | ---: | ---: |
| EUR LGM state | 4.30e-13 | 1.97e-12 |
| USD LGM state | 2.30e-14 | 1.18e-13 |
| GBP LGM state | 9.95e-15 | 5.49e-14 |
| CHF LGM state | 1.68e-13 | 7.06e-13 |
| JPY LGM state | 1.64e-13 | 6.28e-13 |
| USD/EUR FX spot | 2.86e-12 | 8.21e-11 |
| Domestic numeraire | 1.06e-11 | 3.81e-10 |
| EUR-EONIA scenario fixing | 3.07e-13 | 1.68e-12 |
| EUR-EURIBOR-3M scenario fixing | 3.07e-13 | 1.67e-12 |
| USD-LIBOR-3M scenario fixing | 1.55e-14 | 8.09e-14 |

Only the USD/EUR FX spot is present in the saved native scenario-data file;
other FX factors were generated and calibrated but cannot be directly
compared from this artifact. The full 726,000 future stored mark comparisons
against the saved native `rawcube.csv` now show:

| Trade | RMSE (EUR) | Max abs (EUR) | Float32-exact values / 242,000 |
| --- | ---: | ---: | ---: |
| CCSwap | 0.00242 | 0.50 | 241,918 |
| XCCY_Swap_EUR_USD | 0.01327 | 4.00 | 241,975 |
| XCCY_Swap_EUR_USD_RESET | 0.00458 | 2.00 | 241,992 |

All three t0 marks cast to exactly the published native float32 values.
The remaining differences are almost entirely IEEE float32 rounding in
large marks or the four-decimal CSV serialization. Beyond a float32 ULP
and the CSV's 0.00005 rounding band, only two, one, and zero future rows
remain, respectively (small cancellation-level differences). The
maximum absolute differences in EPE/ENE/PFE across all dates are
0.525/0.626/0.500 EUR, 0.742/0.986/0.500 EUR, and 0.488/0.960/0.500 EUR
for the three trades; netting set maxima are 0.481/1.886/0.005 EUR.
The original source-requested net CVA computed from independently built
credit curves is **EUR 210,959.656896**, matching native EUR 210,959.66
to its reporting precision. DVA is not requested by this source and
remains a separately labelled diagnostic (EUR 3,283,230.286484), not a
comparison to native's unrequested zero DVA.

The same unchanged raw XML ran through `build_original_exposure_ccs_xva`
in 35.4 seconds. The diagnostic report renderer executed successfully.
No native run/rebuild or calibration to native output was performed.
This closes the economic numerical CCS zero-MPOR comparison for the
original source but is not a claim of strict CSV equality, full CLI
publication, or XVA coverage beyond this source contract.
