# Original Exposure CCS XVA diagnostic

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

Pinned ORE's exposure calculator aggregates raw cube NPVs. The report adapter
now computes raw-currency EPE, ENE and PFE after the same future-date float32
cube storage and before any numeraire division; t0 remains binary64. Basel
metrics then apply the selected deterministic discount factors to raw EPE.
Numeraire-deflated marks remain a distinct closeout diagnostic and are not used
for the reported exposure profiles.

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

The supported raw route has one netting set, an inactive EUR CSA and zero MPOR.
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
`/private/tmp/ingot-ccs-native-diagnosis-20261207-a`, including the native
`rawcube.csv`, scenario data and INGOT's post-expiry-fix path arrays.

Native raw-cube sample numbers 1 through 1000 align with INGOT's 0-based path
IDs 0 through 999. The exact-expiry correction uses the source's unadjusted
`as-of + option period` date; it fixes a real source convention mismatch but
does not explain the remaining path divergence.

Raw profile reports are compared on the same metric basis. After applying the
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

## Native LGM fit and parameterization follow-up

One ORE diagnostic replay was run on 2026-12-08 from a separate temporary copy
of the pinned Exposure inputs. The only `ore_ccs.xml` changes were `logMask`
31 to 63 and a separate output directory; `simulation_ccs.xml` and all other
referenced input files were byte-identical to the pinned source. The diagnostic
log now includes the native LGM calibration detail rows. Its scenario-data
file SHA-256 is `fec9268d8a2721031ed5119387932f9c9229856a97bbb7e6aa3a508c57fc269d`,
identical to the earlier saved native scenario file, confirming the logging
change did not alter the generated paths. The replay used the configured 1,000
paths and 242 future dates and took 34.15 seconds.

The executable reports ORE `1.8.15.0` and is dynamically linked to QuantLib
`1.41.0`; INGOT was run with QuantLib `1.44`. The ORE checkout HEAD is
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with local uncommitted diagnostic
prints in scenario/XVA files and a CMake link to the existing QuantLib 1.41
library. The pinned `lgmbuilder.cpp` calibration implementation itself was not
modified. This version difference and the different calibration engines mean
the small fitted-alpha differences below cannot be assigned to one of those
causes from this replay alone. The native log prints alpha to six significant
digits, so its values are rounded observations, not full-precision parameters.

The source config requests bootstrap calibration, Hagan volatility, a
piecewise alpha, fixed Hull-White reversion `kappa=0.03`, zero shift and unit
scaling. Pinned `LgmBuilder::initParametrization()` replaces the XML alpha
`TimeGrid` with the 11 configured swaption expiry times, using the first ten
as parameter knots. Native and INGOT knot times agree at the raw dated expiry
values on the curve's ACT/365F clock. In the following EUR table, the native
alpha is the value printed immediately before each expiry; the last row is
the terminal interval beginning at the 18Y knot.

| Alpha interval (ACT/365F years) | Native ORE alpha (6 sig) | INGOT QL 1.44 alpha |
| --- | ---: | ---: |
| `[0, 1.005479)` | 0.0106964 | 0.010683834913 |
| `[1.005479, 2.002740)` | 0.0104022 | 0.010390837129 |
| `[2.002740, 4.002740)` | 0.0107478 | 0.010737695237 |
| `[4.002740, 6.010959)` | 0.0112737 | 0.011268445771 |
| `[6.010959, 8.005479)` | 0.0121427 | 0.012138960491 |
| `[8.005479, 10.008219)` | 0.0135112 | 0.013503219666 |
| `[10.008219, 12.013699)` | 0.0140443 | 0.014033380254 |
| `[12.013699, 14.010959)` | 0.0136264 | 0.013619313317 |
| `[14.010959, 16.010959)` | 0.0156670 | 0.015658345474 |
| `[16.010959, 18.016438)` | 0.0146883 | 0.014679184899 |
| `[18.016438, +inf)` | 0.00895981 | 0.009164519223 |

Both fits use `kappa=0.03`. The current source-selected INGOT baskets fit all 55
configured rate swaptions; maximum price residuals range from `5.38e-14` to
`1.64e-13` across EUR, USD, GBP, CHF and JPY. For the other factors, maximum
absolute native-versus-INGOT alpha differences, using the rounded native log
values, are `1.53e-5` (USD), `2.07e-5` (GBP), `5.07e-5` (CHF) and `5.07e-5`
(JPY). The CHF and JPY model rows are identical in this source run because ORE
resolves the configured JPY volatility model through the CHF calibration
surface and curve role.

The process clock and calibration clock are distinct in the pinned input.
`simulation_ccs.xml` omits a day counter, so ORE uses Actual/Actual ISDA for
scenario times; the swaption expiry/curve clock is Actual/365 Fixed. ORE passes
the Actual/Actual process time directly into LGM `H`, `zeta` and discount
lookup. INGOT does the same. Since all fitted kappas match, reconstructed
native and INGOT `H(t)` agree: `0.0845919347` at the first future date,
`8.6395867343` at 10 years, and `15.1323443908` at the final date. The alpha
difference changes only deterministic `zeta(t)` in the numeraire inversion.
For EUR, reconstructed native-minus-INGOT `zeta` is `+2.28e-8` early,
`+1.79e-6` at 10 years, and `-4.12e-6` at the final date.

| Parameters used to invert native numeraire | State RMSE | Max abs | Mean error | Correlation | Native/INGOT state SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native ORE alpha values from rounded log | 0.00007444 | 0.00096706 | 0.0000000065 | 0.99999827 | 1.00053106 |
| INGOT QL 1.44 fitted alpha values | 0.00007552 | 0.00093590 | 0.00000779 | 0.99999824 | 1.00053106 |

Using native logged parameters reduces state RMSE by `1.08e-6` (about 1.4%)
and recenters the mean, but slightly worsens the maximum error. The state
standard-deviation ratio is unchanged to the reported precision. Alpha and
zeta calibration therefore explain a small mean component, not the remaining
pathwise dispersion. The evidence localizes the unresolved residual to the
stochastic state path, rather than a wrong kappa, alpha-knot schedule, H
formula or clock mapping. The native scenario CSV omits latent states, so a
separate path-data export is used below to compare generated states, Brownian
coordinates and the numeraire on identical sample IDs.

Finally, the current raw CCS adapter entrypoint
`build_original_exposure_ccs_xva(ore_ccs.xml)` completed on the unchanged
source files in this checkout. It generated 1,000 samples on 243 dates in the
configured nine-factor order. Its EUR rate array differs from the saved
same-source INGOT EUR rate array by at most `1.33e-15`, confirming the earlier
path artifact is reproducible to floating-point roundoff through the entrypoint.
No code or model parameters were changed; no native outputs were used at
runtime and no native-parity claim is added.

## Direct native state, Sobol and numeraire replay

The native scenario CSV does not contain LGM states. To expose them, one more
run used the existing ORE diagnostic executable and a separate copy of the
original `Examples/Exposure/Input` and `Examples/Input` trees. The only input
change was an `amcPathDataOutput` destination under the simulation analytic;
`ore_ccs.xml` otherwise retained its source analytics, while
`simulation_ccs.xml` remained byte-identical to the pinned input
(`e2d7c6c321514c654616b55c562689436d3030b79ce886ddf4a6dd5a96b9fe8e`). The
original pinned `ore_ccs.xml` SHA-256 was
`d2e4f19e20ef226f4b197471bb40be35a02df6fd3631384a4923db7c37429ed4`; its
temporary copy adds only the path-data output destination. The
run took 33.28 seconds. The ordinary scenario-data output is byte-identical to
the previous native artifact (SHA-256
`fec9268d8a2721031ed5119387932f9c9229856a97bbb7e6aa3a508c57fc269d`). The
optional Boost `PathData` archive is outside the repository at
`/private/tmp/ingot-native-state-capture-20261208/Examples/Exposure/Output/ccs/amc-path-data.bin`
with SHA-256 `6b15351a210e5e57712f71124bcab6ba7f4950d83f4df70441929ea5196b4a2b`.
It contains five direct IR state arrays, 243 dates including time zero and
1,000 samples. Native sample slots 0 through 999 match INGOT path IDs 0 through
999. No native data was added to INGOT runtime or test fixtures.

The run used the same existing binary described above: pinned ORE source HEAD
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with local diagnostic-print
changes in the working tree, dynamically linked to QuantLib 1.41. No native
rebuild was performed. The raw-source INGOT curve and Sobol replay used
QuantLib 1.44. This checks the path mapping and formulas across the existing
binary/library boundary; it is not a same-library native calibration replay.

Source configuration and call path determine the replay dimensions:
`simulation_ccs.xml` orders factors `IR:EUR`, `IR:USD`, `IR:GBP`, `IR:CHF`,
`IR:JPY`, `FX:USDEUR`, `FX:GBPEUR`, `FX:CHFEUR`, `FX:JPYEUR`; it requests
Sobol Brownian bridge, seed 42 and 1,000 samples. ORE defaults missing
ordering to `Steps` and direction integers to Joe-Kuo D7. The omitted process
day counter defaults to Actual/Actual ISDA.
`TimeStepsPerYear` is absent, so `ScenarioGeneratorBuilder` builds the minimum
process grid and merges the 242 configured valuation dates, giving 242
transitions. The first process state/factor is EUR IR. Under the configured
LGM measure its drift is zero; exact discretization uses the covariance square
root, whose first Cholesky row loads only Brownian coordinate zero. The source
relation for each transition is therefore
`epsilon[step,path] = (x[step+1,path] - x[step,path]) / sqrt(delta_zeta)`.
The source trace is the pinned engine's `ScenarioGeneratorData` defaults and
XML parsing (`OREAnalytics/orea/scenario/scenariogeneratordata.hpp:54-57`,
`scenariogeneratordata.cpp:102-134`), merged process grid
(`OREAnalytics/orea/scenario/scenariogeneratorbuilder.cpp:58-66`), Brownian
bridge generation (`QuantLib/ql/models/marketmodels/browniangenerators/sobolbrowniangenerator.cpp:133-190`,
`QuantLib/ql/methods/montecarlo/brownianbridge.hpp:107-140`), exact covariance
root (`QuantExt/qle/processes/crossassetstateprocess.cpp:631-650` and
`784+`; `QuantExt/qle/models/crossassetanalytics.cpp:210-215`), and LGM
numeraire (`QuantExt/qle/models/lgm.hpp:205-210`).

| Same-path comparison | Result |
| --- | ---: |
| Direct native EUR state vs saved INGOT EUR state, RMSE | `7.428459e-5` |
| Direct native EUR state vs saved INGOT EUR state, max abs | `9.669723e-4` |
| Direct native EUR state vs saved INGOT EUR state, correlation | `0.9999982711` |
| Recovered native normal vs QL 1.44 Sobol factor 0, correlation | `0.9999999999981` |
| Recovered normal vs QL 1.44 stream, RMSE / max abs | `2.7273e-6 / 1.7587e-5` |
| QL bridge replay with native logged alpha vs direct native state, RMSE / max abs | `1.1536e-7 / 5.1091e-7` |
| QL bridge replay with INGOT alpha vs direct native state, RMSE / max abs | `7.4438e-5 / 9.6697e-4` |

The native alpha schedule available from the debug log is rounded to six
significant digits. That rounding accounts for the recovered-normal residual:
using those printed alphas, a direct replay of the first EUR state is within
`5.11e-7` at worst. Using INGOT's independently fitted QL 1.44 alpha schedule
with the same QL Sobol coordinates reproduces the observed native-to-INGOT
state difference. The random stream, first-factor ordering, Brownian bridge
mapping and EUR LGM state transition therefore match; no correction to that
coordinate mapping or state transition is supported.

The native `PathData` state was also checked against ORE's numeraire saved in
the scenario CSV using the pinned LGM identity
`N(t,x) = exp(H(t) x + 0.5 H(t)^2 zeta(t)) / D(t)`. `D(t)` came from the raw
source-selected EUR simulation curve independently rebuilt by INGOT. With the
six-significant-digit native alpha log, formula residuals are relative RMSE
`5.84e-7` and maximum `1.31e-6`; inversion of native numeraire recovers the
direct native state with RMSE `4.51e-8` and maximum `8.68e-8`. This closes the
earlier uncertainty about numeraire generation to the precision available
from the rounded alpha log and the QL 1.44 curve rebuild.

The remaining direct state residual is attributable to the different fitted
alpha schedules, not state generation. Native used ORE's swaption-helper
bootstrap with QuantLib 1.41; INGOT fitted the same raw source basket with
QuantLib 1.44 and its analytic calibration kernel. The evidence cannot
separate library-version effects from calibration-engine differences. The
next decisive comparison is a full-precision native alpha/parameter dump and
a same-QuantLib calibration replay on the exact source-selected market. No
state-derived fit, parameter adjustment or tolerance change was made, and no
native outputs were fed back into INGOT.

## Full-precision calibration follow-up

The existing native log does not contain a higher-precision alpha source. The
EUR calibration rows call `getCalibrationDetails()` in pinned
`OREData/ored/model/utilities.cpp`; it evaluates the model alpha just before
each expiry, then writes it with `std::setprecision(6)`. For this piecewise
constant schedule those observations identify the segment alpha, but only to
six significant digits. The successful `LgmBuilder` path labels a second
identical calibration-details table “Parameter details”; it does not emit the
full parameter vector. The generated `todaysmarketcalibration.csv` has no LGM
alpha fields. Thus the values in the earlier table remain rounded native
observations, not full-precision fitted parameters.

The EUR fit uses the same 11 source expiries from 1Y through 19Y. ORE resolves
the model under the `collateral_inccy` calibration configuration; its log
shows `SwaptionVol(EUR)` falling back to the `default` configuration. The
first helper is 1Y×19Y, ATM, `Euribor6M`, Actual/360, with zero shift. The
native target vols run from `0.0078458` at 1Y×19Y through `0.00725677` at
19Y×1Y; model and market prices agree at the printed precision and reported
EUR calibration RMSE is `8.99339e-14`. INGOT uses the same source-selected
quotes and expiry schedule; its independent 55-instrument cross-currency
basket reprices its targets with maximum price residual `1.64e-13`. The
available source and report records show no helper-date, index, quote,
curve-role, or target-price mismatch at their published precision. They do
not establish that the two optimizers or QuantLib versions produce identical
parameter doubles.

The remaining alpha differences are concentrated at the terminal segment.
For the first ten segments, the maximum absolute difference between the
six-digit ORE values and INGOT QL 1.44 is `1.25651e-5` (`0.1175%` of the
native logged value). The terminal segment differs by `2.04709e-4` (`2.2848%`);
the all-segment RMS absolute difference is `6.23244e-5`. Because ORE's
printed values are rounded, these figures are comparisons to rounded
observations and should not be read as exact parameter errors.

I checked whether the existing ORE 1.8.15 / QuantLib 1.41 executable could
provide the missing precision without rebuilding it. Its Mach-O executable
and libraries contain no DWARF debug information (`dwarfdump --debug-info`
reports empty sections). A debugger breakpoint by the scenario-generator
symbol did not resolve within about 50 seconds, so no additional native
process was launched and no fitted values were extracted from scenario output.
The existing QL 1.41 binary is therefore
not a usable same-library calibration harness by itself. No QL 1.41 Python
binding or standalone calibration harness is present in the available
environment.

There is no source-derived correction supported by this evidence. The bounded
next experiment is a temporary, source-identical ORE diagnostic that prints
the EUR parameter values at full precision, plus an INGOT calibration replay
against the same basket compiled with the pinned QL 1.41 libraries. Comparing
that fit with the existing QL 1.44 fit would separate library-version effects
from calibration-engine differences without using path states to fit
parameters. This requires a diagnostic build or harness linked to the pinned
QL 1.41 libraries. This follow-up did not modify model code or numerical
tolerances.
