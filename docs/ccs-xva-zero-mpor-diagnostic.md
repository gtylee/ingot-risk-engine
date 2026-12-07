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
