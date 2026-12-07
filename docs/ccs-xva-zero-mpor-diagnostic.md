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
IDs 0 through 999. Over the future grid, pathwise raw-mark residuals remain
material and increase with horizon:

| Trade | Pathwise RMSE (EUR) | Maximum absolute path error (EUR) |
| --- | ---: | ---: |
| `CCSwap` | 2,892,443 | 54,766,474 |
| `XCCY_Swap_EUR_USD` | 4,857,919 | 76,632,974 |
| `XCCY_Swap_EUR_USD_RESET` | 768,307 | 21,789,659 |

The `CCSwap` path correlation declines from 0.9999997 at the first future date,
to 0.999396 at date index 24, 0.992589 at 60, 0.945866 at 120 and 0.851242 at
180. This rules out report rounding or aggregation as the sole cause. The
exact-expiry correction changed local marks by at most EUR 2,369 (`CCSwap`),
EUR 10,345 (standard XCCY) and EUR 5,255 (reset XCCY); it fixes a real source
convention mismatch but does not explain the remaining path divergence.

Raw profile reports are now comparable on the same metric basis. Maximum
absolute differences from the fresh native published trade profiles across
the 243 dates are:

| Trade | EPE (EUR) | ENE (EUR) | PFE (EUR) |
| --- | ---: | ---: | ---: |
| `CCSwap` | 1,837,582 | 499,149 | 10,258,254 |
| `XCCY_Swap_EUR_USD` | 4,218,655 | 3,525,650 | 17,979,244 |
| `XCCY_Swap_EUR_USD_RESET` | 417,620 | 366,533 | 1,782,358 |

The netting-set profile maximum absolute differences are EUR 4,676,813 EPE,
EUR 3,901,633 ENE and EUR 23,023,853 PFE. Time-zero raw-cube ENE also differs
from native by EUR 790.14, EUR 19,732.29 and EUR 17,150.61 in trade order;
these are larger than storage or report rounding. INGOT's generated time-zero
marks still agree with its own deterministic source pricing within EUR
`3.73e-9`, which does not explain the native cube difference.

The comparison narrows the remaining issue to stochastic path/valuation
mechanics rather than report profile semantics or the FX expiry date. The
factor order and path count match the configured source; the remaining
covariance/measure, curve and product-path discrepancy is unresolved. No
tolerance was widened, no source output was fitted, and no native output was
used as a runtime input. CVA/DVA remain zero-MPOR diagnostics; full native XVA
parity is not established.
