# Original Exposure CCS XVA diagnostic

`ingot.adapters.report_inputs.exposure_ccs_xva.build_original_exposure_ccs_xva`
resolves the unchanged `ore_ccs.xml`, fits its configured IR and FX baskets,
uses the configured simulation sample count, seed, factor order and date grid,
and returns an identity-bound raw and numeraire-deflated trade cube. The
current source config generates 1,000 paths on the monthly grid. Future cube
marks follow the pinned ORE float-backed cube storage; time zero remains
binary64. The original source pricing NPV is checked per trade at time zero
with the existing one-cent regression bound. The path IDs, count and model
inputs match the configured run contract; the generated path stream is
`ql-sobol-bridge-steps-joekuo-d7-v1`, so this does not claim native Sobol draw
sequence identity.

Exposure profiles are aggregated through the shared `TradeMarkCube`, netting,
credit, and closeout APIs. Credit survival and recovery values come from the
source-selected default curves and quote rows. The closeout is deflated by the
same LGM numeraire exactly once, with default probability increments indexed
on the default-date axis. The resulting exposure and netting-level XVA reports
use the shared report renderers.

The supported source route has one netting set, an inactive EUR CSA and zero
MPOR. Therefore each default and closeout date is the same exact monthly grid
date; no settlement cashflow lies in a closeout gap, so the signed paid-flow
ledger is empty. Off-grid payment dates remain handled in the conditional
marks: a flow contributes while its payment date is after the valuation date
and is excluded at the first later grid date. Active collateral, non-zero
MPOR, multiple netting sets, unsupported analytics, and other source roles
fail closed.

The run status is `DIAGNOSTIC_NOT_NATIVE_PARITY`. The pinned input checkout
contains committed per-trade expected exposure profiles at
`Examples/Exposure/ExpectedOutput/ccs` (reference checkout
`fa5b54bbf37bbab70911747bf73e556dae65d530`). The runner was compared against
those three files on all 243 dates. They do not include a raw cube, netting
profile, or XVA report, and are not treated as a complete fresh native run.

The observed profile differences are material, so the result remains
diagnostic and no tolerance is inferred from this comparison. Maximum absolute
differences, in EUR, were:

| Trade | EPE | ENE | PFE |
| --- | ---: | ---: | ---: |
| `CCSwap` | 954,573.68 | 580,670.96 | 8,142,218 |
| `XCCY_Swap_EUR_USD` | 3,563,525.57 | 1,898,002.82 | 23,983,124 |
| `XCCY_Swap_EUR_USD_RESET` | 816,116.90 | 736,824.99 | 2,647,645 |

The first-date ENE differences are also nonzero: +EUR 790.14, +EUR
19,732.29, and +EUR 17,150.61 in the trade order shown above. These cannot be
explained by report rounding. The generated LGM path marks do agree with the
same run's deterministic source pricing at time zero within EUR
`3.73e-9`; that internal check does not establish agreement with the committed
expected profiles. The pathwise profile and XVA discrepancies remain open and
are not attributed to a specific cause here. No saved raw cube or XVA baseline
is available for a closer decomposition, and this runner does not invoke the
ORE executable.

DVA is calculated as a credit diagnostic from the selected BANK curve, but
the original CCS XML requests CVA only. Neither DVA nor the generated CVA has
a saved CCS XVA reference for comparison.
