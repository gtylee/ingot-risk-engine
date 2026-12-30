# Original Exposure CCS CLI publication

The ordinary CLI selects the bounded raw-swap exposure route when the source
portfolio contains a multi-currency swap and active NPV, simulation and XVA
analytics. The deterministic and simulated markets are constructed from
unchanged XML, quotes and historical fixings, not from saved ORE reports. The
source adapter validates its supported inactive-CSA, CVA-only contract.

The following is the original source-publication receipt. Current eligible
swap books also support explicit [lean output controls](cli-compatibility.md#lean-ccs-containing-swap-reports)
and optional CPU Torch forward evaluation. Those do not widen the original
calibration, CSA or side-report acceptance scope.

## Raw-only exercise

Stage the original Exposure CCS case's raw Input files and its referenced
shared Input files in a new directory, without copying any native Output
files. From an installed INGOT environment, run:

```sh
ingot /path/to/Examples/Exposure/Input/ore_ccs.xml
```

The CLI publishes NPV, additional results, cashflows, native sparse simulation
cube, aggregation scenario data, dense raw and netting cube CSVs, trade/netting
exposure profiles, and XVA CSV. The two simulation intermediates use gzip
transport; the independently saved native build wrote the same text format
without compression despite the .gz suffix.

The overall request remains **incomplete** because full-market curves and
today's-market calibration reports are not implemented for every requested
recipe. The historical run returned 255. The current original-report
dispatcher returns 0 when core analytics are complete, and keeps the
supplemental blockers in the manifest. At `2c358dd0`, an eight-path raw-only
copy of the original case returned 0 with `complete: false` and
`core_analytics_complete: true`; NPV, flows, simulation and XVA were complete,
curves unsupported and calibration partial. See
[completion semantics](cli-compatibility.md#interpreting-completion). Diagnostic DVA is not part of original CVA-only
output; native inactive fields remain zero or N/A as appropriate.

## Independent output comparison

One thousand paths, 242 future dates, three trades. Reference: independently
saved native Exposure CCS output, not accessible to the raw-only run.
Report column names, row counts, and key ordering match on the following:

| Artifact | Rows | Maximum absolute numerical difference |
|---|---:|---:|
| NPV | 3 | 2.20e-5 |
| Cashflows | 226 | PV 3.83e-6; amount 1e-4; fixing 5.86e-7 |
| Additional results | 94 | 2.16e-5 |
| Raw cube | 726,003 | 4 (float32 stored marks) |
| Net cube | 242,001 | 4 (float32 stored marks) |
| Sparse serialized cube | 478,003 | 4, RMSE 0.01013 |
| Dense aggregation scenario data | 1,210,000 | 3.81e-10, RMSE 4.90e-12 |
| Three trade exposures | 729 | 1 (integer reporting units) |
| Netting exposure | 243 | 0.01 |
| XVA | 4 | Byte-identical |

Both simulation text artifacts have exactly equal metadata (including the
source-resolved scenario-generator XML) and ordered row keys. CVA is
€210,959.66 at netting-set level and €87,265.72, €195,456.61 and €10,511.64
at trade level. Trade CVAs are standalone, so need not sum to netted CVA.

ORE's Swap::build sets ISDA taxonomy before classifying leg currencies.
The native report wire label is therefore IR Swap on the initial build,
even though the pricing engine product is CrossCurrencySwap. Likewise,
native index labels use the QuantLib index name rather than the ORE
source identifier. Preserve the report convention without changing the
contract or pricing classification.

This is scoped economic/rounded report reconciliation, not a claim of
byte-identical cube files or complete original-entrypoint parity.

## Fresh native regression

`tests/integration/test_exposure_active_model_paths.py::test_original_ccs_cli_matches_fresh_native_pathwise_outputs`
copies the staged raw source files into separate candidate and native
directories, verifies their file hashes, runs the user-facing Python CLI and
the pinned native ORE executable, and compares keyed reports. Run it with
`INGOT_NATIVE_ORACLE=1` and `INGOT_ORE_EXECUTABLE` set to the pinned executable.
This historical regression compared the supported files despite unavailable
curves and today's-market calibration reports. Its old exit-255 assertion
needs to be brought in line with the current core-complete success contract
before treating a fresh run as a gate; the economic tolerances remain
unchanged.

The fresh run found three keyed NPV rows with maximum absolute difference
`1.90e-5`; all 726,003 ordered rawcube rows were within one float32 ULP plus
`0.000101` serialization tolerance (maximum absolute difference 4); and the
four-row XVA CSV was byte-identical. The native run completed successfully.
The regression is independent of the saved-output receipt above.

## Reusable native inactive-CSA output contract

The source adapter binds a `NativeInactiveCsaXvaReportInputs` from
`ingot.reports.native_exposure_xva`. It contains the once-deflated stored
trade cube, exact netting assignments, a typed per-trade and per-netting
credit book, independently resolved maturities, and the report discount
factors and provenance.
`render_native_inactive_csa_xva_reports` produces the same wire files
irrespective of trade type.

The effective active adjustment set includes any computed amounts
produced due to the source's own obligor or funding-curve configuration,
even if the nominal analytic XML flag is disabled. The calculation policy in
`ingot.exposure.ore_credit` first stores EPE/ENE at the selected float or double
cube precision, then integrates the stored endpoints against the credit curves.
It retains the original wider profile for the independent Basel and PFE
calculations. This follows ORE's `ExposureCalculator` and
`NettedExposureCalculator` cube writes and `StaticCreditXvaCalculator` cube
reads. Neither CSV rounding nor a second discount factor enters credit
integration. The report writer consumes the resulting CVA/DVA, including
calculated marginal allocation where requested, without reintegrating credit.
Every effective funding adjustment must be explicitly supplied for each
applicable trade and netting set; missing active values are rejected.

## XVA-only replay from saved native cubes

For the scoped EUR-base, inactive-CSA mixed swap book, keep the simulation
analytic and its configuration reference but set its `active` flag to `N`.
Enable only XVA, using `cubeFile` and `scenarioFile` to name the two saved
native ORE transport files in the configured **output** directory. Ingot
validates the cube coordinates, portfolio IDs, generator metadata and
numeraire axis, then uses the saved deflated trade marks without rerunning
simulation. The manifest records input file hashes. Active CSA, funding and
other unverified controls are refused.

The pinned native reloader zeroes the first saved scenario value when it
re-exports the file. The witness field is EUR-EONIA at the first date and
sample; that value is not used by this inactive-CSA calculation. Ingot
preserves both source files unchanged, even if the previous generation
owned them as simulation outputs. Neither reports nor the effective CLI
log may replace a replay input. The three-trade, 64-path native
witness reproduced all four trade/net exposure reports, XVA, and both
requested cube CSVs, including a separate positive-DVA run. The CLI
reports the request as incomplete (exit 255) after publishing the computed
reports because native supplemental reports and the scenario re-export
are not implemented.

### Active two-week cash CSA replay

The saved-cube route also supports one bilateral same-currency cash agreement
with daily calls and posts, zero thresholds, minimum transfers, independent
amount and spreads, and `Symmetric` two-week MPOR on the native ActualDate
stored-default grid. It selects the source CSA overnight index from the
scenario keys and feeds the archived rates and numeraires to the existing
collateral ledger. It does not calibrate or regenerate paths, and does not
erase the first archived fixing to mirror the pinned ORE reload defect.

On the 64-path three-trade witness (native CVA €6.37 and DVA €29.87), the
nine supported reports matched both native in-memory and the single-cell
restored reload, including the collateral ledger and both cube CSVs. Stock
native reload zeroed the first EUR-EONIA value and moved one pathwise net mark
by €64.22. This mode keeps the raw producer inputs untouched and still reports
incomplete supplemental publication. Foreign collateral, alternate margin
timing and gap flows, and supplied opening balances remain outside scope.

## Exposure profile file selection

The pinned ORE defaults both XVA exposure profile flags to on. The CCS
adapter accepts the pinned Boolean vocabulary; an omitted or empty flag
uses its default. `exposureProfiles=N` omits the netting exposure and
the inactive-CSA COLVA/CVA-sensitivity companion CSVs; independently,
`exposureProfilesByTrade=N` omits the trade exposure CSVs. Neither
changes the XVA rows, including their Basel fields, or the enabled cube
reports. This does not add support for turning off CVA or enabling
other XVA calculations.

### File-backed MPOR payment modes

The same active CSA replay also supports ORE's ActualDate, regular-grid
`storeFlows=Y` format without a separate closeout grid. Depth zero is the
deflated default PV; depths one and two are the already-deflated positive
and negative gap cashflows. Net the two flow directions separately, add only
the selected directions to the post-VM exposure, and do not change VM
settlement, trade exposure or collateral remuneration. `BothPay` adds
neither, `NonePay` adds both, `WePay` adds positive, and `TheyPay` adds negative.
A missing or misdeclared flow cube, or one with inconsistent signs, is rejected
instead of treating unpaid flows as zero. The original three-depth raw
cube CSV remains dense, including zero flow entries.

Pinned ORE and Ingot used one four-path CCS/IRS trade cube and identical
scenario coordinates (the native scratch input contains only the padding
line needed to avoid losing its first rate). All nine supported financial
reports matched per mode:

| Mode | CVA (EUR) | DVA (EUR) |
|---|---:|---:|
| BothPay | 0.54 | 30.54 |
| NonePay | 998.30 | 1,864.45 |
| WePay | 11,396.40 | 22.18 |
| TheyPay | 0.35 | 18,918.33 |

This is a replay capability, not gap cashflow generation by Ingot. Separate
closeout grids, StickyDate semantics and broader collateral terms remain
outside the validated scope.

#### Directional terms and asymmetric exposure treatment

Saved regular-grid EUR replay also accepts separate pay/receive thresholds
and minimum transfer amounts, with `Symmetric`, `AsymmetricCVA` or
`AsymmetricDVA` exposure treatment. The active agreement remains bilateral,
with daily calls and posts, a two-week MPOR, and zero independent amount and
remuneration spreads. The engine still refuses unsupported inputs instead
of applying symmetric defaults.

A native four-path, three-trade `NonePay` replay with pay/receive thresholds
of €100,000/€250,000 and minimum transfers of €15,000/€30,000 matched all
nine financial CSVs in each mode:

| Treatment | CVA (EUR) | DVA (EUR) |
|---|---:|---:|
| Symmetric | 3,410.27 | 4,321.90 |
| AsymmetricCVA | 3,414.49 | 4,316.21 |
| AsymmetricDVA | 3,408.95 | 4,321.39 |

The cube and scenario inputs remained unchanged. This validates saved replay
on this grid only, not general directional CSA support in source-generated
simulation or complete publication of all native diagnostics.
