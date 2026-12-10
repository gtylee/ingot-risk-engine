# Active CSA + MPOR on a mixed CCS/IRS book

> Historical scope note: this file records an earlier partial report slice.
> The ordinary CLI now emits native-shaped netting/trade XVA reports and the
> post-collateral net cube for the tested source-bounded active cash-CSA
> modes. Fresh mixed-book parity is in [active-mixed-csa-stress.md](active-mixed-csa-stress.md).

This slice applies the source-selected active EUR CSA to one mixed 32-trade
netting set after calibrated CCS/IRS path valuation. It reuses the existing
ORE symmetric stored-cube ledger; it does not introduce a separate collateral
engine or price trades inside the ledger.

## Raw-only setup

The test case is the native-valid 128-path `active-symmetric` stretch staged by
`tests/integration/novel_multicurrency/nastier_cases.py` at fixture commit
`42984265f5c8230d203ba012745ff7c05105c19e`. The selected ORE entrypoint is
`Examples/Case/Input/ore.xml`; its raw portfolio has 12 CCS and 20 IRS across
EUR/USD/GBP/CHF/JPY, assigned to the EUR-reporting `CPTY_A` netting set. The
source CSA uses asymmetric pay/receive thresholds EUR1.25m/EUR0.75m,
asymmetric pay/receive MTAs EUR100k/EUR200k, daily calls, and 2W MPOR. ORE's
`calculationType=Symmetric` is required. The candidate loads only those raw
files, rebuilds the market and paths, and has no access to native reports while
computing. The native ORE output is a separate comparison oracle.

The bridge rejects unsupported FVA, COLVA, MVA, KVA, CVA sensitivity, supplied
opening collateral, unsupported collateral/index/clock configurations, and
named DVA/FVA curves when their adjustment is not explicitly enabled. The
report slice contains the computed net exposure and CVA/DVA row only; it marks
unimplemented XVA fields `#N/A` rather than presenting them as zero. It does
not claim trade-level marginal allocation or a complete native output bundle.

## Independent native comparison

The checked-in native baseline is from the separately executed, fresh native
run documented in `nastier-five-currency-validation.md`. Its input hashes were
checked before and after execution; no native output is an INGOT input. The
source-derived candidate was rerun independently against the unchanged raw
entrypoint in the isolated INGOT worktree.

| Measure | INGOT | Native ORE | Difference |
|---|---:|---:|---:|
| Netting-set CVA | EUR21,128.849621 | EUR21,128.85 | < EUR0.01 (same report value) |
| Netting-set DVA | EUR0.00 | EUR0.00 | EUR0.00 |
| Basel EPE | EUR166,131.84 | EUR166,131.84 | EUR0.00 |
| Basel EEPE | EUR180,957.25 | EUR180,957.25 | EUR0.00 |
| Matched net exposure dates | 243 | 243 | — |
| Maximum EPE row difference | — | — | EUR0.01 |
| Maximum ENE row difference | — | — | EUR0.07 |
| Maximum PFE row difference | — | — | EUR0.00 |
| Maximum expected-collateral row difference | — | — | EUR0.01 |

The small profile residuals are at the cent level after native float-cube
storage and report rounding. This is evidence for this one named active
EUR-CSA case, not general multi-netting, multi-collateral-currency or full XVA
parity.

The source entrypoint generated `xva.csv` and
`exposure_nettingset_CPTY_A.csv` from the new report adapter. No trade XVA
allocations, full path-cube output, COLVA, or other funding/valuation
adjustments are claimed by this slice.

## Common publication and foreign-currency CSA extension

The 128-path same-currency case was rerun through the common CCS source run
and CLI manifest. The value remained EUR21,128.849621, and the manifest
published eight computed files including `xva_diagnostic.csv` and
`exposure_nettingset_CPTY_A_diagnostic.csv`. It correctly remained incomplete
because the native net cube, trade allocation and collateral side reports
are not yet implemented.

A separate raw-only 16-path variant of the same 32-trade source changed
the settlement CSA from EUR/EONIA to GBP/SONIA, including eligible GBP
collateral, explicitly configured GBP-SONIA simulation and aggregation
index and GBP aggregation FX currency. Separate native and INGOT copies
used identical raw inputs, no native outputs were consumed by INGOT.
The typed FX path carries GBP-to-EUR quotes and the same date/path/measure
identity as the collateral index fixings. Native calculator semantics use
base marks divided by CSA-to-base FX for daily margin calls and multiply
the settled foreign-currency account by FX before subtracting it from
the stored base cube. Native t0 initial account and lagged t0 FX-adjusted
margin call are retained; no extra numeraire conversion is introduced.

Both engines produced 243 net exposure dates. INGOT CVA EUR22,213.730823
matches native EUR22,213.73 to cents. Basel EPE/EEPE EUR163,423.96/195,444.24
match exactly; maximum date-level EPE/ENE/PFE/expected collateral report
differences are EUR0.03/0.07/0.00/0.03 respectively, and all four Basel
profile columns match. Foreign CSA needs one configured eligible currency
and the explicitly selected aggregation FX and remuneration index. This is
not a general multicurrency collateral choice or a full XVA publication
claim.

### Initial margin and other unsupported economic controls

The scoped CVA route rejects configured DIM, CSA ApplyInitialMargin, CSA
CalculateIMAmount/CalculateVMAmount, an opening collateral balances file,
flip-view XVA, full initial collateralisation, closeout-valued profiles,
double-precision cube requests, collateral floor adjustment requests and
CVA sensitivity before pathwise XVA computation. The native lowercase
`mporCashFlowMode` spelling is checked alongside the existing source spelling.
These controls are not represented by the validated Symmetric default-cube
ledger and are not silently omitted. The diagnostic result remains limited to
net exposure and CVA, with no native complete-XVA file claim.
