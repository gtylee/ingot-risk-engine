# Mixed active CSA stress: scoped native economic comparison

> Evidence from the candidate based on `5dbffe6` plus source index identity,
> heterogeneous active collateral and native exposure precision fixes
> (`fd6ae37`, `55d6dad`, `701e508`). This is a bounded comparison, not a
> declaration of full ORE XVA or exercise parity.

The independent fixture derives new trades from pinned ORE source templates
and keeps the genuine shared market quotes, curve definitions, conventions
and pricing engines. No native output enters INGOT's runtime. The candidate
runs first on a clean raw-only tree; fresh native ORE runs separately on an
identical raw tree, with all hashes checked before and after both runs.

The books use five model currencies (EUR, USD, GBP, CHF, JPY), three credit
obligors and five legal netting agreements. Four CSAs are active: two EUR,
one USD/FedFunds and one GBP/SONIA, with directional thresholds/MTA, daily
cash margin and 7- or 14-calendar-day MPOR. The fifth agreement is inactive.
The source selects legacy ORE Symmetric/ActualDate, depth-one stored marks.
This is the lagged collateral ledger, **not** a claim for the distinct
gap-closeout or stored-flow MPOR mode. Posted and received collateral accrue
the selected scenario index with nonzero asymmetric remuneration spreads.
Residual notionals are genuinely asymmetric; one economically offsetting
IRS pair is separated across two legal agreements. Small-book thresholds
were selected before the comparison to make future margin calls meaningful.

## Paired results (seed 2939, 81 quarterly future observations plus t0)

| Portfolio | Paths | Raw marks | Max raw mark residual | Netting profile dates | Max profile residual | Native net CVA |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16 swaps (8 local, 8 CCS incl. reset) | 4 | 5,200 | €0.0001 | 410 | €0.01 | 5/5 exact cents |
| 16 heterogeneous rates/FX | 4 | 5,200 | €0.0001 | 410 | €0.01 | 5/5 exact cents |
| Same heterogeneous | 16 | 20,752 | €0.001 | 410 | €0.01 | 5/5 exact cents |
| Same heterogeneous | 128 | 165,904 | €0.001 | 410 | €0.01 | 5/5 exact cents |

The heterogeneous book consists of six local IRS, four CCS including FX
reset, two deliverable FX forwards, two USD collars and two FRAs. Distinct
families price against the **same** calibrated rate/FX paths. The source's
full twelve-factor Sobol order is preserved; only trailing inactive equity
and commodity factors are omitted from the represented marginal.

All 197,056 raw rows match keys, dates, legal netting identities and native
float32 precision. All 64 ordinary trade NPVs match within 2.1 micro-units and
1,210 cashflow row identities and values match the explicit formatting
bounds. The 1,640 profile rows include EPE, ENE, PFE, ExpectedCollateral and
all Basel measures; every metric differs by at most one cent. The reported
expected collateral matches exactly at cent precision. Every active agreement
has nonzero **future** collateral, not merely the native report's t0 legacy
value; inactive future collateral is zero.

| 128-path mixed agreement (currency of CSA) | Native max absolute future ExpectedCollateral (EUR) | Native CVA (EUR) | INGOT diagnostic CVA (EUR) |
| --- | ---: | ---: | ---: |
| A-EUR-CSA (EUR) | 117,048.62 | 41.18 | 41.18 |
| A-USD-CSA (USD) | 293,528.02 | 121.33 | 121.33 |
| B-GBP-CSA (GBP) | 28,265.26 | 53.52 | 53.52 |
| B-EUR-CSA (EUR) | 342,462.58 | 339.89 | 339.89 |
| C-UNCOLLATERALISED (inactive) | 0.00 | 0.00 | 0.00 |

The four paired runs completed in approximately 6–12 seconds per pair on
the local Mac Studio; this is correctness evidence, not a controlled
performance benchmark. The actual 5-test native suite completed in 41.66s.

Initially the USD remuneration lookup uppercased the exact configured
`USD-FedFunds` projection key. The repair resolves a unique canonical name
to the actual selected market key and rejects ambiguous duplicates. The
linear source extension reuses the existing Symmetric collateral ledger
over the common stored cube. A separate two-cent display discrepancy on
large t0 EPE was corrected at the existing native float32 exposure-report
precision, without changing collateral, PFE or Basel arithmetic.

## Explicit boundaries

All four supported candidate CLI runs report **partial**, intentionally.
They publish ordinary NPV/cashflows, simulation and raw trade cube plus
scoped `exposure_nettingset_*_diagnostic.csv` and `xva_diagnostic.csv`.
Active native net cube, native trade allocation and collateral side reports
are not yet published. Uncomputed adjustments are `#N/A`, not invented
zero values. CVA is the only requested/represented adjustment; named own
credit/funding, active risk/sensitivity, initial margin and unsupported
MPOR modes fail closed. Existing inactive-CSA native output remains separate.

A 32-trade exercise stretch is also genuine native-valid: 18 swaps, four
FX forwards, four collars, two FRAs, two Bermudan swaptions and two callable
swaps with broken-coupon exercise, notice and percentage fees. Fresh native
ORE priced every trade and 5 netting agreements at 4 paths, with all four
active agreements' future collateral nonzero (up to EUR512,523.17). The
candidate does **not** compose this combined exercise + heterogeneous active
CSA book; it exits incomplete without writing a plausible native XVA or
path cube. The test records the known capability boundary, not a parity pass.

## Reproduction

The independent generator and hard numerical gates are in
`tests/integration/novel_multicurrency/active_mixed_stress_cases.py` and
`test_active_mixed_stress.py`. On a machine with the pinned raw ORE examples
and native executable, run the opt-in comparison:

```sh
INGOT_NATIVE_ORACLE=1 python -m pytest -q -s tests/integration/novel_multicurrency/test_active_mixed_stress.py
```

The fixture copies only raw inputs. Native reports are not committed or
available to production computation.
