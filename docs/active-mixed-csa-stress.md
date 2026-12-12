# Mixed active CSA stress: ordinary report parity

> Evidence from the candidate based on `5dbffe6` plus source index identity,
> heterogeneous active collateral and native exposure precision fixes
> (`fd6ae37`, `55d6dad`, `701e508`). This is a bounded comparison, not a
> declaration of unrestricted ORE XVA or exercise parity.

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

| Portfolio | Paths | Raw marks | Max raw mark residual | Netting profile dates | Max profile residual | Ordinary CLI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16 swaps (8 local, 8 CCS incl. reset) | 4 | 5,200 | €0.0001 | 410 | €0.01 | complete; XVA and net cube match |
| 16 heterogeneous rates/FX | 4 | 5,200 | €0.0001 | 410 | €0.01 | complete; XVA and net cube match |
| Same heterogeneous | 16 | 20,752 | €0.001 | 410 | €0.01 | complete; XVA and net cube match |
| Same heterogeneous | 128 | 165,904 | €0.001 | 410 | €0.01 | complete; XVA and net cube match |

The heterogeneous book consists of six local IRS, four CCS including FX
reset, two deliverable FX forwards, two USD collars and two FRAs. Distinct
families price against the **same** calibrated rate/FX paths. The source's
full twelve-factor Sobol order is preserved; only trailing inactive equity
and commodity factors are omitted from the represented marginal.

All 197,056 raw rows match keys, dates, legal netting identities and native
float32 precision. The ordinary `xva.csv`, trade/netting exposure reports and
`netcube.csv` are now published. Net XVA rows match native CVA, DVA, FBA/FCA,
COLVA and collateral-floor amounts to cents. Active DVA and all six named
funding values were separately enabled on both the linear and CCS variants;
each matched native cents and produced nonzero DVA and funding. The 1,640
profile rows include EPE, ENE, PFE, ExpectedCollateral and Basel measures;
every metric differs by at most one cent. Pathwise netcube values match within
one float32 ULP plus CSV rounding. Every active agreement has nonzero
**future** collateral; inactive future collateral is zero.

| 128-path mixed agreement (currency of CSA) | Native max absolute future ExpectedCollateral (EUR) | Native CVA (EUR) | INGOT ordinary CVA (EUR) |
| --- | ---: | ---: | ---: |
| A-EUR-CSA (EUR) | 117,048.62 | 41.18 | 41.18 |
| A-USD-CSA (USD) | 293,528.02 | 121.33 | 121.33 |
| B-GBP-CSA (GBP) | 28,265.26 | 53.52 | 53.52 |
| B-EUR-CSA (EUR) | 342,462.58 | 339.89 | 339.89 |
| C-UNCOLLATERALISED (inactive) | 0.00 | 0.00 | 0.00 |

The paired runs completed in approximately 6–12 seconds per pair on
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

The source scope supports `allocationMethod=None` and static `Marginal` with
`calculationType=Symmetric`, `ActualDate`, `BothPay`, cash collateral, and
`firstMporCollateralAdjustment=N`. `None` allocation uses ORE semantics: net
XVA is reported at agreement level and trade allocated XVA is zero. A fresh
native Marginal comparison on both the linear mixed book and CCS swaps matched
trade `AllocatedEPE`/`AllocatedENE` and `AllocatedCVA`/`AllocatedDVA` to cents.
Alternate gap-flow modes remain unsupported by INGOT. The pinned native oracle
was separately run on both portfolios with pathwise flow storage enabled; its
net CVA moved substantially between `NonePay`, `WePay`, and `TheyPay` while
COLVA stayed unchanged. Those results confirm that the modes change exposure
economics and require the path-specific MPOR flow cube, which the ordinary
INGOT adapters do not yet consume. Supplied opening balances, initial margin,
sensitivity and dynamic credit also remain outside scope. `firstMporCollateralAdjustment=Y`
stays gated because the pinned native executable is not a stable reference
for that mode. General exercise + heterogeneous active-CSA books remain
unsupported; only the bounded recorded cash/physical Bermudan net in the
[historical exercise evidence](bermudan-historical-exercise-native.md) is
covered.

| Fresh pinned native oracle, 4 paths | `NonePay` CVA | `WePay` CVA | `TheyPay` CVA | COLVA in all modes |
| --- | ---: | ---: | ---: | ---: |
| Linear mixed book, A-EUR-CSA | 668.39 | 35,131.66 | 0.00 | 25.93 |
| CCS swaps, A-EUR-CSA | 661.52 | 35,891.30 | 0.00 | 19.64 |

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
