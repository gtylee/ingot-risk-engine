# Larger five-currency mixed swap stress

New portfolio generated from the pinned native Engine raw source at
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, independently executed using INGOT
`95cad322fd1502f5ff154e18df5e6adf84cea823` and separate native ORE executable
SHA256 `ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`.
The native runs start only after their INGOT counterpart has executed; all raw
files have identical pre/post hashes. No native output is an INGOT input.

The 32 trades comprise 12 funding CCS (six reset contracts with distinct
principal amounts, starts and exercise-free maturities) and 20 local fixed/Ibor
IRS (two near-offset pairs per currency). All five calibrated source currencies
are traded: EUR, USD, GBP, CHF and JPY. Staggered forward and spot starts,
3M/6M floating periods, 1–17 year terms, short/irregular stub maturities,
negative CHF fixed rates and JPY-billion local principals. The source
five-currency cross-asset market remains intact. The complete case uses
512 Sobol Brownian Bridge paths, seed 1597, 243 dates including t0, inactive CSA
and zero MPOR, one EUR-reporting legal netting set, EUR/USD funding CCS.

| Primary requested result | Fresh paired result |
|---|---:|
| Trades and first-leg notionals | 32 / EUR756,545,130.75 |
| Total NPV (EUR) | -4,091,075.053816 INGOT / -4,091,075.053815 native |
| NPV maximum base / local error | 0.000007 / 0.000008 |
| Cashflow keys / maximum base PV error | 1,723 / 0.000001467 |
| Additional-result keys / max numeric error | 1,004 / 0.00000795 |
| XVA | All 33 rows byte-identical |
| Net CVA (EUR) | 344,265.15 |
| Sum standalone trade CVA (EUR) | 3,087,669.67 |
| Netting CVA reduction | 88.85% |
| Basel EPE / EEPE (EUR) | 1,385,610.85 / 1,422,601.19 |
| Deflated gross vs net month-12 EPE (EUR) | 32,600,444.19 / 2,625,486.67 |
| Raw cube full keyed marks | 3,964,960 |
| Raw cube mean / max absolute error (EUR) | 0.0000102532 / 2 |
| Net cube full keyed marks | 123,905 |
| Net cube mean / max absolute error (EUR) | 0.0002310714 / 2 |
| Trade/net exposure profile rows | 7,776 / 243 |
| CLI wall time incl verbose reports | 151.79s INGOT / 68.71s native |

Both engines completed all requested analytics. DVA/FVA and other adjustments
were **not requested**, so their zero fields are not positive support.
The largest raw EUR2 mark difference is at roughly -EUR17.684m (one float32
unit). All but one raw mark satisfy the per-value float32 unit plus serialization
bound. The sole larger relative residual is a near-cancellation value
790.8555 vs 790.8551, on Funding-USD-03, date index139/sample300; absolute
error 0.0004 EUR, 0.000238 beyond the usual ULP/CSV bound. It is retained as
one specific documented keyed residual, not a generally loosened tolerance.
All net cube errors satisfy the observed constituent raw errors plus native
net storage rounding. Trade exposure reports differ by at most one integer
euro; net EPE/EEPE/Basel at most one cent and net PFE at most three cents
(at EUR19.26m). The keyed comparator is independent of row order.

Three cashflow amounts differ by one 4-decimal reporting unit. Twenty-two
FX-linked coupon `fixingValue` cells differ at most 0.0000354126 in rate
(0.354126bp) because ORE's wrapped floating coupon uses the full index fixing
rather than the at-par coupon-rate-minus-spread diagnostic (pinned
`cashflowutils.cpp`). Effective coupon and amount agree on each affected row;
the specific report-field residuals are recorded and bounded in the test, not
treated as economic cashflow deviations.

## Explicit native-valid stretch variants (128 paths, same raw source)

| Stretch | INGOT receipt | Fresh native evidence |
|---|---|---|
| Five legal netting agreements across three counterparties | Full deterministic, simulation and XVA manifest complete; all 37 XVA rows byte-identical | Five nets EUR106,605.39 / 381,031.54 / 102,788.62 / 23,038.18 / 0 CVA; complete 991,264 raw and 154,885 net marks |
| EUR/GBP, EUR/CHF and EUR/JPY funding crosses added | Complete manifest; all 33 XVA rows and cashflows reconciled | All 32 trades priced, net CVA EUR751,633.95; complete 991,264 raw and 30,977 net marks |
| Active EUR CSA, thresholds pay/receive EUR1.25m/0.75m, MTA EUR100k/200k, 2W MPOR | Deterministic complete; explicit inactive CSA/zero MPOR bound | Symmetric source-style XVA completes net CVA EUR21,128.85 (standalone CVA sum EUR3,012,970.77; netting + collateral effect), nonzero collateral profiles and full cube |

Native origin of `calculationType=Symmetric` is
`Examples/ExposureWithCollateral/Input/ore_mpor.xml`. An initial active
variant inherited NoLag with no closeout grid: native exited 0 but logged a
failed XVA analytic and omitted its report. This was caught and the fresh
Symmetric raw configuration rerun in both engines, not mistaken for success.
The remaining negative scope results are not candidate XVA evidence. Note that changing
sample count means the 128-path active value cannot be directly compared
against the 512-path unsecured value as a collateral-only effect.

The four initial independent raw CLI pairs were run and the committed
validators executed on their output files, including all cube coordinates.
This avoids a redundant multi-minute rerun on the same machine; opt-in
tests regenerate and reproduce all four cases from pinned source. No
production code or native output data appears in this fixture-only commit.

```bash
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/pinned/ORE \
  INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine PYTHONPATH=src \
  python -m pytest -o addopts='' -q -s \
  tests/integration/novel_multicurrency/test_nastier_swap_book.py
```


## Five independent netting agreements now supported

The source binder resolves netting-set membership independently from the
credit counterparty. Two legal agreements under the same obligor share its
source credit curve, never offset exposure across agreements. All trades are
priced on one configured simulation stream and deflated once before float32
cube storage. The generic exposure and ORE XVA serializers then consume all
five assigned netting groups, their own contract maturities and selected
credit curves. No own obligor is invented when the XML omits one.

A candidate run on all 13 hash-identical raw inputs against the fresh
multiple-netting native capture produced a complete manifest, 32 ordinary
NPVs, 1,723 cashflows and byte-identical XVA.csv (37 rows). The five net CVAs
are 106,605.39, 381,031.54, 102,788.62, 23,038.18 and 0 EUR. All 991,264 raw
and 154,885 net cube values compare within one native float32 ULP plus
printed rounding and constituent errors; maxima are EUR1, with mean
absolute errors EUR0.0000111144 and EUR0.0000481073 respectively.
All 5 x 243 net and 32 x 243 trade exposure rows and inactive side reports
are compared. One EPE cell for CPTY_B_ALT on 2023-10-05 differs by 2 cents
(133,792.88 vs 133,792.86); all other report cells use the prior bounds.
The active-CSA variant remains a separate capability boundary.


## Configured CCS currencies

The same raw source now supports alternate funding currency contracts:
EUR/GBP, EUR/CHF and EUR/JPY alongside EUR/USD. The deterministic adapter
uses the actual role's discount curve for each leg, the named projection
index and explicit source FX quote direction. Reset notionals use the
selected index's settlement date and two source curve discount ratios,
independent of the reporting currency. The raw market-selection contract is
revalidated rather than assuming a single USD projection object or curve ID.
Result units and source lineages use the selected reporting base throughout.

The 32-trade alternate-pair native comparison reconciles all 32 NPVs, 1,660
cashflows, 1,004 additional result cells and byte-identical 33-row XVA.csv.
Net CVA is EUR751,633.95. All 991,264 raw and 30,977 net cube coordinates agree
within native float32 ULP, CSV rounding and constituent error. Raw maximum
difference EUR1 (MAE EUR0.0000136693); net maximum difference EUR2
(MAE EUR0.000277309). One PFE cell on 2030-08-05 differs EUR0.50 on EUR60.15m,
well below one float32 ULP; the test binds the exception to that one date.
All other profile cells retain their preceding bounds. These are vanilla
pair crossings on an existing configured five-currency model, not a claim
of unvalidated model currencies or unsupported CCS contract terms.

## Explicit native source boundaries

The inactive CCS XVA adapter is CVA-only. Native ORE can compute own-credit
DVA and funding adjustments merely from configured names, even if the
nominal analytic flags are N. Mutated raw native cases with
`dvaName=BANK` and the named borrowing/lending curves each produce nonzero
adjustments. INGOT now rejects these names explicitly instead of claiming
CVA-only parity with an incomplete XVA report.

All CCS and same-currency swap marks consume the shared native CSV fixing
cutoff. Implied-today Y ignores a raw valuation-date observation, N with an
actual valuation-date observation or a specified cutoff is rejected until
all calibration helpers bind those fixings. Earlier historical observations
are retained. The raw Y mutation matches ordinary and XVA reports against
an independent fresh native run; the valid native N mutation is explicitly
unsupported with no published XVA. A typed synthetic rate/FX reset test
also checks that ORE-style fixing updates do not freeze an as-of observation
after the first scenario date. Explicitly resolved API as-of policy remains
unchanged.

### Inactive foreign collateral currency is inert

The pinned native NettingSetDefinition::fromXML reads CSADetails only when
ActiveCSAFlag is true. For the bounded unsecured zero-MPOR route, retain the
explicit zero-MPOR and source shape checks but do not interpret the stored
collateral currency or remuneration index as the reporting currency.

A fresh raw-only counterfactual used four trades, three legal netting sets
(two sharing a counterparty), 64 Sobol paths, 243 dates and seed 137. The
only difference between native runs was the disabled CSA's currency/index:
USD/FedFunds and GBP/SONIA instead of EUR/EONIA in two agreements. All 24
economic CSVs were byte-identical (excluding the two timing reports).
INGOT on the mutated inputs independently produced all seven XVA rows
byte-identical; 61,956 raw and 46,467 net cube keys matched within one
native float32 ULP plus CSV rounding, maximum difference 0.0039 in base
currency. The explicit active-CSA guard is unchanged.
