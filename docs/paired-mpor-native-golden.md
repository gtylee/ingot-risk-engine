# Frozen native evidence: paired closeout and collateral

This is an always-on **recorded differential regression**, not a fresh native
comparison. The ordinary XML CLI runs from input files only. CI stages the
existing hash-verified public ORE raw source corpus and does not need an ORE
executable. Reference values live outside the input tree in
`tests/oracle_records/paired_mpor_native.json`. Every case XML file and shared
public input used by the case has its SHA-256 recorded; unchanged case files
are shared with BothPay to avoid eight copies of the same configuration.

The recorded values are from independent native runs at local ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, the macOS ARM64 executable
with SHA-256 `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.
The common raw inputs are byte-identical to the committed public ORE source
manifest's ancestor `0b2fc17a0baa908f883808edb7b250f8c262d783`.
Signed-flow and StickyDate results were recorded on 27 December 2026; the
directional terms and USD collateral variants were recorded on 29 December.
No native transports or report files are supplied to the candidate.

| Case | Numerical scope | Witness |
|---|---|---|
| BothPay / NonePay / WePay / TheyPay | ActualDate, NoLag, stored signed flows, EUR reporting, EUR daily bilateral cash, zero thresholds/MTA | All xva.csv rows, initial and first future exposure rows |
| StickyPairNone | StickyDate, NoLag, NonePay, no stored signed flows, EUR cash, zero thresholds/MTA | Same |
| EURTerms | ActualDate, NoLag, BothPay, EUR cash, pay/receive thresholds 100k/250k and MTA 15k/30k | Same, plus four first-future settled VM paths |
| USDZero / USDHigh | ActualDate, NoLag, BothPay, USD FedFunds collateral on EUR reporting, zero thresholds; zero versus 250k bilateral USD MTA | Same, plus four first-future settled VM paths |

All cases use seed 137, four paths, a monthly 242-point grid and two-week
closeout lag. The three-trade portfolio includes an EUR IRS and reset and
non-reset CCS; the signed-flow variants shorten one leg to discriminate the
cashflow modes. For the older signed-flow and StickyDate fixtures the same explicit NPV
analytic used in the full differential tests is added to select the ordinary
CLI; the optional native refresh checks the recorded values with this exact
entrypoint. The source config in each case, rather than the example name,
defines its terms. The native trace date index 0 is the first future VM row,
not the t0 display row. The first path changes from −618,011.84 to
−543,446.34 EUR when bilateral MTA changes on the USD variants.

The frozen report comparison permits one last displayed unit (one cent for
monetary fields, one millionth for time). The direct native trace comparison
uses the same half-cent tolerance as the full differential test. These are
bounded witnesses, not all-date report parity or general collateral support.
The historical full native tests remain unchanged and compare all nine
published XVA reports (raw cube grouped by trade) and additional path/cube
evidence for their supported scope. Non-daily or multiple CSA, independent
amount, nonzero remuneration spreads, and foreign-currency StickyDate are
not established by this record.

To run the frozen gate locally, stage the pinned public raw source corpus
with `scripts/stage_test_sources.py`, then set `INGOT_TEST_SOURCE_ROOT` and
run `python -m pytest tests/integration/test_paired_mpor_native_golden.py`.
To separately check the frozen record against a newly executed native oracle,
also set `INGOT_STANDALONE_CCS_ORE_BIN` to a verified pinned executable
and select `-k refresh_check_native`. The fixture is not rewritten by this
test; a changed record requires deliberate review of provenance and results.
Linux CI is the independent cross-platform gate, not a substitute for the
native refresh.
