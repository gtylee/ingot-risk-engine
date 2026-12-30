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
| BothPay / NonePay / WePay / TheyPay | ActualDate, NoLag, stored signed flows, EUR reporting, EUR daily bilateral cash, zero thresholds/MTA | All xva.csv rows and selected exposure rows around opening, reset and maturity; BothPay's reset trade default and closeout marks |
| StickyPairNone | StickyDate, NoLag, NonePay, no stored signed flows, EUR cash, zero thresholds/MTA | Same, including its separate reset trade closeout witness |
| EURTerms | ActualDate, NoLag, BothPay, EUR cash, pay/receive thresholds 100k/250k and MTA 15k/30k | Same aggregate report rows; four first-future VM samples and one path at four later nodes |
| USDZero / USDHigh | ActualDate, NoLag, BothPay, USD FedFunds collateral on EUR reporting, zero thresholds; zero versus 250k bilateral USD MTA | Same aggregate and pathwise VM coordinates, including the delayed high-MTA posting |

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

The additional sparse cells were selected from the 30 December native refresh
after rechecking the exact input hashes and the pinned executable and revision.
The January and February 2017 nodes bracket the 6 February reset/coupon:
sample 1 of the reset trade retains both the default and closeout cube depths.
The 5 January/5 February 2018 nodes bracket a path-0 balance adjustment in
the 250k USD MTA case (−855,844.44 to −1,079,391.85 EUR); the zero-MTA
control is already −970,974.80 at the January node. The last pre-maturity
node (7 February 2022), first post-maturity node and final grid node witness
the disappearance of exposure and collateral, rather than only the opening
profile. The ordinary CI test alters one checked cell after each of the reset,
MTA and post-maturity controls and verifies all three changes are caught.

The frozen report comparison permits one last displayed unit (one cent for
monetary fields, one millionth for time), except selected post-maturity
zeros must remain zero. The reset trade marks permit one float32 ULP plus
the four-decimal display unit. The direct native trace comparison uses the
same half-cent tolerance as the full differential test. These are bounded
witnesses, not all-date report parity or general collateral support.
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
and select `-k refresh_check_native`. Refresh verifies the recorded binary
SHA-256 before launching ORE and rejects other builds, including a differently
built binary at the same source revision. The fixture is not rewritten by
this test; a changed record requires deliberate review of provenance and results.
Linux CI is the independent cross-platform gate, not a substitute for the
native refresh.
