# Bounded streamed paired CSA profiles

This adds finite, nonnegative directional threshold and MTA amounts to the
existing ActualDate NoLag paired streaming admission. The path shape, calendar,
process, trade, key and currency caps are unchanged. Only one active bilateral
daily EUR-reporting netting set, 2W MPOR, fixed zero IA and zero remuneration
spreads are admitted. The supported collateral/rate pairs remain EUR/EUR-EONIA
and USD/USD-FedFunds, with eligible collateral exactly equal to CSA currency.
Negative or nonfinite amounts refuse before production. Amounts are not
restricted to the examples below:

| Profile | Collateral | Remuneration | Pay / receive thresholds | Pay / receive MTA |
|---|---|---|---:|---:|
| EURTerms | EUR | EUR-EONIA | 100k / 250k EUR | 15k / 30k EUR |
| USDZero | USD | USD-FedFunds | 0 / 0 USD | 0 / 0 USD |
| USDHigh | USD | USD-FedFunds | 0 / 0 USD | 250k / 250k USD |

The table values were the original witnesses. The new small independent native
cases also exercised EUR 80k/180k thresholds with 12k/24k MTAs and USD
175k/225k directional MTAs. The USD cases retain the full five model currencies and the input market's required curve
selection, while their output aggregation selection contains only
`(0, USD-FedFunds)`, `(1, USD)`, and `(2, "")`; this stays below the five-key
ceiling. The EUR case retains the original five keys.

## Full-grid evidence

Evidence was generated on 30 December 2026 from the existing signed WePay
source: 242 monthly valuation dates, 2,048 paths, three trades, seed 137,
485 union dates including as-of, and 495,616 settled collateral coordinates
per profile. The full-grid source tree was `b89ac842e56c7551818a030e833753fecf0d0fc4`
(tree `4e9e66399b723b026010f3033cf61d705d629c66`). The public ORE input corpus
was staged from commit `0b2fc17a0baa908f883808edb7b250f8c262d783`; the source
receipt manifest SHA-256 was
`a2c47511d8da0a3281c018c8e5f19340225559a8e102c615a44f495667148f79`.
Native ORE was source revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`,
executable SHA-256
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.

For each profile, the installed-wheel ordinary CLI streamed result was compared
with an isolated full-width ordinary Ingot reference. The reference used the
same producer and pricing path with a test-only override of its materialized
aggregation cell limit (5,000,000); this does not relax a production cap. The
settled collateral arrays were exactly equal on all 495,616 cells and all 12
requested output files were byte-identical in every profile. These are the
same 12 files listed in `paired-streamed-population.md`.

Fresh pinned ORE producers were checked by both process result and `ORE done.`
in their output log. Direct Ingot and compact Ingot had equal bytes for NPV,
XVA (including CVA and DVA), CVA sensitivity, netting exposure, and all three
trade exposure reports in all three cases. Native XVA and exposure report bytes
also matched these Ingot outputs. Native cube, scenario-data, raw/net cube, and
COLVA bytes differed; they are not claimed as exact native parity.

The native log prints settled VM to cents. Compared over all 495,616 cells,
absolute differences were:

| Profile | Mean abs EUR | 99th percentile EUR | Max EUR | Cells > 0.01 EUR | Cells > 0.05 EUR |
|---|---:|---:|---:|---:|---:|
| EURTerms | 0.0004844 | 0.004738 | 0.05927 | 9 | 2 |
| USDZero | 0.0007447 | 0.005000 | 0.06625 | 16 | 1 |
| USDHigh | 0.0007323 | 0.004829 | 0.06570 | 6 | 2 |

These measured differences are preserved rather than hidden behind a new
tolerance. They are small relative to the positions but exceed the native
two-decimal trace's half-cent rounding at a few coordinates. The four-path
goldens remain the evidence for the specific first-future USD MTA sample;
that amount is not extrapolated to this 2,048-path population.

Uninstrumented installed-wheel elapsed times (seconds) were:

| Profile | Full-width Ingot | Compact Ingot | Fresh native ORE |
|---|---:|---:|---:|
| EURTerms | 13.0 | 18.6 | 164.24 |
| USDZero | 13.0 | 17.2 | 155.26 |
| USDHigh | 13.0 | 16.4 | 154.07 |

Native peak RSS could not be read on this host: `/usr/bin/time -l` returned
`sysctl kern.clockrate: Operation not permitted`, so no RSS comparison is
claimed. The isolated EURTerms timing file is in the evidence directory below.

## FX coordinate and replay controls

The USD source-forward bindings have shape 243 × 2,048 including the as-of
row. The first row is exactly the configured as-of USD/EUR spot
`0.8831293157425749`; the remaining 242 rows are exactly the selected
`(1, USD)` scenario data and vary across future paths. The selected fixing key
is `(0, USD-FedFunds)`. EURTerms binds five keys; both USD profiles bind three.

An installed-wheel saved replay from the generated USDHigh cube reproduced
the seven requested XVA/CVA sensitivity/netting/trade exposure files byte for
byte. Its CLI exit was 255 only for the existing `xva_supplemental_native_reports`
incomplete-artifact status; saved replay does not recreate inactive NPV.
Removing USD from `AggregationScenarioDataCurrencies` caused both the forward
source route and saved replay to refuse with `source aggregation is missing
the selected CSA index or FX`. In each route, all seven existing financial
output files retained their prior SHA-256 hashes.

Saved replay calls the same `require_streamed_scope` and
`validate_compact_model` admission from `exposure_ccs_saved_cli.py::_bind_cubes`
before binding the saved cube. The pinned native saved-replay loader's
first-aggregation-datum omission remains documented in
`ccs-paired-nolag-saved.md`; this run used Ingot's own generated cube and does
not claim native replay parity for that known exception.

## Reproduction and local receipts

Focused tests:

```text
PYTHONPATH= /tmp/ingot-luna-csa-economic-env-dec30/bin/python -m pytest -c /dev/null -q tests/unit/adapters/report_inputs/test_ccs_streaming_population_scope.py
39 passed
```

Wheel SHA-256:
`2a849dbc15c91910c76b242dc8620647ce052a840f8bebe85b95f963681ee5bf`.
The wheel was installed into a new cached-dependency venv and imported from
that venv's `site-packages`, not from the worktree.

The changed EUR and USD amounts were also exercised on the four-path native
paired fixture through the ordinary CLI. The focused custom integration cases
compare all settled VM cells at the existing native half-cent display precision
and report bytes. Saved replay of those same generated outputs retained the
existing supplemental-report incomplete exit contract. The combined follow-up
suite passed 60 focused unit tests, and the architecture gate passed with zero
new or stale findings.

## Opening collateral boundary and next witness

The shared exposure boundary accepts signed opening VM and IM in the CSA
currency. Nonzero IM requires zero opening VM; the guard applies both to the
XML-bound source and to directly constructed typed requests. The CCS source
XML binder admits IM only for this route and only when its explicit collateral
currency matches the active CSA; recorded Bermudan source binding continues
to reject nonzero IM. Pinned ORE source
`OREAnalytics/orea/aggregation/nettedexposurecalculator.cpp` converts opening
VM and IM to reporting currency using as-of spot. Its time-zero positive
exposure/PFE is `max(NPV - VM - IM, 0)`, while negative exposure is
`max(-NPV + VM, 0)` and is independent of IM. VM shifts positive and negative
exposure in opposite directions. `collatexposurehelper.cpp` seeds the collateral account
from opening VM in CSA currency before projecting calls. Existing typed unit
tests cover signed same-currency VM and foreign VM converted at t0 spot. A fresh pinned-native four-path EUR
reporting/USD-CSA case with +20,000 USD opening VM passed pathwise settled VM
and report comparisons through ordinary CLI and saved replay. The as-of report
uses the 2016-02-05 source spot, while future collateral account marks follow
pathwise USD/EUR scenario FX. All 968 settled VM cells compared within the
native log's half-cent display precision (max absolute difference about
€0.005); XVA, netting exposure, COLVA and sensitivity files were byte-identical.
Saved replay returned the existing 255 supplemental-report incomplete status
after reproducing its financial reports. The direct typed API unit witness uses a separate +40 USD
opening VM at 1.25 reporting-currency per CSA-currency and verifies €50 as-of
positive exposure.

### Opening IM witness and typed request

Fresh native runs used the pinned ORE executable above and a positive-as-of
`CPTY_C` netting set with EUR reporting, USD CSA, USD-FedFunds remuneration,
and zero opening VM. Native `InitialMargin` values were 0, +20k, +80k, and
−20k USD. Positive IM reduced as-of EPE/PFE by the USD amount converted at
as-of USD/EUR spot (0.8831293); negative IM increased them by the same rule.
For example, as-of EPE moved from €347,985.13 to €330,322.53 (+20k IM),
€277,334.78 (+80k), and €365,647.72 (−20k). ENE remained €0.00. All future
exposure rows, sampled future settled VM, CVA (€0.00), and DVA (€787.91) were
unchanged. The native 128-cell VM log is a sampled trace, not full pathwise
coverage; this run does not claim a full-grid or all-coordinate VM comparison.
Receipt: `/tmp/ingot-luna-im-positive-native-dec30/native-im-positive-receipt.json`.

`ActiveCsaMporRequest` is the typed Python entry point for resolved caller-owned
cube, assignment, CSA terms, remuneration, credit, and maturity inputs. It
delegates to the same account/exposure function used by the source XML route.
The integration capture constructs this request from the exact resolved XML
route arguments and compares its pathwise exposure, settled collateral, and
adjustments against the XML route result. An incomplete resolved binding is
rejected at request construction. These contracts do not admit unsupported
products, dynamic IM, or arbitrary source calibration.

The staged-native integration was run on all four saved `CPTY_C` cases with
the installed wheel. It compared all 128 logged VM coordinates within the
native half-cent display tolerance, keyed exposure/XVA output, and ordinary
versus saved-replay report bytes. The +20k, +80k, and −20k USD cases matched
native report bytes; zero IM had a single €0.01 `BaselEEPE` rounding delta.
Concretely, zero IM differed by €0.01 in the CPTY_C XVA `BaselEEPE` field and
in three CPTY_C exposure `TimeWeightedBaselEEPE` rows; all other compared
cells/files matched. All four typed-request-to-XML comparisons passed, and saved replay retained the
ordinary candidate financial report bytes (existing exit 255 for supplemental
reports). Reproduce with
`INGOT_CCS_IM_NATIVE_CASES=/tmp/ingot-luna-im-positive-native-dec30` and
`pytest -q tests/integration/test_source_ccs_paired_collateral.py -k staged_native`.

A fresh negative-as-of native control reverses both legs of the same CPTY_C
CCS and uses +20,000 USD opening IM. The pinned ORE reports as-of EPE/PFE
€0.00 and ENE €347,985.13. That ENE is the full negative NPV and is not
offset by IM. The future profile and settled VM are unchanged by the opening
IM. This is a four-path sign control, not full-grid coordinate parity. Native
fixture, input and output files are under
`/tmp/ingot-im-negative-native-dec31/Examples/`; native executable SHA-256 is
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.

The supplied four-path native integration also ran with
`INGOT_CCS_NOLAG_BASE_ORACLE=/private/tmp/ingot-paired-witness.4bkIUA` and the
pinned executable above. Seven existing variants passed, including
`foreign-opening-USD`, and exercised typed-vs-XML comparisons; four staged-IM
cases skipped in that invocation because its environment variable was unset,
then passed separately as described
above.

Detailed per-artifact hashes, pathwise error summaries, and replay refusal
receipts are in `/tmp/ingot-luna-csa-evidence-dec30/`. The evidence includes
`artifact-hashes.json`, `receipt.json`, `replay-check/replay-refusal.json`,
native logs and the EURTerms `/usr/bin/time -l` output. The follow-up native
foreign-opening-VM receipt is `/tmp/ingot-luna-csa-economic-evidence-dec30/foreign-opening-vm.json`.
These local inputs and outputs are not added to the source tree.
