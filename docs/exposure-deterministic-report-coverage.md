# Original Exposure deterministic report coverage

This note separates generated ordinary reports from requested artifacts that
remain unavailable. It describes the pinned raw Exposure inputs; it does not
claim complete simulation or XVA parity.

## Cap/floor

`build_exposure_capfloor_deterministic_reports(ore_xml)` returns computed
report text and a typed status for every active analytic. It reuses the raw
CapFloor pricing ledger, the selected pricing market, and the existing
additional-results adapter. It does not reprice for reporting or use
scenario-market T0 values as ordinary NPVs.

For the pinned input, the bundle emits:

| File | Rows | Status |
| --- | ---: | --- |
| `npv.csv` | 3 | Complete |
| `flows.csv` | 129 | Complete |
| `additional_results.csv` | 1,624 | Complete |

The collar cashflow rows follow ORE's payer-swap representation, so their PV
has the opposite sign from the ordinary collar NPV. The row builder converts
using the selected pricing role's source FX spot bindings.

Saved outputs under the archive's native output tree were compared only after
building these files from the raw inputs. The native and Python Exposure input
directories were byte-for-byte identical, although the saved output's exact
producer/version metadata was not independently established. All three NPV
rows and values match exactly. All 129 cashflow
keys match; the largest local and base present-value differences are
`3.78e-8` and `3.34e-8`, respectively. Generated additional-results keys also
match all 1,624 rows. There are 1,302 exact text matches, four matching blank
vector values, and 318 numeric values that differ at report precision. The
largest observed difference is `5.0069463e-05` in `indexFixings[8]`. The
differences are preserved as evidence; no cause is inferred here. No fresh
native run was used.

The request also activates `curves.csv` on a 240 by 1M grid and the
today's-market calibration companion. The curve builder currently supplies
3 of 37 requested columns, so the adapter marks all 34 missing columns and
does not emit a partial curves file. The calibration companion is explicitly
unsupported. Simulation and XVA statuses name the requested cube files and
explain that the original multi-factor scenario generator, exposure profiles,
and counterparty XVA reports are not produced. The separate bounded
CapFloor path-mark API does not close those original requests.

## FX

`build_original_exposure_fx_deterministic_manifest(ore_xml, assembly=...,
forward_population=..., option_population=...)` combines the two existing
source-bound FX populations. It formats their typed results and checks the
remaining request; it does not build another market or reprice trades. For the
raw input it emits:

| File | Rows | Status |
| --- | ---: | --- |
| `npv.csv` | 5 | Complete |
| `additional_results.csv` | 83 | Complete |

Rows preserve raw portfolio order and include the two event-date trades. The
settled forward and expired option with no unpaid premium have zero NPV and
remain in both reports. An expired option with a future premium retains the
premium NPV, cashflow and premium payment date as its contractual maturity.
The existing result maps contain four embedded `cashFlowResults` entries:
two physical forward legs and one unit option result for each live option.
Those engine diagnostics are included with `additional_results.csv`; they are
not the ordinary cashflows required by `flows.csv`. The existing typed
cashflow report path does not support `FxForward` or `FxOption`, so the
requested `flows.csv` is explicitly blocked.

The selected market supplies 4 of 37 requested curve-report columns; 33
columns and the today's-market calibration companion remain unavailable. The
requested simulation cube/scenario files, raw/net XVA cubes, netting-set and
per-trade exposure profiles, and CVA are marked unsupported. No partial curves
file or placeholder simulation/XVA output is emitted.

The computed additional-results CSV was compared offline with a saved file in
the temporary ORE output archive. It has 83 rows versus 69 in the saved file,
with 60 shared `(trade, result)` keys. Fifty-eight shared keys have identical
result types and values; 32 numeric values were comparable, with a maximum
absolute difference of `8.15e-10`, and one shared key has a type mismatch. The
computed file includes the two event-date trades, which are absent from the
saved file. The saved output's producer/version and matching input copy were
not established. A separate archived `ore_fx.xml` copy has relocated input
paths and a different byte hash from the pinned raw source. This is comparison
evidence only; the saved report is not used to build results. No matching NPV
or ordinary flows report was available for comparison.

The focused FX manifest test is
[`test_exposure_fx_deterministic_manifest.py`](../tests/unit/reports/test_exposure_fx_deterministic_manifest.py).

## FRA

The raw FRA request does not enable additional results. Its existing report
adapter generates ordinary `npv.csv` (4 rows) and `flows.csv` (61 rows) from
the source pricing ledger. The selected market supplies 4 of 37 curve-report
columns; 33 remain unavailable. The request's 1,000-path, five-currency
simulation and XVA/CVA analytics are separately marked unsupported, including
their selected scenario and counterparty inputs. No matching saved native FRA
report was available in the comparison directory used for this work.

`build_original_exposure_fra_deterministic_manifest(ore_xml)` wraps that
existing FRA report bundle without recalculating or reserializing it. It lists
the two complete deterministic files, names the configured simulation and
XVA cube files whose production is blocked, separately marks the requested
netting-set and per-trade exposure profiles and CVA calculation unavailable,
separates the unrequested
today's-market calibration companion, and carries the 33 curve blockers. Pass
an existing report bundle with `report_bundle=` to avoid another valuation.
The focused test is
[`test_exposure_fra_deterministic_manifest.py`](../tests/unit/reports/test_exposure_fra_deterministic_manifest.py).

The FX and FRA manifest APIs are in
[`exposure_fx_manifest.py`](../src/ingot/adapters/report_inputs/exposure_fx_manifest.py)
and [`exposure_fra_manifest.py`](../src/ingot/adapters/report_inputs/exposure_fra_manifest.py).
The CapFloor manifest API is in
[`exposure_capfloor_reports.py`](../src/ingot/adapters/report_inputs/exposure_capfloor_reports.py)
and is covered by
[`test_exposure_capfloor_deterministic_reports.py`](../tests/unit/reports/test_exposure_capfloor_deterministic_reports.py).
