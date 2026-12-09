# Original Exposure cap/floor additional results

This adapter turns the original USD cap, floor, and collar raw-pricing
diagnostic into the source-defined trade-data rows for the separate
`additional_results.csv` report. It does not read an output report while
pricing, and it does not modify the ordinary NPV report.

## Run it

With the pinned Exposure inputs available, the typed API is:

```python
from ingot.adapters.report_inputs.exposure_capfloor_additional_results import (
    build_exposure_capfloor_additional_results,
    render_exposure_capfloor_additional_results,
)

report = build_exposure_capfloor_additional_results(
    ".../Examples/Exposure/Input/ore_capfloor.xml"
)
for trade in report.pricing.trades:
    print(trade.trade_id, trade.usd_npv, trade.eur_npv)

csv_text = render_exposure_capfloor_additional_results(
    ".../Examples/Exposure/Input/ore_capfloor.xml"
)
```

`build_exposure_capfloor_additional_results` returns both the raw priced
trades (`report.pricing`) and typed source fields (`report.result_sets`). The
renderer reads `additionalResults` and `additionalResultsReportPrecision`
from the selected NPV analytic and produces the separate report text. It
does not write files or connect to a CLI. The caller owns the output location.

## Pricing lineage and reported fields

The input is the selected `ore_capfloor.xml`. The pricing path reads the
portfolio, selected pricing configuration, curve configuration, conventions,
market data, fixing file, and the raw optionlet-volatility configuration and
quotes. It hashes the source files, checks that the pricing and report adapter
refer to the same raw input hashes and valuation date, and checks complete
trade coverage. USD1D is used for optionlet stripping discounting, USD3M for
projection, USD-IN-EUR for trade-payment discounting, and source EURUSD spot
for the reported EUR conversion. These roles remain distinct.

The selected source route is an ordinary floating `CapFloor` leg represented
as `CapFloor_as_Swap`, with the selected `Swap` pricing builder configured as
`DiscountedCashflows` / `DiscountingSwapEngine`. The report adapter rejects a
different or ambiguous Swap pricing-engine selection. Its field manifest is
based on the pinned source implementations of `CapFloor::additionalData`,
`CapFloor::build`, the stripped capped/floored coupon, and
`ReportWriter::writeAdditionalResultsReport`:

* Trade data contains the source taxonomy, leg and payer descriptors, USD
  notional, 3M index name, schedule fixing/payment dates, fixings, spreads,
  rates, amounts, and current notionals.
* For future optionlets, the applicable cap/floor strike, effective strike,
  normal volatility and optionlet amount are included. Historical optionlets
  remain in schedule fields but do not receive a future optionlet volatility
  row.
* A cap is reported with its source naked caplet values; a floor uses its
  source naked floorlet values. The collar's stripped coupon rate and amount
  follow the source convention `floorlet - caplet`.
* The pinned ordinary Ibor-coupon branch stores empty
  `effectiveCapletVols` and `effectiveFloorletVols` vectors for the applicable
  cap and floor option types. The writer serializes each as a blank `[0]`
  row, which the adapter preserves using an explicit empty `vector_double`
  marker restricted to those two fields. It does not invent an `optionletPV`
  field. Discounted USD/EUR trade PVs are available on
  `report.pricing.trades`, not under a fabricated additional-results key.

The source checks and typed allowlist are enforced in
[`exposure_capfloor_additional_results.py`](../src/ingot/adapters/report_inputs/exposure_capfloor_additional_results.py). The raw valuation and its
optionlet-level ledger are in
[`raw_capfloor_pricing.py`](../src/ingot/adapters/product_inputs/raw_capfloor_pricing.py).

## Current deterministic result

For the pinned original input, source-derived raw deterministic pricing gives:

| Trade | USD NPV | EUR NPV | Schedule rows |
| --- | ---: | ---: | ---: |
| `cap_01` | -33,040.494948997621 | -29,179.029696104273 | 43 |
| `floor_01` | 17,982.499505528165 | 15,880.872483658281 | 43 |
| `collar_02` | 15,057.995443469454 | 13,298.157212445989 | 43 |

Each trade has 43 schedule rows and 42 future optionlet rows. The three USD
values are generated from the raw contracts and market; they were not used to
fit the adapter. An independent unit-option calculation agrees with the
QuantLib Bachelier formula to a maximum absolute difference of
`2.17e-18`.

After raw pricing was complete, the generated additional-results rows were
compared with the saved CSV under the archive's native output tree. All 1,624
`(TradeId, ResultId)` keys match. `Product`, `Engine`, `ResultType`, and the
field types also match; there is no schema or row-coverage discrepancy. Of the
values, 1,302 match as exact text, four applicable empty-vector values match as
blank, and 318 numeric values differ at the report precision. Of those numeric
differences, 312 are at most `1e-6`. The other six are `indexFixings` values;
the largest gaps are `5.0069463e-05` at `indexFixings[8]` and
`2.5444881e-05` at `indexFixings[32]`. Other fields have smaller differences:
reported amounts differ by at most `4.051e-8`, optionlet amounts by less than
`2.942e-8`, and volatility/rate values by about `1e-12`.

The native and Python raw Exposure input directories in the saved comparison
archive are byte-for-byte identical. The saved output's exact producer/version
metadata was not independently established, however, so the six larger
fixing differences remain unresolved source/economic differences rather than
a schema issue or something to tune away as rounding. No fresh native C++ ORE
run was used for this comparison.

## Separate bounded scenario marks

`build_exposure_capfloor_scenario_mark_cubes(assembly, paths, params, ...)`
delegates to the existing cap/floor path-pricing adapter and converts each
trade result into an identity-bound `TradeMarkCube`. It requires the caller's
assembled market, scenario paths, model parameters, and (where applicable)
historical fixings. This is a separate scenario input API: path values are not
serialized into the deterministic additional-results report because the
pinned deterministic report source defines no pathwise result fields.

The existing path-pricing implementation is explicitly scoped to a USD
single-rate diagnostic. It uses the source normal optionlet surface with its
supported `ConstantVariance` remaining-tenor convention and the supported
LGM payment-measure scenario inputs. It is not a full original Exposure
EUR/USD multi-currency XVA reproduction or native scenario-report parity.

## Verification

Focused tests are in
[`test_capfloor_additional_results.py`](../tests/unit/reports/test_capfloor_additional_results.py).
They check the raw deterministic NPVs and schedule coverage, source field
types and exclusions, configured report rendering, rejection of invented or
mistyped fields, and the separate scenario-mark conversion contract. With
the pinned raw source tree available, run:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m pytest \
  tests/unit/reports/test_capfloor_additional_results.py \
  tests/unit/reports/test_additional_results.py \
  tests/unit/scenario_pricing/test_capfloor_paths.py -q
```

The test fixture skips when that external pinned source tree is absent. No
stored reference output is required at runtime.

### Portable last-bit arithmetic and reuse checks

GitHub Linux CI #8 at `b43a8ea` ran the same pinned raw source but the
three unrounded original cap/floor/collar NPVs differed from the prior
Mac checkpoint by at most 3.51e-10 USD (48.3 gross-PV float64 ULPs).
These are separately accumulated 43–86 optionlet contributions, so the
cross-platform checkpoint uses 64 gross-PV ULPs, bounded by its original
1e-10 floor and a strict 1e-9 ceiling. This remains hundreds of times
tighter than half the six-decimal native monetary reporting unit; that
independent native report gate is unchanged.

The market reuse tests independently compare all computed fields and the
entire serialized configured CSV exactly against the same platform's
default construction. The cross-platform schema fingerprint separately
preserves all 1,624 ordered row identities/types, categorical values,
dates and explicitly empty doubles; every one of the 1,323 nonempty
numeric fields must retain the requested twelve-decimal format. This
avoids treating a last-bit libm difference in a computed numeric string
as a source schema or object-reuse error. No pricing formula, native
reference value, source checksum or economic reporting tolerance changes.
