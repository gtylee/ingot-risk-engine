# CurveBuilding curves report coverage

The source is pinned ORE bf423b2bfe863914618ff8062a28c58038a0d0ab. This route reads the original raw CurveBuilding inputs and reuses the market role selector, the ORE curves request parser and grid, and the existing verified Python market builders. Its additional recipes build the GBP, CHF and JPY OIS/projection curves in QuantLib and the EUR/GBP discount-ratio branch from the raw FX and basis quotes. It does not run ORE or use recorded reports as calculation input.

## Integration API

Call `ingot.adapters.report_inputs.curvebuilding.inspect_curvebuilding_curves_report(ore_xml_path)` with the path to either original `ore_discountratio_eur.xml` or `ore_consistency_ois.xml`.

The returned `CurveBuildingCurvesCoverage` contains the parsed `CurvesRequest`, selected market configuration, as-of date, report grid, source hashes and one `CurveBuildingColumn` per selected ORE curve object. Computed columns contain 240 discount-factor values on the original 240,1M TARGET grid. Unsupported columns have a blocker and carry no source-value claim. Its `report_values` property provides the typed values accepted by the generic renderer in `ingot.reports.curves`.

`complete_curves_csv_available` indicates that every selected column was computed. Call `render_curves_csv(coverage.report_values)` from `ingot.reports.curves` to get the complete native-style CSV; the renderer raises `ValueError` rather than emitting partial output. The requested today's-market calibration companion is reported separately through `market_calibration_blocker` and `complete_original_request_available`.

## Raw case coverage

| Original request | Selected columns | Computed from verified raw builders | Blocked |
| --- | ---: | --- | ---: |
| ore_discountratio_eur.xml | 10 | All 10 selected curves, including EUR-IN-USD, GBP-IN-USD, GBP-IN-EUR and GBP 3M/6M/SONIA | 0 |
| ore_consistency_ois.xml | 37 | 17 columns, including GBP SONIA/3M/6M, CHF TOIS/3M/6M and JPY TONAR/6M | 20 |

For the discount-ratio case, ORE selects the implicit default market object set even though the source market XML has no Configuration element. The route uses the existing role selector's default-object fallback. It first builds the GBP SONIA discount curve, GBP 6M projection curve, and GBP 3M curve from deposits plus the configured 6M/3M tenor-basis swaps. It uses EUR/USD FX-forward points and resettable EUR/USD basis quotes for EUR-IN-USD, the non-resettable USD/GBP basis quotes for GBP-IN-USD, then applies the source ratio definition `EUR1D × GBP-IN-USD ÷ EUR-IN-USD` for GBP-IN-EUR. The generated `curves.csv` is complete for this request.

For the OIS consistency case, the available builders cover the EUR1D/EUR3M/EUR6M and USD1D/USD3M/USD6M recipes, USD-IN-EUR, and the domestic GBP, CHF and JPY OIS/projection recipes. GBP OIS uses SONIA; CHF OIS uses the source CHF-TOIS calendar, fixing lag and day counts; JPY OIS uses TONAR. The CHF 3M, CHF 6M, GBP 3M/6M and JPY 6M projection curves use their configured deposits, FRAs and swaps. Twenty selected cross-currency, named yield, inflation and credit columns remain blocked.

The new curves are bootstrapped with QuantLib rate helpers that independently reprice every selected raw quote. Across these two recipes, the largest absolute quote residual observed was below `1e-12`; the builder fails closed above `1e-8`. Source curve, conventions and market files are pinned by SHA-256, and each recipe verifies its ordered instruments and convention fields before building. The cross-currency calculations use QuantLib's standard resettable and constant-notional basis helpers with the pinned ORE quote orientation and reset flags. They are raw-input calculations; no native ORE run or rowwise ORE output comparison is claimed.

The optional today's-market calibration companion remains unavailable for both requests. It does not block the complete discount-ratio `curves.csv`, but it does prevent either full original request from being marked complete.

The tests compare source selectors, exact selected names, grid, builder coverage, and fail-closed behavior against the pinned raw XML. They do not consume saved ORE output. After computing these raw-source values, I searched both pinned Engine checkouts for the requested historical files; neither case has a corresponding curves.csv. The available CurveBuilding expected reports are for other cases, so there is no exact historical row comparison to report.
