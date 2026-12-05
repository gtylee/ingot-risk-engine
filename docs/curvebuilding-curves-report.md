# CurveBuilding curves report coverage

The source is pinned ORE bf423b2bfe863914618ff8062a28c58038a0d0ab. This route reads the original raw CurveBuilding inputs and reuses the market role selector, the ORE curves request parser and grid, and the existing verified Python market builders. It does not run ORE or use recorded reports as calculation input.

## Integration API

Call ingot.reports.curvebuilding.inspect_curvebuilding_curves_report(ore_xml_path) with the path to either original ore_discountratio_eur.xml or ore_consistency_ois.xml.

The returned CurveBuildingCurvesCoverage contains the parsed CurvesRequest, selected market configuration, as-of date, report grid, source hashes and one CurveBuildingColumn per selected ORE curve object. Computed columns contain 240 discount-factor values on the original 240,1M TARGET grid. Unsupported columns have a blocker and carry no source-value claim.

complete_curves_csv_available indicates that every selected column was computed. render_curves_csv() returns the complete native-style CSV only when that condition holds; otherwise it raises UnsupportedCurvesReport without emitting partial output. The requested today's-market calibration companion is reported separately through market_calibration_blocker and complete_original_request_available.

## Raw case coverage

| Original request | Selected columns | Computed from verified raw builders | Blocked |
| --- | ---: | --- | ---: |
| ore_discountratio_eur.xml | 10 | EUR, EUR-EURIBOR-3M, USD-FedFunds, USD-LIBOR-3M | 6 |
| ore_consistency_ois.xml | 37 | EUR, USD, EUR-EONIA, EUR-EURIBOR-3M, EUR-EURIBOR-6M, USD-FedFunds, USD-LIBOR-3M, USD-LIBOR-6M | 29 |

For the discount-ratio case, ORE selects the implicit default market object set even though the source market XML has no Configuration element. The route uses the existing role selector's default-object fallback. The selected EUR1D, EUR3M, USD1D and USD3M definitions are structurally identical to the recipes accepted by the verified base builders. EUR/GBP cross-currency curves remain blocked.

For the OIS consistency case, the available builders cover the EUR1D/EUR3M/EUR6M and USD1D/USD3M/USD6M recipes, plus USD-IN-EUR. GBP, CHF, JPY, named yield, inflation and credit series are not built by this route. The optional market-calibration companion is also unavailable for both requests.

The tests compare source selectors, exact selected names, grid, builder coverage, and fail-closed behavior against the pinned raw XML. They do not consume saved ORE output. After computing these raw-source values, I searched both pinned Engine checkouts for the requested historical files; neither case has a corresponding curves.csv. The available CurveBuilding expected reports are for other cases, so there is no exact historical row comparison to report.
