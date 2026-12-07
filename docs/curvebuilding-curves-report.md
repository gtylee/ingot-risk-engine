# CurveBuilding curves report coverage

The source is pinned ORE bf423b2bfe863914618ff8062a28c58038a0d0ab. This route reads the original raw CurveBuilding inputs and reuses the market role selector, the ORE curves request parser and grid, and existing verified Python market builders. It also uses the configured CCS source builder for selected cross-currency, tenor-basis and BMA curves, a bounded direct-zero builder, and the existing typed SpreadCDS calibration plus source-bound HazardRate and Benchmark builders. It does not use recorded reports as calculation input.

## Integration API

Call `ingot.adapters.report_inputs.curvebuilding.inspect_curvebuilding_curves_report(ore_xml_path)` with the path to either original `ore_discountratio_eur.xml` or `ore_consistency_ois.xml`.

The returned `CurveBuildingCurvesCoverage` contains the parsed `CurvesRequest`, selected market configuration, as-of date, report grid, source hashes and one `CurveBuildingColumn` per selected ORE curve object. Computed columns contain 240 discount-factor values on the original 240,1M TARGET grid. `helper_quote_residuals` reports the raw quote count and largest absolute repricing residual for source curves with captured helper evidence. Unsupported columns have a blocker and carry no source-value claim. Its `report_values` property provides the typed values accepted by the generic renderer in `ingot.reports.curves`.

`complete_curves_csv_available` indicates that every selected column was computed. Call `render_curves_csv(coverage.report_values)` from `ingot.reports.curves` to get the complete native-style CSV; the renderer raises `ValueError` rather than emitting partial output. The requested today's-market calibration companion is reported separately through `market_calibration_blocker` and `complete_original_request_available`.

## Raw case coverage

| Original request | Selected columns | Computed from verified raw builders | Blocked |
| --- | ---: | --- | ---: |
| ore_discountratio_eur.xml | 10 | All 10 selected curves, including EUR-IN-USD, GBP-IN-USD, GBP-IN-EUR and GBP 3M/6M/SONIA | 0 |
| ore_consistency_ois.xml | 37 | 31 columns, including CHF/GBP-in-EUR, EUR 1M/12M, EUR bond zero, USD-SIFMA and all five selected credit columns | 6 |

For the discount-ratio case, ORE selects the implicit default market object set even though the source market XML has no Configuration element. The route uses the existing role selector's default-object fallback. It first builds the GBP SONIA discount curve, GBP 6M projection curve, and GBP 3M curve from deposits plus the configured 6M/3M tenor-basis swaps. It uses EUR/USD FX-forward points and resettable EUR/USD basis quotes for EUR-IN-USD, the non-resettable USD/GBP basis quotes for GBP-IN-USD, then applies the source ratio definition `EUR1D × GBP-IN-USD ÷ EUR-IN-USD` for GBP-IN-EUR. The generated `curves.csv` is complete for this request.

For the OIS consistency case, the builders cover EUR/USD base curves, the domestic GBP, CHF and JPY OIS/projection recipes, the selected CHF/GBP-in-EUR cross-currency curves, EUR 1M/12M, the direct EUR bond zero curve, and USD-SIFMA. The cross-currency and tenor-basis recipes are resolved from the original curve/convention XML and selected market roles. The direct zero curve follows the pinned ORE tenor, spot-lag, compounding and discount/log-linear construction rules.

Credit report columns use the selected `DefaultCurves` role. `BANK` uses its raw SpreadCDS quotes, the configured USD3M discount curve and CDS convention with the existing typed calibration kernel. Its seven helper quote residuals have a maximum absolute value of `3.7661e-15`. The generic CDS kernel's additional reconstructed trade check is not used here: its synthetic CDS2015 accrual schedule differs from the pinned ORE helper schedule, while the configured helper fit itself reprices every raw quote.

`CPTY_A` and `CPTY_B` both resolve to the same selected `Default/USD/CPTY_A_SR_USD` source. Its eleven raw hazard-rate nodes reprice exactly (maximum residual `0`). `CPTY_C` uses its separate EUR hazard curve and single source node, also with maximum residual `0`. `BOND_YIELD_EUR_OVER_OIS` uses the configured source and benchmark yield curves, recovery default, pillar dates, calendar, and log-linear survival interpolation; it has no market quotes to reprice. The original 26 computed non-credit columns retain the same values as the previous checkpoint, verified by SHA-256 digest `195c42a837db645cee9baa7674029c1f06ee53a088449abd106747b40d8e9035`.

Six inflation report series remain blocked.

The first checkpoint had 20/37 consistency-case columns. Its isolated domestic OIS/projection closure repriced 182 raw helpers with maximum absolute residual `9.7248e-13`. This pass adds six columns. Their maximum absolute raw quote residuals are: CHF-in-EUR `2.2604e-9` (10 helpers), GBP-in-EUR `3.2899e-10` (15), EUR 12M `2.0015e-13` (27), EUR 1M `5.0943e-14` (27), USD-SIFMA `1.3916e-10` (16), and direct EUR zero `6.9389e-18` (2). All are below the existing `1e-8` source-repricing gate. Source curve, conventions, market and selected fixing files are tied to their raw hashes; source definitions and role references are checked before building.

The optional today's-market calibration companion remains unavailable for both requests. It does not block the complete discount-ratio `curves.csv`, but it does prevent either full original request from being marked complete.

The tests compare source selectors, exact selected names, grid, builder coverage, raw/helper quote residuals and fail-closed behavior against the pinned raw XML. They do not consume saved ORE output. I found no saved native `curves.csv` for either requested case in the pinned Engine checkouts or the existing CurveBuilding evidence folders, so these new rows have no independent native rowwise comparison. The requested today's-market calibration companion also remains unavailable; it does not affect the 10/10 discount-ratio curves CSV, but it prevents either complete original request from being marked complete.
