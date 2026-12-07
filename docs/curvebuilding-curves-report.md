# CurveBuilding curves report coverage

The source is pinned ORE bf423b2bfe863914618ff8062a28c58038a0d0ab. This route reads the original raw CurveBuilding inputs and reuses the market role selector, the ORE curves request parser and grid, and existing verified Python market builders. It also uses the configured CCS source builder for selected cross-currency, tenor-basis and BMA curves, a bounded direct-zero builder, and the existing typed SpreadCDS calibration plus source-bound HazardRate and Benchmark builders. It does not use recorded reports as calculation input.

## Integration API

Call `ingot.adapters.report_inputs.curvebuilding.inspect_curvebuilding_curves_report(ore_xml_path)` with the path to either original `ore_discountratio_eur.xml` or `ore_consistency_ois.xml`.

The returned `CurveBuildingCurvesCoverage` contains the parsed `CurvesRequest`, selected market configuration, as-of date, report grid, source hashes and one `CurveBuildingColumn` per selected ORE curve object. Computed columns contain 240 discount-factor values on the original 240,1M TARGET grid. Monthly tenor labels are formatted using ORE's `to_string(Period)` convention, so 12M appears as `1Y` and 13M as `1Y1M`. `helper_quote_residuals` reports the raw quote count and largest absolute repricing residual for source curves with captured helper evidence. Unsupported columns have a blocker and carry no source-value claim. Its `report_values` property provides the typed values accepted by the generic renderer in `ingot.reports.curves`.

`complete_curves_csv_available` indicates that every selected column was computed. Call `render_curves_csv(coverage.report_values)` from `ingot.reports.curves` to get the complete native-style CSV; the renderer raises `ValueError` rather than emitting partial output. The requested today's-market calibration companion is reported separately through `market_calibration_blocker` and `complete_original_request_available`.

## Raw case coverage

| Original request | Selected columns | Computed from verified raw builders | Blocked |
| --- | ---: | --- | ---: |
| ore_discountratio_eur.xml | 10 | All 10 selected curves, including EUR-IN-USD, GBP-IN-USD, GBP-IN-EUR and GBP 3M/6M/SONIA | 0 |
| ore_consistency_ois.xml | 37 | 31 columns, including CHF/GBP-in-EUR, EUR 1M/12M, EUR bond zero, USD-SIFMA and all five selected credit columns | 6 |

For the discount-ratio case, ORE selects the implicit default market object set even though the source market XML has no Configuration element. The route uses the existing role selector's default-object fallback. It first builds the GBP SONIA discount curve, GBP 6M projection curve, and GBP 3M curve from deposits plus the configured 6M/3M tenor-basis swaps. It uses EUR/USD FX-forward points and resettable EUR/USD basis quotes for EUR-IN-USD, the non-resettable USD/GBP basis quotes for GBP-IN-USD, then applies the source ratio definition `EUR1D × GBP-IN-USD ÷ EUR-IN-USD` for GBP-IN-EUR. The generated `curves.csv` is complete for this request.

For the OIS consistency case, the builders cover EUR/USD base curves, the domestic GBP, CHF and JPY OIS/projection recipes, the selected CHF/GBP-in-EUR cross-currency curves, EUR 1M/12M, the direct EUR bond zero curve, and USD-SIFMA. The cross-currency and tenor-basis recipes are resolved from the original curve/convention XML and selected market roles. The direct zero curve follows the pinned ORE tenor, spot-lag, compounding and discount/log-linear construction rules.

Credit report columns use the selected `DefaultCurves` role. `BANK` uses its raw SpreadCDS quotes, the configured `Yield/USD/USD1D` discount curve and CDS convention with the existing typed calibration kernel. Its seven helper quote residuals have a maximum absolute value of `3.7661e-15`. The generic CDS kernel's additional reconstructed trade check is not used here: its synthetic CDS2015 accrual schedule differs from the pinned ORE helper schedule, while the configured helper fit itself reprices every raw quote.

`CPTY_A` and `CPTY_B` both resolve to the same selected `Default/USD/CPTY_A_SR_USD` source. Its eleven raw hazard-rate nodes reprice exactly (maximum residual `0`). `CPTY_C` uses its separate EUR hazard curve and single source node, also with maximum residual `0`. `BOND_YIELD_EUR_OVER_OIS` uses the configured source and benchmark yield curves, recovery default, pillar dates, calendar, and log-linear survival interpolation; it has no market quotes to reprice. The original 26 computed non-credit columns retain the same values as the previous checkpoint, verified by SHA-256 digest `195c42a837db645cee9baa7674029c1f06ee53a088449abd106747b40d8e9035`.

Six inflation report series remain blocked.

The first checkpoint had 20/37 consistency-case columns. Its isolated domestic OIS/projection closure repriced 182 raw helpers with maximum absolute residual `9.7248e-13`. This pass adds six columns. Their maximum absolute raw quote residuals are: CHF-in-EUR `2.2604e-9` (10 helpers), GBP-in-EUR `3.2899e-10` (15), EUR 12M `2.0015e-13` (27), EUR 1M `5.0943e-14` (27), USD-SIFMA `1.3916e-10` (16), and direct EUR zero `6.9389e-18` (2). All are below the existing `1e-8` source-repricing gate. Source curve, conventions, market and selected fixing files are tied to their raw hashes; source definitions and role references are checked before building.

## Fresh native OIS comparison

On 2026-12-07, the original `ore_consistency_ois.xml` was run once with the pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab` build (ORE 1.8.15.0). It completed in 0.82 seconds. The native run used an isolated copy of the raw example; the Python comparison used a separate example tree whose eight request, portfolio, market, fixing and configuration inputs matched the pinned source byte for byte. The comparison reports are retained outside this checkout at `/private/tmp/ingot-curvebuilding-native-comparison-20261207/` and are not runtime inputs.

The native report has 240 rows and 37 selected columns. INGOT computes the 31 in scope and leaves the six inflation columns blocked. All 240 `(Tenor, Date)` pairs and the 31 in-scope column names now match native ORE. Across 7,440 compared values, 29 columns have maximum absolute difference at or below `1e-12`. The two remaining numerical gaps are:

| Column | Native vs INGOT maximum absolute difference | Location | Source evidence |
| --- | ---: | --- | --- |
| `USD-SIFMA` | `6.2590637637e-4` | 20Y, 2036-02-05 | Configured `USDBMA` BMA-basis helper fit residual is `1.3915e-10` over 16 quotes; the resulting curve still differs from native values. |
| `BANK` | `9.1583136853e-5` | 11M, 2017-01-05 | Configured `BANK_SR_USD` SpreadCDS helper fit residual is `3.7661e-15` over 7 quotes; its sampled survival probabilities still differ from native. |

The three selected HazardRate series match native within `5.56e-16` (`CPTY_C` is exact). Pinned ORE source confirms that HazardRate curves use backward-flat hazard interpolation, matching INGOT's implementation. For `BANK`, the pinned ORE source bootstraps a `PiecewiseDefaultCurve<SurvivalProbability, LogLinear>` with ORE's configured iterative bootstrap, then copies its helper-pillar survival values into a log-linear survival curve. INGOT's final SpreadCDS sampler already interpolates those survival values log-linearly; its bootstrap uses QuantLib `PiecewiseFlatHazardRate` with `IterativeBootstrap(1e-13)`. ORE passes `BootstrapConfig` defaults of accuracy `1e-12`, global accuracy `Null`, and five attempts to `QuantExt::IterativeBootstrap`. Changing only the final interpolation would not address the measured gap. A remaining parity investigation must compare the two bootstrap templates' helper-pillar survival values and settings. The separate HazardRate builder must retain backward-flat hazard interpolation. The BMA basis curve needs a source-level comparison of its calibration and interpolation steps even though its raw helper quotes reprice within the existing gate. Neither gap is treated as passing parity.

The native `todaysmarketcalibration.csv` contains 2,694 `yieldCurve` rows and 392 `inflationCurve` rows, with no `defaultCurve` rows. A source-bound probe through the existing generic `YieldCalibration` types reconstructed scalar metadata for eight selected domestic OIS/projection curves; its 1,025 numeric values matched the native rows by object and result key. This is not wired as a report because the original calibration manifest remains incomplete, selected inflation records are not built, and the raw OIS closure currently captures no helper cashflow rows. The native calibration cashflow file has 19,211 rows. Keep the calibration companion blocked until its complete manifest and helper ledger are available.

The focused tests compare source selectors, exact selected names, ORE grid labels, builder coverage, raw/helper quote residuals and fail-closed behavior against pinned raw XML. They do not consume saved ORE output. The discount-ratio case still has complete 10/10 `curves.csv` source coverage, while its requested calibration companion remains unavailable. The consistency OIS `curves.csv` has the two numerical gaps above and six excluded inflation series; neither case is marked as a complete original request.
