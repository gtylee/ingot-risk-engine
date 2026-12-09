# CurveBuilding curves report coverage

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

The source is pinned ORE bf423b2bfe863914618ff8062a28c58038a0d0ab. This route reads the original raw CurveBuilding inputs and reuses the market role selector, the ORE curves request parser and grid, and existing verified Python market builders. It also uses the configured CCS source builder for selected cross-currency, tenor-basis and BMA curves, a bounded direct-zero builder, and the existing typed SpreadCDS calibration plus source-bound HazardRate and Benchmark builders. It does not use recorded reports as calculation input.

## Integration API

Call `ingot.adapters.report_inputs.curvebuilding.inspect_curvebuilding_curves_report(ore_xml_path)` with the path to either original `ore_discountratio_eur.xml` or `ore_consistency_ois.xml`.

The returned `CurveBuildingCurvesCoverage` contains the parsed `CurvesRequest`, selected market configuration, as-of date, report grid, source hashes and one `CurveBuildingColumn` per selected ORE curve object. Computed columns contain 240 discount factors, survival probabilities or CPI fixing levels on the original 240,1M TARGET grid, according to the selected market-object role. Monthly tenor labels are formatted using ORE's `to_string(Period)` convention, so 12M appears as `1Y` and 13M as `1Y1M`. `helper_quote_residuals` reports the raw quote count and largest absolute repricing residual for source curves with captured helper evidence. Unsupported columns have a blocker and carry no source-value claim. Its `report_values` property provides the typed values accepted by the generic renderer in `ingot.reports.curves`.

`complete_curves_csv_available` indicates that every selected column was computed. Call `render_curves_csv(coverage.report_values)` from `ingot.reports.curves` to get the complete native-style CSV; the renderer raises `ValueError` rather than emitting partial output. The requested today's-market calibration companion is reported separately through `market_calibration_blocker` and `complete_original_request_available`.

## Raw case coverage

| Original request | Selected columns | Computed from verified raw builders | Blocked |
| --- | ---: | --- | ---: |
| ore_discountratio_eur.xml | 10 | All 10 selected curves, including EUR-IN-USD, GBP-IN-USD, GBP-IN-EUR and GBP 3M/6M/SONIA | 0 |
| ore_consistency_ois.xml | 37 | All 37 columns, including all six zero-inflation index series | 0 |

For the discount-ratio case, ORE selects the implicit default market object set even though the source market XML has no Configuration element. The route uses the existing role selector's default-object fallback. It first builds the GBP SONIA discount curve, GBP 6M projection curve, and GBP 3M curve from deposits plus the configured 6M/3M tenor-basis swaps. It uses EUR/USD FX-forward points and resettable EUR/USD basis quotes for EUR-IN-USD, the non-resettable USD/GBP basis quotes for GBP-IN-USD, then applies the source ratio definition `EUR1D × GBP-IN-USD ÷ EUR-IN-USD` for GBP-IN-EUR. The generated `curves.csv` is complete for this request.

For the OIS consistency case, the builders cover EUR/USD base curves, the domestic GBP, CHF and JPY OIS/projection recipes, the selected CHF/GBP-in-EUR cross-currency curves, EUR 1M/12M, the direct EUR bond zero curve, and USD-SIFMA. The cross-currency and tenor-basis recipes are resolved from the original curve/convention XML and selected market roles. The direct zero curve follows the pinned ORE tenor, spot-lag, compounding and discount/log-linear construction rules.

Credit report columns use the selected `DefaultCurves` role. `BANK` uses its raw SpreadCDS quotes, the configured `Yield/USD/USD3M` discount curve and CDS convention with the existing typed calibration kernel. Its seven helper quote residuals have a maximum absolute value of `3.7661e-15`. The generic CDS kernel's additional reconstructed trade check is not used here: its synthetic CDS2015 accrual schedule differs from the pinned ORE helper schedule, while the configured helper fit itself reprices every raw quote.

`CPTY_A` and `CPTY_B` both resolve to the same selected `Default/USD/CPTY_A_SR_USD` source. Its eleven raw hazard-rate nodes reprice exactly (maximum residual `0`). `CPTY_C` uses its separate EUR hazard curve and single source node, also with maximum residual `0`. `BOND_YIELD_EUR_OVER_OIS` uses the configured source and benchmark yield curves, recovery default, pillar dates, calendar, and log-linear survival interpolation; it has no market quotes to reprice. The historical 26 nominal yield/discount/index column snapshot has digest `4e5cc6485861d10927515790b0a5e70ebcc94cec3a85e2c3c94f03b9e9946c52`; this intentionally includes the corrected USD-SIFMA values. The portable test authenticates that exact snapshot and source identities, then compares all 6,240 discount factors at the independent native gate of absolute `1e-12` (zero relative tolerance), rather than requiring bitwise floating-point serialization across platforms.

Six inflation report series are now built using the source-selected zero-inflation curve and nominal dependency; see the current native inflation verification below.

The first checkpoint had 20/37 consistency-case columns. Its isolated domestic OIS/projection closure repriced 182 raw helpers with maximum absolute residual `9.7248e-13`. This pass adds six columns. Their maximum absolute raw quote residuals are: CHF-in-EUR `2.2604e-9` (10 helpers), GBP-in-EUR `3.2899e-10` (15), EUR 12M `2.0015e-13` (27), EUR 1M `5.0943e-14` (27), USD-SIFMA `1.3922e-10` (16), and direct EUR zero `6.9389e-18` (2). All are below the existing `1e-8` source-repricing gate. Source curve, conventions, market and selected fixing files are tied to their raw hashes; source definitions and role references are checked before building.

The pinned ORE market parser maps the fourth BMA quote-key field to `BMASwapQuote::term`, and `yieldcurve.cpp` passes that term to `BMASwapRateHelper` as the BMA leg period. INGOT had used `BMAIndex::tenor()` instead; that is the one-week BMA fixing interval, while this source curve's coupons are quarterly. The raw worker now carries each quote's term into its BMA schedule.

## Fresh native OIS comparison

On 2026-12-07, the original `ore_consistency_ois.xml` was run once with the pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab` build (ORE 1.8.15.0). It completed in 0.82 seconds. The native run used an isolated copy of the raw example; the Python comparison used a separate example tree whose eight request, portfolio, market, fixing and configuration inputs matched the pinned source byte for byte. The comparison reports are retained outside this checkout at `ingot-curvebuilding-native-comparison-20261207/` and are not runtime inputs.

At that 7 December checkpoint, the native report had 240 rows and 37 selected columns. INGOT computed the 31 then in scope and left six inflation columns blocked. All 240 `(Tenor, Date)` pairs and the 31 in-scope column names now match native ORE. Across 7,440 compared values, 30 columns have maximum absolute difference at or below `1e-12`. One numerical gap remains:

| Column | Native vs INGOT maximum absolute difference | Location | Source evidence |
| --- | ---: | --- | --- |
| `USD-SIFMA` | `2.2382096176e-13` | 3M, 2016-05-05 | The source BMA quote term now drives the quarterly coupon schedule; 16 helper quote residuals remain below `1.4e-10`. |
| `BANK` | `9.1583136853e-5` | 11M, 2017-01-05 | Configured `BANK_SR_USD` SpreadCDS helper fit residual is `3.7661e-15` over 7 quotes; its sampled survival probabilities still differ from native. |

The three selected HazardRate series match native within `5.56e-16` (`CPTY_C` is exact). Pinned ORE source confirms that HazardRate curves use backward-flat hazard interpolation, matching INGOT's implementation. For `BANK`, the raw convention resolves to one settlement day, `WeekendsOnly`, quarterly coupons, `Following`, `CDS2015`, `A360`, accrued premium on default, and protection paid at default. The source and INGOT helper construction use the same values and the same USD3M discount curve; the USD3M output samples match the saved native report to below `1e-15`. The configured helper pillar dates are 2016-12-20, 2017-12-20, 2018-12-20, 2019-12-20, 2020-12-21, 2022-12-20, and 2025-12-22. ORE bootstraps `PiecewiseDefaultCurve<SurvivalProbability, LogLinear>` with `QuantExt::IterativeBootstrap`, then copies helper-pillar survivals into a log-linear curve. INGOT bootstraps `PiecewiseFlatHazardRate` with `IterativeBootstrap(1e-13)` and samples the same log-linear survival shape. The final interpolation is therefore not the source of this discrepancy. Interpolating between neighboring saved native report rows using ORE's documented log-linear curve reconstructs pillar values that are `9.06e-5` below INGOT at the first helper date and `6.65e-5` below it at the last. ORE's bootstrap defaults are accuracy `1e-12`, global accuracy `Null`, and five attempts; the saved output does not include default helper cashflows, so the remaining difference cannot yet be assigned between the helper's effective pricing inputs and the bootstrap implementation. The separate HazardRate builder retains backward-flat hazard interpolation. The BANK gap remains blocked pending a source-level explanation; it is not treated as passing parity.

The native `todaysmarketcalibration.csv` contains 2,694 `yieldCurve` rows and 392 `inflationCurve` rows, with no `defaultCurve` rows. A source-bound probe through the existing generic `YieldCalibration` types reconstructed scalar metadata for eight selected domestic OIS/projection curves; its 1,025 numeric values matched the native rows by object and result key. This is not wired as a report because the original calibration manifest remains incomplete, selected inflation records are not built, and the raw OIS closure currently captures no helper cashflow rows. The native calibration cashflow file has 19,211 rows. Keep the calibration companion blocked until its complete manifest and helper ledger are available.

The focused tests compare source selectors, exact selected names, ORE grid labels, builder coverage, raw/helper quote residuals and fail-closed behavior against pinned raw XML. They do not consume saved ORE output. The discount-ratio case still has complete 10/10 `curves.csv` source coverage, while its requested calibration companion remains unavailable. The consistency OIS `curves.csv` retains the documented BANK numerical gap but now includes all six inflation series; neither case is marked as a complete original request.


## 8 December: original configured inflation curves and CLI publication

The pinned native report writer samples `ZeroInflationIndex::fixing(date)`,
not the curve's annualised zero rates. The report adapter therefore calibrates
each selected original monthly ZC source definition using its configured
nominal dependency, historical CPI and seasonality, and samples index fixing
levels on the unchanged report grid. No saved native output is read at runtime.
The native calendar alias ZAR resolves to QuantLib SouthAfrica
(`calendarparser.cpp`); a ZC recipe may select a distinct nominal currency
because its single maturity net payment's discount cancels. The explicit
nominal source identity/as-of is still retained, and the YY same-currency
discount guard remains in force. ZACPI's original definition selects
`Yield/EUR/EUR1D` despite the ZAR index currency.

A fresh native run of the unchanged original `ore_consistency_ois.xml`
completed in 0.85s; its curves.csv was byte-identical to the previous verified
native run. The separately built 1,440 CPI levels agreed as follows:

| Selected index | Helper quotes | Max absolute CPI difference |
|---|---:|---:|
| EUHICP | 15 | 1.42e-14 |
| EUHICPXT | 15 | 1.42e-14 |
| FRHICP | 15 | 1.42e-14 |
| UKRPI | 16 | 5.68e-14 |
| USCPI | 16 | 5.68e-14 |
| ZACPI | 15 | 2.84e-14 |

The original raw XML capability is selected from active NPV, cashflow and
curves analytics, a mixed swap/FRA portfolio, and configured zero-inflation
report mappings. It uses the existing source-bounded raw builders and ordinary
transactional original-report publication lifecycle, including the explicit
completeness receipt. The complete 37-column curves report is now emitted with
240 native grid dates. This means computed column coverage, not absolute
numerical parity on BANK. The known deferred portfolio trade rows and
unavailable full calibration companion remain explicitly partial/unsupported.
No complete original-request claim is made.

The exact end-to-end CLI native regression is opt-in:

```sh
INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/test_native_curvebuilding_curves.py
```

## DiscountRatio source-clock correction (9 December 2026)

Native `QuantExt::DiscountRatioModifiedCurve` inherits its **base** curve's
reference date, day counter, calendar and settlement convention. Its
`discountImpl(t)` is `D_base(t) * D_numerator(t) / D_denominator(t)`, where
each dependency receives the same *numeric* time. It does not query the same
calendar date on each dependency. For example, base/denominator Actual/365
and a numerator Actual/360 produce discount 0.8185513249057705 at 2 January
2029 for flat continuous rates 3%, 5%, 4%, respectively (as-of 2 January
2024); the calendar-date product was 0.815710957532.

The generic builder composes QuantLib continuous zero-yield structures as
base + numerator − denominator. That identity preserves the dependencies'
original interpolation, including knots at fractional base-clock days and
different reference dates, rather than inserting sampled dates into a
log-linear curve. The input binding receipt records each configured role,
curve reference, reference date, clock and available numeric knot times.
QuantLib's composite forces underlying extrapolation, so the supported
contract requires all three dependencies already allow extrapolation; a
changed source range policy also fails closed. The composite's `maxDate`
inspector reflects the base horizon, not ORE's sentinel maximum calendar
date; no inference about persisted nodes or economic horizon is made from it.
The existing isolated raw-worker transport retains exact dated node
arithmetic only for its known jump-free log-linear aligned clocks, and
rejects misaligned knots or other interpolation types.

Independent native source probe
`tests/integration/native_probes/discount_ratio_clock.cpp` was compiled
against the actual native QuantExt and QuantLib libraries of ORE
`bf423b2bfe863914618ff8062a28c58038a0d0ab` (C++ QuantLib 1.41) and compared
with INGOT QuantLib Python 1.44. The flat-rate case is exact at binary64
precision; across 436 values including unequal curve anchor dates,
staggered numeric knot times, dense date sampling and extrapolation, the
maximum absolute discount factor residual is **4.44e−16**. The native
probe executable SHA-256 is
`33d38799092e4efab8c3d0ec391f64668262eb6185c27dfb327a91fea198fe31`;
its generated CSV SHA-256 is
`24ba1a1ccbf37e6c796d28707e452e64c994c75f64d4f24a84e445c629cc9e2f`.
The executable and its output remain independent scratch evidence, not
runtime dependencies. The regular Python test module covers the same
numerical identity plus live handles, non-extrapolating failure, exact
aligned transport and nonlinear interpolation without resampling.

## Secondary dependency clocks and native BMA helper alternatives

Transporting a secondary dependency to the isolated worker preserves its
actual registered day counter, original log-linear discount knots and
extrapolation flag. The worker must echo the exact supplied typed source
coordinates. Only fixed, owned, jump-free discount-node snapshots are
transported this way; arbitrary native curves, jumps and nonlinear
interpolation fail closed rather than being reconstructed as A365. This
also applies to the reference curves used by configured zero spreads.

For SIFMA BMA calibration, distinct externally selected discount and
reference-index projection curves remain distinct. If the source omits the
external discount ID, the native helper uses the selected reference-index
curve. The supported target curve is the source's A365/log-linear discount
bootstrap with LastRelevantDate pillars and continuous-forward extrapolation.
Other target interpolation, clock, pillar or extrapolation modes fail
closed. The last relevant term-index date is the actual coupon's fixing
period end, not the bare index maturity applied to a fixing date.

The extended helper resolves a named registered USD term or overnight
reference index, source settlement lag, payment period and payment
calendar/convention/lag. For overnight reference indices, it also retains
the native end-of-month policy and the source's exact
`OvernightLockouDays` field spelling (including its missing “t”).
QuantLib-Python 1.44 exposes only its legacy `BMASwap` constructor; the
implementation reuses its weekly-average BMA coupon valuation and creates
the modern reference leg using QuantLib's existing `IborLeg` or
`OvernightLeg`. It solves the ratio of discounted legs using the existing
QuantLib scalar bootstrap. No new BMA coupon model is introduced.

There is a source-specific distinction: the pinned native extended
`BMASwapRateHelper` constructor in
`QuantLib/ql/termstructures/yield/ratehelpers.cpp` initializes its BMA payment
convention to Following and lag to zero, irrespective of the requested
parameters. `AverageBMALeg` also advances its schedule calendar, rather
than the supplied alternate payment calendar. The helper reproduces this
actual calibration behavior, and the source binding receipt distinguishes
requested from effective BMA payment terms. It does not assert that traded
municipal swaps ignore their explicit payment terms.

A fresh independent compiled source probe
`tests/integration/native_probes/bma_ratio_conventions.cpp` uses the
pinned ORE QuantLib C++ 1.41 `BMASwapRateHelper`: distinct A365 external
discount and A360 projection curves; BMA settlement one or four business
days; index settlement five business days; 6M index payments, index payment
lag two; requested BMA lag three and alternate payment calendar; named
LIBOR-3M or SOFR with two-day overnight lockout. The actual native
cashflow ledger confirms the zero effective BMA lag. The source-worker
regressions use the native default one-day BMA settlement and independently
specified raw XML, quotes and fixings. All three native pillar dates match
each new book exactly; maximum discount factor residual is
**1.752e−13** (term) and **1.501e−13** (overnight). Maximum computed ratio
quote residuals are 2.436e−12 and 2.077e−12, respectively. Original BMA
and CurveBuilding report regressions retain their earlier numerical bounds.

The independent executable SHA-256 is
`ff2c1e97f1dddb7d8aab1033c4c6924cbae0cd151afbeb41efe2f66140c92810`;
its generated knot CSV SHA-256 is
`c7899ab17824f1bc31944e99bed5034958defa5860309d72d2e12aede9a2a575`
and detailed coupon ledger SHA-256 is
`45c0895580d378753dd6938ad9532831dae010269ebf85b8ebe62f2b9faa57a9`.
These are independent source-convention tests, not pricing/XVA support for
every municipal product or a general native overnight basis calibration.
