# Exposure FX additional results

The scoped APIs are:

- `ingot.adapters.report_inputs.exposure_fx_forward.populate_exposure_fx_forward_additional_results(request)` for a typed subset of the two raw EUR-bought/USD-sold forwards.
- `ingot.adapters.report_inputs.exposure_fx_option.populate_exposure_fx_option_additional_results(request)` for the three FX options loaded directly from the pinned source portfolio. This request must have an empty typed portfolio because the general INGOT trade model does not yet represent `FxOption`.

Both consume source-selected market assembly, retain raw source hashes, and
produce `AdditionalTradeResults` for the configured NPV renderer. The original
FX source-report dispatcher also uses these product-specific inputs. This
does not imply that the general typed portfolio reader accepts every FX option
or that all original side reports are complete.

For deterministic XML report generation, selected FX pricing configuration
metadata (`PricingConfigEngine`, `PricingConfigModel`, and
`PricingConfigProductType`) is taken from the source `pricingEnginesFile` and
checked against each priced product and engine. FX-forward `valueDate` uses
the native string result type in this report. These fields do not add new FX
product or settlement support.

## Forwards

The forward adapter binds every caller-supplied trade by full typed value to its entry in the original `portfolio_fx.xml`; a changed amount, date, currency, counterparty, or netting set is rejected. It checks the pinned `ore_fx.xml` path and `pricingengine.xml` hash, including the `DiscountedCashflows` / `DiscountingFxForwardEngine` selection. The request must select `xois_eur` without fallback, using `Yield/EUR/EUR1D`, `Yield/USD/USD-IN-EUR`, and the raw `FX/EUR/USD` spot.

Payment dates follow `EUR-USD-FX-CONVENTIONS`: zero spot days, `TARGET,US,UK` joint calendar, and Following adjustment. The 2026-03-01 value date adjusts to 2026-03-02. For the 10-year trade, spot is 1.132337, EUR and USD-IN-EUR discount factors on the payment date are 0.9599486341257362 and 0.8034969082112079, and the computed EUR NPV is 179397.7919009138.

The historical simulation-side trade-exposure CSV reports 179402.89 in its t0 `TimeWeightedBaselEPE` and `TimeWeightedBaselEEPE` columns; `EPE` rounds to 179403. These are exposure-profile outputs rather than the typed pricing NPV. The pinned simulation uses 1,000 Sobol Brownian-bridge samples, so simulation estimation is a plausible contributor to the 5.0980990862 EUR difference, but that gap has not been independently attributed or adjusted.

The source `FXFWD_MATURING` pays on the valuation date. Under pinned QuantLib event settings the payment has occurred: the instrument NPV is zero and `DiscountingFxForwardEngine` retains only its initial `fairForwardRate`, `currency[1]`, and `currency[2]` results. The adapter emits exactly that reduced result map and reports a zero trade NPV. Reduced maps require an event context tied to the pay date, valuation date, complete six-file source hash set, and the exact emitted trade data. Dates before valuation remain unsupported.

## Options

The option adapter reads source European cash-settled contracts and rejects unsupported caller portfolios, option styles, physical settlement, any declared `SettlementMethod`, delayed option settlement dates, and source changes. It preserves `LongShort` on option value, multiplier, and premium cashflows. Premiums due on the valuation date are excluded under ORE's reference-date event setting. A future premium is discounted on its own selected curve, converted into the sold currency using the selected FX spot, then reconciled into report-base currency.

The contractual live maturity is the later of option expiry and any unpaid premium date. An expired option with a future premium therefore retains its premium NPV and cashflow in ordinary reports. Both public stochastic option routes preserve position and premium terms. The domestic-account route emits conditional marks and a signed paid-cashflow ledger, so future expiry and premium payment dates must be exact grid dates. The LGM route emits conditional market marks only: expiry may fall between grid dates, with the option mark switching off at the first grid date on or after expiry; an unpaid premium remains marked through its payment date, which must be on the grid so the mark clears on payment. The public LGM XVA wrapper uses the later of expiry and any unpaid premium date as the live trade maturity, retaining premium-only exposure and XVA after option expiry.

For the configured EURUSD ATM surface, it builds a QuantLib `BlackVarianceCurve` with the source defaults: `Actual/365 (Fixed)`, the EUR/USD joint calendar, linear interpolation in variance, non-monotone variance allowed, and flat-volatility time extrapolation. For a selected BFRR surface, pricing queries the source smile at the contract expiry and strike, then uses its total variance in the Black calculation. The requested EUR/USD expiry is 24 calendar days beyond the last configured 10-year quote, so the source flat-volatility extrapolation applies. Pricing uses the selected bought- and sold-currency curves and FX spot. The expiry date remains contractual; cash-option expiration is not adjusted.

Raw QuantLib NPVs are USD 288852.4527052442 for the call and USD 85737.73606130417 for the put, or EUR 255094.0689081468 and EUR 75717.50818113703 after conversion at the source spot. The adapter emits the source trade fields, the eight `AnalyticEuropeanEngine` result fields (`spot`, discounts, forward, strike, volatility, time to expiry, and discount factor), the expected-flow cashflow result, and the position-signed `instMultiplier`. The same-day option is expired under the pinned default reference-date event setting: NPV zero, trade fields present, and no instrument result map or multiplier row. The empty engine map is accepted only with a source event context proving the option expiry, valuation date, all six input-file hashes, and exact emitted trade data.

The original simulation output has t0 `TimeWeightedBaselEPE` values of EUR 255096.95 for the call and EUR 75715.27 for the put. These are exposure-profile values, while this adapter returns analytic pricing NPVs. The differences (about +2.88 EUR for the call and -2.24 EUR for the put) have not been attributed. Historical outputs were inspected after raw pricing and were not used to fit or adjust the implementation.

## Boundaries

The general typed ordinary portfolio reader does not accept arbitrary FX
options; the option API is a dedicated source adapter. Strike-aware BFRR
queries are implemented for ordinary option pricing, but a full raw-source
BFRR-option NPV regression is still open: the selected Products market
requires additional curve recipes. See
[the surface and option evidence](fx-bfrr-surface-adapter.md) and
[remaining source dependencies](market-risk-swaption-native-reconciliation.md).
The ATM stochastic routes described above are separately scoped; their
unmoved volatility models do not establish BFRR pathwise parity. The older
EUR/USD forward additional-results adapter rejects past-settled forwards;
the newer general XML settlement lane has separate contracts. Physical
option exercise, delayed option settlement, declared settlement methods,
alternate engine parameters, and unrepresented market combinations remain
unsupported in this option route. See [current status](current-status.md)
for the broader original-report coverage.
