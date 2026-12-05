# Exposure FX additional results

The scoped APIs are:

- `ingot.adapters.report_inputs.exposure_fx_forward.populate_exposure_fx_forward_additional_results(request)` for a typed subset of the two raw EUR-bought/USD-sold forwards.
- `ingot.adapters.report_inputs.exposure_fx_option.populate_exposure_fx_option_additional_results(request)` for the three FX options loaded directly from the pinned source portfolio. This request must have an empty typed portfolio because the general INGOT trade model does not yet represent `FxOption`.

Both build the pinned market through `build_exposure_usd_in_eur_closure`, retain raw source hashes, and produce `AdditionalTradeResults` suitable for the configured NPV additional-results renderer. Neither API changes CLI routing or makes a complete original-portfolio acceptance claim.

## Forwards

The forward adapter binds every caller-supplied trade by full typed value to its entry in the original `portfolio_fx.xml`; a changed amount, date, currency, counterparty, or netting set is rejected. It checks the pinned `ore_fx.xml` path and `pricingengine.xml` hash, including the `DiscountedCashflows` / `DiscountingFxForwardEngine` selection. The request must select `xois_eur` without fallback, using `Yield/EUR/EUR1D`, `Yield/USD/USD-IN-EUR`, and the raw `FX/EUR/USD` spot.

Payment dates follow `EUR-USD-FX-CONVENTIONS`: zero spot days, `TARGET,US,UK` joint calendar, and Following adjustment. The 2026-03-01 value date adjusts to 2026-03-02. For the 10-year trade, spot is 1.132337, EUR and USD-IN-EUR discount factors on the payment date are 0.9599486341257362 and 0.8034969082112079, and the computed EUR NPV is 179397.7919009138.

The historical simulation-side trade-exposure CSV reports 179402.89 in its t0 `TimeWeightedBaselEPE` and `TimeWeightedBaselEEPE` columns; `EPE` rounds to 179403. These are exposure-profile outputs rather than the typed pricing NPV. The pinned simulation uses 1,000 Sobol Brownian-bridge samples, so simulation estimation is a plausible contributor to the 5.0980990862 EUR difference, but that gap has not been independently attributed or adjusted.

The source `FXFWD_MATURING` pays on the valuation date. Under pinned QuantLib event settings the payment has occurred: the instrument NPV is zero and `DiscountingFxForwardEngine` retains only its initial `fairForwardRate`, `currency[1]`, and `currency[2]` results. The adapter emits exactly that reduced result map and reports a zero trade NPV. Reduced maps require an event context tied to the pay date, valuation date, complete six-file source hash set, and the exact emitted trade data. Dates before valuation remain unsupported.

## Options

The option adapter accepts only the three exact source contracts: long cash-settled European EUR/USD call and put expiring 2026-03-01, plus the long cash-settled European call expiring on the 2016-02-05 valuation date. It rejects other caller portfolios, terms, option styles, settlement types, currencies, and source changes.

It reads the configured EURUSD ATM expiries and quotes from the pinned raw curve configuration and market file, then builds a QuantLib `BlackVarianceCurve` with the source defaults: `Actual/365 (Fixed)`, the EUR/USD joint calendar, linear interpolation in variance, non-monotone variance allowed, and flat-volatility time extrapolation. The requested expiry is 24 calendar days beyond the last configured 10-year quote, so the source flat-volatility extrapolation applies. Pricing uses the source `GarmanKohlhagen` / `AnalyticEuropeanEngine` setup: EUR1D as the underlying yield, USD-IN-EUR as the USD risk-free and discount curve, the raw spot 1.132337, strike 1.1, and the 10-year ATM quote 0.13628. The expiry date remains the contractual Sunday 2026-03-01; the source cash-option branch does not adjust it.

Raw QuantLib NPVs are USD 288852.4527052442 for the call and USD 85737.73606130417 for the put, or EUR 255094.0689081468 and EUR 75717.50818113703 after conversion at the source spot. The adapter emits the source trade fields, the eight `AnalyticEuropeanEngine` result fields (`spot`, discounts, forward, strike, volatility, time to expiry, and discount factor), the expected-flow cashflow result, and the native `instMultiplier` of 1000000. The same-day option is expired under the pinned default reference-date event setting: NPV zero, trade fields present, and no instrument result map or multiplier row. The empty engine map is accepted only with a source event context proving the option expiry, valuation date, all six input-file hashes, and exact emitted trade data.

The original simulation output has t0 `TimeWeightedBaselEPE` values of EUR 255096.95 for the call and EUR 75715.27 for the put. These are exposure-profile values, while this adapter returns analytic pricing NPVs. The differences (about +2.88 EUR for the call and -2.24 EUR for the put) have not been attributed. Historical outputs were inspected after raw pricing and were not used to fit or adjust the implementation.

## Boundaries

The implementation uses source-backed raw inputs and QuantLib calculations but has not been run against the native ORE executable. The general input parser, domain model, and CLI still do not accept FX options as portfolio trades; the option API is a dedicated source adapter. Past-settled forwards, other FX options, volatility smiles, premiums, physical option exercise, non-EUR/USD pairs, alternate engine parameters, and other curve/market snapshots fail closed or remain outside this adapter. The source `ore_fx.xml` also activates analytics beyond the current CLI input slice. These results are bounded candidates, not complete portfolio acceptance or native ORE parity.
