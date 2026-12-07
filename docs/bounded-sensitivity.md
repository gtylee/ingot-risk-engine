# Bounded sensitivity repricing

`adapters.risk_inputs.ore_sensitivity` resolves parsed ORE `SensitivityAnalysis`
definitions through the semantic `RiskFactorRegistry` and one explicit ORE
layout version. Each resolved shift retains its ORE label, semantic key, source
quote, selected market role, representation, unit and explicit currency.
Unknown buckets, mismatched labels or roles, built-node shifts, keyed shifts,
par conversion, spreaded structures, cross gamma and model recalibration fail
closed. Only `pricing_only_no_model` is supported.

`sensitivity.repricing.reprice_quote_sensitivities` owns only finite-difference
arithmetic over resolved semantic quote values. It has no ORE, XML, currency,
market graph or product dependency. For each base and shifted quote map, an
injected valuation returns an NPV, fingerprint and rebuild counts. Forward,
backward and central deltas use the actual source shift; gamma is calculated
only when requested. FX spot bumps must preserve positive oriented quote values.

`adapters.risk_inputs.ore_market.reprice_raw_request` binds each registry
`QuoteKey` against the selected `MarketSnapshot` role and the configured curve
ID. Discount factors accept direct zero-rate quotes; index factors accept
selected zero-rate quotes or market-rate quotes whose currency matches the
configured yield curve. FX nodes resolve from the ORE `sensitivity` market
role, with direct-pair precedence and reciprocal inverse-source support. The
adapter enriches the raw snapshot with those selected FX mappings and source
quotes; non-FX mappings must agree with the pricing role. Missing, conflicting
or ambiguous source bindings fail closed. FX shifts are applied in the oriented
ORE node units and converted back to the selected raw source quote before each
independent rebuild. Discount and projection sources remain separate
configured roles. The cache stores selected quote data and source identity
only, never a built market or live QuantLib handle.

Tests compare raw ORE quote bumps against independent market rebuilds for the
existing swap and FX fixtures, including selected direct and inverse FX source
roles. They also cover USD discounting, an alternate
configured curve ID, a GBP market-rate index quote, distinct discount and
projection roles, currency and source mismatches, ORE layout rejection, cache
reuse, coupon policy and unchanged finite-difference results. The capability
audit for original ORE MarketRisk inputs lives in
`adapters.risk_inputs.market_risk`; it reports unsupported selectors and does
not claim to produce prices. The native MarketRisk configuration's keyed
shifts and par conversion remain outside this slice.

This path does not run stochastic scenarios, XVA, model calibration or native
ORE. It requires an explicit `layout_version`; the current raw fixtures do not
provide an ORE risk-index layout, so their tests supply a versioned layout.
