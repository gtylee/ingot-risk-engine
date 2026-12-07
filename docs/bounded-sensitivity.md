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
injected valuation returns an NPV, fingerprint and rebuild counts. The kernel
retains the actual applied shift and the ORE target shift separately. Forward,
backward and central delta P&L use the target-to-actual ratio; gamma uses its
square. Explicit cross-factor pairs use ORE's joint-UP inclusion-exclusion
calculation and both target-to-actual ratios. Scenario NPVs remain the raw
values at the actual bumped quotes. FX spot bumps must preserve positive
oriented quote values.

This arithmetic contract does not yet make original MarketRisk's configured
cross-gamma filter executable: the XML resolver rejects that filter and the
raw-market adapter does not yet bind its selected pair list to this kernel.
The adapter must resolve the configured filter to registered factor-key pairs
and pass those pairs as `cross_pairs`. The report serializer must emit
`RepricedFactor.target_shift` and normalized P&L fields; cross rows must use
`RepricedCrossFactor.factors`, `target_shifts` and `cross_gamma_pnl`. Those are
integration contracts, not proof that the original mixed portfolio or its
configured par risks can be priced.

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

## Original MarketRisk coverage inventory

The original `ore_sensi.xml` entrypoint is a mixed run, not an executable
raw-price sensitivity request in the current bounded market adapter. It
activates NPV, cashflow, curves and sensitivity analytics; the sensitivity
analytic requests model recalibration, par sensitivity and Jacobian output.
Its 24-trade portfolio mixes supported product names with credit, option,
inflation and other trade types. The source audit retains hashes for the
entrypoint, sensitivity config and portfolio, all portfolio trade types, and
shift details for risk families represented by the current parser. It reports
other families and controls as blockers so a partial selection cannot be
mistaken for full ORE coverage.

The configured rate subset has three discount curves and ten index curves,
each with 16 tenors. The generic shift is absolute 1 bp, while the `IR_FD`
override is absolute 10 bp and central. Every rate entry also has a par
conversion block. These are built curve nodes, so mapping them to raw market
quotes requires the selected curve build and its quote-to-node Jacobian; the
raw adapter cannot treat a tenor label as a quote ID. The FX subset has
`USDEUR` and `GBPEUR`, each shifted 1% relative and forward. They map to the
explicit inverse raw sources `FX/RATE/EUR/USD` and `FX/RATE/EUR/GBP`; inverse
orientation itself is supported by the selected FX node binding.

The original sensitivity-stress entrypoint is also mixed: its config contains
rate and FX factors alongside volatility, credit, equity and inflation
families, plus cross-gamma filters. The stress file defines two multi-factor
stress cases. Those analytics are inventoried but are outside the raw
single-factor report slice. The report renderer emits ORE's accepted
10-column aggregate sensitivity record; it does not fabricate trade rows or
par, cross-gamma, recalibrated-model or stress results.

The original MarketRisk source still cannot be repriced end to end by this
slice. The raw request reader rejects its active curves/sensitivity analytics
and mixed portfolio; source-specific FX-forward conventions are ambiguous;
the selected market also contains an index name and curve-helper segment that
the current market-input adapter cannot resolve. Resolving those requires
shared market/trade/calibration work. Until then, the MarketRisk audit is a
coverage inventory and the ORE report writer is exercised with independent
raw-fixture bump-and-reprice results, not native MarketRisk parity evidence.

This path does not run stochastic scenarios, XVA, model calibration or native
ORE. It requires an explicit `layout_version`; the current raw fixtures do not
provide an ORE risk-index layout, so their tests supply a versioned layout.
