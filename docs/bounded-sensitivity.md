# Bounded sensitivity repricing

`adapters.risk_inputs.ore_sensitivity` resolves parsed ORE `SensitivityAnalysis`
definitions through the semantic `RiskFactorRegistry` and one explicit ORE
layout version. Each resolved shift retains its ORE label, semantic key, source
quote, selected market role, representation, unit and explicit currency.
Unknown buckets, mismatched labels or roles, built-node shifts, keyed shifts,
par conversion, spreaded structures and model recalibration fail closed. ORE
cross-gamma prefixes resolve to registered factor-key pairs; unmatched prefixes
and duplicate selected pairs fail closed. Only `pricing_only_no_model` is
supported.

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

The resolver returns the resolved shifts, `ComputeGamma` setting and selected
cross pairs together. `reprice_raw_request` accepts that pair list and rebuilds
each joint-UP state through the same valuation callback. The ORE report writer
uses target shift sizes for both single-factor and cross rows; cross rows leave
Delta as `#N/A` and place the normalized joint-UP result in Gamma. This wires
the configuration-to-kernel-to-report contract for the supported raw quote
slice; it does not resolve built-node par risks or make the original mixed
portfolio executable.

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
reuse, coupon policy, target-shift output, and ORE-configured joint-UP cross
gamma against independent rebuilds. The capability audit for original ORE
MarketRisk inputs lives in
`adapters.risk_inputs.market_risk`; it reports unsupported selectors and does
not claim to produce prices. The separate typed scope adapter is described
below. The native MarketRisk configuration's keyed shifts and par conversion
remain outside this slice.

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
orientation is now validated against the original `xois_eur` pricing and
sensitivity roles through `resolve_selected_fx_risk_bindings`. That check
returns typed node/source bindings and verifies source quote values.

`adapters.risk_inputs.market_risk_scope.build_market_risk_fx_scope` now builds
an explicit typed slice from the unchanged source. It retains the four active
analytics, all 24 source trade identifiers, all configured sensitivity
families and factors, the `curves` analytic configuration, all active output
filenames, and sensitivity controls. Its selected set contains the one source
FX forward and its `USDEUR` spot dependency; the GBP spot, rate nodes, other
factor families, other trades and all ORE report outputs remain explicitly
deferred. The parser selects only those source trades and the NPV input through
the common typed request path. `FXFWD`'s `SensitivityTemplate` engine parameter
is accepted as metadata; duplicate unrelated pricing-engine product entries
do not block the selected trade.

The original sensitivity-stress entrypoint is also mixed: its config contains
rate and FX factors alongside volatility, credit, equity and inflation
families, plus cross-gamma filters. The stress file defines two multi-factor
stress cases. Those source-specific mixed stress analytics are inventoried but
remain outside the raw quote-risk slice. The report renderer emits ORE's
10-column aggregate sensitivity record; it does not fabricate trade rows,
par, recalibrated-model or stress results.

The typed scope now builds the selected FX-forward discount curve from the
source `YieldCurve` configuration. For the pinned `USD-IN-EUR` selection, the
recipe resolves the EUR discount curve, USD and EUR projection curves, FX
forward quote conventions, and resettable USD/EUR basis conventions. It uses
the shared helper bootstrap and resettable-basis kernels, then evaluates the
selected FX forward through the common cashflow and pricing interfaces. The
configured `USDEUR` node retains its inverse mapping to `FX/RATE/EUR/USD`; a
node bump converts back to that raw quote and independently rebuilds the full
selected curve before repricing. Quote-to-pillar residuals and the selected
source binding are returned as typed evidence. The test compares the original
trade's base NPV with the pinned MarketRisk SMRC expected output, without
running native ORE. It also converts the configured inverse-node bump to the
raw EUR/USD quote, rebuilds the configured market independently, and checks the
repriced NPV against that separate bumped build.

The pinned files contain two different historical base NPVs for this trade:
`SMRC/smrcdetail.csv` records 179397.79 EUR, while
`Sensi/sensitivity.csv` records 179362.44 EUR. The candidate matches the SMRC
valuation; the sensitivity file's base and delta are therefore not used as a
numerical parity claim for this raw repricing slice. The discrepancy remains
open with the deferred sensitivity/report contract.

This remains a bounded raw repricing slice. The original active cashflow,
curves and sensitivity report artifacts, configured rate nodes and their par
conversion, other risk families, other trades, model recalibration, stress
analytics and Jacobian outputs remain deferred. No partial report is emitted
as if it fulfilled those analytics. The curve recipe resolves configured
curve IDs and currencies; it has no MarketRisk-specific currency defaults.

This path does not run stochastic scenarios, XVA, model calibration or native
ORE. It requires an explicit `layout_version`; the current raw fixtures do not
provide an ORE risk-index layout, so their tests supply a versioned layout.
