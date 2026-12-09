# Bounded sensitivity repricing

`adapters.risk_inputs.ore_sensitivity` resolves parsed ORE `SensitivityAnalysis`
definitions through the semantic `RiskFactorRegistry` and one explicit ORE
layout version. Each resolved shift retains its ORE label, semantic key, source
quote, selected market role, representation, unit and explicit currency.
Unknown buckets, mismatched labels or roles, unbound built nodes, keyed shifts,
par conversion, spreaded structures and model recalibration fail closed. ORE
cross-gamma prefixes resolve to registered factor-key pairs; unmatched prefixes
and duplicate selected pairs fail closed. Only `pricing_only_no_model` is
supported.

`sensitivity.repricing.reprice_factor_sensitivities` owns only finite-difference
arithmetic over resolved semantic factor values, whether a selected source is a
quote or a built curve node. It has no ORE, XML, currency, market graph or
product dependency. For each base and shifted factor map, an injected valuation
returns an NPV, fingerprint and rebuild counts. The kernel retains the actual
applied shift and the ORE target shift separately. Forward,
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

`adapters.risk_inputs.market_risk_scope.build_market_risk_fx_scope` builds an
explicit typed slice from the unchanged source. It retains the four active
analytics, all 24 source trade identifiers, all configured sensitivity
families and factors, the `curves` analytic configuration, all active output
filenames, and sensitivity controls. The selected pricing request contains the
one source FX forward. Its ORE simulation-market risk set contains the 16
configured EUR discount nodes, the 16 configured USD discount nodes, and its
`USDEUR` spot dependency. GBP discount and spot nodes, index nodes, other risk
families, other trades and ORE report files remain outside this scoped result.
The remaining 23 trades stay outside this scope. Two vanilla swaps parse as
typed input, but their common-kernel base NPVs do not yet match saved ORE
evidence; the other 21 fail the current typed request path on unsupported
product terms or trade types. The selected FX-forward request uses the common
parser, cashflow and pricing interfaces.
`FXFWD`'s `SensitivityTemplate` engine parameter is accepted as metadata;
duplicate unrelated pricing-engine product entries do not block the selected
trade.

The original sensitivity-stress entrypoint is also mixed: its config contains
rate and FX factors alongside volatility, credit, equity and inflation
families, plus cross-gamma filters. The stress file defines two multi-factor
stress cases. Those source-specific mixed stress analytics are inventoried but
remain outside the raw quote-risk slice. The report renderer emits ORE's
10-column aggregate sensitivity record; it does not fabricate trade rows,
par, recalibrated-model or stress results.

The source-bound recipe resolves the selected `USD-IN-EUR` discount curve,
EUR discount dependency, USD and EUR projection curves, FX-forward conventions,
and resettable USD/EUR basis conventions. It uses shared helper-bootstrap and
resettable-basis kernels. For ORE sensitivity rows, the adapter then resamples
the selected discount curves on the configured ORE simulation grid and applies
the configured discount-node and FX-spot moves to that market through the
common cashflow and pricing interfaces. Discount nodes retain explicit
`BuiltNodeKey` bindings to the selected curve IDs. The `USDEUR` spot node
retains its inverse mapping to `FX/RATE/EUR/USD`; ORE spot bumps move that
oriented node while keeping the already-built discount curves fixed. The
separate raw-quote spot-bump path still rebuilds the configured source curve
and is not reported as an ORE spot-node sensitivity.

The pinned `ore_smrc.xml` and `ore_sensi.xml` use the same date, market inputs,
pricing configuration, and FX-forward terms. The difference comes from the
analytics' market state. ORE C++ `SMRC::tradeDetails` reads the instrument NPV
on the original pricing market. `SensitivityAnalysis::generateSensitivities`
instead builds a `ScenarioSimMarket`; `ScenarioSimMarket::addYieldCurve`
samples the original curves at the `simulation.xml` tenor grid and rebuilds
log-linear discount curves for the sensitivity cube. The original curve
valuation is therefore not the sensitivity cube's base valuation. This slice
now carries a typed sensitivity market built by the risk input adapter. It
uses ORE's unadjusted `asof + tenor` dates, the source day counter separately
for each discount curve, and the ORE `TARGET` curve calendar. The legacy
boolean extrapolation setting maps to ORE's `FlatFwd` default. Configured rate
nodes use ORE's triangular zero-rate shift profile; inverse FX nodes move the
mapped spot quote while keeping the selected discount curves fixed. The
numerical replay uses the shared QuantLib curve and pricing interfaces, and
the focused tests cover an unadjusted TARGET holiday date, distinct curve
clocks, spot orientation, and the configured 10Y rate shifts:

| Measure | Pinned sensitivity output | Shared-kernel grid replay | Replay minus pinned |
|---|---:|---:|---:|
| Base NPV (EUR) | 179362.44 | 179361.41 | -1.03 |
| `USDEUR` +1% relative spot delta (actual node shift 0.008831293) | -7805.51 | -7805.44 | +0.07 |
| EUR discount 10Y +0.0001 zero-rate delta | -950.23 | -947.07 | +3.16 |
| USD discount 10Y +0.0001 zero-rate delta | +772.68 | +770.11 | -2.57 |

The source-built original market prices at 179397.79 EUR, matching the pinned
SMRC detail output. Regridding moves the replay base to 179361.41 EUR, close
to the sensitivity base but still 1.03 EUR away. The FX risk comparison also
shows why rebuilding the full curve on a raw spot quote bump is not an ORE
spot-node sensitivity: that path gives -7804.31 EUR, because the selected
FX-forward and resettable basis curve is rebuilt as well. The residuals in
the grid replay remain unresolved; without a native run this work cannot
separate exact ORE curve-construction details from drift in the historical
outputs. These values are diagnostic evidence, not a fresh native parity
claim.

The selected trade produces 33 single-factor rows: 32 discount nodes and one
FX spot. It also produces the 120 configured EUR/EUR discount cross-gamma
pairs. The saved native sensitivity file has six rows for this trade, covering
the two active discount nodes on each currency, the FX spot, and the EUR 10Y / EUR
15Y cross row. The table compares those saved rows with the common-kernel replay
at the native file's displayed precision. The base and selected deltas retain
the measured residuals above; these are diagnostics, not a parity claim.

| Source factor | Replay delta | Saved delta | Replay minus saved |
|---|---:|---:|---:|
| EUR discount 10Y | -947.0741 | -950.23 | +3.1559 |
| EUR discount 15Y | -19.7275 | -16.58 | -3.1475 |
| USD discount 10Y | +770.1103 | +772.68 | -2.5697 |
| USD discount 15Y | +16.0413 | +13.48 | +2.5613 |
| `USDEUR` relative spot | -7805.4427 | -7805.51 | +0.0673 |
| EUR 10Y / EUR 15Y cross gamma | +0.01946 | +0.02 | -0.00054 |

The EUR 10Y gamma replay is +0.93534 versus +0.94 saved; the USD 10Y gamma is
-0.76057 versus -0.77 saved. The native sensitivity base is 179362.44 EUR and
the replay base is 179361.4056 EUR, leaving the measured -1.0344 EUR gap.
Focused tests independently apply EUR 10Y and EUR 15Y node moves together, and
independently replay the selected FX spot node. The typed node result is
available from `reprice_market_risk_node_scope`. The report-input adapter
projects it into the shared typed ORE sensitivity row schema, and the report
serializer returns the configured sensitivity CSV with the selected source
trade ID plus a coverage sidecar derived from that output filename. The sidecar
retains the 23 excluded trade IDs, omitted risk factors and cross-gamma filters,
par conversion entries, deferred controls, and active output files. These
artifacts are available to a caller; engine/CLI publication is not wired. FX
trade-currency subrows remain unsupported.

This remains a bounded source repricing slice. Original cashflow and curve
reports, par conversion, index and other risk families, other trades, model
recalibration, stress analytics, Jacobian outputs, and FX trade-currency
sensitivity subrows remain deferred. The source's `IR_FD` keyed 10bp central
rate overrides are retained in the exclusion inventory; selected FX-forward
discount rows use the generic 1bp forward shifts seen in the saved sensitivity
file. No partial report is emitted as if it fulfilled the active ORE
analytics. The curve recipe resolves configured curve IDs and currencies; it
has no MarketRisk-specific currency defaults.

## Linear swap extension status

The raw adapter can now parse the source's `SWAP_EUR` and `SWAP_EUR_12Y` as
typed vanilla swaps, preserve their separate payment-date conventions, and
build the selected `EUR1D` discount and `EUR6M` projection curves through the
common market builder. This source path also skips unselected raw quote rows
before duplicate checks, ignores configured helper sections with no quotes,
reads ORE's ISO-form fixing dates, and builds curve dependencies in order. A
focused source regression verifies the distinct configured curve roles and
ordinary SMRC pricing; it does not add swap rows to the MarketRisk report.

The original source-market valuation now reconciles to saved SMRC evidence.
With the selected `EUR1D` discount curve, separate `EUR6M` index curve, source
fixings, and the default `useAtParCouponsCurves=true` /
`useAtParCouponsTrades=true` policy, `SWAP_EUR` prices at approximately 0.00
EUR and `SWAP_EUR_12Y` at 180,822.139 EUR. Saved SMRC values are 0.00 and
180,822.14 EUR. The focused regression also checks the 60 and 36 contractual
cashflows and all 64 floating reset values.

The previously reported +331.49 EUR and +16,100.68 EUR differences compared
those source-market SMRC values with the saved Sensi `Base NPV` values
(-331.49 and 164,721.46 EUR). They are different valuation states: ORE's
sensitivity path first constructs `ScenarioSimMarket`. Its C++
`ScenarioSimMarket::addYieldCurve` resamples each configured index's actual
`iborIndex(...)->forwardingTermStructure()` on the simulation grid, using that
index's day counter and fixing calendar, then clones the index onto the rebuilt
curve. The adapter now rebuilds configured index curves as well as discount
curves, using each index's forwarding curve, curve day counter, fixing calendar,
and configured simulation tenors. It pins QuantLib's evaluation date to the
source as-of and sets the configured curve coupon policy while sampling lazy
source curves, then restores both global settings. The earlier direct projection
grid attempt sampled those lazy curves at the host date instead of the market
as-of; that produced the large mismatch.

### Distinct aligned and unaligned sensitivity states

The apparent +294.437376 and -98.629141 EUR residuals were a comparison
between two different sensitivity states, not stale reference data. Native
`OREApp` defaults `alignPillars` to `parSensitivity` when the former is absent.
`ParSensitivityAnalysis::alignPillars` then replaces the simulation-grid
tenors with the latest relevant dates of the par instruments, and
`SensitivityAnalysis::overrideTenors` makes the raw bumps use those dates
while retaining the displayed nominal tenor labels.

The rates scope now honours both controls. The selected ORE `ParConversion`
instruments and convention identifiers determine the actual pillars:
deposit helpers use the selected index's calendar and day count with the
requested helper tenor; OIS uses native MakeOIS defaults; IRS uses native
MakeVanillaSwap fixed/floating calendars and conventions, considering the
last coupon's forecast-end date for its latest relevant pillar. These are
source-derived, not adjustments fitted to a reference NPV. The common
zero-rate bump calculation uses the actual grid clock, including aligned
pillars. The par quote path removes today's fixing in a scoped QuantLib
context and restores the caller's index history and settings.

Fresh native comparisons use ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`
and executable SHA-256 `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.
The original `ore_sensi.xml` SHA-256 is
`7212da4215ee52006c6986cc1d4996c04acaf4bcfb057b23a527d4f9839d14a7`.
Both cases select the two source swaps in the scratch native portfolio;
only unrelated curves reporting is disabled there. For the explicit
nonaligned run, both separate raw-input trees set `parSensitivity=N`.
For the original aligned run, INGOT reads the unchanged entrypoint and
native retains `parSensitivity=Y`. Source market, curve definitions,
fixing history, simulation config, raw quotes and shifts remain unchanged.
Native outputs are used solely for comparison.

| Mode | Source trade | INGOT Sensi base (EUR) | Fresh native (EUR) | Published raw/cross/par rows |
| --- | --- | ---: | ---: | ---: |
| N / unaligned | SWAP_EUR | -37.052624125 | -37.05 | 25 / 79 / — |
| N / unaligned | SWAP_EUR_12Y | 164622.830858664 | 164622.83 | 21 / 65 / — |
| Y / aligned | SWAP_EUR | -331.485549112 | -331.49 | 21 / 46 / 11 |
| Y / aligned | SWAP_EUR_12Y | 164721.458594396 | 164721.46 | 19 / 41 / 13 |

All published raw deltas, gammas and cross-gammas in **both** modes
reconcile to native's two-decimal reporting precision. For original
aligned mode the maximum absolute delta, gamma and cross-gamma differences
are EUR 0.004709, 0.004913 and 0.004990. All unpublished raw factors are
zero and cross pairs remain below the source publication threshold of
EUR 0.000001. The historical saved report remains unchanged and agrees
with the aligned native run.

### Selected rate par conversion

For the original aligned mode, the corresponding ORE `ParSensitivityAnalysis`
uses its single UP scenario to obtain the forward finite-difference
Jacobian of par rates with respect to raw node shifts. INGOT now uses that
same forward difference with the configured absolute shifts, then solves
the rank-checked existing conversion kernel. No fitted correction,
regularisation or oracle value is used. The result is a typed selected
portfolio par-P&L vector, with base par quotes and Jacobian evidence.

- All 32 selected par instrument quotes agree to within 4.82e-13.
- The complete selected 32×32 Jacobian agrees within 6.20e-13,
  and its inverse also matches native; condition number 1.3822.
- Native optimises and augments to 80 par axes for this two-trade
  selection. Its excluded raw axes have no influence on the selected par
  instruments. The integration test explicitly verifies this dependency
  closure before comparing the selected matrix.
- All 24 published per-trade par deltas reconcile to two-decimal native
  reporting precision, max absolute difference EUR 0.004544; unreported
  par deltas are below the configured EUR 0.000001 publication threshold.

Reproduce with
`INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_market_risk_rates.py`
and set `INGOT_PINNED_ENGINE_SOURCE` and `INGOT_ORE_EXECUTABLE` if required.
Selective native wall times were 2.70s unaligned and 3.25s aligned.

This is a bounded single-currency DEP/OIS/vanilla IRS par conversion,
covering configured discount and projection nodes for selected plain
swaps with absolute forward shifts. Other currencies' unsupported
helper families (including FXF, XBS), spreaded structures, explicit
par-helper discount overrides, subperiod IRS, model recalibration and
mixed-asset original report publication remain out of scope. A scoped
successful solve is not complete original MarketRisk gate acceptance.
The INGOT runtime does not run native ORE.

### Expanded original aligned rates/FX risk closure

The expanded source-bound route selects structurally supported single-currency
fixed/term-floating swaps and deliverable FX forwards. It closes the selected
curve axes under their configured par FXF and resettable XBS helpers and
configured cross-gamma filter. It uses the same raw-only source as the
selected two-swap gate above, independently of native output. FXF uses
native instantaneous spot and the relative discount factors; the resettable
flat-index XBS par helper uses the existing resettable basis cashflow kernel
with the native settlement-date FX-index reference. The curve/term-index
conventions and other-currency binding are read from the source. No sample
currency or named portfolio trade is hardcoded in the runtime.

On the **unchanged original par-enabled config**, four actual source trades
(`SWAP_EUR`, `SWAP_EUR_12Y`, `SWAP_USD`, `FXFWD_EURUSD_10Y`) are selected
automatically from 24 original trades. In the independent scratch native
run only the other 20 trades and unrelated curves reporting are removed.
This closes all 112 rate par axes in the resulting native sensitivity
run (two discount and five projection families), including FXF/XBS
helpers, plus one FX spot axis. FX spot P&L passes unchanged through the
par sensitivity stream as in native ORE.

| Native report | Scoped reconciliation |
| --- | --- |
| sensitivity.csv | all 155 keyed rows (67 single-factor, 88 cross-gamma), base/shift/delta/gamma and trade-currency columns exactly at report precision |
| parsensitivity.csv | all 113 keyed rows, exactly at report precision |
| scenario.csv | all 3,070 keyed rows, exactly at report precision |
| scenario_par_rates.csv | all 112 base and shifted par quotes, exactly at 12 decimals |
| sensitivity_config.csv | all 113 selected factor rows match 8-decimal values; 323 other native raw axes explicitly excluded |
| jacobi.csv | 1,541 matching sparse keys; maximum absolute numeric difference 4.1e-12 |
| jacobi_inverse.csv | maximum absolute numeric difference 1.18e-9 (16 omitted zero-level entries each at most 3e-12) |

Four Sensi base NPVs match to cents: -331.49, 164721.46, 8336.11,
179362.44 EUR, respectively. Jacobian condition number is 50.81;
converted deltas use the existing rank-checked linear solve. Forward
finite differences are computed from the actual source-aligned raw node
values. The selected 32-axis two-swap route remains independently tested.

Use `reprice_market_risk_rates_fx_scope(entrypoint)` followed by
`build_market_risk_rates_fx_reports(valuation)` for the typed result and
native-schema CSV artifacts (including the separate coverage ledger).
This does not register the shared CLI or claim a complete original
mixed-asset run: OIS/basis/cross-currency portfolio swaps, nonlinear
products, other FX pairs/helper families, other asset classes, model
recalibration and non-risk active reports remain explicitly outside
this selected scope. Sensitivity configuration and trade coverage are
partial; no stale output or native runtime is consumed.

Fresh native verification:
`INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_market_risk_rates_fx.py`.

### Combined original mixed-product MarketRisk reporting

`reprice_combined_market_risk_scope(ore_xml)` resolves all currently verified
product risk contributions on the same original raw source. It passes one
aligned rate market to the CCS, floating-swaps and FX-option lanes and the actual coupled
rate/credit par conversion. Independently selected equity pricing scopes
and credit curves retain their native source identities. All ten source
file hashes, reported factor labels, shift semantics, curve identities
and shared raw node values must agree; incompatible or stale inputs
fail closed.

`build_combined_market_risk_reports(valuation)` returns native-schema
CSV artifacts, a per-trade/per-factor coverage ledger and a source hash
scope receipt. It never invokes native ORE or reads saved outputs. It
does not claim complete NPV, cashflow or curve report publication, and
does not manufacture values for unsupported products.

The combined source contains four linear swaps/forwards, two cross-currency
swaps (including FX-reset notionals), two floating swaps (overnight/term
basis and single geared overnight leg), two FX options, two equity options
and two CDS trades (single-name and linear constituent basket): 14 of 24
actual portfolio trades. Their extra source-declared USD six-month
projection curve contributes 16 raw nodes and 16 par axes. The SIFMA
floating swap is explicitly excluded because the original simulation
market omits its index. The other nine remaining contracts are outside
the verified combined scope. This is a bounded combined risk gate, not
full original MarketRisk acceptance.

Fresh native scratch invocation (only those fourteen actual original trades
selected, unrelated curves reporting disabled, all quote/contract/risk
inputs and original `parSensitivity=Y` retained) verifies:

| Report | Result |
| --- | --- |
| sensitivity.csv | all 587 rows identical, ordering and all columns |
| parsensitivity.csv | all 441 rows identical |
| scenario.csv | all 11,140 keys and ordering identical; 11,138 rows exact, two reset CCS joint scenarios differ by one cent on ~19.5m NPVs |
| scenario_par_rates.csv | all 177 rows identical at 12 decimals |
| sensitivity_config.csv | all 209 selected rows identical; 227 other source axes not represented |
| jacobi.csv | 2,327 identical sparse keys; max absolute difference 4.1e-12 |
| jacobi_inverse.csv | max absolute difference 1.18e-9; omitted numerical zero entries at most 3e-12 |

The full 177×177 par matrix consists of the actual coupled 161-axis
rate/credit block (including the expanded 128-axis rate matrix) and the
16-axis independent equity discount block. The configured equity helper
set is single-curve DEP/IRS/OIS with no outside dependencies; the rate
and credit closures use other explicit discount roles. Source dependency
checks authorize the zero off-block entries; no incompatible Jacobians
are spliced together.

Native publishes a joint-UP scenario even when one factor has no economic
dependency on the selected CDS trade. The CDS product consumes its coupon-
currency discount curve and explicitly selected survival curves, not
forwarding indexes. For these configured mixed scenarios the existing
computed single-UP value is reused exactly; the coverage ledger identifies
the absent axis as a source-proven invariant, rather than claiming a new
pricing run. Four FX volatility factors have native report zero sentinels
for base and shift size; actual positive volatilities and applied shifts
remain in the typed result and coverage ledger.

The combined original INGOT computation took 17.7 seconds in the focused
run; native scoped run 4.05 seconds. The acceptance evidence is numerical,
not a claim of performance advantage on this deterministic risk example.

Fresh verification:
`INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_market_risk_combined.py`.

### Consolidated caps/floors and European swaption

The common source rate state now feeds both the source-normal cubic cap/floor
surfaces and the configured ATM normal European swaption matrix. The cap/floor
term-volatility par helpers are integrated as a triangular extension of the
existing rate/credit block: the common rate matrix and base quotes must be
identical, each optionlet helper may depend only on its named rate discount,
projection and own-currency volatility axes, and credit/swaption/equity factors
are absent from those helpers. Swaption volatility axes are direct raw/par
passthrough, not fabricated flat-cap-volatility helpers. Native scenario order
is the scenario generator ordering (not the risk-factor enum ordering).

Independent fresh source-only native selected 19-trade run (4.47s):

| Report | Comparison |
|---|---|
| sensitivity.csv | all 784 rows identical |
| parsensitivity.csv | all 618 rows identical |
| scenario.csv | all 14,239 keys; two reset CCS joint NPVs differ by one reporting cent |
| sensitivity_config.csv | all 281 selected native rows identical |
| scenario_par_rates.csv | all 237 quotes; max 3.11e-12 |
| jacobi.csv | max absolute difference 9.43e-8; nonmatching sparse entries at most 3.4e-11 |
| jacobi_inverse.csv | max absolute difference 4.94e-7; missing sparse values at most 3e-12 |

The residual matrix differences are in the native cap implied-volatility
finite-difference block, not the monetary sensitivity output. No reference
rounding or correction is applied at runtime. The original `ore_sensi.xml`
CLI invokes this consolidated pipeline and writes all seven native risk
reports, the explicit scope/coverage receipt and original generation manifest.
The CLI correctly returns incomplete while requested ordinary NPV/cashflow/
curves artifacts or portfolio types remain beyond the implemented scope.

### Consolidated original CPI and YY inflation swaps

The named inflation helper source closure introduces the GBP six-month
projection, zero-coupon inflation and year-on-year inflation axes. Every
shared nominal source factor/base value/shift and existing par helper column
must reconcile with the rate/equity matrices. The new inflation columns use
only the explicit helper dependencies from the source inflation adapter;
zero-coupon inflation maturity discount cancels, while YY helpers depend on
the selected nominal discount curve. The existing blocks are joined only
where these dependency sets connect them. Every local trade par contribution
is checked against the enlarged full matrix in shift-adjusted P&L units and
normwise backward error, rather than presumed correct after consolidation.

A fresh selected native 21-trade run completed in 4.23s. The combined
original input (24 source trades, no runtime native output) produced:

| Report | Comparison |
|---|---|
| sensitivity.csv | all 879 rows/columns/ordering identical |
| parsensitivity.csv | all 667 rows/columns/ordering identical |
| scenario.csv | all 15,473 keys/order; 15,471 exact rows, two earlier CCS cent differences |
| sensitivity_config.csv | all 321 selected source rows identical (115 other native axes outside scope) |
| scenario_par_rates.csv | 277 axes, max cap quote difference 3.11e-12 |
| jacobi.csv | max 9.43e-8; sparse omission/extra values ≤3.4e-11 |
| jacobi_inverse.csv | max 4.94e-7; missing sparse values ≤3e-12 |

The coherent 277-axis par matrix consists of 233 coupled common rates,
credit, cap-volatility and YY axes; 32 coupled independent nominal discount
and projection axes for the second nominal market; and 12 independent zero
inflation axes. No economic report discrepancies arise from the matrix
rounding residual. The three remaining trade exclusions are the source
synthetic credit tranche, index CDS option and SIFMA swap lacking a simulated
index. Ordinary requested NPV/cashflow/curve publication remains explicitly
partial rather than inferred from simulated sensitivity base NPVs.

## Independent traded FX cross and third-currency reporting

A deliverable forward's discount curves and its **traded FX pair** determine
its sold-currency NPV. The reporting currency converts that local NPV once;
the notional's currency is converted separately. Both the ordinary selected
market and its sensitivity-role raw view retain the configured traded pair
even when neither leg uses the reporting currency. A direct or inverse
configured pair takes precedence over a longer reporting-currency path.
If no such pair is configured, a genuinely selected unambiguous graph path
may resolve the cross; no raw market quote is silently borrowed from another
role.

This follows pinned native `DiscountingFxForwardEngine::calculate`: the
builder supplies the bought/sold spot and the instrument values the physical
exchange in sold currency. Independent risk shocks need not preserve
triangular no-arbitrage. Two separately converted discounted legs through a
third currency are only equivalent to the native local value when their
reporting-rate ratio equals the traded pair.

On an independently staged, previously unseen five-trade GBP-reporting
book, a 1% relative central bump to inverse GBP/EUR (the source EUR/GBP quote
moves reciprocally) must not affect the EUR/USD forward or USD/GBP forward.
Fresh native ordinary pricing in the base and each raw shock gives a book
delta of +2,102.0008065 GBP and gamma of -42.040015 GBP. Before preserving
the traded cross INGOT incorrectly produced -11,835.8248825 and
+236.7164977 GBP. The corrected raw repricer produces +2,102.0008065477
and -42.0400161310 GBP, respectively. This is raw-quote sensitivity
evidence, not a claim that every native market-risk par configuration is
supported. The explicit evaluated traded cross is also carried through
FX path/valuation and additional-results consumers.

The same direct-source rule applies to raw stress and simulated forward
initialization. The flat GBP/USD test fixture has a separately configured
GBP/USD quote and two EUR reporting crosses. Independent pinned native
ordinary repricing before and after a +1% raw EUR/GBP stress keeps the first
GBP-bought/USD-sold forward at **36.929287 USD / 35.172659 EUR**. Its
GBP notional conversion changes, but the traded spot and USD→EUR report
conversion do not. The old stressed expectation of -12,837.37 EUR arose
from incorrectly substituting the reporting-cross ratio for the configured
traded rate.

For the OIS-bootstrap raw forward fixture, seeded simulated time-zero
marks use the selected **GBP/USD** quote (native USD NPV 5752.544172,
EUR NPV 5479.048110), with both reporting quotes retained in the source
snapshot. The generic shortest-path resolver records the actual source
pair(s) used; a specifically configured direct or inverse route wins,
and only an absent direct pair allows an unambiguous configured cross.
Deterministic and stochastic FX simulations now share that initialized
traded rate. Opt-in native tests independently reproduce both the raw
stress boundary and time-zero local/reporting NPVs.

### Portable implied-normal-volatility checkpoint

Linux CI #8 (`b43a8ea`) observed 0.01357075823102173 versus the stored
0.013570758226 flat normal par volatility on the same source cap helper;
the earlier Mac recomputation gave 0.013570758229102845 (largest of its
60 comparisons; the next discrepancy was 5.75e-13). The implied-volatility
helper uses the existing native NewtonSafe solver with 1e-6 x-accuracy,
not an exact symbolic inverse. The source-recorded quotes have twelve
decimal places. The portable base-vol check permits ten last printed
quanta (absolute 1e-11, zero relative tolerance), equivalent to 1e-7 vol
basis points and ten million times tighter than the source one-bp shift.
Every original raw/par axis and source checksum, matrix condition and
linear residual, and all 148 independent cap/floor par delta rows at
money-report rounding remain checked. No model/solver/output change.
