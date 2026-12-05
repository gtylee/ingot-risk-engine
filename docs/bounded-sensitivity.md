# Bounded sensitivity repricing

`ingot.sensitivity.resolver` maps parsed `SensitivityAnalysis` definitions to
the existing semantic `RiskFactorKey` registry and one explicit ORE layout
version. Supported shifts are whole-year EUR discount zero-rate **raw quotes**
and oriented FX spot **raw quotes**. The resolved record retains the ORE
type/name/index label, bucket, representation, unit, currency and source key.
Unknown buckets, reversed FX orientation, built-node shifts, keyed shifts,
par conversion, spreaded structures, cross gamma and model recalibration fail
closed. Only `pricing_only_no_model` is accepted; frozen-model valuation also
requires a bound model snapshot and is unavailable here.

`reprice_sensitivities` rebuilds EUR discount quote scenarios with the shared
`MarketBuildCache` and `build_eur_discount_snapshot`. FX spot quotes are passed
to a caller-supplied pure pricing callback as quote currency per base currency.
The callback receives immutable curve data and FX mappings and may construct a
disposable runtime curve. No QuantLib handle is retained in the cache. Base
quotes are copied. Forward, backward and central deltas use the actual shift;
gamma scenarios and output are omitted when `ComputeGamma=false`, except a
down scenario required by backward or central delta arithmetic. No target-shift
rescaling, cross gamma, par conversion or report writer is implied.

Unit tests use a hand-priced EUR zero-coupon bond and USD/EUR spot exposure,
compare analytic bump P&L, confirm exact ORE labels, and compare incremental
and clean market fingerprints. This is a callback slice, not raw ORE portfolio
or model execution.

The result identifies its valuation mode as `pricing_only_no_model`. It does
not bind a calibrated or frozen stochastic model. FX base and every generated
up/down quote must remain positive and finite; invalid scenarios are rejected
before the first pricing callback. The typed `eur_fx_forward_pricer` values a
deliverable EUR/USD exchange in EUR using a rebuilt EUR discount curve, the
oriented USD/EUR spot, and a market `EvaluatedFXForward` that binds the frozen
USD discount factor to its resolved settlement date. Settled, as-of and
pre-contract settlement dates are rejected. The typed
`euribor_swap_pricer` values one future-start EUR fixed versus EURIBOR-6M swap
with a rebuilt EUR discount curve and an explicit frozen projection snapshot;
it constructs disposable QuantLib curves and a vanilla swap for each call. A
floating coupon fixing on or before as-of is rejected after QuantLib resolves
the actual adjusted schedule and coupon dates. This slice does not bind an
observed fixing history or a same-day fixing policy. A March 2024 regression
shows the unguarded valuation changes under an ambient same-day fixing while
the adapter rejects that contract in either global history state.

`reprice_raw_dual_curve` adds a bounded quote-level path for the named
EUR-EURIBOR-6M builder. It takes typed raw deposit, FRA, and swap quotes,
semantic EUR zero-rate quotes, a registry, and a pricing callback. The shared
market graph rebuilds the projection node when an index quote changes and
rebuilds both nodes when a discount quote changes. The `IndexCurves` resolver
requires an exact tenor bucket and an ORE layout label; duplicate or ambiguous
bucket mappings fail closed. `euribor_dual_curve_swap_pricer` reprices the
existing future-start vanilla swap using both rebuilt curve snapshots and the
adjusted coupon-fixing guard. A resolved FX forward callback may use the same
graph and oriented spot quote. Results retain source quote units (`decimal`
rates, `quote_per_base` FX), actual shifts and pricing-currency P&L. Built-node
shifts, par conversion, cross gamma and model recalibration remain unsupported.
This path performs deterministic pricing only; it does not execute a stochastic
scenario or XVA engine.

Because the QuantLib helper bootstrap can consume an ambient as-of EURIBOR
fixing, this raw path rejects any actual named-index history on or before as-of
before its first market build. QuantLib's empty time-series placeholder is not
treated as a fixing. The regression injects a same-day 90% fixing and verifies
the run fails closed instead of returning contaminated P&L.

An optional IBOR helper with `rate=None` must be absent from semantic base
quotes and cannot be selected for a shift. A quoted rate of `0.0` remains an
active helper and is rebuilt normally. This prevents an omitted helper from
producing a false zero delta or gamma; the zero-rate regression compares cold,
warm and fresh market outputs.

`reprice_raw_request` connects unchanged supported raw ORE pricing inputs to
source-quote sensitivities. It reads the existing `RunRequest` and selected
`MarketSnapshot`, resolves each `QuoteKey` to an exact direct-zero curve quote
or oriented FX spot, bumps that source value, and independently calls
`build_market_from_snapshot`, `evaluate_cashflows`, and `price` for base, up,
and down states.
The result carries the selected trade IDs and base-currency P&L unit; each
factor retains its ORE label, source quote ID, quote unit and actual shift.
The cache holds only immutable selected quote data, never a `BuiltMarket` or
QuantLib handle. Tests use the unchanged `minimal_eur_swap` and `fx_gbp_usd`
fixtures, compare each up/down NPV against a separate raw market rebuild, and
confirm cold, warm and fresh results agree. This raw pricing path does not run
scenario, XVA, par conversion or model recalibration.

The raw request driver requires an explicit `layout_version` and verifies that
every supplied ORE type/name/index exactly matches `registry.encode` for its
semantic key. It also checks family, qualifier and bucket against that key
before building a market. The unchanged `minimal_eur_swap` and `fx_gbp_usd`
fixtures have no sensitivity configuration or ORE risk-index layout, so their
tests supply a versioned layout explicitly. A native MarketRisk sensitivity
file contains keyed shifts and par conversion outside this bounded slice; it
cannot be silently treated as the fixtures' risk layout.
