# Bounded sensitivity repricing

`ingot.sensitivity.resolver` maps parsed `SensitivityAnalysis` definitions to
the existing semantic `RiskFactorKey` registry and one explicit ORE layout
version. Supported shifts are whole-year EUR discount zero-rate **raw quotes**
and oriented FX spot **raw quotes**. The resolved record retains the ORE
type/name/index label, bucket, representation, unit, currency and source key.
Unknown buckets, reversed FX orientation, built-node shifts, keyed shifts,
par conversion, spreaded structures, cross gamma and model recalibration fail
closed. The model policy is explicitly frozen.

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
Both adapters reject unsupported contracts. Swap and FX tests check quote-unit
P&L, incremental versus clean equality, and a smaller-shift derivative check.
