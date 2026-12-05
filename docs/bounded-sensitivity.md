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
