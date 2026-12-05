# Raw GBP/USD forward scenario slice

`ingot.adapters.scenario_inputs.raw_fx.price_raw_gbpusd_forward_scenarios` selects one
deliverable GBP-bought, USD-sold forward from an ORE input directory. It reads
raw EUR/GBP and EUR/USD spot quotes, rolls them to the valuation date using
their configured conventions, and uses their ratio for USD per GBP. The
market compiler resolves the forward's actual settlement date, including FX
spot-day rules. GBP and USD discount curves come from the selected raw market
configuration; their source day counts and quote provenance remain in the
shared ACT/365F model-clock views.

The USD quote-currency path sampler uses deterministic GBP and USD rates and
a caller-supplied constant GBP/USD lognormal volatility. That volatility is an
explicit model assumption, not an inferred or calibrated market quote. The
existing FX path valuer returns pre-settlement USD marks, one signed pair of
settlement legs on the exact resolved date, and zero ex-dividend marks after
settlement. The discounted cumulative gain is checked against its time-zero
mark within five standard errors under the USD measure.

This is a single selected trade path slice. It does not price a portfolio,
simulate stochastic GBP/USD interest rates, infer an FX volatility surface, or
calculate XVA. Source curves must cover every requested observation and the
resolved settlement; unsupported horizons fail closed.
