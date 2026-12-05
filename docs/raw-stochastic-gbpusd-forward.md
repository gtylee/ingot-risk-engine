# Raw GBP/USD forward with stochastic rates

`ingot.adapters.scenario_inputs.raw_stochastic_fx` binds the same raw ORE GBP/USD
forward, EUR/GBP and EUR/USD spot quotes, resolved settlement, and GBP/USD
discount curves as the deterministic-rate raw FX adapter. It then uses the
validated `simulate_domestic` five-coordinate Gaussian sampler under the USD
bank-account measure. Caller-supplied typed GBP and USD LGM parameters must
carry the raw valuation date and shared ACT/365F model clock; both must have
nonzero rate volatility. Constant GBP/USD lognormal volatility and the
three-factor correlation matrix are explicit assumptions.

The existing `price_domestic_fx_forward` values both signed legs from the
stochastic conditional bonds, pays their domestic equivalent once on the
market-resolved settlement date, and leaves ex-dividend marks at zero from
settlement onward. Its pathwise USD bank-account deflator applies once. A
20,000 path test checks the mean of discounted marks plus accumulated
discounted payments at every observation against the deterministic time-zero
mark within five standard errors. Model and curve fingerprints reject source
mismatches.

This is an uncollateralized forward path slice with manual model parameters,
FX volatility, and correlation. It does not claim calibrated FX volatility,
stochastic cross-currency basis, or an XVA result.
