# Sourced USD credit and FX settlement MPOR

`ingot.adapters.scenario_inputs.raw_fx_mpor` binds two explicitly named USD
`SpreadCDS` inputs to the same raw USD discount curve used by a stochastic
GBP/USD forward run. The parser requires constructed, date-prefixed CDS spread
and recovery quotes, exact convention XML, and a matching discount CurveId.
Both the short `USD1D` and qualified `Yield/USD/USD1D` identifiers select the
same configured USD curve, and the supplied identifier remains in provenance.
The existing QuantLib helper bootstrap reprices those quotes and keeps source
digests. This fixture credit is constructed test market data, not a claim that
the FX ORE input supplied CDS quotes or that credit was calibrated from it.

Endpoint exposure and MPOR closeout are distinct outputs. Endpoint CVA/DVA
uses ex-dividend marks divided once by the USD bank account at each exposure
date. MPOR uses an identified signed settlement payment ledger. A payment in
`(default, closeout]` is accumulated from payment to closeout with the path's
explicit USD bank-account ratio. The raw closeout adds that amount to the
ex-dividend closeout mark and subtracts frozen cash collateral. Default
probability increments remain indexed by default date; the closeout value is
divided once by the domestic bank account at the exact closeout date. The
integrator applies recovery and the pathwise positive/negative split without
another discount factor.
Endpoint and closeout bindings must carry the same model clock, recovery rates,
and survival probabilities on every shared date. Matching provenance text
alone cannot establish this consistency.

The adapter requires exact scenario dates for defaults, closeouts, settlement,
and margin calls. It does not infer historical payments, interpolate missing
dates, simulate correlated defaults, or claim calibrated FX volatility or XVA
parity with native ORE.
