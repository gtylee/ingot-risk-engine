# Ordinary exposure and credit for stochastic GBP/USD forward

`ingot.adapters.scenario_inputs.raw_fx_credit` adapts one validated stochastic USD
bank-account forward run to the existing identity-bound exposure kernel. It
constructs a raw USD mark cube, sets the numeraire to the simulated USD bank
account, and deflates the marks exactly once. The existing exposure kernel
computes pathwise positive and negative parts before averaging; the existing
CVA/DVA kernel applies caller-supplied survival decrements and recoveries
without a second discount factor.

The caller supplies `BoundNettingCredit` with the same scenario identity,
netting set, USD currency, exact exposure dates and model clock, trade
counterparty obligor, and a distinct own obligor. `credit_source_kind` must be
`synthetic_nodes` or `raw_typed`, with matching provenance on `CreditInputs`.
`raw_typed` means the caller already supplied dated typed survival and recovery
inputs; this adapter does not bootstrap raw CDS quotes. Both source labels use
the same deterministic independent-credit integration.

Signed settlement payments stay in the original path result. The adapter
preserves their discounted cumulative gain exactly and checks raw payments
against one USD bank-account division. This is ordinary endpoint CVA/DVA on
ex-dividend marks. It does not include settlement gap risk, MPOR collateral
closeout, stochastic default, or calibrated credit input claims.
