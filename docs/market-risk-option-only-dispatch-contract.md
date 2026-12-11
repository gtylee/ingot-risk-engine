# Option-only MarketRisk dispatch: deferred composition contract

The dedicated raw source option adapters can now consume a zero-rate/FX state
without a par conversion Jacobian; see the
[SensiSmile native reconciliation](market-risk-swaption-native-reconciliation.md).
They use actual source portfolio dependencies and retain the contractual
strike. The **combined** dispatcher still accepts only
`reprice_combined_market_risk_scope(ore_xml=...)`; it selects product
adapters from the raw portfolio and its full aligned rates/FX requirements.
This is not a public option-only combined CLI guarantee.

The original design proposal below remains a follow-up, **not an implemented
API**: allow a validated source product scope to be passed to the combined
dispatcher, then build one aligned zero-rate/FX state and invoke only the
represented adapters. For zero-only requests, a par Jacobian would be absent;
a product needing par conversion would reject with its missing dependency
named. The default all-trade dispatch would retain its current semantics.

SensiSmile contains equity options alongside a swaption; validating its
dedicated swaption adapter does not validate an all-product request. Do not
remove or ignore other requested products to manufacture a complete report.
