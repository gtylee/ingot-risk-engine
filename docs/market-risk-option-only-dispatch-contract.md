# Proposed option-only MarketRisk dispatcher contract

The XML owner should expose the source portfolio product-type selection to the
combined MarketRisk dispatcher. The option-only SensiSmile inputs contain
`FxOption` and `Swaption` trades and request zero-rate factors, so the dispatch
must not build par instruments or invoke unrelated `EquityOption`, `CapFloor`,
credit, or inflation adapters.

Suggested interface:

```python
reprice_combined_market_risk_scope(
    ore_xml,
    *,
    product_types: frozenset[str] | None = None,
)
```

When `product_types` is supplied, validate it against the raw portfolio, build
one aligned zero-rate/FX state, and invoke only adapters for the selected types.
The option adapters consume that shared state. The state contract permits
`par_sensitivity=False`, exposes source zero-rate factor nodes, and represents
the par Jacobian as absent. A dispatcher request for any adapter that requires
par conversion must fail with the required adapter named in the error.

When `product_types` is omitted, preserve the existing all-trade dispatch
behavior. This proposal is separate from the source-adapter changes in this
branch and does not modify the shared dispatcher.
