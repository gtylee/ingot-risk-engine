# Scoped equity calibration details

The ordinary Exposure CLI can publish `todaysmarketcalibration_equity_scoped.csv` when the curves analytic requests today's-market calibration and the active model or scenario market consumes supported equity data. It does not add equity trades, equity scenario factors, or changes to any portfolio valuation, exposure, or XVA calculation.

- **Dividend term structures** use the actual selected physical equity forecast curve already materialized by the existing source market closure; an unavailable dependency is not replaced or rebuilt. The input can be explicit dividend yields or quoted forwards with no announced-dividend file. The native report calls them `yieldCurve` and samples its standard, unadjusted report tenors. Quote tenors and report tenors are different: native equity dividend/forward quote periods adjust with WeekendsOnly/Following, while explicit quote dates stay as written. There are no invented rate helpers or cashflows.
- **Volatility metadata** is emitted only after building and checking a live, source-selected lognormal ATM node with QuantLib. The observed no-grid `isArbitrageFree=true` is a native report convention, not a test of arbitrage. The manifest records the exact input quote, observed annualised volatility and node expiry. A missing selected quote produces a partial result, even when native ORE continues core work.
- **Coverage** uses lazy equity demand: model names, effective model-calibration templates and scenario-market names. Dividend reporting uses the intersection with default physical equity bindings. Merely declaring a market curve does not request its report. Divergent physical role mappings, eager market building, custom calendar adjustments, announced dividends, multi-node or smile/proxy volatility, and active report grids are explicitly outside this slice. Metadata does not stand in for an unsupported grid. The full native calibration report remains partial.

The disclosed rates/FX mixed book generated 88 equity dividend rows and 20 ATM metadata rows. Native-first quote controls independently moved the dividend rate, a forward price, the configured physical forecast, and the ATM quote. Additional controls removed the ATM quote and model/scenario demand, and enabled a report grid; an unrelated dormant-market quote produced no change.

Run the opt-in comparison with pinned ORE source and executable:

```sh
INGOT_NATIVE_ORACLE=1 \
INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine \
INGOT_ORE_EXECUTABLE=/path/to/ore \
python -m pytest -q tests/integration/novel_multicurrency/test_equity_calibration_reports.py
```
