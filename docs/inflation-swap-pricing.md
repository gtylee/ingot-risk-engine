# Monthly inflation swap pricing and direct risk

INGOT supports a bounded, independently sourced CPI coupon and year-on-year
(YY) inflation swap through typed native contracts and ORE input adapters.
This is not a simplified equity-like inflation proxy or an inflation XVA
claim.

- `products.inflation_terms.InflationSwapContract`: one plain CPI-indexed
  fixed-rate or YY leg and one same-currency term IBOR leg. The CPI coupon
  uses its contractual base CPI, not the most recent observation or curve
  base. Neither leg contains implicit principal exchanges.
- `market.inflation.InflationCurve`: explicitly named monthly zero or YY
  rates at observation months, historical raw CPI (not historical YoY rates),
  a curve base month, observation lag, rate clock and optional twelve-month
  multiplicative seasonal factors. The market separately binds nominal
  discount, IBOR projection and inflation curve roles.
- `market_builders.inflation_curve.build_inflation_curve`: QuantLib
  inflation swap helpers bootstrap the selected raw quotes; the returned
  immutable curve contains detached nodes and helper residuals. A nominal
  calibration curve is explicit and may differ from the trade discount curve.
- `products.inflation_swap.price_inflation_swap`: scheduled local-currency
  dated cashflows and NPV. QuantLib forecasts indices, supplies observation
  dates, inflation coupon accruals and YY pricing, and the existing nominal
  leg evaluator prices IBOR. QuantLib-Python cannot attach a CPI coupon
  pricer, so the plain CPI coupon uses the exact linear contractual
  fixed-rate × projected CPI / contractual base CPI. History and evaluation
  date are scoped and restored; use separate processes for parallel QL work.
- `adapters.market_inputs.ore_inflation_market.build_source_inflation_portfolio`:
  unchanged ORE XML, market config, raw quotes, conventions and fixings. The
  adapter selects named inflation indices by leg type and independently
  follows the nominal curve dependency graph. It does not read native outputs.
- `adapters.risk_inputs.ore_inflation_sensitivity.build_source_inflation_risk_market`
  resolves the explicit sensitivity market, including the native-style aligned
  nominal and inflation pillars; the scenario market may have a different
  base NPV than the pricing market. A zero-inflation grid samples
  unseasonalised rates then reapplies seasonality, while YY annual
  same-month seasonal factors cancel. Its first scenario rate is repeated
  at the base month. `price_source_inflation_direct_risk` reprices
  selected discount, projection, inflation-rate and local/base FX nodes.
  These are direct absolute built-rate shifts (relative/absolute FX), not
  par-market quote sensitivity or cross gamma.

## Verified original MarketRisk slice

The original raw portfolio, selected pricing configuration and original
sensitivity definitions (pinned Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`) contain two relevant trades.
A fresh native run isolated only those two unchanged trades; INGOT built from
a separate raw-only full-portfolio tree. All three configured inflation
curves (UK RPI zero, EU HICP excluding tobacco zero and YY) calibrated 46
quotes with max residual below 1.8e-13.

| Trade | Pricing local NPV | Pricing EUR NPV | Aligned sensitivity EUR base |
|---|---:|---:|---:|
| CPI_Swap | GBP 829,612.548929 | 1,021,768.347989 | 1,015,164.20 |
| YearOnYear_Swap | EUR 590,271.224568 | 590,271.224568 | 590,527.80 |

The direct risk lane covers 89 configured trade-factor rows, including the
45 nonzero native published direct delta/gamma rows and 90 up/down
scenarios. The integration test compares dates, fixings, rates, amounts,
discounts, 30 cashflows, quote pillar rates and the direct risk results at
native output precision. It is opt-in:

```sh
INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/test_native_market_risk_inflation.py
```

This does **not** close full-original MarketRisk: inflation par conversion,
cross-gamma publication, portfolio-wide mixed asset sensitivities and
dispatcher integration remain separate work. Unsupported CPI growth or
principal redemption, inflation caps/floors, non-monthly/custom index
conventions, publication rolls, adjusted inflation observations, spreaded
sensitivity curves, non-aligned incompatible grids, stochastic inflation and
XVA fail closed or remain outside this contract. The monthly index registry
contains only source-compatible QuantLib named indices; no default currency
or case identifier determines core logic.
