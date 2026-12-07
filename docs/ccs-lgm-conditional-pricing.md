# CCS revaluation on ORE LGM scenarios

`scenario_pricing.lgm_market` exposes the discount, projection, FX and
numeraire operations needed to revalue cashflows on the native LGM factor
paths. `scenario_pricing.ccs_lgm` applies that market to resolved CCS coupon
and principal terms. It emits raw domestic/measure-currency marks and signed
paid flows with the original `LGM` `ScenarioIdentity`.

For a currency curve with initial discount factors `P(0,t)`, an LGM state
`x_t`, loading `H`, and variance `zeta`, the conditional bond is

```text
P(t,T) = P(0,T) / P(0,t)
         * exp(-(H(T)-H(t))*x_t - (H(T)^2-H(t)^2)*zeta(t)/2)
```

The market uses the path's exact process-grid coordinate for `t`. An off-grid
cashflow maturity uses its exact date on the configured process clock, while
the selected QuantLib term structure supplies its normal date interpolation
for `P(0,T)`. No scenario state is interpolated and no dates are inserted in
the path grid. Model reference dates and
day-count conventions remain bound to each `LGMParams` and are not relabelled
as the process clock. Named-index forwards use the ratio of moved projection
curve discounts. FX forwards use the ordinary market relation
`F(t,T) = S(t) * P_base(t,T) / P_quote(t,T)` in the explicit quote-per-base
orientation.

ORE's `NPVCalculator` converts the scenario NPV to the domestic currency and
divides it by `simMarket->numeraire()`. Accordingly, raw conditional marks are
computed without a numeraire input; `LgmScenarioMarket.deflate()` applies the
bound domestic LGM numeraire once. The LGM numeraire is
`exp(H(t)*x_t + H(t)^2*zeta(t)/2) / P(0,t)`. It is distinct from a domestic
bank account numeraire.

Future floating fixings and FX reset notionals follow pinned ORE
`FixingManager::applyFixings`: after each scenario update, it finds required
fixing dates in the preceding update interval, forecasts one fixing at the
calendar-adjusted update date, and assigns that value to each intervening
fixing. It does not interpolate fixings. The binding adapter resolves the
forecast fixing date and the Ibor or FX value dates from explicit index
conventions. FX-index forecasts carry the current scenario spot from its own
settlement value date to the fixing value date, as `FxIndex::forecastFixing`
does. A fixing exactly on a grid date is backfilled at the next update,
matching the source's end-exclusive interval. This preserves the configured
monthly path dates and Sobol path identity. It follows ordinary cashflow
revaluation and does not add a future FX/rate covariance correction. Valuation
dates remain exact grid dates; payment and forecast value dates may be
off-grid and use the selected source curves' date-based discounts. Missing
history, curves, FX factors or source conventions fail closed.

The original three-trade CCS source can now be valued as raw LGM-measure marks
on its configured 243 monthly dates through 2036-04-07. Its contractual fixing,
reset, and payment dates do not add Sobol dimensions. The marks-only result
does not invent a paid-cashflow ledger at off-grid payment dates, so it does
not yet form an exposure cube or feed the existing domestic-bank-account
closeout/XVA adapters. This is a conditional-mark milestone, not native cube
or XVA acceptance.

The source boundary is pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab`:

- `OREAnalytics/orea/scenario/crossassetmodelscenariogenerator.cpp` creates
  moved discount/index curves from the LGM state and publishes the domestic
  model numeraire separately.
- `OREAnalytics/orea/simulation/fixingmanager.cpp` applies the source's
  calendar-adjusted, non-interpolated pseudo-fixing backfill on each update.
- `QuantExt/qle/models/modelimpliedyieldtermstructure.hpp` defines the
  conditional discount and forward-curve revaluation.
- `OREAnalytics/orea/engine/valuationcalculator.cpp` converts NPV by FX and
  divides by the scenario numeraire.
- `QuantExt/qle/models/lgm.hpp` defines the LGM numeraire and conditional
  discount-bond identities.
