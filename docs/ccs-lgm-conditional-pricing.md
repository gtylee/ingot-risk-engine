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

The market uses the path's exact process-grid coordinate for `t` and `T`, as
ORE's `CrossAssetModelScenarioGenerator` does. Model reference dates and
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

Future floating fixings and FX reset notionals are projected independently
from the scenario's moved market curves, then become path observations on
their configured fixing dates. An FX reset binding supplies both the source
fixing date and its index value date, so settlement days/calendar are resolved
outside the reusable pricing kernel. This follows ordinary cashflow
revaluation and does not add a future FX/rate covariance correction. Every
valuation, observation, reset, FX value and payment date queried by this
bounded interface must be present on the exact scenario grid. Missing
history, curves, FX factors or dates fail closed.

This interface does not feed the existing domestic-bank-account CCS closeout
or XVA adapters. It does not claim native cube/XVA acceptance, collateral
support, or full original three-trade integration.

The original Exposure CCS portfolio cannot be passed directly to this exact
event-grid kernel yet. Its `simulation_ccs.xml` uses a 242-step monthly grid
from 2016-02-05, resolving to 243 dates through 2036-04-07. Across the
required future coupon fixing, FX reset, and payment dates, `CCSwap` has 161
distinct dates missing from that grid; each of `XCCY_Swap_EUR_USD` and
`XCCY_Swap_EUR_USD_RESET` has 19 of 39 required dates missing. In particular,
the path must observe future index and FX reset fixings at their actual dates.
The kernel therefore rejects this source grid rather than interpolating path
states. A source-resolved event-grid path adapter is still needed before these
three original trades can be valued pathwise.

The source boundary is pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab`:

- `OREAnalytics/orea/scenario/crossassetmodelscenariogenerator.cpp` creates
  moved discount/index curves from the LGM state and publishes the domestic
  model numeraire separately.
- `QuantExt/qle/models/modelimpliedyieldtermstructure.hpp` defines the
  conditional discount and forward-curve revaluation.
- `OREAnalytics/orea/engine/valuationcalculator.cpp` converts NPV by FX and
  divides by the scenario numeraire.
- `QuantExt/qle/models/lgm.hpp` defines the LGM numeraire and conditional
  discount-bond identities.
