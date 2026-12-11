# MarketRisk FX option extension

`reprice_market_risk_fx_options(ore_xml, aligned=...)` resolves cash-settled
European Garman–Kohlhagen FX options and explicit premium payments from the
selected original ORE portfolio and its pricing/sensitivity engine configuration.
It shares the existing aligned MarketRisk rate/FX simulation state and par
Jacobian; no native output or fitted coefficients are used at runtime.

The original input selects an ATM FX term-volatility curve. ORE's
`FXVolCurve::buildVannaVolgaOrATMCurve` constructs a Black variance curve from
its configured market quote expiries without discount handles for the ATM case.
The simulation market samples this strike-independent curve on its own expiry
grid. `BlackVarianceSurfaceMoneynessForward` is flat in moneyness because both
the initial source and the configured single ATM shift-strike are flat in
strike. Linear-total-variance interpolation and flat volatility extrapolation
therefore reduce exactly to a one-dimensional term slice. Relative expiry
shifts use flat-ended linear hat weights on the simulation nodes, not raw quote
perturbations. The actual simulated volatility factor keys are `BuiltNodeKey`
values. The source sensitivity report's **zero shift-size sentinel** for ATM
when the native numeric strike does not occur on the moneyness grid is recorded
separately as `reported_shift_overrides`; actual semantic shifts are positive.
Rate axes use the existing par conversion; vol and spot pass through. Raw
cross-gamma coverage is the existing explicitly configured rate filters.

The aligned rates result now captures immutable SHA256 identities of every
resolved input dependency, with symmetry checks against the raw curve build
and at completion. Additional adapters must reject stale caller-supplied
aligned states when combining products. Optional requested index axes must be
declared in the source simulation market and belong to the selected currencies;
existing default behavior is unaffected and unsupported source curve recipes
still fail closed.

## Evidence

A fresh independent ORE 1.8.15 run on the same eleven selected rates/FX products,
in a raw-input-only copy, completed in 4.07s. The two FX option results match all
14 nonzero native sensitivity rows (base, delta, gamma, cross gamma and
trade-currency equivalents at native reporting precision):

| Trade | INGOT base NPV | Native risk base NPV |
|---|---:|---:|
| Call | 255068.59113434138 | 255068.59 |
| Put | 74765.76529943510 | 74765.77 |

The 5Y ATM volatility shift is 0.0013075336541273853 in decimal vol units;
the call delta is 1302.8004947744485 and its gamma 2.366930985299405 (native
1302.80 and 2.37). The original expected output and fresh native rows agree.
The combined typed rate/spot/vol axis count is 117 (113 existing plus four
FX-vol buckets), with 3,160 configured rate crosses per trade. The value is
computed on the simulation sensitivity market, not the unbumped pricing-market
NPV report. Raw sensitivity agreement does not claim full mixed-asset report,
full source par report or full MarketRisk gate completion. This historical comparison is for an ATM curve. A selected BFRR source
surface is now retained at actual strike: the supported ATM expiry shift is
added to the queried smile volatility, rather than replacing it with an ATM
number. Non-ATM keyed FX-vol sensitivity factors and extra FX-vol cross-gamma
filters remain outside the represented risk contract. Standalone
[smile and RR/BF bump evidence](fx-bfrr-surface-adapter.md) is not a full
raw-source MarketRisk gate. The common combined dispatcher renders the
represented scope and reports remaining dependencies explicitly.
