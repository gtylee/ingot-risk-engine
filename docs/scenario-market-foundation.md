# Scenario market foundation

`ingot.scenario_market` provides an immutable per-path market observation. A
`SimulationMarketGrid` binds one existing `ScenarioIdentity` to exact
observation dates, absolute discount pillar dates, and existing
`ContinuousCurveView` or `ModelClockCurveView` sources. The source curve's
date clock, horizon, provenance, and t0 discounts are checked when the grid is
created. The grid snapshots those discounts and pillar clock values at
construction and fingerprints the sampled values with source metadata.
`open_path` copies only that immutable snapshot into a fresh path; later
changes inside a source curve callback cannot alter the same grid's paths.

`update_path` accepts a complete set of positive absolute discount factors at
the same pillars for one observation date. `PathMarketState.discount` uses
log-linear interpolation in each source curve's own date clock and divides
by the interpolated discount at the evaluation date. Default evaluation uses
the observation date. Sticky closeout retains the observation's market nodes
while using an explicit later evaluation date. Dates beyond the sampled
pillars and source horizon fail; no extrapolation or missing-node backfill is
performed.

An optional existing `LifecyclePlan` supplies the fixing schedule and
historical records. Explicit observations on scheduled fixing dates become
immutable locked `FixingRecord`s. Crossing a required fixing without its
observation raises `MissingFixingError`. A fresh `open_path` resets the path;
path A and path B cannot share mutable fixing state. Lifecycle cashflow and
payment replay remain with `ingot.lifecycle`.

This is a small update contract, not a native ORE `ScenarioSimMarket` or a
complete XVA engine. It has no QuantLib global date/fixing writes and does
not claim native output parity. Pinned ORE `ScenarioSimMarket::updateDate`,
`FixingManager::update/reset`, and `ValuationEngine` informed the separation
of observation, closeout evaluation, and path fixing state.
