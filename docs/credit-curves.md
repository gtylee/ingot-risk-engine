# Synthetic credit inputs for closeout

`ingot.credit` binds one counterparty and one own obligor to a netting set and
the same `ScenarioIdentity` as its raw same-currency closeout paths. Its dated
nodes are explicit synthetic inputs. This module does not ingest market quotes
or bootstrap CDS curves. `source_kind="synthetic_nodes"` is required; other
sources fail closed.

Supported credit day counts are ACT/365F and ACT/360, independently of the
scenario model clock. The counterparty and own credit curves must use the same
declared credit day count. `HazardRateNodes` applies a nonnegative annual
continuous hazard from each node date up to the next, with survival
`exp(-integrated hazard)`. Its extrapolation is either `error` or an explicit
`flat_hazard` using the final rate. `SurvivalProbabilityNodes` requires a
positive, non-increasing curve starting at one. It uses log-linear survival
between nodes and rejects extrapolation. Both reject dates before the reference
date. Recovery is an explicit fraction in [0,1], selected separately for each
obligor.

`bound_credit_from_config` samples survival on the exact default dates `t`,
starting at the scenario reference date. The existing bound closeout adapter
computes each default increment as `S(t_previous)-S(t)` and applies it to the
pathwise positive or negative raw closeout exposure, after exactly one division
by `N(tau)` at the closeout date. The curve and configuration provenance travel
to the result. This is unilateral independent-credit CVA/DVA; correlated
default, joint survival, recovery dynamics, and raw market curve mappings are
outside this synthetic input contract.

Reference inspected: ORE commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`,
`OREData/ored/marketdata/defaultcurve.cpp` (hazard curve construction and
extrapolation policy) and
`OREAnalytics/orea/aggregation/staticcreditxvacalculator.cpp` (survival
decrements and loss-given-default). The explicit synthetic interpolation here
is a declared input policy, not a claim of full ORE default-curve equivalence.
