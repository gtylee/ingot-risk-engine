# INGOT architecture

INGOT separates source-file adaptation from financial computation. The
public Python API and ORE-compatible XML CLI converge on shared typed
contracts and kernels where their implemented scopes overlap. A single
calculation should not accidentally combine two market roles, currencies,
model measures or simulation path identities.

The design/ownership contract is [AGENTS.md](../AGENTS.md). The
[current status](current-status.md) records actual supported combinations;
this page explains how the components fit together, not a parity promise.

## Runtime map

```text
                  ORE XML / raw market data      Native Python request
                              |                           |
                       source adapters                     |
                              +---------+-----------------+
                                        v
                       resolved contracts + selected market roles
                                        |
                      curve/surface/credit builds + fixing history
                                        |
                  +---------------------+---------------------+
                  |                     |                     |
                  v                     v                     v
           contractual cashflows    configured model      risk-factor registry
           ordinary product PV     calibration/paths      repricing / Jacobian
                                        |
                                        v
                        resolved conditional product marks
                       + settlement/fixing/exercise state
                                        |
                                        v
                   shared trade cube + ordered scenario identity
                   net by legal agreement; margin/closeout if supported
                      one deflation at the correct numeraire date
                                        |
                                        v
                       exposure profiles, CVA/DVA, supported funding
                                        |
                         typed results / ORE-format reports
```

- `ingot.run(AnalyticsRequest)` is the file-free caller interface. It returns
  typed results. Unsupported requested combinations reject the whole request.
- `ingot.run(CompressedAnalyticsRequest)` is a separate opt-in net-only
  contract: compile immutable resolved linear portfolio coefficients once,
  then select curves, simulation grid/model, credit and backend for evaluation.
  It does not construct a per-trade full cube by default. It shares native
  curve and path kernels; ordinary requests are not implicitly compressed.
- Explicit `ingot.aad_*` / `ingot.aad` APIs differentiate the supported resolved
  numerical contracts. QuantLib prepares and validates convention-dependent
  geometry before the graph. Optional float64 Torch reuses numerical
  formulas; it is not a separate pricing engine or default requirement.
- `ingot.cli`, `engine` and `adapters/original_cli_reports` dispatch source
  capabilities from actual product/analytic/market configuration. A complete
  supported request exits zero. An explicitly incomplete source route may
  publish only computed reports with a coverage receipt and exits nonzero;
  unsupported economics fail before misleading calculations or publication.
- ORE simulation XML parsing is separate from execution. Parsed definitions
  alone are not a scenario market. Source adapters resolve the selected
  calibration market, pricing market, simulation market and model roles before
  generating compatible paths. The user-supplied native scenario path has its
  own narrower contract.

## Ownership by layer

| Directory under `src/ingot/` | Owns |
| --- | --- |
| `domain/`, `market/native_inputs.py`, `api.py` | Immutable public requests/results and valuation context; thin analytics orchestration. |
| `adapters/`, `ore_definitions/` | Read source files, resolve XML roles/conventions, validate source coverage, assemble typed inputs. No oracle data. |
| `conventions/`, `cashflows/`, `lifecycle/`, `products/`, `capfloor/` | Calendars/indices, contractual accrual/fixing/payment terms, lifecycle/option rules and product maths. |
| `market/`, `market_builders/`, `market_graph/` | Quote-to-curve/surface build graphs, selected curve views and immutable dependency/rebuild identity. |
| `calibration/`, `simulation/` | Fit represented source model baskets; generate ordered factor paths, measures and numeraires on explicit clocks/grids. |
| `numerical/`, `aad*.py` | Backend-neutral arithmetic, resolved numerical geometry and explicit adjoint orchestration; no XML, duplicate models or implicit graph detach. |
| `portfolio_compression/` | Compile reusable exact contractual linear terms; execute explicit net-only requests with validated source identities and trade drilldown. |
| `scenario_pricing/`, `portfolio_cube.py` | Price resolved instruments on supplied scenario markets, retain marks and ledgers; compose only compatible product partitions. |
| `exposure/`, `collateral/`, `credit/`, `funding/` | Net mark values, EPE/ENE/PFE, selected closeout/margin state, survival curves and XVA. These are separate from product price engines. |
| `risk_factors/`, `sensitivity/` | Semantic factor identities, absolute/relative shifts, rebuild/reprice and zero-to-par conversion. |
| `reports/`, `provenance/` | Typed results-to-native schema, output publication, exact source/market/model/path identity. |
| `validation/`, `tests/`, `scripts/` (latter two outside `src`) | Independent correctness, comparison, provenance, timing and regression; never inputs to valuation. |

Adapters can consume common kernels; kernels must not import adapters, CLI,
XML readers, validation/oracle files or report writers. Keep modules cohesive,
under 20 KiB, and currency-agnostic except where an explicit source convention
requires a registered currency-specific rule. Keep examples and expected
outputs in tests. Do not preserve obsolete internal import facades.

## Market selection, conventions and global state

Every curve/index/FX/collateral binding comes from explicit configured roles.
Separate discount and projection curves can share identical numerical
nodes without becoming interchangeable economic identities. Dated discounts
are preserved independently of simulation clocks. Contractual accrual,
index projection accrual, fixing date, payment date and reference periods
are distinct. A named direct traded FX pair takes precedence over a longer
reporting-currency path.

QuantLib is used where its schedules, coupons, helper curves and instrument
calculations express the represented convention. It is not restricted to one
folder. Global date, coupon mode and historical fixing state are scoped and
restored (or the compatible isolated worker is retired). QuantLib contexts
must not be shared across incompatible dates or fixing histories.

Use the shared market/curve builders rather than reimplementing each source
example. Source-specific restrictions should remain explicit in adapters;
unsupported controls must fail closed. The architecture gate checks import
boundaries, currency defaults, executable example references, cycles and
module size; it does not prove financial correctness.

## Scenario and portfolio identities

A `ScenarioIdentity` includes a run ID, base and measure currencies, measure,
clock reference date, day counter and **ordered path IDs**. Model/curve/grid
fingerprints bind the path state to its numerical inputs. Equal shapes do not
prove equality of path identities.

Typical array convention:

| Quantity | Shape | Units |
| --- | --- | --- |
| Factor paths and pricer marks | `[date, path]` | Model state / currency amount |
| Numeraire | `[path, date]` in exposure layer | Dimensionless, normalized to 1 at as-of |
| `TradeMarkCube`/`DiscountedMarkCube` | `[trade, path, date]` | Raw / already-deflated base currency |
| Raw collateral / closeout | `[default event, path]` | Signed currency amount, paired default and closeout dates |

The source-based heterogeneous exposure route partitions by actual product
and leg semantics. Components use one calibrated run and return marks with
exact original trade IDs, dates, path ordering and model fingerprints. The
composer validates disjoint complete coverage, then nets by legal agreement,
not counterparty name alone. A validated common unsecured 12-trade source
book is described in [heterogeneous exposure marks](heterogeneous-exposure-marks.md).

**Raw and deflated values are different types.** For ordinary static credit,
deflate once by the date's numeraire, then use the deflated EPE/ENE and source
survival decrements; do not rediscount. For the separate contractual-date
MPOR closeout kernel, use `N(tau)` on the closeout date, with default mass at
`t`. The native Symmetric default-cube source adapter instead follows its
explicit native stored-cube convention. It does not equate the two policies.
See [exposure kernels](exposure-kernels.md), [collateral mechanics](collateral-mechanics.md)
and [active CSA source integration](active-csa-mixed-swap-validation.md).

## Performance principles

Compile schedules and selected market roles once per compatible run. Reuse
resolved curve geometry and immutable compatible state; rebuild exactly the
market dependencies a bump changes. Keep path data dense and typed, moving
rounding to the native storage/report boundary and serialization to the final
report stage. One full cube should not be repeatedly expanded into Python
scalar tuples. The exact first-wave design uses byte-owned read-only float64
arrays with separate axes/identity and native rounding at source-specific
storage boundaries. Native PFE is the half-up order statistic over the
complete path population; do not replace it with a chunk-quantile average.
Complete legal-net aggregation precedes clipping exposure by sign. Stream
large outputs with their original CSV/gzip semantics, and honour explicit
source omission controls rather than creating unrequested cube files.
Separate net-only compression changes reduction order; its economic tests
are not a claim of identical per-trade storage precision.

[Matched benchmark receipts](performance.md) show measured improvements
on the same 84-swap workload, including equality checks; timings and memory
are not guarantees for other portfolios. Model calibration, pricing, reports
and validation are measured separately.

See [optional AAD](aad-architecture.md) and [net-only compression](super-swap-compression.md)
for the supported execution contracts. They reuse curve semantics, scenario
identity and exposure arithmetic rather than creating unrelated market,
cube, collateral or risk domains.

## Verify changes

1. Resolve an explicit source or native request and test the smallest owning
   numerical component (including an alternative currency/convention where
   relevant and a fail-closed negative case).
2. Test the actual public entrypoint and report shape for source integrations.
3. Run a selective independent native comparison on identical raw inputs
   where appropriate. Keep source hashes, versions, tolerance and actual
   numerical results separate from unit/synthetic evidence.
4. Run [parallel unit tests](parallel-unit-tests.md) and the
   [architecture gate](architecture-gates.md) on the exact integrated commit.
5. Update the capability and evidence notes without widening scope by assertion.

Read the [developer walkthrough](developer-walkthrough.md) for numerical
units, signs, model formulas and lifecycle details, the [native Python guide](native-python-api.md)
for direct usage, and [the documentation index](README.md) for deeper source notes.
