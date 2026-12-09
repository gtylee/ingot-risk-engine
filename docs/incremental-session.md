# Transactional native analytics sessions

A normal INGOT valuation consumes an explicit typed source. A session keeps
one committed source and can accept the next edit without losing the exact
source lineage. The economics are still those of the existing native
valuation engine.

The session foundation supports `AnalyticsRequest` and
`CrossCurrencyLgmRequest`. It is opt-in, not a replacement for `run` or
`run_cross_currency_lgm`. Other request families, in particular mixed bond
financing and collateral-specific stochastic workflows, are not generic
session inputs yet.

## A simple update

Use a typed request constructed as in the native Python examples:

```python
from ingot.incremental import ChangeSet, IncrementalSession, TradeChange

session, initial = IncrementalSession.open(
    request,
    artifact_budget_bytes=64 * 1024**2,
)

outcome = session.update(
    ChangeSet(
        expected_generation=initial.snapshot.generation,
        updates=(TradeChange(trade_id=revised_trade.trade_id, trade=revised_trade),),
    )
)

print(outcome.receipt.execution)
print(outcome.receipt.stages)
print(outcome.snapshot.source_digest)
```

The trade must be an existing typed INGOT contract with its contractual
identifiers; an absent trade ID is appended, an existing ID is replaced in
place, and `TradeChange(trade_id=..., trade=None)` removes it. All edits
are staged together and validated as one resulting source. A duplicate or
unsupported edit, missing coordinate, valuation error or stale expected
generation leaves the previous session generation intact.

- `CurveChange` replaces/removes a full dated curve or quote recipe.
- `QuoteChange` sets an existing physical recipe's named helper quote in
  decimal rate units. It does not infer that every curve using the same
  quote label was shocked.
- `DiscountNodeChange` sets a dated discount factor, **not** a zero-rate
  bump.
- `FixingChange` sets/removes a dated named-index history value.
- `SpotChange` updates one existing explicitly oriented foreign/reporting
  quote; inverse pairs are not silently substituted.
- `CreditChange` replaces the selected static bilateral netting credit.
- `RequestReplacement` supplies a complete replacement of the same typed
  request family, without mixing other patches. Use this for as-of,
  reporting, role configuration, model, scenario or analytics-selection
  changes.

The semantic source SHA-256 includes all typed fields, provenance, ordered
trade/curve/quote axes, registry, model, scenario, credit and analytics
selection; unordered mapping entries are canonicalized. The diff reports
actual added/removed/modified IDs and order changes, and separately identifies
changed source sections. It is not itself proof that a dependency can be
reused.

## Execution and retention

The default session adapter safely invokes the complete existing native
engine for every changed source, and records a single observed full-run
invocation. It does **not** claim selective curve/calibration, pricing,
path-generation or XVA savings. If the source is unchanged and the last
result is retained, a no-op returns the same immutable result without calling
the engine or incrementing the generation. If the result was too large to
retain, the unchanged source is recalculated at the same generation.

One optional trusted `StageAdapter.prepare(snapshot, previous,
previous_artifacts, changes)` returns a `StageExecution` binding the exact
source digest, typed native result, immutable current artifacts and observed
`StageCount(stage, computed, reused, unit)` entries. This is the integration
seam for selective market construction, local trade geometry/price reuse and
static-credit reintegration; each adapter must prove its own dependency
closure and cold parity. An explicit `IncrementalFallback` executes cold on
a source outside its reuse scope. Other exceptions roll back; they are not
silently swallowed. Any completed candidate-stage work discarded before a
fallback belongs in the exception's `discarded_stages` receipt.

The session publishes the source, result, artifacts and generation receipt
together after validation. It does not retain historical generations.
Mutable arrays, caches and QuantLib handles are not retained. Adapters must
stage mutable work privately, return owned immutable values, and never
mutate inputs/previous artifacts or keep a second hidden cache. This is a
trusted Python extension contract, not an isolation sandbox for arbitrary
plugins.

The retention budget counts the kept immutable result and artifacts'
recursive Python storage, including owned byte-array payloads and shared
references once. The current request, receipt, transient execution memory,
caller-retained outputs and runtime/allocator overhead are excluded. Results
too large for the budget still return from `open` or `update`, but are not
retained in the session. A large artifact is skipped rather than forcing
unbounded memory growth. This is a bounded session-owned value budget, not an
operating-system RSS limit. Independent sessions are not a guarantee of
concurrent QuantLib global-state safety.

## Verification

The tests compare a seeded sequence of add, amend, delete, raw quote, fixing,
spot, credit, legal-net move, failed update, no-op and full restoration with
fresh native cold runs at every successful state. For the supported
cross-currency book, raw/deflated arrays, each profile and XVA are compared
exactly, including a near-offset book. These tests establish the session's
source and transactional mechanics for the existing native lanes. They are
not additional product/ORE parity claims or proof of a selective performance
gain before an independently validated adapter is attached.
