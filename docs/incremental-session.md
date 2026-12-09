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
from ingot.incremental import (
    ChangeSet, IncrementalSession, NativeIncrementalAdapter, TradeChange,
)

session, initial = IncrementalSession.open(
    request,
    adapter=NativeIncrementalAdapter(),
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

Without an adapter, the session safely invokes the complete existing native
engine for every changed source, and records a single observed full-run
invocation. The opt-in `NativeIncrementalAdapter()` composes the exact
scoped stages:

| Request and edit | Reuse scope |
| --- | --- |
| Ordinary pricing, raw deposit/swap quote recipes or dated curves | Physical curve dependency cache; calibrated recipe changes invalidate their dependency closure. Every applicable helper geometry receipt is still checked. |
| Ordinary pricing, native local swaps and selected credit-free fixed/term bonds | Existing compiled trade dependency geometry, local price and reporting conversion. The dependency-geometry count for bonds does not include private schedule compilation within a new native bond price. Cashflow-report selection is applied after pricing. |
| Native cross-currency local term swap/FX static XVA, compatible portfolio edit | Existing exact paths; reprice only changed signed trade marks (including additions), reuse unchanged row owners, and rebuild affected *complete legal-net* profiles and static credit. |
| Native cross-currency static XVA, credit-only edit | Identical paths, raw/deflated marks and exposure profiles; reintegrate only changed static-credit netting rows. |
| Exact PFE quantile-only change | Identical paths and marks; recompute net PFE profiles, reusing CVA/DVA where deflated EPE/ENE and credit inputs remain unchanged. |
| Market, model, spot, fixing source, settings or changed event/role grid; unsupported same-grid products or missing retained generation | Explicit full existing path valuation and ordered net aggregation. Reseed a compatible generation where possible; the exact phase-one credit-only lane remains available for supported cold products outside the same-grid cache. |
| Other ordinary supported cold analytics/products | Full existing native run with an explicit reason; no selective-reuse claim. |

Identical path **objects**, full effective dated event grid, model/curve role
receipts, ordered path IDs and source identity are required for selective
trade mark reuse. The same seed alone is not compatibility. Adding a unique
contractual event or removing the last owner of a date can change the grid
and therefore triggers full regeneration. Ordinary native simulation
observations must cover the contractual horizon.

No selective path regeneration for an altered grid/model, overnight mark
reuse, bond/financing, collateral/MPOR, exercise, issuer credit/WWR, AAD
or general market-risk optimization is implied. If the source is unchanged and the last
result is retained, a no-op returns the same immutable result without calling
the engine or incrementing the generation. If the result was too large to
retain, the unchanged source is recalculated at the same generation.

One optional trusted `StageAdapter.prepare(snapshot, previous,
previous_artifacts, changes)` returns a `StageExecution` binding the exact
source digest, typed native result, immutable current artifacts and observed
`StageCount(stage, computed, reused, unit)` entries. This is the integration
seam for selective market construction, local trade geometry/price reuse and
static-credit reintegration; each adapter must prove its own dependency
closure and cold parity. The provided native adapter emits observed curve nodes/bootstraps, helper
geometry receipts, trade dependency preparation, local pricing and reporting
conversion, or actual path generation, whole coupon-book compilation,
recomputed/reused trade and deflated rows, dense public cube assembly,
affected/reused net profiles and credit-integration counts as applicable.
An amendment/add/delete conservatively recompiles and validates the
complete current swap coupon ledger before pricing only the changed trades:
this is not incremental schedule construction. Pure credit, legal-net
reassignment, order-only and PFE-quantile changes with identical economics
need no coupon compilation. The standalone deterministic cross-currency PV
stage is separate from these stochastic mark updates. An explicit `IncrementalFallback` executes cold on
a source outside its reuse scope. Other exceptions roll back; they are not
silently swallowed. Any completed candidate-stage work discarded before a
fallback belongs in the returned or exception's `discarded_stages` receipt.

QuantLib calendar implementations hold process-global mutable added/removed
holiday sets. The session binds a separate actual runtime receipt before
execution and every reuse, including no-op. It conservatively fingerprints
all exported primitive calendar market variants (covering hidden LIBOR joint
calendars), QL version, coupon and relevant global settlement/fixing flags.
Even an unrelated calendar amendment invalidates the retained generation.
A change rejects the update without advancing the session; restore the prior
runtime or open an independent session for intentionally different economics.
The scoped evaluation date and explicit request histories are not ambient
cache keys. This guard isn't a lock against concurrent external QL mutation.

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

### Same-grid storage and full-cube compatibility

The mark cache keeps independent current immutable float64 trade rows, in
addition to the ordinary public contiguous raw and once-deflated cubes.
Unchanged row owners can be reused across an edit. Those rows and both
public cube payloads are included in the session artifact budget; this is
not the separate net-only compression representation. Rebuilding a changed
public full cube still copies its rows, even when most mark arithmetic is
reused. Retention can therefore cost up to three raw payloads plus paths,
profiles and metadata.

The adapter's positive `same_grid_max_cube_bytes` (default 512 MiB) is a
conservative additional dense cube/copy workspace gate for this reuse
lane. It preflights one-fifth of that budget against the exact raw mark size
before pricing (and checks the explicit observation lower bound before
allocating the path axis). The independent netting stage validates the
actual additional cube workspace estimate. This is not a total RSS cap
or a limit on ordinary native cold valuation. The separate session budget
(default 64 MiB) controls what can be retained after calculation; if no
compatible state fits, the next edited source is a full fallback. Large
books require deliberately chosen bounds.

Affected legal nets are recomputed in the full existing ordered native
reduction, not by subtracting an old rounded net and adding the difference.
EPE/ENE/PFE are calculated from a complete net distribution; PFE is never
summed across trades or path batches. Unaffected net profiles and credit
rows are reused. Moving a trade changes the old and new legal nets but
not its signed market mark, provided its economics are unaltered.

For a phase-one comparison or to disable same-grid trade reuse explicitly,
construct `NativeIncrementalAdapter(same_grid_trade_updates=False)`.
Static credit-only reuse remains available under that adapter. Ordinary
`run` and `run_cross_currency_lgm` are unchanged as cold API contracts.

The separate [incremental super-trade compiler](super-swap-compression.md)
updates opt-in compressed membership and pricing-bucket coefficients. It
is not wired into the ordinary full-trade session, and never silently
changes a trade-reporting result into a compressed net-only result.


## Verification

The tests compare seeded source edits with fresh native cold runs at every
successful state. A separate 20-step same-grid sequence includes near-offset
add/amend/delete, legal-net move, combined trade/credit edits, canonical
ordering, quantile-only update, no-op, a new and removed final contractual
event inside the observation horizon, FX spot/seed/market changes, two
failed updates (including credit survival-horizon failure after marking),
and full source restoration. A further deterministic sequence covers raw
helper quotes and historical fixings. For the supported
cross-currency book, raw/deflated arrays, each profile and XVA are compared
exactly, including a near-offset book. These tests establish the session's
source and transactional mechanics for the existing native lanes. They are
not additional product/ORE parity claims or proof of general selective performance. Additional integrated tests spy on
actual market, geometry, local price and credit calls; they also check
unsupported fallbacks and that a failed pricing transaction does not leak
a newly built market into the retained cache. Performance depends on the
book, edited dependencies and retained artifact budget.
