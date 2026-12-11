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
    request=request,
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
| Native cross-currency local term swap/FX static XVA, supported historical fixing-only edit | Identical paths and retained compiled coupon ledger. Rebind only swaps actually consuming changed history; an unused observation updates the source receipt without pricing work. Missing required history fails atomically. |
| Native cross-currency static XVA, credit-only edit | Identical paths, raw/deflated marks and exposure profiles; reintegrate only changed static-credit netting rows. |
| Exact PFE quantile-only change | Identical paths and marks; recompute net PFE profiles, reusing CVA/DVA where deflated EPE/ENE and credit inputs remain unchanged. |
| Market curves/roles, model, spot, unsupported fixing policy, settings or changed event/role grid; unsupported same-grid products or missing retained generation | Explicit full existing path valuation and ordered net aggregation. Reseed a compatible generation where possible; the exact phase-one credit-only lane remains available for supported cold products outside the same-grid cache. |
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
recomputed/reused trade and deflated rows, immutable block cube assembly,
affected/reused net profiles and credit-integration counts as applicable.
An amendment/add/delete conservatively recompiles and validates the
complete current swap coupon ledger before pricing only the changed trades:
this is not incremental schedule construction. Pure credit, legal-net
reassignment, order-only and PFE-quantile changes with identical economics
need no coupon compilation. A fixing-only edit on this explicit dated-curve
source retains the compiled term cashflow rows and their consumed-fixing
dependency receipt. The retained full source grid and role ledger are
rechecked, and the actual native projection binder checks newly observed
values for affected contracts. No calibration or curve bump can
take this shortcut. Historical dates are eligible; as-of observations are
eligible only under the historical-today fixing policy. Future-dated
history is malformed market data and rejected. A simultaneous economic
trade edit can require the full coupon-book validation. The standalone deterministic cross-currency PV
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

The mark cache and the public raw cube now share the same immutable
float64 trade-row owners. Deflated rows have their own immutable owners
and are calculated once for each changed trade. A changed cube builds
only a new ordered row index: untouched rows are not copied. The current
ordinary result still has every trade, path and date, not just net
aggregates. The session's retention budget charges shared owners once,
approximately two raw payloads plus paths, profiles and metadata rather
than three separate copies.

The public shape and values remain the same. Asking explicitly for
`exposure.raw_cube.marks.array` or
`exposure.deflated_cube.values.array` materializes a fresh read-only
contiguous `[trade, path, date]` NumPy array; it is not cached. Equality,
canonical payload fingerprints, receipt validation, retention and
affected-net aggregation use bounded row views instead. A caller that
requests the entire cube or a legacy dense report pays that cost
separately; update-only timings exclude those explicit inspections.
Caller-held prior results remain valid immutable values, but the
session itself does not retain old generations.

The adapter's positive `same_grid_max_cube_bytes` (default 512 MiB)
separately bounds the total logical raw-mark payload before pricing
(including the explicit observation lower bound before allocating the
path axis), and the net stage's additional changed-row and aggregation
workspace. It is not a process RSS limit or a cap on ordinary native cold
valuation. The separate session retention budget (default 64 MiB) controls
what can be retained after calculation. If compatible state does not
fit, the next edit falls back to a complete native calculation. Large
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
successful state. A separate 24-step same-grid sequence includes near-offset
add/amend/delete, legal-net move, combined trade/credit edits, canonical
ordering, consumed/unused historical fixing changes, quantile-only update,
no-op, a new and removed final contractual
event inside the observation horizon, FX spot/seed/market changes,
failed updates (including missing history, invalid future fixing and credit
survival-horizon failure after marking),
and full source restoration. A further deterministic sequence covers raw
helper quotes and historical fixings. For the supported
cross-currency book, raw/deflated arrays, each profile and XVA are compared
exactly, including a near-offset book. Integrated tests disable block-cube dense
materialization during real transactions and check unchanged raw and deflated
row identity, deduplicated retention, exact logical digests, and actual
legacy native cube serializers on their native-rounded data. These tests establish the session's
source and transactional mechanics for the existing native lanes. They are
not additional product/ORE parity claims or proof of general selective performance. Additional integrated tests spy on
actual market, geometry, local price and credit calls; they also check
unsupported fallbacks and that a failed pricing transaction does not leak
a newly built market into the retained cache. Performance depends on the
book, edited dependencies and retained artifact budget.
