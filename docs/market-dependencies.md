# Risk factors and market dependency builds

This note documents two independent foundations for later market risk work:

1. semantic risk-factor identities with explicit, versioned ORE label mappings;
2. a deterministic dependency graph and bounded content cache for market builds.

These modules do not change `MarketSnapshot`, `BuiltMarket`, curve views, cashflow
specifications, or collateral types. They are not wired into market construction
yet, and they add no ORE or QuantLib runtime dependency. Sensitivity shift sizes
also remain outside the registry.

## Semantic risk-factor registry

`RiskFactorKey(kind, qualifier, coordinate)` identifies a financial factor by
meaning. Coordinates are named values, sorted for canonical equality, so a
swaption volatility can carry expiry, tenor, and strike without relying on a
flattened array position. Equivalent integer, float, and decimal coordinates
normalize to the same numeric value, while text coordinates remain distinct.
Qualifiers preserve complete identifiers such as
`EUR-EURIBOR-6M`. An FX spot qualifier preserves orientation as `BASE/QUOTE`; its
rate means quote currency per unit of base currency, so `EUR/USD` and `USD/EUR`
remain separate factors.

Each `RiskFactorDefinition` supplies the representation, unit, currency, domain,
and source key. `QuoteKey` and `BuiltNodeKey` are separate types, so an observed
market datum cannot be confused with a constructed curve or other market node.
The registry exposes a deterministic `order`, `resolve`, and content `digest`.
Partial lookups are allowed only when they identify one registered key; unknown,
duplicate, and ambiguous lookups fail explicitly.

`ORELayout` maps a semantic key to the ORE scenario triplet `(type, name,
index)`. A registry may hold multiple named versions, but callers must select a
version when more than one is registered. The ORE index is preserved as an
integer or string label; it is not embedded into the semantic key. For example:

```python
key = RiskFactorKey(
    "SWAPTION_VOLATILITY",
    "EUR-EURIBOR-6M",
    {"expiry": "10Y", "tenor": "5Y", "strike": "ATM"},
)
label = OREFactorLabel("SwaptionVolatility", "EUR-EURIBOR-6M", 17)
layout = ORELayout("ore-layout-v1", [ORELayoutEntry(label, key)])
assert layout.decode("SwaptionVolatility", "EUR-EURIBOR-6M", 17) == key
```

The entry stores the complete index name and all semantic coordinates while
retaining ORE's array index solely in the layout. New ORE ordering conventions
should be added as a new layout version rather than changing factor identity.

## Dependency graph and lineage

`DependencyEdge(prerequisite, dependent)` points in build order: the prerequisite
must be available before its dependent. `MarketDependencyGraph` validates node
and role uniqueness, resolves role aliases to one canonical node, and computes a
lexically stable topological order. A cycle raises `DependencyCycleError` with
the cycle path; cyclic objects are not collapsed into a buildable group.

Each `DependencyNode` names a stable `configuration_key`, `builder_version`,
`builder_hash`, and the keys of its material external inputs. Multiple roles can
point to one node. For example, `discount:EUR` and `ois:EUR` can both name the
same built EUR OIS curve, so the graph builds it once. Input and configuration
keys must represent all construction-relevant quote, convention, fixing,
mapping, and other settings. The builder hash should identify the implementation
used for that node.

`build_plan(asof)` returns a deterministic `BuildPlan` and digest. The plan is
for review and execution; its whole-graph digest is not used as every cache
entry's key. This lets an unrelated configuration change leave independent
market objects reusable.

`affected_nodes(graph, changed)` and `reverse_affected_nodes` walk from changed
prerequisites to every dependent in build order. `explain_dependency(graph,
prerequisite, dependent)` returns the shortest deterministic path or `None`.
Aliases are accepted by these queries and resolve to their one built node.

## Incremental cache

`MarketBuildCache` is a bounded LRU cache for builder outputs. Each node's
content key includes:

- the node and valuation as-of date;
- configuration key, builder version, and builder hash;
- that node's declared material input values; and
- content keys for all direct prerequisites (which already include their own
  ancestors and inputs).

Content encoding preserves container type. A tuple and a frozenset with the
same elements have different keys. Cached curve outputs are immutable data;
`build_eur_discount_snapshot` consumes EUR pillar `RiskFactorKey` values and
continuous zero quotes, and `runtime_eur_discount_curve` constructs a fresh
QuantLib curve from the saved dates and discount factors when one is needed.

Builders receive a read-only `BuildContext` with their selected inputs and
prerequisite outputs. Outputs are copied into recursively immutable snapshots:
mappings become read-only mappings, sequences become tuples, and sets become
frozensets. Opaque handles, mutable dataclasses, and other unsupported outputs
fail closed. `BuildArtifact(value, fingerprint)` can provide an explicit
semantic output fingerprint, but `value` must still be snapshot-safe; it does
not allow live QuantLib handles into the cache. The caller is responsible for
changing a configuration key or input value whenever a construction convention
changes.

`BuildResult.semantic_fingerprint` combines node content and output hashes. It
excludes cache hit/miss state, so cold and warm builds over the same inputs have
the same semantic fingerprint.

The synthetic EUR example in `tests/unit/market_graph/test_cache.py` has a
dependency path:

```text
EUR-OIS -> EUR-FWD -> EUR-MARKET
    |                    ^
    +-> EUR-VOL ---------+
EUR-FIXINGS ------------+
USD-OIS -> USD-MARKET
```

Changing `quote:EUR:1Y` changes the EUR OIS content key. The affected lineage is
`EUR-OIS -> EUR-FWD -> EUR-MARKET`; `EUR-VOL` also rebuilds from EUR OIS, while
the independent EUR fixings and USD market are reused. In the fixture this
produces **4 rebuilt and 3 reused nodes**. A cold build with the same updated
inputs produces the same outputs as the incremental build. Changing the EUR
convention, fixing, or index mapping invalidates only that input's descendants.

## Reference conventions

The edge direction, labelled market-object roles, and deterministic build-order
approach follow the architecture in Engine commit `bf423b2bf`:
`OREData/ored/marketdata/dependencygraph.hpp`,
`OREData/ored/marketdata/dependencygraph.cpp`, and
`OREData/ored/marketdata/todaysmarket.cpp`. ORE scenario labels are based on
`QuantExt/qle/termstructures/scenario.hpp`. The pinned PythonORE revision
`e2dff507c` was used only as a convention reference for explicit factor ordering
and oriented FX pair labels in `src/pythonore/compute/lgm.py`,
`lgm_calibration.py`, and `lgm_fx_hybrid.py`. None of those repositories or
reference outputs are runtime dependencies.
