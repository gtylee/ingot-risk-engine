from __future__ import annotations

from datetime import date

import pytest

import ingot.market_graph as market_graph
import ingot.market_graph.cache as market_graph_cache
from ingot.market_graph import (
    BuildArtifact,
    CacheInputError,
    DependencyEdge,
    DependencyNode,
    MarketBuildCache,
    MarketDependencyGraph,
)
from ingot.market_graph.eur_curve import build_eur_discount_snapshot, runtime_eur_discount_curve
from ingot.risk_factors import RiskFactorKey


def test_eur_builders_are_not_cache_compatibility_facades():
    for module in (market_graph, market_graph_cache):
        assert not hasattr(module, "build_eur_discount_snapshot")
        assert not hasattr(module, "runtime_eur_discount_curve")


def graph() -> MarketDependencyGraph:
    nodes = [
        DependencyNode("EUR-OIS", "cfg:eur-ois", "1", "code:eur-ois:v1",
                       ("discount:EUR", "ois:EUR"),
                       ("quote:EUR:1Y", "convention:EUR", "mapping:discount:EUR")),
        DependencyNode("EUR-FWD", "cfg:eur-fwd", "1", "code:eur-fwd:v1", (),
                       ("mapping:index:EUR-EURIBOR-6M",)),
        DependencyNode("EUR-FIXINGS", "cfg:eur-fixings", "1", "code:fixings:v1", (),
                       ("fixing:EUR-EURIBOR-6M:2027-01-01",)),
        DependencyNode("EUR-VOL", "cfg:eur-vol", "1", "code:eur-vol:v1", (),
                       ("quote:EUR:SWAPTION:10Yx5Y", "convention:EUR:VOL")),
        DependencyNode("EUR-MARKET", "cfg:eur-market", "1", "code:eur-market:v1"),
        DependencyNode("USD-OIS", "cfg:usd-ois", "1", "code:usd-ois:v1", (), ("quote:USD:1Y",)),
        DependencyNode("USD-MARKET", "cfg:usd-market", "1", "code:usd-market:v1"),
    ]
    edges = [
        DependencyEdge("EUR-OIS", "EUR-FWD"),
        DependencyEdge("EUR-FWD", "EUR-MARKET"),
        DependencyEdge("EUR-FIXINGS", "EUR-MARKET"),
        DependencyEdge("EUR-OIS", "EUR-VOL"),
        DependencyEdge("EUR-VOL", "EUR-MARKET"),
        DependencyEdge("USD-OIS", "USD-MARKET"),
    ]
    return MarketDependencyGraph(nodes, edges)


def inputs() -> dict[str, object]:
    return {
        "quote:EUR:1Y": 0.02,
        "convention:EUR": {"day_counter": "A365F", "spot_lag": 2},
        "mapping:discount:EUR": "EUR-OIS",
        "mapping:index:EUR-EURIBOR-6M": "EUR-OIS",
        "fixing:EUR-EURIBOR-6M:2027-01-01": 0.021,
        "quote:EUR:SWAPTION:10Yx5Y": 0.20,
        "convention:EUR:VOL": {"strike": "ATM"},
        "quote:USD:1Y": 0.04,
    }


def builders(calls: list[str] | None = None):
    def make(key: str):
        def build(context):
            if calls is not None:
                calls.append(key)
            return {
                "node": key,
                "inputs": dict(context.inputs),
                "prerequisites": {name: value for name, value in context.prerequisites.items()},
                "asof": context.asof.isoformat(),
            }
        return build
    return {key: make(key) for key in graph().build_plan(date(2026, 12, 4)).order}


def build(cache: MarketBuildCache, values: dict[str, object]):
    return cache.build(graph().build_plan(date(2026, 12, 4)), values, builders())


def test_eur_quote_change_rebuilds_descendants_and_reuses_unrelated_market() -> None:
    cache = MarketBuildCache()
    original = inputs()
    first = build(cache, original)
    assert first.rebuilt_count == 7 and first.reused_count == 0

    changed = dict(original, **{"quote:EUR:1Y": 0.025})
    incremental = build(cache, changed)
    assert incremental.rebuilt_count == 4
    assert incremental.reused_count == 3
    assert {record.node_key for record in incremental.records if not record.reused} == {
        "EUR-OIS", "EUR-FWD", "EUR-VOL", "EUR-MARKET"}
    assert incremental.record("EUR-MARKET").prerequisites == ("EUR-FIXINGS", "EUR-FWD", "EUR-VOL")
    assert incremental.values["USD-MARKET"] == first.values["USD-MARKET"]

    clean = build(MarketBuildCache(), changed)
    assert dict(incremental.values) == dict(clean.values)
    assert incremental.semantic_fingerprint == clean.semantic_fingerprint


def test_convention_fixing_and_mapping_changes_invalidate_only_their_dependents() -> None:
    cache = MarketBuildCache()
    original = inputs()
    build(cache, original)

    convention = dict(original)
    convention["convention:EUR"] = {"day_counter": "A360", "spot_lag": 2}
    convention_result = build(cache, convention)
    assert {r.node_key for r in convention_result.records if not r.reused} == {
        "EUR-OIS", "EUR-FWD", "EUR-VOL", "EUR-MARKET"}

    fixing = dict(convention)
    fixing["fixing:EUR-EURIBOR-6M:2027-01-01"] = 0.022
    fixing_result = build(cache, fixing)
    assert {r.node_key for r in fixing_result.records if not r.reused} == {
        "EUR-FIXINGS", "EUR-MARKET"}

    mapping = dict(fixing)
    mapping["mapping:index:EUR-EURIBOR-6M"] = "EUR-ALT-OIS"
    mapping_result = build(cache, mapping)
    assert {r.node_key for r in mapping_result.records if not r.reused} == {
        "EUR-FWD", "EUR-MARKET"}


def test_builder_version_configuration_asof_and_missing_inputs_are_in_content_keys() -> None:
    base_graph = graph()
    base_plan = base_graph.build_plan(date(2026, 12, 4))
    changed_node = DependencyNode("EUR-OIS", "cfg:eur-ois-v2", "2", "code:eur-ois:v2",
                                  ("discount:EUR", "ois:EUR"),
                                  ("quote:EUR:1Y", "convention:EUR", "mapping:discount:EUR"))
    changed_nodes = [changed_node if node.key == "EUR-OIS" else node for node in base_graph.nodes]
    changed_plan = MarketDependencyGraph(changed_nodes, base_graph.edges).build_plan(date(2026, 12, 4))
    assert changed_plan.digest != base_plan.digest
    assert base_plan.digest != base_graph.build_plan(date(2026, 12, 5)).digest

    cache = MarketBuildCache()
    cache.build(base_plan, inputs(), builders())
    config_change = cache.build(changed_plan, inputs(), builders())
    assert {r.node_key for r in config_change.records if not r.reused} == {
        "EUR-OIS", "EUR-FWD", "EUR-VOL", "EUR-MARKET"}
    asof_change = cache.build(base_graph.build_plan(date(2026, 12, 5)), inputs(), builders())
    assert asof_change.rebuilt_count == 7

    with pytest.raises(CacheInputError, match="missing inputs"):
        MarketBuildCache().build(base_plan, {}, builders())


def test_lru_cache_is_bounded() -> None:
    cache = MarketBuildCache(max_entries=2)
    plan = graph().build_plan(date(2026, 12, 4))
    cache.build(plan, inputs(), builders())
    assert len(cache._entries) <= 2
    assert cache.evictions == 5


def test_builder_context_protects_nested_mapping_inputs() -> None:
    values = inputs()
    seen = []

    def inspect(context):
        seen.append(context.inputs["convention:EUR"])
        with pytest.raises(TypeError):
            context.inputs["convention:EUR"]["spot_lag"] = 9
        return {"ok": True}

    callbacks = builders()
    callbacks["EUR-OIS"] = inspect
    MarketBuildCache().build(graph().build_plan(date(2026, 12, 4)), values, callbacks)
    assert values["convention:EUR"] == {"day_counter": "A365F", "spot_lag": 2}
    assert seen[0]["spot_lag"] == 2


def test_cached_outputs_are_recursively_immutable_and_semantic_fingerprints_ignore_hits() -> None:
    cache = MarketBuildCache()
    values = inputs()
    cold = build(cache, values)
    warm = build(cache, values)
    assert cold.rebuilt_count == 7 and warm.reused_count == 7
    assert cold.semantic_fingerprint == warm.semantic_fingerprint
    assert [record.content_key for record in cold.records] == [record.content_key for record in warm.records]
    assert [record.output_hash for record in cold.records] == [record.output_hash for record in warm.records]
    with pytest.raises(TypeError):
        warm.values["EUR-OIS"]["inputs"]["quote:EUR:1Y"] = 0.50

    again = build(cache, values)
    assert again.reused_count == 7
    assert again.values["EUR-OIS"]["inputs"]["quote:EUR:1Y"] == 0.02
    assert again.semantic_fingerprint == cold.semantic_fingerprint


def test_outputs_are_snapshotted_and_opaque_handles_are_rejected_even_with_fingerprint() -> None:
    values = inputs()
    mutable_source = {"items": [0.98]}
    callbacks = builders()
    callbacks["EUR-OIS"] = lambda _context: mutable_source
    cache = MarketBuildCache()
    first = cache.build(graph().build_plan(date(2026, 12, 4)), values, callbacks)
    first_hash = first.record("EUR-OIS").output_hash
    mutable_source["items"][0] = 0.5
    assert first.values["EUR-OIS"]["items"] == (0.98,)
    again = cache.build(graph().build_plan(date(2026, 12, 4)), values, callbacks)
    assert again.values["EUR-OIS"]["items"] == (0.98,)
    assert again.record("EUR-OIS").output_hash == first_hash
    assert again.record("EUR-OIS").reused

    class OpaqueHandle:
        pass

    callbacks["EUR-OIS"] = lambda _context: OpaqueHandle()
    with pytest.raises(CacheInputError, match="live handles"):
        MarketBuildCache().build(graph().build_plan(date(2026, 12, 4)), values, callbacks)
    callbacks["EUR-OIS"] = lambda _context: BuildArtifact(OpaqueHandle(), "claimed-fingerprint")
    with pytest.raises(CacheInputError, match="live handles"):
        MarketBuildCache().build(graph().build_plan(date(2026, 12, 4)), values, callbacks)


def test_set_and_tuple_inputs_have_distinct_cache_keys() -> None:
    node = DependencyNode("X", "cfg", "1", "builder", input_keys=("shape",))
    plan = MarketDependencyGraph((node,)).build_plan(date(2026, 12, 4))
    cache = MarketBuildCache()
    builder = {"X": lambda context: {"shape": tuple(sorted(context.inputs["shape"]))}}
    tuple_result = cache.build(plan, {"shape": (1, 2)}, builder)
    warm = cache.build(plan, {"shape": frozenset({1, 2})}, builder)
    fresh = MarketBuildCache().build(plan, {"shape": frozenset({1, 2})}, builder)
    assert warm.rebuilt_count == 1
    assert warm.values == fresh.values
    assert warm.semantic_fingerprint == fresh.semantic_fingerprint
    assert warm.record("X").content_key != tuple_result.record("X").content_key


def test_eur_curve_snapshot_invalidation_and_disposable_runtime_curve() -> None:
    eur = DependencyNode("EUR-CURVE", "eur-v1", "1", "curve-v1",
                         input_keys=("eur_quotes", "eur_convention"))
    fix = DependencyNode("EUR-FIX", "fix-v1", "1", "fix-v1", input_keys=("eur_fixing",))
    market = DependencyNode("EUR-MARKET", "market-v1", "1", "market-v1")
    usd = DependencyNode("USD-CURVE", "usd-v1", "1", "usd-v1", input_keys=("usd_quote",))
    plan = MarketDependencyGraph((eur, fix, market, usd),
                                 (DependencyEdge("EUR-CURVE", "EUR-MARKET"),
                                  DependencyEdge("EUR-FIX", "EUR-MARKET"))).build_plan(date(2026, 12, 4))
    builders = {
        "EUR-CURVE": build_eur_discount_snapshot,
        "EUR-FIX": lambda ctx: {"fixing": ctx.inputs["eur_fixing"]},
        "EUR-MARKET": lambda ctx: {"curve": ctx.prerequisites["EUR-CURVE"],
                                   "fixing": ctx.prerequisites["EUR-FIX"]},
        "USD-CURVE": lambda ctx: {"quote": ctx.inputs["usd_quote"]},
    }
    factors = {RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"}): 0.02,
               RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "2Y"}): 0.025}
    values = {"eur_quotes": factors, "eur_convention": "A365F",
              "eur_fixing": 0.019, "usd_quote": 0.04}
    cache = MarketBuildCache()
    first = cache.build(plan, values, builders)
    first_curve = runtime_eur_discount_curve(first.values["EUR-CURVE"])
    assert 0 < first_curve.discount(first_curve.maxDate()) < 1
    assert runtime_eur_discount_curve(first.values["EUR-CURVE"]) is not first_curve

    changed = dict(values, eur_quotes={**factors,
                RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "1Y"}): 0.03})
    incremental = cache.build(plan, changed, builders)
    assert {r.node_key for r in incremental.records if not r.reused} == {"EUR-CURVE", "EUR-MARKET"}
    assert incremental.reused_count == 2
    clean = MarketBuildCache().build(plan, changed, builders)
    assert incremental.values == clean.values
    assert incremental.semantic_fingerprint == clean.semantic_fingerprint
    first_pillar = first_curve.dates()[1]
    assert runtime_eur_discount_curve(incremental.values["EUR-CURVE"]).discount(first_pillar) != first_curve.discount(first_pillar)

    fixing = cache.build(plan, dict(changed, eur_fixing=0.021), builders)
    assert {r.node_key for r in fixing.records if not r.reused} == {"EUR-FIX", "EUR-MARKET"}
    convention = cache.build(plan, dict(changed, eur_convention="A360"), builders)
    assert {r.node_key for r in convention.records if not r.reused} == {"EUR-CURVE", "EUR-MARKET"}
    with pytest.raises(CacheInputError, match="A365F or A360"):
        MarketBuildCache().build(plan, dict(changed, eur_convention="BAD"), builders)
