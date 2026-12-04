from __future__ import annotations

from datetime import date

import pytest

from ingot.market_graph import (
    DependencyCycleError,
    DependencyEdge,
    DependencyNode,
    MarketDependencyGraph,
    affected_nodes,
    explain_dependency,
    reverse_affected_nodes,
)


def node(key: str, *, roles: tuple[str, ...] = (), inputs: tuple[str, ...] = ()) -> DependencyNode:
    return DependencyNode(key, f"config:{key}:v1", "1", f"hash:{key}", roles, inputs)


def sample_graph(node_order: tuple[str, ...] = ("EUR", "EUR-FWD", "USD", "EUR-MARKET"),
                 edge_order: tuple[tuple[str, str], ...] = (("EUR", "EUR-FWD"),
                                                            ("EUR-FWD", "EUR-MARKET"))
                 ) -> MarketDependencyGraph:
    all_nodes = {
        "EUR": node("EUR", roles=("discount:EUR", "ois:EUR"), inputs=("quote:EUR",)),
        "EUR-FWD": node("EUR-FWD", inputs=("mapping:EUR-index",)),
        "USD": node("USD", inputs=("quote:USD",)),
        "EUR-MARKET": node("EUR-MARKET"),
    }
    return MarketDependencyGraph([all_nodes[key] for key in node_order],
                                 [DependencyEdge(*edge) for edge in edge_order])


def test_plan_and_digest_are_deterministic_and_roles_alias_one_curve() -> None:
    first = sample_graph()
    second = sample_graph(tuple(reversed(("EUR", "EUR-FWD", "USD", "EUR-MARKET"))),
                          (("EUR-FWD", "EUR-MARKET"), ("EUR", "EUR-FWD")))
    plan = first.build_plan(date(2026, 12, 4))
    other = second.build_plan(date(2026, 12, 4))
    assert plan.order == other.order == ("EUR", "EUR-FWD", "EUR-MARKET", "USD")
    assert plan.digest == other.digest
    assert first.node("discount:EUR") is first.node("ois:EUR")
    assert first.affected_nodes("discount:EUR") == ("EUR", "EUR-FWD", "EUR-MARKET")
    assert affected_nodes(first, "EUR") == reverse_affected_nodes(first, "EUR")
    assert explain_dependency(first, "discount:EUR", "EUR-MARKET") == ("EUR", "EUR-FWD", "EUR-MARKET")
    assert explain_dependency(first, "USD", "EUR-MARKET") is None


def test_graph_rejects_duplicate_nodes_and_ambiguous_role_aliases() -> None:
    with pytest.raises(ValueError, match="duplicate dependency node"):
        MarketDependencyGraph([node("EUR"), node("EUR")])
    with pytest.raises(ValueError, match="assigned to multiple nodes"):
        MarketDependencyGraph([node("EUR", roles=("discount:EUR",)),
                               node("EUR-ALT", roles=("discount:EUR",))])


def test_cycle_reports_path_and_plan_fails_closed() -> None:
    graph = MarketDependencyGraph([node("A"), node("B"), node("C")],
                                  [DependencyEdge("A", "B"), DependencyEdge("B", "C"),
                                   DependencyEdge("C", "A")])
    with pytest.raises(DependencyCycleError, match=r"A -> B -> C -> A") as error:
        graph.build_plan(date(2026, 12, 4))
    assert error.value.cycle == ("A", "B", "C", "A")


def test_invalid_asof_and_unknown_explanations_are_rejected() -> None:
    graph = sample_graph()
    with pytest.raises(ValueError, match="must be a date"):
        graph.build_plan("2026-12-04")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="unknown"):
        graph.explain_dependency("missing", "EUR")
