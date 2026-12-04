"""Small lineage queries shared by build planning and cache consumers."""
from __future__ import annotations

from typing import Iterable

from ingot.market_graph.planning import MarketDependencyGraph


def affected_nodes(graph: MarketDependencyGraph, changed: str | Iterable[str]) -> tuple[str, ...]:
    """List nodes invalidated by a changed prerequisite, in build order."""
    return graph.affected_nodes(changed)


def reverse_affected_nodes(graph: MarketDependencyGraph,
                           changed: str | Iterable[str]) -> tuple[str, ...]:
    """Traverse prerequisite-to-dependent links to find every affected build."""
    return graph.affected_nodes(changed)


def explain_dependency(graph: MarketDependencyGraph, prerequisite: str,
                       dependent: str) -> tuple[str, ...] | None:
    """Explain the shortest prerequisite-to-dependent build path."""
    return graph.explain_dependency(prerequisite, dependent)
