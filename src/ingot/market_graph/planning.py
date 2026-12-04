"""Dependency graph construction, stable planning, and cycle diagnostics."""
from __future__ import annotations

from collections import deque
from datetime import date, datetime
from hashlib import sha256
import heapq
import json
from types import MappingProxyType
from typing import Iterable, Mapping

from ingot.market_graph.types import BuildPlan, DependencyCycleError, DependencyEdge, DependencyNode


class MarketDependencyGraph:
    """A fail-closed, deterministic graph of prerequisites and built objects."""

    def __init__(self, nodes: Iterable[DependencyNode], edges: Iterable[DependencyEdge] = ()) -> None:
        node_values = tuple(nodes)
        if any(not isinstance(node, DependencyNode) for node in node_values):
            raise TypeError("market graph nodes must be DependencyNode values")
        by_key: dict[str, DependencyNode] = {}
        for node in node_values:
            if node.key in by_key:
                raise ValueError(f"duplicate dependency node {node.key!r}")
            by_key[node.key] = node
        role_map: dict[str, str] = {}
        for node in node_values:
            for role in node.roles:
                if role in by_key and role != node.key:
                    raise ValueError(f"role alias {role!r} conflicts with a dependency node key")
                previous = role_map.get(role)
                if previous is not None and previous != node.key:
                    raise ValueError(f"role alias {role!r} is assigned to multiple nodes")
                role_map[role] = node.key
        self._nodes = by_key
        self._role_map = role_map
        normalized_edges: set[DependencyEdge] = set()
        for edge in edges:
            if not isinstance(edge, DependencyEdge):
                raise TypeError("market graph edges must be DependencyEdge values")
            prerequisite = self.resolve_node(edge.prerequisite)
            dependent = self.resolve_node(edge.dependent)
            if prerequisite not in by_key or dependent not in by_key:
                raise ValueError(f"edge references an unknown node: {edge!r}")
            normalized_edges.add(DependencyEdge(prerequisite, dependent))
        self._edges = tuple(sorted(normalized_edges, key=lambda e: (e.prerequisite, e.dependent)))
        self._dependents = {key: set() for key in by_key}
        self._prerequisites = {key: set() for key in by_key}
        for edge in self._edges:
            self._dependents[edge.prerequisite].add(edge.dependent)
            self._prerequisites[edge.dependent].add(edge.prerequisite)

    @property
    def nodes(self) -> tuple[DependencyNode, ...]:
        return tuple(self._nodes[key] for key in sorted(self._nodes))

    @property
    def edges(self) -> tuple[DependencyEdge, ...]:
        return self._edges

    @property
    def reverse_dependencies(self) -> Mapping[str, tuple[str, ...]]:
        """For each node, list its prerequisites in deterministic order."""
        return MappingProxyType({key: tuple(sorted(values))
                                 for key, values in sorted(self._prerequisites.items())})

    @property
    def dependents(self) -> Mapping[str, tuple[str, ...]]:
        return MappingProxyType({key: tuple(sorted(values))
                                 for key, values in sorted(self._dependents.items())})

    def resolve_node(self, key_or_role: str) -> str:
        if not isinstance(key_or_role, str) or not key_or_role.strip():
            raise ValueError("dependency key or role must be non-empty")
        key = key_or_role.strip()
        if key in self._nodes:
            return key
        return self._role_map.get(key, key)

    def node(self, key_or_role: str) -> DependencyNode:
        key = self.resolve_node(key_or_role)
        try:
            return self._nodes[key]
        except KeyError as exc:
            raise KeyError(f"unknown dependency node or role {key_or_role!r}") from exc

    def topological_order(self) -> tuple[str, ...]:
        indegree = {key: len(self._prerequisites[key]) for key in self._nodes}
        ready = [key for key, count in indegree.items() if count == 0]
        heapq.heapify(ready)
        order: list[str] = []
        while ready:
            key = heapq.heappop(ready)
            order.append(key)
            for dependent in sorted(self._dependents[key]):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    heapq.heappush(ready, dependent)
        if len(order) != len(self._nodes):
            raise DependencyCycleError(self._find_cycle())
        return tuple(order)

    def build_plan(self, asof: date) -> BuildPlan:
        if isinstance(asof, datetime) or not isinstance(asof, date):
            raise ValueError("build-plan asof must be a date")
        order = self.topological_order()
        nodes = tuple(self._nodes[key] for key in order)
        prerequisites = tuple((key, tuple(sorted(self._prerequisites[key]))) for key in order)
        payload = {
            "asof": asof.isoformat(),
            "nodes": [{"key": node.key, "configuration_key": node.configuration_key,
                       "builder_version": node.builder_version, "builder_hash": node.builder_hash,
                       "roles": node.roles, "input_keys": node.input_keys} for node in nodes],
            "edges": [(edge.prerequisite, edge.dependent) for edge in self._edges],
            "order": order,
        }
        digest = _digest(payload)
        return BuildPlan(asof, nodes, self._edges, order, prerequisites, digest)

    def affected_nodes(self, changed: str | Iterable[str]) -> tuple[str, ...]:
        """Return changed nodes and every dependent that must be rebuilt."""
        seeds = (changed,) if isinstance(changed, str) else tuple(changed)
        pending = [self.resolve_node(seed) for seed in seeds]
        unknown = [key for key in pending if key not in self._nodes]
        if unknown:
            raise KeyError(f"unknown changed dependency node(s): {unknown!r}")
        seen = set(pending)
        queue = deque(sorted(seen))
        while queue:
            source = queue.popleft()
            for dependent in sorted(self._dependents[source]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        order = self.topological_order()
        return tuple(key for key in order if key in seen)

    def explain_dependency(self, prerequisite: str, dependent: str) -> tuple[str, ...] | None:
        """Return a deterministic prerequisite-to-dependent path, or ``None``."""
        start, target = self.resolve_node(prerequisite), self.resolve_node(dependent)
        if start not in self._nodes or target not in self._nodes:
            raise KeyError("dependency explanation references an unknown node or role")
        queue = deque([(start, (start,))])
        visited = {start}
        while queue:
            current, path = queue.popleft()
            if current == target:
                return path
            for child in sorted(self._dependents[current]):
                if child not in visited:
                    visited.add(child)
                    queue.append((child, (*path, child)))
        return None

    def _find_cycle(self) -> tuple[str, ...]:
        color = {key: 0 for key in self._nodes}
        stack: list[str] = []
        positions: dict[str, int] = {}

        def visit(key: str) -> tuple[str, ...] | None:
            color[key] = 1
            positions[key] = len(stack)
            stack.append(key)
            for child in sorted(self._dependents[key]):
                if color[child] == 0:
                    cycle = visit(child)
                    if cycle:
                        return cycle
                elif color[child] == 1:
                    return tuple((*stack[positions[child]:], child))
            stack.pop()
            positions.pop(key)
            color[key] = 2
            return None

        for key in sorted(self._nodes):
            if color[key] == 0:
                cycle = visit(key)
                if cycle:
                    return cycle
        return ()


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(encoded.encode("utf-8")).hexdigest()
