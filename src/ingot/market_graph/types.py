"""Immutable market dependency and build-lineage records."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


def _required_text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class DependencyNode:
    """One built object; multiple roles may alias this same canonical node."""

    key: str
    configuration_key: str
    builder_version: str
    builder_hash: str
    roles: tuple[str, ...] = ()
    input_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("key", "configuration_key", "builder_version", "builder_hash"):
            object.__setattr__(self, name, _required_text(getattr(self, name), f"node {name}"))
        if isinstance(self.roles, str) or isinstance(self.input_keys, str):
            raise ValueError("node roles and input_keys must be iterables of strings")
        roles = tuple(sorted({_required_text(role, "node role") for role in self.roles}))
        inputs = tuple(sorted({_required_text(key, "input key") for key in self.input_keys}))
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "input_keys", inputs)


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """Directed edge ``prerequisite -> dependent``."""

    prerequisite: str
    dependent: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "prerequisite", _required_text(self.prerequisite, "edge prerequisite"))
        object.__setattr__(self, "dependent", _required_text(self.dependent, "edge dependent"))


@dataclass(frozen=True, slots=True)
class BuildPlan:
    """A deterministic topological build plan for a single market as-of date."""

    asof: date
    nodes: tuple[DependencyNode, ...]
    edges: tuple[DependencyEdge, ...]
    order: tuple[str, ...]
    prerequisites: tuple[tuple[str, tuple[str, ...]], ...]
    digest: str

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("build-plan asof must be a date")

    @property
    def node_map(self) -> dict[str, DependencyNode]:
        return {node.key: node for node in self.nodes}

    @property
    def prerequisite_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.prerequisites)


@dataclass(frozen=True, slots=True)
class BuildRecord:
    """Build or reuse evidence for one node, including its exact cache inputs."""

    node_key: str
    content_key: str
    output_hash: str
    configuration_key: str
    builder_version: str
    builder_hash: str
    prerequisites: tuple[str, ...]
    input_digest: str
    reused: bool
    value: Any = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("node_key", "content_key", "output_hash", "configuration_key",
                     "builder_version", "builder_hash", "input_digest"):
            object.__setattr__(self, name, _required_text(getattr(self, name), f"build record {name}"))
        object.__setattr__(self, "prerequisites", tuple(self.prerequisites))


class DependencyCycleError(ValueError):
    """A dependency cycle prevents safe market construction."""

    def __init__(self, cycle: tuple[str, ...]):
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))
