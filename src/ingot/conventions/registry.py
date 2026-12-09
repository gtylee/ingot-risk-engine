"""Immutable, request-scoped explicit index convention declarations."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from ingot.conventions.index_identity import canonical_index_declaration_id
from ingot.conventions.indices import IndexOverrideSpec, find_index_override, make_index, resolve_index


@dataclass(frozen=True, slots=True)
class IndexConventionRegistry:
    """Caller-owned declarations, never global QuantLib calendars or index state.

    Library defaults remain the fallback only for unconfigured named indices.
    Registry keys are canonical ORE declaration identities. A derived compiler
    may retain the exact selected declaration, but cannot change its economics.
    """

    definitions: Mapping[str, IndexOverrideSpec] = field(default_factory=dict)
    identity: str | None = field(init=False)

    def __post_init__(self):
        definitions = {}
        if not isinstance(self.definitions, Mapping):
            raise TypeError("typed index convention mapping required")
        for name, declaration in self.definitions.items():
            if not isinstance(declaration, IndexOverrideSpec):
                raise TypeError("typed index convention declaration required")
            key = canonical_index_declaration_id(name)
            if key != declaration.identifier or key in definitions:
                raise ValueError("duplicate or mismatched canonical index declaration")
            resolve_index(key, override=declaration)
            definitions[key] = declaration
        ordered = dict(sorted(definitions.items()))
        object.__setattr__(self, "definitions", MappingProxyType(ordered))
        object.__setattr__(self, "identity",
            sha256(repr(tuple(ordered.items())).encode()).hexdigest() if ordered else None)

    @property
    def binding_identity(self) -> str:
        """Source transport receipt, also binding an explicitly empty registry."""
        return self.identity or sha256(repr(()).encode()).hexdigest()

    def merge(self, *registries: IndexConventionRegistry) -> IndexConventionRegistry:
        combined = dict(self.definitions)
        for registry in registries:
            if not isinstance(registry, IndexConventionRegistry):
                raise TypeError("typed index convention registry required")
            for index, declaration in registry.definitions.items():
                if index in combined and combined[index] != declaration:
                    raise ValueError(f"conflicting configured index convention {index!r}")
                combined[index] = declaration
        return IndexConventionRegistry(combined)

    def override(self, name: str, *, tenor: str | None = None) -> IndexOverrideSpec | None:
        return find_index_override(name, tenor=tenor, overrides=self.definitions)

    def resolve(self, name: str, *, tenor: str | None = None):
        return resolve_index(name, tenor=tenor, override=self.override(name, tenor=tenor))

    def make(self, name: str, *, tenor: str | None = None, forwarding_curve=None):
        return make_index(name, tenor=tenor, forwarding_curve=forwarding_curve,
                          override=self.override(name, tenor=tenor))

    def __bool__(self):
        return bool(self.definitions)


__all__ = ["IndexConventionRegistry"]
