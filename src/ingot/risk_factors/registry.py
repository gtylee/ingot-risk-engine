"""Deterministic registry for semantic risk factors and ORE layouts."""
from __future__ import annotations

from hashlib import sha256
import json
from types import MappingProxyType
from typing import Iterable, Mapping

from ingot.risk_factors.ore_mapping import OREFactorLabel, ORELayout
from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey


class UnknownRiskFactorError(KeyError):
    """Raised when a semantic key or ORE label is not registered."""


class DuplicateRiskFactorError(ValueError):
    """Raised when a semantic key or ORE layout version is registered twice."""


class AmbiguousRiskFactorError(ValueError):
    """Raised when a partial key or unversioned ORE label has multiple matches."""


class RiskFactorRegistry:
    """Definitions have canonical order; ORE array positions live only in layouts."""

    def __init__(self, definitions: Iterable[RiskFactorDefinition] = (),
                 layouts: Iterable[ORELayout] = ()) -> None:
        self._definitions: dict[RiskFactorKey, RiskFactorDefinition] = {}
        self._layouts: dict[str, ORELayout] = {}
        for definition in definitions:
            self.register(definition)
        for layout in layouts:
            self.register_layout(layout)

    def register(self, definition: RiskFactorDefinition) -> None:
        if not isinstance(definition, RiskFactorDefinition):
            raise TypeError("registry accepts RiskFactorDefinition values")
        if definition.key in self._definitions:
            raise DuplicateRiskFactorError(f"duplicate risk-factor key: {definition.key!r}")
        self._definitions[definition.key] = definition

    def register_layout(self, layout: ORELayout) -> None:
        if not isinstance(layout, ORELayout):
            raise TypeError("registry accepts ORELayout values")
        if layout.version in self._layouts:
            raise DuplicateRiskFactorError(f"duplicate ORE layout version: {layout.version!r}")
        unknown = set(layout.keys).difference(self._definitions)
        if unknown:
            raise UnknownRiskFactorError(f"ORE layout references unregistered risk factors: {sorted(unknown, key=lambda k: k.sort_key)!r}")
        self._layouts[layout.version] = layout

    @property
    def definitions(self) -> Mapping[RiskFactorKey, RiskFactorDefinition]:
        return MappingProxyType(dict(self._definitions))

    @property
    def keys(self) -> tuple[RiskFactorKey, ...]:
        return tuple(sorted(self._definitions, key=lambda key: key.sort_key))

    @property
    def order(self) -> tuple[RiskFactorKey, ...]:
        """Deterministic registry order for vectors, reports, and factor layouts."""
        return self.keys

    @property
    def layout_versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._layouts))

    @property
    def digest(self) -> str:
        payload = []
        for key in self.keys:
            definition = self._definitions[key]
            payload.append({
                "key": _key_record(key),
                "representation": definition.representation,
                "unit": definition.unit,
                "currency": definition.currency,
                "domain": definition.domain,
                "source_type": type(definition.source_key).__name__,
                "source_key": definition.source_key.value,
            })
        layouts = [{
            "version": version,
            "entries": [{"type": e.label.ore_type, "name": e.label.name,
                         "index": {"type": type(e.label.index).__name__, "value": e.label.index},
                         "key": _key_record(e.key)} for e in self._layouts[version].entries],
        } for version in self.layout_versions]
        encoded = json.dumps({"definitions": payload, "layouts": layouts}, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False)
        return sha256(encoded.encode("utf-8")).hexdigest()

    def resolve(self, key_or_kind: RiskFactorKey | str, qualifier: str | None = None,
                coordinate: Mapping[str, object] | Iterable[tuple[str, object]] | None = None
                ) -> RiskFactorDefinition:
        """Resolve exact keys or partial kind, qualifier, and coordinates uniquely."""
        if isinstance(key_or_kind, RiskFactorKey):
            key = key_or_kind
            try:
                return self._definitions[key]
            except KeyError as exc:
                raise UnknownRiskFactorError(f"unknown risk factor: {key!r}") from exc
        if not isinstance(key_or_kind, str) or not key_or_kind.strip():
            raise ValueError("risk-factor kind must be non-empty")
        kind = key_or_kind.strip().upper().replace("-", "_").replace(" ", "_")
        matches = [key for key in self.keys if key.kind == kind]
        coordinate_query = None
        if coordinate is not None:
            placeholder = qualifier or ("XXX/YYY" if kind == "FX_SPOT" else "__coordinate_query__")
            coordinate_query = RiskFactorKey(kind, placeholder, coordinate)
        if qualifier is not None:
            qualifier_query = RiskFactorKey(kind, qualifier).qualifier
            matches = [key for key in matches if key.qualifier == qualifier_query]
        if coordinate_query is not None:
            query_coordinates = dict(coordinate_query.coordinate)
            query_types = dict(coordinate_query.coordinate_types)
            matches = [key for key in matches
                       if all(dict(key.coordinate).get(label) == value
                              and dict(key.coordinate_types).get(label) == query_types[label]
                              for label, value in query_coordinates.items())]
        if not matches:
            query = (kind, qualifier, coordinate)
            raise UnknownRiskFactorError(f"unknown risk factor: {query!r}")
        if len(matches) > 1:
            raise AmbiguousRiskFactorError(
                f"risk-factor query {(kind, qualifier, coordinate)!r} matches {len(matches)} keys; refine the query")
        return self._definitions[matches[0]]

    def encode(self, key: RiskFactorKey, layout_version: str | None = None) -> OREFactorLabel:
        self.resolve(key)
        layout = self._select_layout(layout_version)
        try:
            return layout.encode(key)
        except KeyError as exc:
            raise UnknownRiskFactorError(str(exc)) from exc

    def decode(self, ore_type: str, name: str, index: int | str,
               layout_version: str | None = None) -> RiskFactorDefinition:
        label = OREFactorLabel(ore_type, name, index)
        layouts = (self._select_layout(layout_version),) if layout_version is not None else tuple(
            self._layouts[v] for v in self.layout_versions)
        if not layouts:
            raise UnknownRiskFactorError("no ORE layouts are registered")
        matches: list[RiskFactorKey] = []
        for layout in layouts:
            try:
                matches.append(layout.decode(label.ore_type, label.name, label.index))
            except KeyError:
                continue
        unique = tuple(dict.fromkeys(matches))
        if not unique:
            raise UnknownRiskFactorError(f"unknown ORE label: {label!r}")
        if layout_version is None and len(layouts) > 1:
            raise AmbiguousRiskFactorError("layout_version is required when multiple ORE layouts are registered")
        if len(unique) > 1:
            raise AmbiguousRiskFactorError(f"ORE label {label!r} maps to multiple semantic keys")
        return self._definitions[unique[0]]

    def _select_layout(self, version: str | None) -> ORELayout:
        if version is not None:
            try:
                return self._layouts[version]
            except KeyError as exc:
                raise UnknownRiskFactorError(f"unknown ORE layout version: {version!r}") from exc
        if not self._layouts:
            raise UnknownRiskFactorError("no ORE layouts are registered")
        if len(self._layouts) > 1:
            raise AmbiguousRiskFactorError("layout_version is required when multiple ORE layouts are registered")
        return next(iter(self._layouts.values()))


def _key_record(key: RiskFactorKey) -> dict[str, object]:
    return {"kind": key.kind, "qualifier": key.qualifier, "coordinate": list(key.coordinate),
            "coordinate_types": list(key.coordinate_types)}
