"""Bounded content-addressed cache for deterministic market builders."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
import json
from math import isfinite
from types import MappingProxyType
from typing import Any, Callable, Mapping

from ingot.market_graph.types import BuildPlan, BuildRecord, DependencyNode


class CacheInputError(ValueError):
    """A build input is missing or cannot be represented deterministically."""


def _decimal_text(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


class BuildArtifact:
    """Immutable cacheable value with an explicit semantic output fingerprint.

    The value must still be composed of supported immutable snapshots. A
    fingerprint does not make a live handle or other opaque mutable object safe
    to retain.
    """

    __slots__ = ("value", "fingerprint")

    def __init__(self, value: Any, fingerprint: str):
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("build artifact fingerprint must be non-empty")
        self.value = value
        self.fingerprint = fingerprint.strip()


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Read-only inputs presented to one node's builder."""

    node: DependencyNode
    asof: date
    inputs: Mapping[str, Any]
    prerequisites: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", _readonly_mapping(self.inputs))
        object.__setattr__(self, "prerequisites", _readonly_mapping(self.prerequisites))


class BuildResult:
    """Ordered build records and outputs for a plan."""

    __slots__ = ("plan", "records", "values")

    def __init__(self, plan: BuildPlan, records: tuple[BuildRecord, ...], values: Mapping[str, Any]):
        self.plan = plan
        self.records = records
        self.values = MappingProxyType(dict(values))

    @property
    def rebuilt_count(self) -> int:
        return sum(not record.reused for record in self.records)

    @property
    def reused_count(self) -> int:
        return sum(record.reused for record in self.records)

    @property
    def semantic_fingerprint(self) -> str:
        """Fingerprint outputs and content keys, excluding hits and run facts."""
        return stable_digest(tuple((record.node_key, record.content_key, record.output_hash)
                                   for record in self.records))

    def record(self, node_key: str) -> BuildRecord:
        for record in self.records:
            if record.node_key == node_key:
                return record
        raise KeyError(node_key)


class MarketBuildCache:
    """LRU object cache keyed by as-of, builder/config, inputs, and ancestors."""

    def __init__(self, max_entries: int = 512):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[Any, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def build(self, plan: BuildPlan, inputs: Mapping[str, Any],
              builders: Mapping[str, Callable[[BuildContext], Any]]) -> BuildResult:
        if not isinstance(plan, BuildPlan):
            raise TypeError("build requires a BuildPlan")
        if not isinstance(inputs, Mapping) or not isinstance(builders, Mapping):
            raise TypeError("inputs and builders must be mappings")
        nodes = plan.node_map
        prerequisites_by_node = plan.prerequisite_map
        values: dict[str, Any] = {}
        content_keys: dict[str, str] = {}
        records: list[BuildRecord] = []
        for node_key in plan.order:
            node = nodes[node_key]
            missing_inputs = [key for key in node.input_keys if key not in inputs]
            if missing_inputs:
                raise CacheInputError(f"missing inputs for {node_key!r}: {missing_inputs!r}")
            if node_key not in builders or not callable(builders[node_key]):
                raise CacheInputError(f"missing callable builder for {node_key!r}")
            local_inputs = {key: inputs[key] for key in node.input_keys}
            prereq_keys = prerequisites_by_node[node_key]
            prereq_content = {key: content_keys[key] for key in prereq_keys}
            input_digest = stable_digest(local_inputs)
            content_key = stable_digest({
                "node": node_key,
                "asof": plan.asof.isoformat(),
                "configuration_key": node.configuration_key,
                "builder_version": node.builder_version,
                "builder_hash": node.builder_hash,
                "inputs": local_inputs,
                "prerequisites": prereq_content,
            })
            cached = self._entries.get(content_key)
            if cached is not None:
                value, output_hash = cached
                self._entries.move_to_end(content_key)
                self.hits += 1
                reused = True
            else:
                context = BuildContext(node, plan.asof, local_inputs,
                                       {key: values[key] for key in prereq_keys})
                built = builders[node_key](context)
                if isinstance(built, BuildArtifact):
                    value, output_hash = _immutable_snapshot(built.value), built.fingerprint
                else:
                    value = _immutable_snapshot(built)
                    output_hash = stable_digest(value)
                self._entries[content_key] = (value, output_hash)
                self.misses += 1
                reused = False
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
                    self.evictions += 1
            values[node_key] = value
            content_keys[node_key] = content_key
            records.append(BuildRecord(
                node_key=node_key,
                content_key=content_key,
                output_hash=output_hash,
                configuration_key=node.configuration_key,
                builder_version=node.builder_version,
                builder_hash=node.builder_hash,
                prerequisites=prereq_keys,
                input_digest=input_digest,
                reused=reused,
                value=value,
            ))
        return BuildResult(plan, tuple(records), values)


def stable_digest(value: Any) -> str:
    """SHA-256 of a canonical JSON-safe value, rejecting unstable objects."""
    normalized = _canonical(value)
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise CacheInputError("cache values cannot contain non-finite floats")
        return {"$float": repr(value)}
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise CacheInputError("cache values cannot contain non-finite decimals")
        return {"$decimal": _decimal_text(value)}
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, datetime):
        return {"$datetime": value.isoformat()}
    if isinstance(value, date):
        return {"$date": value.isoformat()}
    if is_dataclass(value) and not isinstance(value, type):
        return {"$type": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {item.name: _canonical(getattr(value, item.name)) for item in fields(value)}}
    if isinstance(value, Mapping):
        normalized = []
        for key, item in value.items():
            normalized_key = _canonical(key)
            key_json = json.dumps(normalized_key, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            normalized.append((key_json, normalized_key, _canonical(item)))
        normalized.sort(key=lambda item: item[0])
        return {"$map": [[key, item] for _, key, item in normalized]}
    if isinstance(value, (tuple, list)):
        return {"$tuple" if isinstance(value, tuple) else "$list": [_canonical(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        canonical = [_canonical(item) for item in value]
        ordered = sorted(canonical, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"),
                                                        ensure_ascii=False))
        return {"$frozenset" if isinstance(value, frozenset) else "$set": ordered}
    raise CacheInputError(f"unsupported cache value {type(value).__name__}; opaque objects cannot be content-keyed")


def _readonly_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({key: _readonly_value(value) for key, value in values.items()})


def _readonly_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({deepcopy(key): _readonly_value(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_readonly_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_readonly_value(item) for item in value)
    return deepcopy(value)


def _immutable_snapshot(value: Any) -> Any:
    """Copy supported output data into recursively immutable containers."""
    if isinstance(value, Decimal) and not value.is_finite():
        raise CacheInputError("build outputs cannot contain non-finite decimals")
    if value is None or isinstance(value, (str, bytes, bool, int, Decimal, date, datetime)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise CacheInputError("build outputs cannot contain non-finite floats")
        return value
    if isinstance(value, Mapping):
        snapshot = {}
        for key, item in value.items():
            frozen_key = _immutable_snapshot(key)
            frozen_item = _immutable_snapshot(item)
            try:
                snapshot[frozen_key] = frozen_item
            except TypeError as exc:
                raise CacheInputError("build output mapping keys must remain immutable and hashable") from exc
        return MappingProxyType(snapshot)
    if isinstance(value, (tuple, list)):
        return tuple(_immutable_snapshot(item) for item in value)
    if isinstance(value, (set, frozenset)):
        try:
            return frozenset(_immutable_snapshot(item) for item in value)
        except TypeError as exc:
            raise CacheInputError("build output set values must remain immutable and hashable") from exc
    raise CacheInputError(
        f"unsupported build output {type(value).__name__}; cache only immutable data snapshots, not live handles")


def build_eur_discount_snapshot(context: BuildContext) -> dict[str, Any]:
    """Compatibility import for the source-specific EUR snapshot builder."""
    from ingot.market_graph.eur_curve import build_eur_discount_snapshot as build

    return build(context)


def runtime_eur_discount_curve(snapshot: Mapping[str, Any]) -> Any:
    """Compatibility import for EUR snapshot reconstruction."""
    from ingot.market_graph.eur_curve import runtime_eur_discount_curve as build

    return build(snapshot)
