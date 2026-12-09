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
from ingot.exposure.array_storage import BlockFloat64Array, Float64Array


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


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Immutable ordered build records and outputs for a plan."""

    plan: BuildPlan
    records: tuple[BuildRecord, ...]
    values: Mapping[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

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


@dataclass(frozen=True, slots=True)
class MarketCacheSnapshot:
    """Immutable LRU artifact store; no live builders or mutable runtime state.

    Budget measures canonical serialized payload bytes, not Python allocator
    overhead or process peak RSS. A containing engine can stage a fresh cache
    from this snapshot and publish only after all dependent stages succeed.
    """

    max_entries: int
    max_bytes: int | None
    entries: tuple[tuple[str, Any, str, int], ...]
    hits: int
    misses: int
    evictions: int

    def __post_init__(self):
        _validate_budget(self.max_entries, self.max_bytes)
        if any(type(value) is not int or value < 0
               for value in (self.hits, self.misses, self.evictions)):
            raise ValueError("market cache counters must be nonnegative integers")
        rows = []
        seen = set()
        for key, value, output_hash, size in self.entries:
            if (not isinstance(key, str) or not key or key in seen
                    or not isinstance(output_hash, str) or not output_hash):
                raise ValueError("market cache snapshot requires unique content keys and output fingerprints")
            snapshot = _immutable_snapshot(value)
            if type(size) is not int or size != len(_canonical_bytes(snapshot)):
                raise ValueError("market cache snapshot payload byte receipt differs")
            rows.append((key, snapshot, output_hash, size))
            seen.add(key)
        if (len(rows) > self.max_entries or self.max_bytes is not None
                and sum(row[3] for row in rows) > self.max_bytes):
            raise ValueError("market cache snapshot exceeds retained budget")
        object.__setattr__(self, "entries", tuple(rows))

    @property
    def retained_bytes(self) -> int:
        return sum(row[3] for row in self.entries)


def _validate_budget(max_entries, max_bytes):
    if type(max_entries) is not int or max_entries <= 0:
        raise ValueError("max_entries must be a positive integer")
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("max_bytes must be a positive integer or None")


class MarketBuildCache:
    """Transaction-safe LRU cache keyed by exact inputs, config and ancestors.

    By default the historical entry limit is retained. An optional byte
    limit bounds canonical serialized immutable payloads as well. Oversized
    outputs still participate in the current successful build, but are not
    retained or allowed to evict unrelated useful entries. A failed build
    leaves all retained data, recency and counters unchanged. Serial owner;
    callers stage via an immutable snapshot for wider update transactions.
    """

    def __init__(self, max_entries: int = 512, *, max_bytes: int | None = None):
        _validate_budget(max_entries, max_bytes)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, tuple[Any, str, int]] = OrderedDict()
        self._retained_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def retained_bytes(self) -> int:
        return self._retained_bytes

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def snapshot(self) -> MarketCacheSnapshot:
        return MarketCacheSnapshot(
            self.max_entries, self.max_bytes,
            tuple((key, value, fingerprint, size)
                  for key, (value, fingerprint, size) in self._entries.items()),
            self.hits, self.misses, self.evictions)

    @classmethod
    def from_snapshot(cls, snapshot: MarketCacheSnapshot) -> MarketBuildCache:
        if type(snapshot) is not MarketCacheSnapshot:
            raise TypeError("typed immutable market cache snapshot required")
        cache = cls(snapshot.max_entries, max_bytes=snapshot.max_bytes)
        cache._entries.update((key, (value, fingerprint, size))
                              for key, value, fingerprint, size in snapshot.entries)
        cache._retained_bytes = snapshot.retained_bytes
        cache.hits, cache.misses, cache.evictions = snapshot.hits, snapshot.misses, snapshot.evictions
        return cache

    def fork(self) -> MarketBuildCache:
        """Independent mutable staging cache sharing only immutable artifacts."""
        result = type(self)(self.max_entries, max_bytes=self.max_bytes)
        result._entries = self._entries.copy()
        result._retained_bytes = self._retained_bytes
        result.hits, result.misses, result.evictions = self.hits, self.misses, self.evictions
        return result

    def _adopt(self, staged: MarketBuildCache) -> None:
        """Publish a completed serial transaction with matching cache limits."""
        if (type(staged) is not type(self) or
                (staged.max_entries, staged.max_bytes) != (self.max_entries, self.max_bytes)):
            raise ValueError("cannot publish a staged cache with different limits")
        self._entries = staged._entries.copy()
        self._retained_bytes = staged._retained_bytes
        self.hits, self.misses, self.evictions = staged.hits, staged.misses, staged.evictions

    def build(self, plan: BuildPlan, inputs: Mapping[str, Any],
              builders: Mapping[str, Callable[[BuildContext], Any]]) -> BuildResult:
        if not isinstance(plan, BuildPlan):
            raise TypeError("build requires a BuildPlan")
        if not isinstance(inputs, Mapping) or not isinstance(builders, Mapping):
            raise TypeError("inputs and builders must be mappings")
        # Cache entries are already recursively immutable. Shallow staging
        # protects recency, retention and counters on every failure without
        # copying large payloads or executing extra builders.
        entries = self._entries.copy()
        retained = self._retained_bytes
        hits, misses, evictions = self.hits, self.misses, self.evictions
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
            cached = entries.get(content_key)
            if cached is not None:
                value, output_hash, _size = cached
                entries.move_to_end(content_key)
                hits += 1
                reused = True
            else:
                context = BuildContext(node, plan.asof, local_inputs,
                                       {key: values[key] for key in prereq_keys})
                built = builders[node_key](context)
                value = _immutable_snapshot(built.value if isinstance(built, BuildArtifact) else built)
                encoded = _canonical_bytes(value)
                output_hash = built.fingerprint if isinstance(built, BuildArtifact) else sha256(encoded).hexdigest()
                size = len(encoded)
                misses += 1
                reused = False
                if self.max_bytes is None or size <= self.max_bytes:
                    entries[content_key] = (value, output_hash, size)
                    retained += size
                    while (len(entries) > self.max_entries or self.max_bytes is not None
                           and retained > self.max_bytes):
                        _, (_, _, removed_size) = entries.popitem(last=False)
                        retained -= removed_size
                        evictions += 1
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
        result = BuildResult(plan, tuple(records), values)
        self._entries, self._retained_bytes = entries, retained
        self.hits, self.misses, self.evictions = hits, misses, evictions
        return result


def stable_digest(value: Any) -> str:
    """SHA-256 of the canonical value, with bounded blocked-cube hashing."""
    payloads = []
    normalized = _canonical(value, payloads)
    if not payloads:
        # Preserve the ordinary fast source-key path and exact old encoding.
        return sha256(_json_bytes(normalized)).hexdigest()
    digest = sha256()
    for chunk in _json_chunks(normalized):
        digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _BlockedHexPayload:
    owner: BlockFloat64Array


def _json_chunks(value: Any):
    """Encode the existing canonical JSON tree, streaming only large block bytes."""
    if type(value) is _BlockedHexPayload:
        yield b'"'
        for chunk in value.owner.iter_payload_chunks():
            yield chunk.hex().encode("ascii")
        yield b'"'
    elif isinstance(value, dict):
        yield b"{"
        for i, key in enumerate(sorted(value)):
            if i:
                yield b","
            yield _json_bytes(key)
            yield b":"
            yield from _json_chunks(value[key])
        yield b"}"
    elif isinstance(value, list):
        yield b"["
        for i, item in enumerate(value):
            if i:
                yield b","
            yield from _json_chunks(item)
        yield b"]"
    else:
        yield _json_bytes(value)


def _json_sort_key(value: Any) -> bytes:
    # Mapping keys and set members historically sort by canonical JSON text.
    # UTF-8 byte ordering preserves Unicode code-point ordering.
    try:
        return _json_bytes(value)
    except TypeError:
        return b"".join(_json_chunks(value))


def _canonical_bytes(value: Any) -> bytes:
    return _json_bytes(_canonical(value))


def _canonical(value: Any, payloads: list | None = None) -> Any:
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
    if type(value) is BlockFloat64Array:
        # The block representation is an implementation detail of the same
        # logical Float64Array. Preserve the previous type/shape/byte encoding
        # exactly, without a dense ndarray or whole-payload hex copy in hashes.
        if payloads is None:
            encoded = "".join(chunk.hex() for chunk in value.iter_payload_chunks())
        else:
            encoded = _BlockedHexPayload(value)
            payloads.append(encoded)
        return {"$type": f"{Float64Array.__module__}.{Float64Array.__qualname__}",
                "fields": {"shape": _canonical(value.shape, payloads),
                           "_buffer": {"$bytes": encoded}}}
    if is_dataclass(value) and not isinstance(value, type):
        return {"$type": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {item.name: _canonical(getattr(value, item.name), payloads)
                           for item in fields(value)}}
    if isinstance(value, Mapping):
        normalized = []
        for key, item in value.items():
            normalized_key = _canonical(key, payloads)
            key_json = _json_sort_key(normalized_key)
            normalized.append((key_json, normalized_key, _canonical(item, payloads)))
        normalized.sort(key=lambda item: item[0])
        return {"$map": [[key, item] for _, key, item in normalized]}
    if isinstance(value, (tuple, list)):
        return {"$tuple" if isinstance(value, tuple) else "$list":
                [_canonical(item, payloads) for item in value]}
    if isinstance(value, (set, frozenset)):
        canonical = [_canonical(item, payloads) for item in value]
        ordered = sorted(canonical, key=_json_sort_key)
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
