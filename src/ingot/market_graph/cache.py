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
from math import exp
import re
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
    """Build a bounded EUR continuous-zero curve snapshot from semantic factors.

    Inputs are ``eur_quotes`` (RiskFactorKey -> zero rate) and
    ``eur_convention`` (day_counter ``A365F`` or ``A360``). Only whole-year EUR discount
    pillars are supported. The result is data, never a live QuantLib handle.
    """
    import QuantLib as ql
    from ingot.risk_factors import RiskFactorKey

    quotes = context.inputs["eur_quotes"]
    convention = context.inputs["eur_convention"]
    if not isinstance(quotes, Mapping) or not quotes or convention not in {"A365F", "A360"}:
        raise CacheInputError("EUR curve requires quotes and A365F or A360 convention")
    asof = ql.Date(context.asof.day, context.asof.month, context.asof.year)
    day_counter = ql.Actual365Fixed() if convention == "A365F" else ql.Actual360()
    knots: list[tuple[date, float]] = [(context.asof, 1.0)]
    seen: set[int] = set()
    for factor, raw_rate in quotes.items():
        if not isinstance(factor, RiskFactorKey) or factor.kind != "DISCOUNT_CURVE" or factor.qualifier != "EUR":
            raise CacheInputError("EUR curve quote requires a EUR discount RiskFactorKey")
        pillar = factor.coordinate_value("pillar")
        match = re.fullmatch(r"([1-9][0-9]*)Y", pillar or "")
        if factor.coordinate_type("pillar") != "text" or match is None:
            raise CacheInputError("EUR curve pillar must be a positive whole-year tenor")
        years = int(match.group(1))
        if years in seen:
            raise CacheInputError("duplicate EUR curve pillar")
        seen.add(years)
        rate = float(raw_rate)
        if not isfinite(rate):
            raise CacheInputError("EUR curve zero rates must be finite")
        maturity = ql.TARGET().advance(asof, ql.Period(years, ql.Years))
        maturity_date = date(maturity.year(), maturity.month(), maturity.dayOfMonth())
        discount = exp(-rate * day_counter.yearFraction(asof, maturity))
        if not isfinite(discount) or discount <= 0:
            raise CacheInputError("EUR curve discount factors must be finite and positive")
        knots.append((maturity_date, discount))
    knots.sort(key=lambda item: item[0])
    return {"asof": context.asof, "currency": "EUR", "day_counter": convention, "knots": tuple(knots)}


def runtime_eur_discount_curve(snapshot: Mapping[str, Any]) -> Any:
    """Construct a disposable QuantLib log-linear curve from immutable data."""
    import QuantLib as ql

    if snapshot.get("currency") != "EUR" or snapshot.get("day_counter") not in {"A365F", "A360"}:
        raise CacheInputError("unsupported EUR curve snapshot")
    knots = tuple(snapshot["knots"])
    if len(knots) < 2 or knots[0] != (snapshot["asof"], 1.0):
        raise CacheInputError("EUR curve snapshot requires an as-of anchor and a pillar")
    dates = [ql.Date(day.day, day.month, day.year) for day, _ in knots]
    discounts = [float(discount) for _, discount in knots]
    day_counter = ql.Actual365Fixed() if snapshot["day_counter"] == "A365F" else ql.Actual360()
    return ql.DiscountCurve(dates, discounts, day_counter)
