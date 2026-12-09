"""Immutable state accounting and factual incremental execution receipts.

The retention budget counts owned Python value storage, not temporary working
memory or process RSS. No Qt/QL handles, mutable ndarrays or opaque caches
may be retained. Shared immutable objects and bytes are charged once.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date
from decimal import Decimal
from math import isfinite
from sys import getsizeof
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.market_graph.cache import stable_digest


def immutable_storage_bytes(*values: object) -> int:
    """Validate recursively frozen value objects and count their storage.

    Mapping proxies in trusted INGOT value classes own copied dictionaries.
    An adapter must likewise supply genuinely owned immutable values, not
    proxies onto dictionaries it will mutate. This is not an untrusted plugin
    sandbox. Counting uses object sizes; immutable byte-backed arrays are
    counted without serializing or copying their payload.
    """
    seen: set[int] = set()

    def size(value):
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        kind = type(value)
        if value is None or kind in (str, bytes, bool, int, date):
            return getsizeof(value)
        if kind in (float, Decimal, np.float64):
            if not isfinite(value):
                raise ValueError("incremental immutable values must be finite")
            return getsizeof(value)
        if kind in (tuple, frozenset):
            return getsizeof(value) + sum(size(item) for item in value)
        if kind is MappingProxyType:
            # Charge the owner dictionary in addition to its proxy. The
            # temporary shallow dictionary has only references, no data copy.
            return getsizeof(value) + getsizeof(dict(value)) + sum(
                size(key) + size(item) for key, item in value.items())
        if is_dataclass(value) and not isinstance(value, type):
            if not kind.__dataclass_params__.frozen:
                raise TypeError("incremental state cannot retain mutable dataclasses")
            # Non-slotted frozen value objects also own an instance dict.
            storage = getsizeof(value)
            members = fields(value)
            if hasattr(value, "__dict__"):
                if set(value.__dict__) - {member.name for member in members}:
                    raise TypeError("incremental values cannot own undeclared mutable state")
                storage += getsizeof(value.__dict__)
            return storage + sum(size(getattr(value, member.name)) for member in members)
        raise TypeError(f"incremental state cannot retain {kind.__name__}; use immutable typed values")

    return sum(size(value) for value in values)


def source_identity(value: object) -> str:
    """Canonical typed source fingerprint, not a repr or a mutable live handle."""
    immutable_storage_bytes(value)
    # Existing market-graph canonical serializer preserves dataclass field
    # types, exact float values, tuple order and semantic mapping keys.
    return stable_digest(value)


def require_digest(value: str, label: str) -> None:
    if (type(value) is not str or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{label} must be a SHA256 digest")


def require_name(value: str, label: str) -> None:
    if type(value) is not str or not value.strip() or value.strip() != value:
        raise ValueError(f"{label} must be non-empty canonical text")


@dataclass(frozen=True, slots=True)
class StageCount:
    """Observed work counts in one explicitly stated unit, not cache guesses."""
    stage: str
    computed: int
    reused: int
    unit: str

    def __post_init__(self):
        require_name(self.stage, "stage")
        require_name(self.unit, "stage unit")
        if any(type(count) is not int or count < 0
               for count in (self.computed, self.reused)):
            raise ValueError("stage work counts must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class StageExecution:
    """Candidate result and owned reusable artifacts from trusted stage code.

    `source_digest` binds this execution to its proposed normalized source;
    the adapter is responsible for actually computing that source. The
    session checks the binding, result type, immutability and budget before
    publication. Unsupported incremental stages should raise IncrementalFallback.
    """
    source_digest: str
    result: object
    stages: tuple[StageCount, ...]
    artifacts: Mapping[str, object] = field(default_factory=dict)
    fallback_reason: str | None = None
    discarded_stages: tuple[StageCount, ...] = ()

    def __post_init__(self):
        require_digest(self.source_digest, "execution source")
        if self.fallback_reason is not None:
            require_name(self.fallback_reason, "fallback reason")
        stages = tuple(self.stages)
        if (not stages or any(type(row) is not StageCount for row in stages)
                or len({row.stage for row in stages}) != len(stages)):
            raise ValueError("execution requires unique typed stage counts")
        discarded = tuple(self.discarded_stages)
        if (any(type(row) is not StageCount for row in discarded)
                or (discarded and self.fallback_reason is None)):
            raise ValueError("discarded staged work requires an explicit fallback")
        object.__setattr__(self, "discarded_stages", discarded)
        artifacts = dict(self.artifacts)
        for name in artifacts:
            require_name(name, "artifact")
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "artifacts", MappingProxyType(artifacts))


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    """One attempted/successful execution, with no historical result cache."""
    generation: int
    source_digest: str
    parent_generation: int | None
    parent_source_digest: str | None
    stages: tuple[StageCount, ...]
    execution: str  # cold, incremental, full_fallback, no_op
    fallback_reason: str | None
    elapsed_seconds: float
    retained_bytes: int
    retained_artifacts: tuple[str, ...]
    result_retained: bool
    artifact_budget_bytes: int
    runtime_identity: str
    discarded_stages: tuple[StageCount, ...] = ()

    def __post_init__(self):
        require_digest(self.source_digest, "receipt source")
        require_digest(self.runtime_identity, "QuantLib runtime")
        if self.parent_source_digest is not None:
            require_digest(self.parent_source_digest, "parent source")
        if self.execution not in {"cold", "incremental", "full_fallback", "no_op"}:
            raise ValueError("unknown incremental execution")
        if (type(self.generation) is not int or self.generation < 0
                or (self.parent_generation is None) != (self.parent_source_digest is None)
                or (self.parent_generation is not None and (
                    type(self.parent_generation) is not int or self.parent_generation < 0))
                or (self.parent_generation is None and (
                    self.generation != 0 or self.execution != "cold"))
                or (self.execution == "no_op" and (
                    self.generation != self.parent_generation
                    or self.source_digest != self.parent_source_digest))
                or (self.execution != "no_op" and self.parent_generation is not None
                    and self.generation != self.parent_generation + 1
                    and not (self.execution == "full_fallback"
                             and self.generation == self.parent_generation
                             and self.source_digest == self.parent_source_digest))):
            raise ValueError("invalid generation lineage")
        for name in ("stages", "discarded_stages", "retained_artifacts"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in self.retained_artifacts:
            require_name(name, "retained artifact")
        if (len(set(self.retained_artifacts)) != len(self.retained_artifacts)
                or not self.stages
                or any(type(row) is not StageCount for row in (*self.stages, *self.discarded_stages))
                or (self.discarded_stages and self.fallback_reason is None)):
            raise ValueError("execution counts must be typed; discarded work requires a fallback")
        if (type(self.retained_bytes) is not int or self.retained_bytes < 0
                or type(self.artifact_budget_bytes) is not int
                or self.retained_bytes > self.artifact_budget_bytes
                or type(self.elapsed_seconds) not in (float, int)
                or not isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0
                or type(self.result_retained) is not bool):
            raise ValueError("invalid execution storage or timing receipt")
