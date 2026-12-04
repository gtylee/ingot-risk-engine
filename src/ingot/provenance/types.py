"""Immutable records used to describe reproducible INGOT runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path
import re
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from ingot.provenance.canonical import (canonical_digest, canonical_json as serialize_canonical_json,
                                        canonical_snapshot, canonical_tree, validate_logical_path)
from ingot.scenario_identity import ScenarioIdentity


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    normalized = value.lower()
    if any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    return normalized


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _freeze(value: Any) -> Any:
    return canonical_snapshot(value)


def _freeze_mapping(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    frozen = _freeze(value)
    if any(not isinstance(key, str) or not key for key in frozen):
        raise ValueError(f"{name} keys must be non-empty strings")
    return frozen


@dataclass(frozen=True, slots=True)
class InputArtifact:
    """Logical input identity and content digest, with no machine path."""

    role: str
    logical_name: str
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _text(self.role, "role"))
        object.__setattr__(self, "logical_name", validate_logical_path(self.logical_name, "logical_name"))
        object.__setattr__(self, "digest", _digest(self.digest, "digest"))

    @classmethod
    def from_file(cls, role: str, logical_name: str, path: str | Path) -> "InputArtifact":
        from ingot.provenance.canonical import sha256_file
        return cls(role, logical_name, sha256_file(path))

    @classmethod
    def from_value(cls, role: str, logical_name: str, value: Any) -> "InputArtifact":
        return cls(role, logical_name, canonical_digest(value))


@dataclass(frozen=True, slots=True)
class ImplementationIdentity:
    """Version identity for code and its resolved runtime dependencies."""

    commit: str
    source_digest: str
    dependencies: Mapping[str, str]

    def __post_init__(self) -> None:
        commit = _text(self.commit, "commit")
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
            raise ValueError("commit must be a 7 to 64 character hexadecimal revision")
        object.__setattr__(self, "commit", commit.lower())
        object.__setattr__(self, "source_digest", _digest(self.source_digest, "source_digest"))
        if not isinstance(self.dependencies, Mapping):
            raise ValueError("dependencies must be a mapping")
        dependencies = dict(self.dependencies)
        if not dependencies:
            raise ValueError("dependencies must name at least one dependency")
        for name, version in dependencies.items():
            _text(name, "dependency name")
            _text(version, f"dependency {name!r} version")
        object.__setattr__(self, "dependencies", MappingProxyType(dict(sorted(dependencies.items()))))
        canonical_tree(self)


@dataclass(frozen=True, slots=True)
class RunSpecification:
    """Semantic inputs to one valuation, independent of an execution attempt."""

    context: Any
    analytics: tuple[str, ...]
    policies: Mapping[str, Any]
    registry_digest: str
    input_artifacts: tuple[InputArtifact, ...] = ()
    parsed_input_digests: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.analytics, str):
            raise ValueError("analytics must be a sequence of names, not a string")
        analytics = tuple(_text(item, "analytic") for item in self.analytics)
        if not analytics or len(set(analytics)) != len(analytics):
            raise ValueError("analytics must be non-empty and unique")
        object.__setattr__(self, "analytics", analytics)
        policies = _freeze_mapping(self.policies, "policies")
        object.__setattr__(self, "policies", policies)
        object.__setattr__(self, "registry_digest", _digest(self.registry_digest, "registry_digest"))
        inputs = tuple(self.input_artifacts)
        if any(not isinstance(item, InputArtifact) for item in inputs):
            raise ValueError("input_artifacts must contain InputArtifact values")
        keys = [(item.role, item.logical_name) for item in inputs]
        if len(keys) != len(set(keys)):
            raise ValueError("input artifact role and logical name pairs must be unique")
        object.__setattr__(self, "input_artifacts", tuple(sorted(inputs, key=lambda item: (item.role, item.logical_name))))
        if not isinstance(self.parsed_input_digests, Mapping):
            raise ValueError("parsed_input_digests must be a mapping")
        parsed: dict[str, str] = {}
        for name, digest in self.parsed_input_digests.items():
            parsed[_text(name, "parsed input name")] = _digest(digest, f"parsed input {name!r} digest")
        object.__setattr__(self, "parsed_input_digests", MappingProxyType(dict(sorted(parsed.items()))))
        object.__setattr__(self, "context", _freeze(self.context))
        canonical_tree(self)

    @property
    def input_digest(self) -> str:
        return canonical_digest({"raw": self.input_artifacts, "parsed": self.parsed_input_digests})

    @property
    def digest(self) -> str:
        return canonical_digest(self)

    @property
    def canonical_specification(self) -> str:
        """Complete canonical JSON representation, suitable for a manifest."""
        return serialize_canonical_json(self)


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Content and layout contract for one published result artifact."""

    logical_path: str
    digest: str
    size_bytes: int
    schema: str
    shape: tuple[int, ...] | None = None
    axes: tuple[str, ...] = ()
    complete: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "logical_path", validate_logical_path(self.logical_path, "artifact logical_path"))
        if self.logical_path == "manifest.json":
            raise ValueError("manifest.json is reserved for the run manifest")
        object.__setattr__(self, "digest", _digest(self.digest, "artifact digest"))
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
        object.__setattr__(self, "schema", _text(self.schema, "artifact schema"))
        if not isinstance(self.complete, bool):
            raise ValueError("complete must be a bool")
        if isinstance(self.axes, (str, bytes)):
            raise ValueError("axes must be a sequence of names")
        axes = tuple(_text(axis, "artifact axis") for axis in self.axes)
        if len(axes) != len(set(axes)):
            raise ValueError("artifact axes must be unique")
        object.__setattr__(self, "axes", axes)
        if self.shape is None:
            if axes:
                raise ValueError("axis names require a shape")
        else:
            if isinstance(self.shape, (str, bytes)):
                raise ValueError("shape must be a sequence of dimensions")
            shape = tuple(self.shape)
            if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape):
                raise ValueError("shape dimensions must be non-negative integers")
            if len(shape) != len(axes):
                raise ValueError("shape and axes must have the same number of dimensions")
            object.__setattr__(self, "shape", shape)
        canonical_tree(self)

    def to_dict(self) -> dict[str, Any]:
        return {"logical_path": self.logical_path, "digest": self.digest, "size_bytes": self.size_bytes,
                "schema": self.schema, "shape": list(self.shape) if self.shape is not None else None,
                "axes": list(self.axes), "complete": self.complete}


@dataclass(frozen=True, slots=True)
class ExecutionAttempt:
    """Timing, cache-hit, and attempt identity outside semantic fingerprints."""

    attempt_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    duration_seconds: float | None = None
    cache_hit: bool = False
    cache_source_attempt_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "attempt_id", _text(self.attempt_id, "attempt_id"))
        for name in ("started_at", "completed_at"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None):
                raise ValueError(f"{name} must be a timezone-aware datetime")
        if not isinstance(self.cache_hit, bool):
            raise ValueError("cache_hit must be a bool")
        if self.cache_source_attempt_id is not None:
            object.__setattr__(self, "cache_source_attempt_id",
                               _text(self.cache_source_attempt_id, "cache_source_attempt_id"))
        if self.duration_seconds is not None:
            if isinstance(self.duration_seconds, bool):
                raise ValueError("duration_seconds must be numeric, not bool")
            duration = float(self.duration_seconds)
            if not isfinite(duration) or duration < 0:
                raise ValueError("duration_seconds must be finite and non-negative")
            object.__setattr__(self, "duration_seconds", duration)

    def completed(self, duration_seconds: float) -> "ExecutionAttempt":
        return ExecutionAttempt(attempt_id=self.attempt_id, started_at=self.started_at,
                                completed_at=datetime.now(timezone.utc), duration_seconds=duration_seconds,
                                cache_hit=self.cache_hit,
                                cache_source_attempt_id=self.cache_source_attempt_id)


def semantic_digest(value: Any) -> str:
    """Convenience name for hashing a parsed semantic input value."""
    return canonical_digest(value)
