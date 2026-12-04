"""Deterministic serialization and streaming content digests for run provenance."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import math
import os
from numbers import Integral, Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from collections.abc import Mapping
from types import MappingProxyType
import stat
from typing import Any


_RESERVED_PREFIX = "$ingot_"


@dataclass(frozen=True, slots=True)
class FrozenCanonicalRecord:
    """Immutable snapshot retaining an original dataclass's canonical type."""

    class_name: str
    values: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class FrozenCanonicalEnum:
    """Immutable snapshot retaining an original enum's canonical type."""

    class_name: str
    value: Any


def validate_logical_path(value: str, field: str = "logical path") -> str:
    """Validate a portable, relative name that can safely appear in a manifest."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a non-empty relative path")
    if "\x00" in value or "\\" in value or value.startswith("~"):
        raise ValueError(f"{field} must use a safe relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{field} must be relative")
    if any(part in {"", ".", ".."} for part in path.parts) or path.as_posix() != value:
        raise ValueError(f"{field} contains an unsafe or non-canonical path component")
    return value


def _json_value(value: Any) -> Any:
    """Convert supported semantic values into an unambiguous JSON tree.

    Mapping keys beginning with ``$ingot_`` are reserved for type markers.
    Callables, filesystem paths, sets, bytes, and non-finite numbers are
    rejected so a digest cannot accidentally depend on runtime state.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        windows_path = PureWindowsPath(value)
        if (value.startswith("/") or windows_path.root or windows_path.drive
                or value.lower().startswith("file://")):
            raise ValueError("absolute filesystem paths cannot be serialized; use a logical name")
        return value
    if isinstance(value, Path):
        raise ValueError("filesystem paths cannot be serialized; use a logical name")
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime values must include a timezone")
        normalized = value.astimezone(timezone.utc).isoformat(timespec="microseconds")
        return {"$ingot_type": "datetime", "value": normalized}
    if isinstance(value, date):
        return {"$ingot_type": "date", "value": value.isoformat()}
    if isinstance(value, FrozenCanonicalEnum):
        return {"$ingot_type": "enum", "class": value.class_name,
                "value": _json_value(value.value)}
    if isinstance(value, Enum):
        return {"$ingot_type": "enum", "class": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": _json_value(value.value)}
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite numbers cannot be serialized")
        return 0.0 if number == 0.0 else number
    if callable(value):
        raise ValueError("callbacks and callable values cannot be serialized")
    if isinstance(value, FrozenCanonicalRecord):
        return {"$ingot_type": "dataclass", "class": value.class_name,
                "fields": {name: _json_value(item) for name, item in value.values.items()}}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "$ingot_type": "dataclass",
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {field.name: _json_value(getattr(value, field.name))
                       for field in fields(value) if not field.name.startswith("_")},
        }
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError("mapping keys must be non-empty strings")
            if key.startswith(_RESERVED_PREFIX):
                raise ValueError(f"mapping key {key!r} uses the reserved {_RESERVED_PREFIX!r} prefix")
            items[key] = _json_value(item)
        return {key: items[key] for key in sorted(items)}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise ValueError(f"unsupported canonical value type: {type(value).__module__}.{type(value).__qualname__}")


def canonical_tree(value: Any) -> Any:
    """Return a JSON-compatible, deterministic representation of ``value``."""
    return _json_value(value)


def canonical_snapshot(value: Any) -> Any:
    """Recursively snapshot supported values into immutable canonical values.

    Dataclasses and enums retain their original type tags without retaining
    mutable instances. Cycles and opaque values are rejected.
    """
    active: set[int] = set()

    def visit(item: Any) -> Any:
        if callable(item):
            raise ValueError("callbacks and callable values cannot be snapshotted")
        if isinstance(item, FrozenCanonicalRecord):
            return FrozenCanonicalRecord(item.class_name,
                                         MappingProxyType({name: visit(field_value)
                                                           for name, field_value in item.values.items()}))
        if isinstance(item, FrozenCanonicalEnum):
            return FrozenCanonicalEnum(item.class_name, visit(item.value))
        if isinstance(item, Enum):
            return FrozenCanonicalEnum(f"{type(item).__module__}.{type(item).__qualname__}", visit(item.value))
        if is_dataclass(item) and not isinstance(item, type):
            marker = id(item)
            if marker in active:
                raise ValueError("cyclic values cannot be snapshotted")
            active.add(marker)
            try:
                declared_fields = fields(item)
                declared_names = {field.name for field in declared_fields}
                try:
                    extra_state = set(vars(item)) - declared_names
                except TypeError:
                    extra_state = set()
                if extra_state:
                    raise ValueError("dataclasses with non-field state cannot be snapshotted")
                all_values = {field.name: visit(getattr(item, field.name)) for field in declared_fields}
                if getattr(type(item), "__dataclass_params__").frozen:
                    try:
                        snapshot = object.__new__(type(item))
                        for name, field_value in all_values.items():
                            object.__setattr__(snapshot, name, field_value)
                        return snapshot
                    except (AttributeError, TypeError):
                        pass
                values = {name: field_value for name, field_value in all_values.items()
                          if not name.startswith("_")}
                return FrozenCanonicalRecord(f"{type(item).__module__}.{type(item).__qualname__}",
                                             MappingProxyType(values))
            finally:
                active.remove(marker)
        if isinstance(item, Mapping):
            marker = id(item)
            if marker in active:
                raise ValueError("cyclic values cannot be snapshotted")
            active.add(marker)
            try:
                result: dict[str, Any] = {}
                for key, field_value in item.items():
                    if not isinstance(key, str) or not key:
                        raise ValueError("mapping keys must be non-empty strings")
                    if key.startswith(_RESERVED_PREFIX):
                        raise ValueError(f"mapping key {key!r} uses the reserved {_RESERVED_PREFIX!r} prefix")
                    result[key] = visit(field_value)
                return MappingProxyType(result)
            finally:
                active.remove(marker)
        if isinstance(item, (tuple, list)):
            marker = id(item)
            if marker in active:
                raise ValueError("cyclic values cannot be snapshotted")
            active.add(marker)
            try:
                return tuple(visit(child) for child in item)
            finally:
                active.remove(marker)
        canonical_tree(item)
        return item

    return visit(value)


def canonical_json(value: Any) -> str:
    """Serialize supported values with sorted keys and stable separators."""
    return json.dumps(canonical_tree(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_digest_tree(tree: Any) -> str:
    """Hash an already-normalized JSON tree, as loaded from a manifest."""
    # json.dumps also rejects accidental NaN and catches non-JSON values here.
    payload = json.dumps(tree, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def canonical_digest(value: Any) -> str:
    """Return the SHA-256 digest of a canonical semantic value."""
    return canonical_digest_tree(canonical_tree(value))


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file in bounded memory, rejecting non-regular and symlink files."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    file_path = Path(path)
    try:
        descriptor = os.open(file_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ValueError(f"content hashes require a readable regular non-symlink file: {exc}") from exc
    digest = sha256()
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("content hashes require a regular non-symlink file")
        while block := stream.read(chunk_size):
            digest.update(block)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("file changed while its content digest was calculated")
    return digest.hexdigest()


def digest_files(files: Mapping[str, str | Path]) -> str:
    """Hash a named file set independent of checkout location or mapping order."""
    if not isinstance(files, Mapping) or not files:
        raise ValueError("files must be a non-empty mapping of logical names to paths")
    prepared: list[tuple[str, Path]] = []
    for name, path in files.items():
        logical_name = validate_logical_path(name, "source logical name")
        prepared.append((logical_name, Path(path)))
    if len({name for name, _ in prepared}) != len(prepared):
        raise ValueError("source logical names must be unique")
    digest = sha256(b"ingot-source-set-v1\0")
    for logical_name, path in sorted(prepared):
        encoded_name = logical_name.encode("utf-8")
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except OSError as exc:
            raise ValueError(f"source {logical_name!r} cannot be opened safely: {exc}") from exc
        stream = os.fdopen(descriptor, "rb")
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            stream.close()
            raise ValueError(f"source {logical_name!r} must be a regular non-symlink file")
        size = info.st_size
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(size.to_bytes(8, "big"))
        copied = 0
        with stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                copied += len(block)
            final_info = os.fstat(stream.fileno())
        if copied != size or (info.st_mtime_ns, info.st_ino) != (final_info.st_mtime_ns, final_info.st_ino):
            raise ValueError(f"source {logical_name!r} changed while it was being hashed")
    return digest.hexdigest()
