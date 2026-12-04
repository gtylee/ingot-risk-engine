"""Deterministic serialization and streaming content digests for run provenance."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import math
import os
from numbers import Integral, Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from collections.abc import Mapping
import stat
from typing import Any


_RESERVED_PREFIX = "$ingot_"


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
