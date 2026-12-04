"""Semantic run manifests and integrity verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import stat
from collections.abc import Mapping
from typing import Any

from ingot.provenance.canonical import canonical_digest, canonical_digest_tree, canonical_tree, sha256_file, validate_logical_path
from ingot.provenance.types import ArtifactRecord, ExecutionAttempt, ImplementationIdentity, RunSpecification, _digest, _freeze_mapping
from ingot.scenario_identity import ScenarioIdentity


_FORMAT = "ingot-run-manifest/v2"
_SEMANTIC_FIELDS = ("specification_digest", "specification", "implementation", "scenario_identity",
                    "graph_records", "numeric_settings", "artifacts")


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Semantic provenance and one separate execution-attempt record."""

    specification_digest: str
    canonical_specification: str
    implementation: ImplementationIdentity
    scenario_identity: ScenarioIdentity | None
    graph_records: tuple[Mapping[str, Any], ...]
    numeric_settings: Mapping[str, Any]
    artifacts: tuple[ArtifactRecord, ...]
    status: str = "success"
    execution_attempt: ExecutionAttempt = field(default_factory=ExecutionAttempt)

    def __post_init__(self) -> None:
        object.__setattr__(self, "specification_digest", _digest(self.specification_digest, "specification_digest"))
        if not isinstance(self.canonical_specification, str):
            raise ValueError("canonical_specification must be canonical JSON text")
        try:
            specification_tree = json.loads(self.canonical_specification)
            normalized_specification = json.dumps(specification_tree, ensure_ascii=False, sort_keys=True,
                                                 separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"canonical_specification is invalid JSON: {exc}") from exc
        if normalized_specification != self.canonical_specification:
            raise ValueError("canonical_specification must use canonical JSON encoding")
        if canonical_digest_tree(specification_tree) != self.specification_digest:
            raise ValueError("canonical specification does not match specification_digest")
        if not isinstance(self.implementation, ImplementationIdentity):
            raise ValueError("implementation must be an ImplementationIdentity")
        if self.scenario_identity is not None and not isinstance(self.scenario_identity, ScenarioIdentity):
            raise ValueError("scenario_identity must be a ScenarioIdentity or None")
        rows = tuple(_freeze_mapping(row, "graph record") for row in self.graph_records)
        object.__setattr__(self, "graph_records", rows)
        settings = _freeze_mapping(self.numeric_settings, "numeric_settings")
        object.__setattr__(self, "numeric_settings", settings)
        records = tuple(self.artifacts)
        if any(not isinstance(record, ArtifactRecord) for record in records):
            raise ValueError("artifacts must contain ArtifactRecord values")
        paths = [record.logical_path for record in records]
        if len(paths) != len(set(paths)):
            raise ValueError("artifact logical paths must be unique")
        records = tuple(sorted(records, key=lambda record: record.logical_path))
        object.__setattr__(self, "artifacts", records)
        if self.status not in {"success", "failed", "incomplete"}:
            raise ValueError("status must be success, failed, or incomplete")
        if self.status == "success" and (not records or any(not record.complete for record in records)):
            raise ValueError("a successful run requires at least one complete artifact")
        if not isinstance(self.execution_attempt, ExecutionAttempt):
            raise ValueError("execution_attempt must be an ExecutionAttempt")
        canonical_tree(self)

    @classmethod
    def for_run(cls, specification: RunSpecification, implementation: ImplementationIdentity,
                scenario_identity: ScenarioIdentity | None, graph_records, numeric_settings,
                artifacts, *, status: str = "success",
                execution_attempt: ExecutionAttempt | None = None) -> "RunManifest":
        if not isinstance(specification, RunSpecification):
            raise ValueError("specification must be a RunSpecification")
        return cls(specification.digest, specification.canonical_specification, implementation,
                   scenario_identity, tuple(graph_records),
                   numeric_settings, tuple(artifacts), status,
                   execution_attempt or ExecutionAttempt())

    def semantic_payload(self) -> dict[str, Any]:
        """Fields that define the run, excluding status and attempt metadata."""
        return {
            "specification_digest": self.specification_digest,
            "specification": json.loads(self.canonical_specification),
            "implementation": canonical_tree(self.implementation),
            "scenario_identity": canonical_tree(self.scenario_identity),
            "graph_records": canonical_tree(self.graph_records),
            "numeric_settings": canonical_tree(self.numeric_settings),
            "artifacts": [record.to_dict() for record in self.artifacts],
        }

    @property
    def semantic_fingerprint(self) -> str:
        return canonical_digest_tree(self.semantic_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _FORMAT,
            "status": self.status,
            **self.semantic_payload(),
            "semantic_fingerprint": self.semantic_fingerprint,
            "execution_attempt": canonical_tree(self.execution_attempt),
            "attempt_digest": canonical_digest(self.execution_attempt),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=2, allow_nan=False) + "\n"


def _manifest_semantic_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    if any(field not in value for field in _SEMANTIC_FIELDS):
        raise ValueError("manifest is missing required semantic fields")
    return {field: value[field] for field in _SEMANTIC_FIELDS}


def _artifact_records(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("manifest must list at least one artifact")
    records: list[dict[str, Any]] = []
    paths: set[str] = set()
    required = {"logical_path", "digest", "size_bytes", "schema", "shape", "axes", "complete"}
    for item in value:
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError("manifest contains an incomplete artifact record")
        logical_path = validate_logical_path(item["logical_path"], "artifact logical_path")
        if logical_path == "manifest.json" or logical_path in paths:
            raise ValueError("manifest has a reserved or duplicate artifact path")
        paths.add(logical_path)
        _digest(item["digest"], "artifact digest")
        if isinstance(item["size_bytes"], bool) or not isinstance(item["size_bytes"], int) or item["size_bytes"] < 0:
            raise ValueError("artifact size_bytes must be a non-negative integer")
        if not isinstance(item["schema"], str) or not item["schema"].strip():
            raise ValueError("artifact schema must be non-empty")
        if item["complete"] is not True:
            raise ValueError(f"artifact {logical_path!r} is marked incomplete")
        axes = item["axes"]
        shape = item["shape"]
        if not isinstance(axes, list) or any(not isinstance(axis, str) or not axis for axis in axes):
            raise ValueError("artifact axes must be a list of names")
        if len(axes) != len(set(axes)):
            raise ValueError("artifact axes must be unique")
        if shape is None:
            if axes:
                raise ValueError("artifact axis names require a shape")
        elif (not isinstance(shape, list) or len(shape) != len(axes)
              or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)):
            raise ValueError("artifact shape must match its axes")
        records.append(item)
    return tuple(records)


def verify_published_run(run_directory: str | Path) -> str:
    """Verify a published run and return its semantic fingerprint.

    The check rejects failed/incomplete manifests, changed or missing files,
    symlinks, path traversal, and unexpected files in the run directory.
    """
    run_dir = Path(run_directory)
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError("published run must be a real directory")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("published run has no regular manifest.json")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read run manifest: {exc}") from exc
    if not isinstance(value, dict) or value.get("format") != _FORMAT:
        raise ValueError("unsupported run manifest format")
    if value.get("status") != "success":
        raise ValueError("published run manifest does not report success")
    attempt = value.get("execution_attempt")
    if not isinstance(attempt, dict) or not isinstance(value.get("attempt_digest"), str):
        raise ValueError("manifest is missing its execution attempt record")
    if canonical_digest_tree(attempt) != value["attempt_digest"]:
        raise ValueError("run manifest execution attempt digest does not match its contents")
    payload = _manifest_semantic_payload(value)
    # The payload is already normalized JSON from the manifest writer.
    try:
        fingerprint = canonical_digest_tree(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"manifest semantic payload is invalid: {exc}") from exc
    if value.get("semantic_fingerprint") != fingerprint:
        raise ValueError("run manifest semantic fingerprint does not match its contents")
    _digest(payload["specification_digest"], "specification_digest")
    if canonical_digest_tree(payload["specification"]) != payload["specification_digest"]:
        raise ValueError("canonical specification does not match specification_digest")
    records = _artifact_records(payload["artifacts"])
    expected_files = {"manifest.json"}
    expected_directories: set[str] = set()
    for record in records:
        logical_path = record["logical_path"]
        expected_files.add(logical_path)
        parts = logical_path.split("/")
        expected_directories.update("/".join(parts[:index]) for index in range(1, len(parts)))
        target = run_dir.joinpath(*parts)
        cursor = run_dir
        for part in parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink() or not cursor.is_dir():
                raise ValueError(f"artifact parent for {logical_path!r} is unsafe or missing")
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"artifact {logical_path!r} is missing or not a regular file")
        info = target.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"artifact {logical_path!r} is not a regular file")
        if info.st_size != record["size_bytes"] or sha256_file(target) != record["digest"]:
            raise ValueError(f"artifact {logical_path!r} failed its digest or size check")

    found_files: set[str] = set()
    found_directories: set[str] = set()
    for current, directories, files in os.walk(run_dir, followlinks=False):
        current_path = Path(current)
        for name in directories:
            directory = current_path / name
            relative = directory.relative_to(run_dir).as_posix()
            if directory.is_symlink():
                raise ValueError(f"unexpected symlink in published run: {relative}")
            found_directories.add(relative)
        for name in files:
            file_path = current_path / name
            relative = file_path.relative_to(run_dir).as_posix()
            if file_path.is_symlink():
                raise ValueError(f"unexpected symlink in published run: {relative}")
            found_files.add(relative)
    if found_files != expected_files or found_directories != expected_directories:
        raise ValueError("published run contains missing or unexpected files/directories")
    return fingerprint
