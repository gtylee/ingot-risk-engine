"""Staged, local, atomic publication of content-verified run artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Sequence
from typing import Any

from ingot.provenance.manifest import RunManifest, verify_published_run
from ingot.provenance.types import (ArtifactRecord, ExecutionAttempt, ImplementationIdentity,
                                    RunSpecification, _digest)
from ingot.scenario_identity import ScenarioIdentity
from ingot.provenance.canonical import validate_logical_path


_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


@dataclass(frozen=True, slots=True)
class ArtifactSource:
    """Local source file and declared output contract for a run artifact."""

    logical_path: str
    source_path: str | Path
    schema: str
    shape: tuple[int, ...] | None = None
    axes: tuple[str, ...] = ()
    complete: bool = True
    expected_digest: str | None = None

    def __post_init__(self) -> None:
        logical_path = validate_logical_path(self.logical_path, "artifact logical_path")
        if logical_path == "manifest.json":
            raise ValueError("manifest.json is reserved for the run manifest")
        object.__setattr__(self, "logical_path", logical_path)
        object.__setattr__(self, "source_path", Path(self.source_path))
        if not isinstance(self.schema, str) or not self.schema.strip():
            raise ValueError("artifact schema must be non-empty")
        object.__setattr__(self, "schema", self.schema.strip())
        if not isinstance(self.complete, bool):
            raise ValueError("complete must be a bool")
        if self.expected_digest is not None:
            object.__setattr__(self, "expected_digest", _digest(self.expected_digest, "expected_digest"))
        if isinstance(self.axes, (str, bytes)):
            raise ValueError("axes must be a sequence of names")
        axes = tuple(self.axes)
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
        if any(not isinstance(axis, str) or not axis.strip() for axis in axes) or len(set(axes)) != len(axes):
            raise ValueError("artifact axes must be unique non-empty names")
        object.__setattr__(self, "axes", axes)


def _copy_artifact(stage: Path, source: ArtifactSource) -> ArtifactRecord:
    src = Path(source.source_path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(src, flags)
    except OSError as exc:
        raise ValueError(f"cannot open artifact source {src.name!r}: {exc}") from exc
    with os.fdopen(descriptor, "rb") as source_stream:
        source_stat = os.fstat(source_stream.fileno())
        if not stat.S_ISREG(source_stat.st_mode):
            raise ValueError("artifact sources must be regular files")
        destination = stage.joinpath(*source.logical_path.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        size = 0
        try:
            with destination.open("xb") as target_stream:
                while block := source_stream.read(1024 * 1024):
                    target_stream.write(block)
                    digest.update(block)
                    size += len(block)
                target_stream.flush()
                os.fsync(target_stream.fileno())
        except OSError as exc:
            raise ValueError(f"cannot stage artifact {source.logical_path!r}: {exc}") from exc
        source_after = os.fstat(source_stream.fileno())
    actual_digest = digest.hexdigest()
    if source.expected_digest is not None and actual_digest != source.expected_digest:
        raise ValueError(f"artifact {source.logical_path!r} changed from its expected digest")
    if (size != source_stat.st_size
            or (source_stat.st_mtime_ns, source_stat.st_ino) != (source_after.st_mtime_ns, source_after.st_ino)):
        raise ValueError(f"artifact {source.logical_path!r} changed while it was copied")
    return ArtifactRecord(source.logical_path, actual_digest, size, source.schema,
                          source.shape, source.axes, source.complete)


def _reserve(lock_path: Path):
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError("another publication is using this run name") from exc
    return os.fdopen(descriptor, "wb")


def _sync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_run(output_root: str | Path, run_name: str,
                specification: RunSpecification, implementation: ImplementationIdentity,
                artifacts: Sequence[ArtifactSource], *,
                scenario_identity: ScenarioIdentity | None = None,
                graph_records=(), numeric_settings: dict[str, Any] | None = None,
                execution_attempt: ExecutionAttempt | None = None) -> Path:
    """Stage, verify, and atomically publish one new local run directory.

    Existing run names are never overwritten. The final manifest is written
    after all artifact bytes are staged and checked, and the complete staging
    directory becomes visible with one same-filesystem rename.
    """
    if not isinstance(run_name, str) or not _RUN_NAME.fullmatch(run_name) or run_name in {".", ".."}:
        raise ValueError("run_name must be a single safe path component")
    if not isinstance(specification, RunSpecification):
        raise ValueError("specification must be a RunSpecification")
    if not isinstance(implementation, ImplementationIdentity):
        raise ValueError("implementation must be an ImplementationIdentity")
    sources = tuple(artifacts)
    if not sources or any(not isinstance(source, ArtifactSource) for source in sources):
        raise ValueError("artifacts must contain at least one ArtifactSource")
    if len({source.logical_path for source in sources}) != len(sources):
        raise ValueError("artifact logical paths must be unique")
    if any(not source.complete for source in sources):
        raise ValueError("incomplete artifacts cannot be published as a successful run")
    if scenario_identity is not None and not isinstance(scenario_identity, ScenarioIdentity):
        raise ValueError("scenario_identity must be a ScenarioIdentity or None")

    root = Path(output_root)
    if root.is_symlink():
        raise ValueError("output_root cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError("output_root must be a directory")
    root = root.resolve(strict=True)
    destination = root / run_name
    lock_path = root / f".{run_name}.publish.lock"
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"run destination already exists: {run_name}")

    started = time.monotonic()
    attempt = execution_attempt or ExecutionAttempt()
    stage: Path | None = None
    published = False
    lock_stream = _reserve(lock_path)
    try:
        if destination.is_symlink() or destination.exists():
            raise FileExistsError(f"run destination already exists: {run_name}")
        stage = Path(tempfile.mkdtemp(prefix=f".{run_name}.stage-", dir=root))
        records = tuple(sorted((_copy_artifact(stage, source) for source in sources),
                               key=lambda record: record.logical_path))
        if any(not record.complete for record in records):
            raise ValueError("incomplete artifacts cannot be published as a successful run")
        manifest = RunManifest.for_run(specification, implementation, scenario_identity,
                                       tuple(graph_records), {} if numeric_settings is None else numeric_settings, records,
                                       execution_attempt=attempt.completed(time.monotonic() - started))
        manifest_path = stage / "manifest.json"
        with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(manifest.to_json())
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        verify_published_run(stage)
        _sync_directory(root)
        if destination.is_symlink() or destination.exists():
            raise FileExistsError(f"run destination already exists: {run_name}")
        os.rename(stage, destination)
        published = True
        stage = None
        return destination
    finally:
        try:
            lock_stream.close()
        except OSError:
            pass
        try:
            lock_path.unlink()
        except OSError:
            # A stale lock is harmless after publication and must not turn a
            # completed atomic rename into a reported failed run.
            pass
        if not published and stage is not None:
            try:
                (stage / "manifest.json").unlink()
            except OSError:
                pass
            shutil.rmtree(stage, ignore_errors=True)
