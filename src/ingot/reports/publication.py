"""Commit flat report generations, retaining files not owned by a prior run.

ORE consumers require ordinary filenames in a shared output directory, so
replacing the entire directory is not appropriate. Stage every report and the
new receipt first, move the prior receipt out of view, then publish the new
receipt last. Roll back all moves on a recoverable publication failure.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from ingot.reports.chunks import ReportChunks, ReportContent, _IndependentAggregation
from ingot.reports.formatting import block_writer, formatting_job


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _bytes(value: str | bytes) -> bytes:
    if isinstance(value, bytes):
        return value
    if not isinstance(value, str):
        raise ValueError("report content must be text or bytes")
    return value.encode("utf-8")


def report_filename(name: str) -> bool:
    """Only plain filenames, never relative paths or directory names."""
    return (isinstance(name, str) and bool(name) and name not in {".", ".."}
            and not any(char in name for char in ("/", "\\", "\0"))
            and Path(name).name == name and not Path(name).is_absolute())


def _validate_names(names, *, manifest_name: str) -> None:
    names = tuple(names)
    if (not report_filename(manifest_name)
            or any(not report_filename(name) or name.casefold() == manifest_name.casefold()
                   for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("report generation contains unsafe or colliding filenames")


def _identity(receipt: Mapping[str, object]) -> str:
    data = {key: value for key, value in receipt.items() if key != "generation_id"}
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def render_generation_receipt(reports: Mapping[str, str | bytes], *,
                              manifest_name: str, schema: str,
                              metadata: Mapping[str, object],
                              retained_unowned: tuple[str, ...] = ()) -> str:
    """List and hash exactly the current generation's owned reports."""
    return _render_receipt(
        {name: sha256(_bytes(content)).hexdigest() for name, content in reports.items()},
        manifest_name=manifest_name, schema=schema, metadata=metadata,
        retained_unowned=retained_unowned)


def _render_receipt(hashes: Mapping[str, str], *, manifest_name: str, schema: str,
                    metadata: Mapping[str, object], retained_unowned: tuple[str, ...]) -> str:
    _validate_names(hashes, manifest_name=manifest_name)
    receipt = dict(metadata)
    if type(receipt.get("complete")) is not bool or not isinstance(schema, str) or not schema:
        raise ValueError("generation receipt needs an explicit schema and completeness")
    reserved = {"schema", "generation_id", "computed_report_files", "report_sha256",
                "retained_unowned_report_files"}
    if reserved.intersection(receipt):
        raise ValueError("generation metadata collides with its ownership receipt")
    receipt.update(schema=schema, computed_report_files=tuple(hashes),
                   report_sha256=dict(hashes),
                   retained_unowned_report_files=retained_unowned)
    receipt["generation_id"] = _identity(receipt)
    return json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"


def read_generation_receipt(output_dir: Path, manifest_name: str, schema: str,
                            legacy_schema: str | None = None) -> dict | None:
    """Return the validated current generation, or None without hash ownership."""
    target = output_dir / manifest_name
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"report destination must be a regular file: {target}")
    if not target.exists():
        return None
    try:
        descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("previous report generation receipt is not a regular file")
            receipt = json.load(stream)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("cannot read the previous report generation receipt") from exc
    if not isinstance(receipt, dict):
        raise ValueError("invalid previous report generation receipt")
    names = receipt.get("computed_report_files")
    if not isinstance(names, list):
        raise ValueError("previous report generation has no report filename list")
    _validate_names(names, manifest_name=manifest_name)
    if legacy_schema is not None and receipt.get("schema") == legacy_schema:
        # Legacy receipts contain no hashes, so they do not prove ownership
        # of the bytes currently at their declared paths. Leave them alone.
        return None
    hashes = receipt.get("report_sha256")
    if (receipt.get("schema") != schema or type(receipt.get("complete")) is not bool
            or not isinstance(hashes, dict) or set(names) != set(hashes)
            or any(not isinstance(value, str) or not _DIGEST.fullmatch(value)
                   for value in hashes.values())
            or receipt.get("generation_id") != _identity(receipt)):
        raise ValueError("invalid previous report generation ownership receipt")
    return receipt


def _read_previous(output_dir: Path, manifest_name: str, schema: str,
                   legacy_schema: str | None) -> dict[str, str]:
    receipt = read_generation_receipt(output_dir, manifest_name, schema, legacy_schema)
    return {} if receipt is None else dict(receipt["report_sha256"])


def _file_digest(path: Path) -> str | None:
    """Hash regular bytes only, without following a symlink or an unstable file."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return None
            digest = sha256()
            while block := stream.read(1024 * 1024):
                digest.update(block)
            after = os.fstat(stream.fileno())
        current = path.lstat()
    except OSError:
        return None
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
    if identity(before) != identity(after) or identity(before) != identity(current):
        return None
    return digest.hexdigest()


def _regular_destination(target: Path) -> None:
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"report destination must be a regular file: {target}")


def _stage_reports(new, reports):
    # Keep Python and small requests serial. Resolve the writer exactly once
    # on the owning thread, before copying the job context to the worker.
    job = next((name for name, stream in reports.items()
                if isinstance(stream, _IndependentAggregation)), None)
    if job is None or block_writer() is None:
        return {name: _stage_file(new / name, content) for name, content in reports.items()}

    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    # Independent files only. The executor joins before any commit or cleanup.
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(copy_context().run, _stage_file, new / job, reports[job])
        hashes = {name: _stage_file(new / name, content)
                  for name, content in reports.items() if name != job}
        hashes[job] = future.result()
    return {name: hashes[name] for name in reports}


def _stage_file(path: Path, content: ReportContent) -> str:
    """Write and hash in one pass, never materializing a streamed report."""
    digest = sha256()
    chunks = content.iter_bytes() if isinstance(content, ReportChunks) else (_bytes(content),)
    with path.open("xb") as stream:
        for block in chunks:
            if stream.write(block) != len(block):
                raise OSError("short write while staging report")
            digest.update(block)
        stream.flush()
        os.fsync(stream.fileno())
    return digest.hexdigest()


class _ReportRollbackError(RuntimeError):
    """Publication failed and the staged backups require manual recovery."""


def _replace_report_files(
    backups: Iterable[tuple[Path, Path]],
    replacements: Iterable[tuple[Path, Path]],
    *,
    recovery_location: Path | str,
    check_backup: Callable[[Path, Path], None] | None = None,
) -> None:
    """Move originals aside, publish staged files, and undo moves on failure."""
    moved = []
    published = []
    try:
        for target, backup in backups:
            if target.exists() or target.is_symlink():
                os.replace(target, backup)
                moved.append((target, backup))
                if check_backup is not None:
                    check_backup(target, backup)
        for staged, target in replacements:
            os.replace(staged, target)
            published.append(target)
    except BaseException:
        try:
            for target in reversed(published):
                target.unlink(missing_ok=True)
            for target, backup in reversed(moved):
                os.replace(backup, target)
        except BaseException as rollback_error:
            raise _ReportRollbackError(
                f"report publication and rollback failed; recover the previous generation from {recovery_location}"
            ) from rollback_error
        raise


def publish_report_files(reports: Mapping[Path, str]) -> None:
    """Publish explicit CSV paths with rollback and no ownership receipt.

    Each file replacement is atomic. Readers can observe intermediate
    filenames during publication, so callers must serialize access if they
    need a consistent view of the full set.
    """
    stages = []
    backups = []
    replacements = []
    preserve_for_recovery = False
    try:
        for target, content in reports.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not target.is_file() and not target.is_symlink():
                raise IsADirectoryError(f"report destination must be a file: {target}")
            stage = Path(tempfile.mkdtemp(prefix=".ingot-csv-", dir=target.parent))
            stages.append(stage)
            staged = stage / "new"
            descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            backup_dir = stage / "previous"
            backup_dir.mkdir()
            backups.append((target, backup_dir / target.name))
            replacements.append((staged, target))
        _replace_report_files(
            backups, replacements, recovery_location=", ".join(map(str, stages)))
    except _ReportRollbackError:
        preserve_for_recovery = True
        raise
    finally:
        if not preserve_for_recovery:
            for stage in stages:
                shutil.rmtree(stage, ignore_errors=True)


def publish_report_generation(reports: Mapping[str, ReportContent], output_dir: Path, *,
                              manifest_name: str, schema: str,
                              metadata: Mapping[str, object],
                              legacy_schema: str | None = None,
                              protected_input_names: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Publish current receipt last; retire only prior, digest-verified outputs.

    Explicit current report destinations may replace regular files, as in
    ordinary ORE output publication. Obsolete paths must be proven owned by
    the preceding receipt and still match its recorded digest before removal.
    Modified, missing, unowned or protected inputs are never retired.

    An exclusive transaction reservation prevents cooperating publishers from
    interleaving. A crash may leave a reservation and staging directory for
    recovery, but no complete receipt is exposed for a mixed generation.
    """
    reports = dict(reports)
    _validate_names(reports, manifest_name=manifest_name)
    _validate_names(protected_input_names, manifest_name=manifest_name)
    protected = {name.casefold() for name in protected_input_names}
    owned = {name.casefold() for name in (*reports, f".{manifest_name}.publish.lock")}
    if protected & owned:
        raise ValueError("report generation cannot publish over a protected input")
    # Snapshot ownership metadata before invoking any report factories.
    metadata = json.loads(json.dumps(dict(metadata), allow_nan=False))
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / f".{manifest_name}.publish.lock"
    if any(name.casefold() == lock.name.casefold() for name in reports):
        raise ValueError("report destination collides with publication reservation")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("another report generation owns this output reservation") from exc
    lock_stat = os.fstat(descriptor)
    os.close(descriptor)
    stage: Path | None = None
    preserve_for_recovery = False
    committed = False
    try:
        previous = _read_previous(output_dir, manifest_name, schema, legacy_schema)
        targets = tuple((*reports, manifest_name))
        existing_names = {path.name for path in output_dir.iterdir()}
        # Some output directories are case-insensitive; preserve the old
        # directory-entry spelling when backing up a renamed report.
        existing_targets = {}
        for name in targets:
            target = output_dir / name
            _regular_destination(target)
            if target.exists() and name not in existing_names:
                aliases = [entry for entry in existing_names if entry.casefold() == name.casefold()
                           and target.samefile(output_dir / entry)]
                if len(aliases) != 1:
                    raise ValueError(f"ambiguous existing report destination: {name}")
                existing_targets[name] = aliases[0]
            else:
                existing_targets[name] = name

        obsolete, retained = [], []
        for name, digest in previous.items():
            if name in reports:
                continue
            if name.casefold() == lock.name.casefold():
                raise ValueError("previous receipt names the publication reservation")
            target = output_dir / name
            if not target.exists() and not target.is_symlink():
                continue
            # A differently cased name may refer to the same directory entry.
            if name in existing_targets.values():
                continue
            if name.casefold() in protected:
                retained.append(name)
                continue
            if _file_digest(target) == digest:
                obsolete.append(name)
            else:
                retained.append(name)

        stage = Path(tempfile.mkdtemp(prefix=".ingot-report-generation-", dir=output_dir))
        new = stage / "new"
        backup = stage / "backup"
        new.mkdir()
        backup.mkdir()
        with formatting_job():
            staged_hashes = _stage_reports(new, reports)
        # Recheck retirement ownership immediately before committing. The
        # reservation excludes other publishers; external edits are retained.
        verified = []
        for name in obsolete:
            if _file_digest(output_dir / name) == previous[name]:
                verified.append(name)
            else:
                retained.append(name)
        receipt = _render_receipt(
            staged_hashes, manifest_name=manifest_name, schema=schema, metadata=metadata,
            retained_unowned=tuple(sorted(set(retained))))
        _stage_file(new / manifest_name, receipt)

        # Move the old receipt first and publish the new one last. Reverse
        # rollback order restores the old receipt only after its reports.
        backup_names = (*[existing_targets[name] for name in (manifest_name, *reports)],
                        *verified)

        def backup_paths():
            for name in backup_names:
                target = output_dir / name
                _regular_destination(target)
                yield target, backup / name

        def check_backup(target, saved):
            name = target.name
            if name in verified and _file_digest(saved) != previous[name]:
                raise ValueError(f"obsolete report changed during publication: {name}")

        try:
            _replace_report_files(
                backup_paths(), ((new / name, output_dir / name) for name in targets),
                recovery_location=stage, check_backup=check_backup)
            committed = True
        except _ReportRollbackError:
            preserve_for_recovery = True
            raise
        return targets
    finally:
        if not preserve_for_recovery:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            try:
                current_lock = lock.lstat()
                if (current_lock.st_dev, current_lock.st_ino) == (lock_stat.st_dev, lock_stat.st_ino):
                    lock.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                # A committed receipt is authoritative even if cleanup of the
                # reservation fails. Leave the lock for explicit recovery.
                if not committed:
                    raise
