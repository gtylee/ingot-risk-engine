"""Bind raw input files to their resolved path, bytes, and content digest."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True, slots=True)
class BoundSourceFile:
    """One regular source file as read, with provenance for those exact bytes."""

    path: Path
    contents: bytes
    sha256: str

    def __post_init__(self) -> None:
        if (not isinstance(self.path, Path) or not self.path.is_absolute()
                or not isinstance(self.contents, bytes)
                or self.sha256 != sha256(self.contents).hexdigest()):
            raise ValueError("BoundSourceFile path, bytes, and digest are inconsistent")


def bind_source_file(path: Path, label: str) -> BoundSourceFile:
    """Resolve and read a regular non-symlink file once, retaining its digest."""
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{label} must be a regular raw file")
    try:
        resolved = candidate.resolve(strict=True)
        contents = resolved.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc
    return BoundSourceFile(resolved, contents, sha256(contents).hexdigest())
