"""Resolved reserved destinations for narrow CLI report routes."""
from __future__ import annotations

from pathlib import Path


def zero_to_par_reserved_targets(dispatch, output_dir: Path) -> tuple[Path, ...]:
    """Resolve source-declared deferred native paths for zero-to-par only."""
    if (dispatch.capability != "original_cli_reports"
            or dispatch.prepared_result is None
            or dispatch.prepared_result.capability != "zero_to_par_shift"):
        return ()
    names = tuple(
        name
        for artifact in dispatch.prepared_result.artifacts
        if artifact.get("status") == "DEFERRED"
        for name in artifact.get("unavailable_native_outputs", ())
    )
    if any(not isinstance(name, str) or not name or name in {".", ".."}
           or any(char in name for char in ("/", "\\", "\0"))
           or Path(name).name != name or Path(name).is_absolute() for name in names):
        raise ValueError("deferred zero-to-par destination must be a plain filename")
    targets = tuple((output_dir / name).resolve() for name in names)
    if any(not target.is_relative_to(output_dir) for target in targets):
        raise ValueError("deferred zero-to-par destination escapes outputPath")
    return targets


__all__ = ["zero_to_par_reserved_targets"]
