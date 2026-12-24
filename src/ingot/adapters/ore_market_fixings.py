"""Read source-bound, loader-eligible ORE fixing observations."""
from __future__ import annotations

from pathlib import Path

from ingot.domain import FixingSelection, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_fixing_selection import select_fixing_source


def read_selected_fixings(request: RunRequest) -> FixingSelection:
    """Return one immutable fixing selection bound to the request source bytes."""
    selection = getattr(request, "fixing_selection", None)
    context = getattr(request, "context", None)
    asof = getattr(context, "asof", None)
    imply_today = getattr(request, "imply_todays_fixings", None)
    cutoff = getattr(request, "fixing_cutoff", None)
    path = getattr(request, "fixing_data_file", None)
    if selection is not None:
        if (selection.asof != asof or selection.imply_todays_fixings != imply_today
                or selection.cutoff != cutoff
                or selection.source_path != (None if path is None else Path(path).resolve())
                or (getattr(request, "fixing_data_sources", None) is not None and
                    (selection.source_paths != request.fixing_data_sources.paths
                     or selection.source_hashes != request.fixing_data_sources.sha256))):
            raise UnsupportedInputError("bound fixing selection differs from request settings")
        if not selection.source_is_unchanged():
            raise UnsupportedInputError("fixing source changed after request binding")
        return selection
    if path is not None:
        path = Path(path)
        if path.is_symlink():
            raise UnsupportedInputError("fixing input must be a regular raw file")
        if not path.exists():
            raise UnsupportedInputError(f"configured fixing input does not exist: {path}")
        if not path.is_file():
            raise UnsupportedInputError("fixing input must be a regular raw file")
    if asof is not None and type(imply_today) is not bool:
        raise UnsupportedInputError("dated fixing selection requires a boolean imply-today policy")
    return select_fixing_source(
        path, asof=asof, imply_today=imply_today, cutoff=cutoff)


__all__ = ["FixingSelection", "read_selected_fixings"]
