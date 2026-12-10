"""Resolve the active XVA sensitivity market file from the raw entrypoint."""
from pathlib import Path

from ingot.errors import UnsupportedInputError


def resolve_xva_sensitivity_market_file(assembly) -> Path:
    request = assembly.report_request.active_by_name.get("xvaSensitivity")
    name = request.parameter("marketConfigFile") if request is not None else ""
    relative = Path(name)
    root = assembly.entrypoint.parent.resolve()
    if not name or relative.is_absolute() or ".." in relative.parts:
        raise UnsupportedInputError("xvaSensitivity market config must be a local input file")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise UnsupportedInputError("xvaSensitivity market config is unavailable in its input directory")
    return path


__all__ = ["resolve_xva_sensitivity_market_file"]
