"""Resolve the active XVA sensitivity market file from the raw entrypoint."""
from pathlib import Path

from ingot.errors import UnsupportedInputError


def resolve_xva_sensitivity_market_file(assembly) -> Path:
    path = assembly.source_files.get("xvaSensitivityMarketConfigFile")
    if path is None or not path.is_file():
        raise UnsupportedInputError("xvaSensitivity market config is unavailable in its input directory")
    return path


__all__ = ["resolve_xva_sensitivity_market_file"]
