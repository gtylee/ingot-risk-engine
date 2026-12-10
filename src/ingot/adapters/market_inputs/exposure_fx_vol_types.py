"""Shared source identity types for ATM and BFRR FX volatility adapters."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ExposureFxVolSourceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ExposureFxVolSources:
    ore: Path
    curveconfig: Path
    todaysmarket: Path
    market: Path


__all__ = ["ExposureFxVolSourceError", "ExposureFxVolSources"]
