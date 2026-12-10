"""Immutable ORE market-role views for scenario path generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping

from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid


@dataclass(frozen=True, slots=True)
class OreExposureScenarioMarket:
    """Prebuilt objects indexed by full ORE references and market role.

    Simulation discounts and calibration discounts are separate namespaces:
    the same raw reference can resolve to different curves in each role.
    """

    asof: date
    discount_curves: Mapping[str, object]
    forward_curves: Mapping[str, object]
    fx_spots: Mapping[str, float]
    role_configurations: Mapping[str, str]
    object_provenance: Mapping[str, str]
    source_sha256: Mapping[str, str]
    scenario_curve_grid: ScenarioCurveGrid | None = None
    calibration_discount_curves: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        for name in ("discount_curves", "forward_curves", "fx_spots",
                     "role_configurations", "object_provenance", "source_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "calibration_discount_curves",
                           MappingProxyType(dict(self.calibration_discount_curves or {})))
        if (any(not isinstance(key, str) or not key for key in self.object_provenance)
                or any(not isinstance(value, str) or not value for value in self.object_provenance.values())
                or not self.source_sha256
                or any(not key for key in self.source_sha256)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for value in self.source_sha256.values())):
            raise ValueError("scenario market requires object provenance and source SHA-256 identities")
        if (self.scenario_curve_grid is not None
                and self.source_sha256.get("simulationFile")
                != self.scenario_curve_grid.source_sha256):
            raise ValueError("scenario curve grid differs from the selected simulation source")
