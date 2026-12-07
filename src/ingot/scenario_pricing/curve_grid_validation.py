"""Validation for typed ScenarioSimMarket conditional curve views."""
from __future__ import annotations

from typing import Mapping

from ingot.curve_views import curve_fingerprint
from ingot.simulation.paths import ScenarioPaths


def validate_conditional_curve_views(
    paths: ScenarioPaths,
    discount_bindings: Mapping[str, object],
    projection_bindings: Mapping[str, object],
    conditional_discounts: Mapping[str, object],
    conditional_projections: Mapping[str, object],
    grid_sha256: str,
) -> None:
    """Keep sampled views bound to the selected process curves and grid."""
    if (set(conditional_discounts) - set(discount_bindings)
            or set(conditional_projections) - set(projection_bindings)
            or bool(conditional_discounts or conditional_projections) != bool(grid_sha256)):
        raise ValueError("conditional scenario curves require their source grid identity")
    for index, curve in conditional_projections.items():
        binding = projection_bindings[index]
        source_fingerprint = getattr(curve, "source_curve_fingerprint", None)
        grid_fingerprint = getattr(curve, "scenario_curve_grid_sha256", None)
        fingerprint = curve_fingerprint(curve, paths.grid.calendar_dates,
                                        paths.grid.model_times)
        if (source_fingerprint != paths.curve_fingerprints.get(binding.reference)
                or grid_fingerprint != grid_sha256 or len(fingerprint) != 64):
            raise ValueError(f"conditional projection grid differs from generated paths: {index}")
    for currency, curve in conditional_discounts.items():
        binding = discount_bindings[currency]
        source_fingerprint = getattr(curve, "source_curve_fingerprint", None)
        grid_fingerprint = getattr(curve, "scenario_curve_grid_sha256", None)
        fingerprint = curve_fingerprint(curve, paths.grid.calendar_dates,
                                        paths.grid.model_times)
        if (source_fingerprint != paths.curve_fingerprints.get(binding.reference)
                or grid_fingerprint != grid_sha256 or len(fingerprint) != 64):
            raise ValueError(f"conditional discount grid differs from generated paths: {currency}")


__all__ = ["validate_conditional_curve_views"]
