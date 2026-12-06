"""Assemble MinimalSetup EUR curve and swaption targets from raw inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from ingot.calibration.minimal_setup import (MinimalEurSurfaceBasket,
                                             build_minimal_eur_surface_basket)
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.curve_views import ModelClockCurveView
from ingot.adapters.minimal_setup_market import (
    MinimalSetupEurClosure,
    build_minimal_setup_eur_closure,
    minimal_setup_model_views,
)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class MinimalSetupActualCurveBasket:
    """Source-bound pair of selected EUR curves and the observed-surface basket."""

    closure: MinimalSetupEurClosure
    discount: ModelClockCurveView
    projection: ModelClockCurveView
    basket: MinimalEurSurfaceBasket

    def __post_init__(self) -> None:
        discount_curve_id = self.closure.snapshot.currency_discount_curves.get("EUR")
        projection_curve_id = self.closure.snapshot.index_forward_curves.get("EUR-EURIBOR-6M")
        discount_reference = f"Yield/EUR/{discount_curve_id}" if discount_curve_id else ""
        projection_reference = f"Yield/EUR/{projection_curve_id}" if projection_curve_id else ""
        discount_digest = source_curve_digest(self.discount)
        projection_digest = source_curve_digest(self.projection)
        if (not discount_curve_id or not projection_curve_id
                or discount_curve_id == projection_curve_id
                or self.basket.observation.discount_curve_id != discount_reference
                or self.basket.observation.projection_curve_id != projection_reference
                or self.discount.reference_date != self.closure.snapshot.asof
                or self.projection.reference_date != self.closure.snapshot.asof
                or any(dict(self.basket.observation.source_hashes).get(name) != digest
                       for name, digest in self.closure.source_hashes)
                or any(instrument.source_curve_digest != discount_digest
                       or instrument.projection_curve_digest != projection_digest
                       for instrument in self.basket.instruments)):
            raise ValueError("actual MinimalSetup curve target binding is inconsistent")


def build_minimal_setup_actual_eur_basket(
    source_input: str | Path, *, through_date: date,
) -> MinimalSetupActualCurveBasket:
    """Build the source-bounded EUR curves and all eleven quote targets."""
    closure = build_minimal_setup_eur_closure(source_input)
    discount, projection = minimal_setup_model_views(closure, through_date=through_date)
    basket = build_minimal_eur_surface_basket(source_input, discount, projection)
    return MinimalSetupActualCurveBasket(closure, discount, projection, basket)


__all__ = ["MinimalSetupActualCurveBasket", "build_minimal_setup_actual_eur_basket"]
