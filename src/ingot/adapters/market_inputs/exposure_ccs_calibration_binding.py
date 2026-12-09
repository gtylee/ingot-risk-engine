"""Read-only bindings from typed CCS calibration requests to selected market inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_swaption_config import CcsSwaptionSurface
from ingot.adapters.market_inputs.exposure_ccs_surface_market import (
    CcsFxSpot, CcsFxVolSurface,
)
from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationRequestSet, FactorCalibrationRequest,
)


@dataclass(frozen=True, slots=True)
class BoundCcsCalibrationRequest:
    """Read-only binding of one typed request to its selected market objects."""

    request: FactorCalibrationRequest
    discount_curves: tuple[ql.YieldTermStructure, ...]
    volatility_surface: CcsSwaptionSurface | CcsFxVolSurface
    target_values: tuple[float, ...]
    source_spot: CcsFxSpot | None

    def __post_init__(self) -> None:
        curves = tuple(self.discount_curves)
        values = tuple(float(value) for value in self.target_values)
        if (not isinstance(self.request, FactorCalibrationRequest)
                or len(curves) != len(self.request.discount_curves)
                or len(values) != len(self.request.targets)
                or any(not isfinite(value) or value <= 0 for value in values)):
            raise ValueError("bound CCS calibration request is incomplete")
        if self.request.family == "IR":
            valid_objects = (isinstance(self.volatility_surface, CcsSwaptionSurface)
                             and self.source_spot is None)
        else:
            valid_objects = (isinstance(self.volatility_surface, CcsFxVolSurface)
                             and isinstance(self.source_spot, CcsFxSpot))
        if not valid_objects:
            raise ValueError("bound CCS calibration request has inconsistent family objects")
        object.__setattr__(self, "discount_curves", curves)
        object.__setattr__(self, "target_values", values)


def bind_ccs_calibration_requests(
    *, requests: CalibrationRequestSet,
    curves: Mapping[str, ql.YieldTermStructure],
    swaption_surfaces: Mapping[str, CcsSwaptionSurface],
    fx_vol_surfaces: Mapping[str, CcsFxVolSurface],
    fx_spots: Mapping[str, CcsFxSpot],
    target_values: Mapping[str, tuple[float, ...]],
) -> tuple[BoundCcsCalibrationRequest, ...]:
    """Resolve selected object references without constructing or fitting a model."""
    bound = []
    asof = ql.Date.from_date(requests.clock.asof)
    for request in requests.requests:
        selected_curves = []
        for reference in request.discount_curves:
            curve = curves.get(reference.object_reference)
            if curve is None:
                raise ExposureCcsMarketError(
                    f"selected calibration curve is unavailable for {request.factor}: "
                    f"{reference.object_reference}")
            if curve.referenceDate() != asof:
                raise ExposureCcsMarketError(
                    f"selected calibration curve has the wrong as-of for {request.factor}: "
                    f"{reference.object_reference}")
            selected_curves.append(curve)
        if request.family == "IR":
            surface = swaption_surfaces.get(request.surface.object_reference)
            source_spot = None
        else:
            surface = fx_vol_surfaces.get(request.surface.object_reference)
            orientation = request.fx_orientation
            source_spot = (None if orientation is None else fx_spots.get(
                orientation.source_spot_reference.object_reference))
            if (source_spot is None or orientation is None
                    or source_spot.pair != orientation.source_spot_pair):
                raise ExposureCcsMarketError(
                    f"selected calibration spot is unavailable or misoriented for {request.factor}")
        if surface is None:
            raise ExposureCcsMarketError(
                f"selected calibration surface is unavailable for {request.factor}: "
                f"{request.surface.object_reference}")
        values = target_values.get(request.factor)
        if values is None:
            raise ExposureCcsMarketError(
                f"selected calibration targets are unavailable for {request.factor}")
        bound.append(BoundCcsCalibrationRequest(
            request, tuple(selected_curves), surface, values, source_spot))
    return tuple(bound)


__all__ = ["BoundCcsCalibrationRequest", "bind_ccs_calibration_requests"]
