"""Read the source surface on the ORE helper's exact calibration coordinates."""
from datetime import date
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.calibration_request_types import FactorCalibrationRequest
from ingot.adapters.market_inputs.exposure_ccs_swaption_config import CcsSwaptionSurface
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxVolSurface
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_helper_coordinates
from ingot.market.ql_conventions import _period
from ingot.calibration.swaption_targets import surface_target_volatility


def target_volatility(
    request: FactorCalibrationRequest, swaps: Mapping[str, CcsSwaptionSurface],
    fxvols: Mapping[str, CcsFxVolSurface], asof: date, conventions: ET.Element,
) -> tuple[float, ...]:
    reference = request.surface.object_reference
    result = []
    for target in request.targets:
        if request.family == "IR":
            selected = swaps[reference]
            if target.term is None or target.strike_kind != "ATM":
                raise ExposureCcsMarketError(f"unsupported IR calibration target {request.factor}")
            helper = resolve_helper_coordinates(target, selected, conventions, asof)
            term = target.term.date if helper.dated_term else target.term.source
            try:
                value = surface_target_volatility(selected.surface, helper, term=term)
            except ValueError as exc:
                raise ExposureCcsMarketError(str(exc)) from exc
        else:
            selected = fxvols[reference]
            if target.term is not None or target.strike_kind != "ATMF":
                raise ExposureCcsMarketError(f"unsupported FX calibration target {request.factor}")
            # FxBsBuilder resolves periods without a volatility calendar.
            value = float(selected.surface.blackVol(
                ql.Date.from_date(asof) + _period(target.expiry.source), 0.0, True))
        if not isfinite(value) or value <= 0:
            raise ExposureCcsMarketError(f"invalid surface value for {request.factor} target {target.ordinal}")
        result.append(value)
    return tuple(result)
