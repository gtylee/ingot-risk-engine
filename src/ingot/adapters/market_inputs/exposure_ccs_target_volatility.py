"""Read the source surface on the ORE helper's exact calibration coordinates."""
from datetime import date
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.model_inputs.calibration_request_types import FactorCalibrationRequest
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsSwaptionSurface, CcsFxVolSurface
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_helper_coordinates
from ingot.market.ql_conventions import _period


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
            # QL Python exposes (Time, Time) and (Date, Period) overloads.
            # The former preserves ORE's dated term rounding and the
            # surface's own option-date clock rather than the helper clock.
            if helper.dated_term:
                value = float(selected.surface.volatility(
                    selected.surface.timeFromReference(helper.surface_expiry),
                    helper.surface_term_years, 0.0))
            else:
                value = float(selected.surface.volatility(
                    helper.surface_expiry, _period(target.term.source), 0.0))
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
