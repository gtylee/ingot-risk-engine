"""Resolve raw ORE cap/floor volatility configuration into typed inputs."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from ingot.capfloor import CapFloorCalibrationSpec
from ingot.domain import CapFloorTrade, RunRequest
from ingot.errors import UnsupportedInputError


def capfloor_calibration_specs(request: RunRequest) -> dict[str, CapFloorCalibrationSpec]:
    """Read selected cap/floor surface settings before entering market kernels."""
    root = ET.parse(request.curve_config_file).getroot()
    supported = {trade.index.upper() for trade in request.portfolio
                 if isinstance(trade, CapFloorTrade)}
    result: dict[str, CapFloorCalibrationSpec] = {}
    for node in root.findall("./CapFloorVolatilities/CapFloorVolatility"):
        index = (node.findtext("./IborIndex") or "").strip().upper()
        if index not in supported:
            continue
        curve_id = (node.findtext("./CurveId") or "").strip()
        if not curve_id:
            raise ValueError("cap/floor volatility configuration is missing CurveId")
        volatility_type = (node.findtext("./VolatilityType") or "Normal").strip()
        calendar = (node.findtext("./Calendar") or "").strip()
        bdc = (node.findtext("./BusinessDayConvention") or "").strip()
        day_counter = (node.findtext("./DayCounter") or "").strip()
        include_atm = (node.findtext("./IncludeAtm") or "false").strip().lower() in {
            "true", "y", "1"}
        period = index.rsplit("-", 1)[-1]
        interpolate_on = (node.findtext("./InterpolateOn") or "TermVolatilities").strip()
        time_interpolation = (node.findtext("./TimeInterpolation") or "LinearFlat").strip()
        strike_interpolation = (node.findtext("./StrikeInterpolation") or "LinearFlat").strip()
        if interpolate_on.lower() not in {"optionletvolatilities", "optionlet"}:
            raise UnsupportedInputError("cap/floor config must explicitly select OptionletVolatilities")
        if (time_interpolation.lower() not in {"linear", "linearflat"}
                or strike_interpolation.lower() not in {"linear", "linearflat"}):
            raise UnsupportedInputError(
                "only linear cap/floor optionlet time/strike interpolation is supported")
        if volatility_type.lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        result[index] = CapFloorCalibrationSpec(
            index, curve_id, period, calendar, bdc, day_counter,
            input_type="TermVolatilities", volatility_type=volatility_type,
            interpolate_on=interpolate_on, include_atm=include_atm,
            settlement_days=int((node.findtext("./SettlementDays") or "0").strip()),
            quote_currency=(node.findtext("./Currency") or index[:3]).strip(),
        )
    missing = supported - set(result)
    if missing:
        raise UnsupportedInputError(
            f"missing explicit cap/floor volatility settings for {', '.join(sorted(missing))}")
    return result


__all__ = ["capfloor_calibration_specs"]
