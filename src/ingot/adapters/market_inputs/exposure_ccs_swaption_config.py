"""Exact raw ORE ATM swaption quote coordinates for a supported direct surface."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.ore_definitions._xml_common import SimulationXmlError, _text


def swaption_source_quote_coordinates(node: ET.Element) -> tuple[str, str, str | None]:
    """Resolve source quote unit/tag; reject unsupported surface transformations.

    ORE builds these quote keys from the input volatility type, independently
    of its optionally transformed output surface. Only direct linear ATM
    Normal or unshifted Lognormal surfaces are currently implemented.
    """
    try:
        if node.find("ProxyConfig") is not None:
            raise ExposureCcsMarketError("proxy swaption volatility configuration is unsupported")
        if _text(node, "Dimension", required=True).casefold() != "atm":
            raise ExposureCcsMarketError("selected swaption surface is not ATM")
        vol_type = _text(node, "VolatilityType", required=True)
        qtype = {"normal": "RATE_NVOL", "lognormal": "RATE_LNVOL"}.get(vol_type.casefold())
        if qtype is None:
            raise ExposureCcsMarketError(
                f"unsupported swaption volatility type {vol_type!r}: shifted volatility requires explicit shift calibration")
        vol_type = "Normal" if qtype == "RATE_NVOL" else "Lognormal"
        output_type = _text(node, "OutputVolatilityType") or vol_type
        if output_type.casefold() != vol_type.casefold():
            raise ExposureCcsMarketError(
                f"unsupported swaption OutputVolatilityType conversion {vol_type!r} to {output_type!r}")
        interpolation = _text(node, "Interpolation") or "Linear"
        if interpolation.casefold() != "linear" or node.find("ParametricSmileConfiguration") is not None:
            raise ExposureCcsMarketError(f"unsupported swaption interpolation {interpolation!r}")
        if any(node.findall(tag) for tag in (
                "ModelShift", "OutputShift", "ModelShifts", "OutputShifts", "Shifts", "Shift")):
            raise ExposureCcsMarketError("swaption ModelShift/OutputShift configuration is unsupported")
        quote_tag = _text(node, "QuoteTag") or None
        if quote_tag is not None and ("/" in quote_tag or any(c.isspace() for c in quote_tag)):
            raise ExposureCcsMarketError("swaption QuoteTag must be one exact source quote coordinate")
    except SimulationXmlError as exc:
        raise ExposureCcsMarketError(str(exc)) from exc
    return vol_type, qtype, quote_tag
