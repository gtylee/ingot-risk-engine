"""Exact raw ORE ATM swaption quote coordinates for a supported direct surface."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.ore_definitions._xml_common import SimulationXmlError, _text


@dataclass(frozen=True, slots=True)
class CcsSwaptionSurface:
    reference: str
    curve_id: str
    qualifier: str
    short_swap_index_base: str
    swap_index_base: str
    quote_type: str
    quote_keys: tuple[str, ...]
    quote_values: tuple[float, ...]
    max_abs_quote_residual: float
    source_sha256: tuple[tuple[str, str], ...]
    surface: ql.SwaptionVolatilityStructure
    quote_tag: str | None = None
    shift_quote_keys: tuple[str, ...] = ()
    shift_quote_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if (not self.reference or not self.curve_id or not self.qualifier
                or (self.quote_tag is not None and (not self.quote_tag or "/" in self.quote_tag
                                                    or any(c.isspace() for c in self.quote_tag)))
                or not self.short_swap_index_base or not self.swap_index_base
                or self.quote_type not in {"Normal", "Lognormal", "ShiftedLognormal"}
                or len(self.shift_quote_keys) != len(self.shift_quote_values)
                or bool(self.shift_quote_keys) != (self.quote_type == "ShiftedLognormal")
                or any(not isfinite(v) or v < 0 for v in self.shift_quote_values)
                or not self.quote_keys or len(self.quote_keys) != len(self.quote_values)
                or not isfinite(self.max_abs_quote_residual)
                or self.max_abs_quote_residual > 1e-12):
            raise ValueError("invalid CCS swaption surface evidence")
        for name in ("quote_keys", "quote_values", "source_sha256", "shift_quote_keys", "shift_quote_values"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


def swaption_source_quote_coordinates(node: ET.Element) -> tuple[str, str, str | None]:
    """Resolve source quote unit/tag; reject unsupported surface transformations.

    ORE builds these quote keys from the input volatility type, independently
    of its optionally transformed output surface. Only direct linear ATM
    Normal, Lognormal and directly tenor-shifted Lognormal surfaces are implemented.
    """
    try:
        if node.find("ProxyConfig") is not None:
            raise ExposureCcsMarketError("proxy swaption volatility configuration is unsupported")
        if _text(node, "Dimension", required=True).casefold() != "atm":
            raise ExposureCcsMarketError("selected swaption surface is not ATM")
        vol_type = _text(node, "VolatilityType", required=True)
        qtype = {"normal": "RATE_NVOL", "lognormal": "RATE_LNVOL",
                 "shiftedlognormal": "RATE_SLNVOL"}.get(vol_type.casefold())
        if qtype is None:
            raise ExposureCcsMarketError(
                f"unsupported swaption volatility type {vol_type!r}")
        vol_type = {"RATE_NVOL": "Normal", "RATE_LNVOL": "Lognormal",
                    "RATE_SLNVOL": "ShiftedLognormal"}[qtype]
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
