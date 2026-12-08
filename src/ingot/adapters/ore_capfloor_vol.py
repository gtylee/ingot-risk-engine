"""Resolve raw ORE cap/floor volatility configuration into typed inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import xml.etree.ElementTree as ET

from ingot.capfloor import CapFloorCalibrationSpec
from ingot.domain import CapFloorTrade, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration


def _selected_nodes(request: RunRequest) -> tuple[tuple[str,str,ET.Element],...]:
    trades={trade.index.upper():trade.currency for trade in request.portfolio
            if isinstance(trade,CapFloorTrade)}
    if not trades:
        return ()
    root=ET.parse(request.curve_config_file).getroot()
    role=resolve_pricing_configuration(request.market_config_file,request.market_configuration)
    selected=role.objects["CapFloorVolatilities"].values
    result=[]
    for index,currency in sorted(trades.items()):
        reference=selected.get(currency,"")
        parts=reference.split("/")
        if len(parts)!=3 or parts[0]!="CapFloorVolatility" or parts[1]!=currency:
            raise UnsupportedInputError(f"missing selected cap/floor volatility role for {currency}")
        nodes=[node for node in root.findall("./CapFloorVolatilities/CapFloorVolatility")
               if (node.findtext("CurveId") or "").strip()==parts[2]]
        if len(nodes)!=1 or (nodes[0].findtext("IborIndex") or "").strip().upper()!=index:
            raise UnsupportedInputError(f"selected cap/floor volatility {reference} does not bind index {index}")
        result.append((index,currency,nodes[0]))
    return tuple(result)


def capfloor_calibration_specs(request: RunRequest) -> dict[str, CapFloorCalibrationSpec]:
    """Read the actual selected cap/floor surface and its typed settings."""
    result: dict[str, CapFloorCalibrationSpec] = {}
    for index, currency, node in _selected_nodes(request):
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
            quote_currency=(node.findtext("./Currency") or currency).strip(),
        )
    return result


@dataclass(frozen=True,slots=True)
class CapFloorQuoteSelection:
    """Configured raw normal-volatility quote axes for one selected surface."""
    currency: str
    period: str
    tenors: frozenset[str]
    strikes: frozenset[float]
    include_atm: bool

    def coordinate(self,quote_id: str):
        parts=quote_id.strip().upper().split("/")
        if (len(parts) not in {6,8,9} or parts[:3]!=["CAPFLOOR","RATE_NVOL",self.currency]
                or parts[3] not in self.tenors or parts[4]!=self.period):
            return None
        atm=len(parts)==9 and parts[-3:]==["1","0","1"]
        if atm:
            return (parts[3],None) if self.include_atm else None
        strike=float(parts[-1])
        if not isfinite(strike):
            raise UnsupportedInputError("nonfinite selected cap/floor quote strike")
        return (parts[3],strike) if strike in self.strikes else None

    def validate_quotes(self,quote_ids):
        found={coordinate for key in quote_ids if (coordinate:=self.coordinate(key)) is not None}
        required={(tenor,strike) for tenor in self.tenors for strike in self.strikes}
        if self.include_atm:
            required.update((tenor,None) for tenor in self.tenors)
        if found!=required:
            raise UnsupportedInputError(f"missing configured normal cap/floor quotes for {self.currency}/{self.period}")


def capfloor_quote_selections(request: RunRequest) -> tuple[CapFloorQuoteSelection,...]:
    """Retain only the declared normal vol tenors/strikes of used role(s)."""
    selections=[]
    for index,currency,node in _selected_nodes(request):
        tenor_values=tuple(t.strip().upper() for t in (node.findtext("Tenors") or "").split(",") if t.strip())
        strike_values=tuple(float(k.strip()) for k in (node.findtext("Strikes") or "").split(",") if k.strip())
        if (not tenor_values or len(set(tenor_values))!=len(tenor_values)
                or not strike_values or len(set(strike_values))!=len(strike_values)
                or any(not isfinite(k) for k in strike_values)):
            raise UnsupportedInputError("selected cap/floor quote grid must be explicit and unique")
        if (node.findtext("VolatilityType") or "Normal").strip().casefold()!="normal":
            raise UnsupportedInputError("only selected normal cap/floor quote surfaces are supported")
        include_atm=(node.findtext("IncludeAtm") or "false").strip().lower() in {"true","y","1"}
        selections.append(CapFloorQuoteSelection(
            (node.findtext("Currency") or currency).strip().upper(), index.rsplit("-",1)[-1],
            frozenset(tenor_values),frozenset(strike_values),include_atm))
    return tuple(selections)


__all__ = ["capfloor_calibration_specs","capfloor_quote_selections"]
