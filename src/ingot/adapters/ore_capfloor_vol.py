"""Resolve raw ORE cap/floor volatility configuration into typed inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import xml.etree.ElementTree as ET

from ingot.capfloor import CapFloorCalibrationSpec
from ingot.capfloor.quotes import decode_normal_capfloor_quote
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration


def _selected_nodes(request: RunRequest) -> tuple[tuple[str,str,ET.Element,str],...]:
    trades={}
    for trade in request.portfolio:
        if not isinstance(trade,CapFloorTrade):
            continue
        try:
            index=resolve_index(trade.index,tenor=trade.index_period)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid cap/floor source index/tenor: {exc}") from exc
        if index.overnight or index.currency!=trade.currency:
            raise UnsupportedInputError("cap/floor source trade currency and index differ")
        trades[index.name]=trade.currency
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
        stripping_ref=capfloor_stripping_discount_reference(root,nodes[0],currency)
        pricing_ref=role.objects["DiscountingCurves"].values.get(currency)
        # The ordinary bounded market contains only the selected pricing
        # discount and index projection handles. A separate stripping curve
        # requires a separate source dependency path, not a currency alias.
        if stripping_ref!=pricing_ref:
            raise UnsupportedInputError(
                f"distinct cap/floor stripping DiscountCurve {stripping_ref!r} is outside the ordinary "
                f"same-curve scope; selected pricing discount is {pricing_ref!r}")
        result.append((index,currency,nodes[0],stripping_ref))
    return tuple(result)


def capfloor_stripping_discount_reference(config_root: ET.Element, node: ET.Element, currency: str) -> str:
    """Bind exactly one configured yield-curve reference and matching currency."""
    rows=node.findall("./DiscountCurve")
    if len(rows)!=1 or not (rows[0].text or "").strip() or rows[0].attrib or len(rows[0]):
        raise UnsupportedInputError("cap/floor stripping DiscountCurve must be explicit and unique")
    reference=rows[0].text.strip()
    parts=reference.split("/")
    if len(parts)!=3 or parts[:2]!=["Yield",currency] or not parts[-1] or parts[-1]!=parts[-1].strip():
        raise UnsupportedInputError(f"cap/floor stripping DiscountCurve reference {reference!r} has invalid role or currency")
    definitions=[row for row in config_root.findall("./YieldCurves/YieldCurve")
                 if (row.findtext("CurveId") or "").strip()==parts[-1]]
    if len(definitions)!=1 or len(definitions[0].findall("CurveId"))!=1:
        raise UnsupportedInputError(f"cap/floor stripping DiscountCurve {reference!r} is missing or ambiguous")
    currencies=definitions[0].findall("Currency")
    if len(currencies)!=1 or (currencies[0].text or "").strip()!=currency:
        raise UnsupportedInputError(f"cap/floor stripping DiscountCurve {reference!r} currency differs from selected index")
    return reference


def _include_atm(node: ET.Element) -> bool:
    rows=node.findall("./IncludeAtm")
    if len(rows)>1:
        raise UnsupportedInputError("duplicate cap/floor IncludeAtm configuration")
    text=(rows[0].text or "").strip().casefold() if rows else "false"
    if text not in {"true","false","y","n","1","0"}:
        raise UnsupportedInputError("invalid cap/floor IncludeAtm flag")
    if text in {"true","y","1"}:
        raise UnsupportedInputError("ATM cap/floor quotes are outside the absolute-strike closure")
    return False


def _quote_currency(node,index,currency):
    rows=node.findall("./Currency")
    if len(rows)>1:
        raise UnsupportedInputError("duplicate cap/floor quote currency configuration")
    selected=(rows[0].text or "").strip().upper() if rows else currency
    if selected!=currency or resolve_index(index).currency!=currency:
        raise UnsupportedInputError("cap/floor quote currency and selected index differ")
    return selected


def capfloor_calibration_specs(request: RunRequest) -> dict[str, CapFloorCalibrationSpec]:
    """Read the actual selected cap/floor surface and its typed settings."""
    result: dict[str, CapFloorCalibrationSpec] = {}
    for index, currency, node, stripping_ref in _selected_nodes(request):
        curve_id = (node.findtext("./CurveId") or "").strip()
        if not curve_id:
            raise ValueError("cap/floor volatility configuration is missing CurveId")
        volatility_type = (node.findtext("./VolatilityType") or "Normal").strip()
        calendar = (node.findtext("./Calendar") or "").strip()
        bdc = (node.findtext("./BusinessDayConvention") or "").strip()
        day_counter = (node.findtext("./DayCounter") or "").strip()
        include_atm = _include_atm(node)
        period = index.rsplit("-", 1)[-1]
        def setting(name: str, default: str) -> str:
            nodes = node.findall(name)
            if not nodes:
                return default
            if (len(nodes) != 1 or not (nodes[0].text or "").strip()
                    or nodes[0].attrib or len(nodes[0])):
                raise UnsupportedInputError(f"empty or ambiguous cap/floor {name}")
            return nodes[0].text.strip()

        interpolate_on = setting("InterpolateOn", "TermVolatilities")
        time_interpolation = setting("TimeInterpolation", "LinearFlat")
        strike_interpolation = setting("StrikeInterpolation", "LinearFlat")
        if interpolate_on.lower() == "termvolatilities":
            # ORE's default term-volatility branch uses a bicubic term surface
            # followed by Cubic/Cubic stripped optionlet interpolation when
            # Extrapolation=Linear. Do not silently substitute the explicitly
            # configured linear optionlet branch or its flat continuation.
            method = setting("InterpolationMethod", "BicubicSpline")
            extrapolation = setting("Extrapolation", "None")
            if method != "BicubicSpline" or extrapolation != "Linear":
                raise UnsupportedInputError("only normal bicubic cap/floor term vols with Linear extrapolation are supported")
            if node.find("TimeInterpolation") is not None or node.find("StrikeInterpolation") is not None:
                raise UnsupportedInputError("explicit optionlet interpolation settings in term-vol config are unsupported")
        elif interpolate_on.lower() in {"optionletvolatilities", "optionlet"}:
            if (time_interpolation.lower() not in {"linear", "linearflat"}
                    or strike_interpolation.lower() not in {"linear", "linearflat"}):
                raise UnsupportedInputError(
                    "only linear cap/floor optionlet time/strike interpolation is supported")
        else:
            raise UnsupportedInputError("unsupported cap/floor volatility InterpolateOn")
        if volatility_type.lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        result[index] = CapFloorCalibrationSpec(
            index, curve_id, period, calendar, bdc, day_counter,
            input_type="TermVolatilities", volatility_type=volatility_type,
            interpolate_on=interpolate_on, include_atm=include_atm,
            settlement_days=int(setting("SettlementDays", "0")),
            quote_currency=_quote_currency(node,index,currency),
            stripping_discount_reference=stripping_ref,
            at_par_coupons=request.use_at_par_coupons_curves,
        )
    return result


@dataclass(frozen=True,slots=True)
class CapFloorQuoteSelection:
    """Configured raw normal-volatility quote axes for one selected surface."""
    currency: str
    index: str
    period: str
    tenors: frozenset[str]
    strikes: frozenset[float]

    def __post_init__(self):
        try:
            index=resolve_index(self.index,tenor=self.period)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid cap/floor quote index/tenor: {exc}") from exc
        if (index.overnight or index.currency!=self.currency or not self.tenors or not self.strikes
                or any(not isfinite(k) for k in self.strikes)):
            raise UnsupportedInputError("invalid selected absolute cap/floor quote grid or currency")

    def coordinate(self,quote_id: str):
        coordinate=decode_normal_capfloor_quote(quote_id,currency=self.currency,index=self.index,
                                                rate_period=self.period)
        if coordinate is None:
            return None
        tenor,strike=coordinate
        return coordinate if tenor in self.tenors and strike in self.strikes else None

    def validate_quotes(self,quote_ids):
        found=[]
        for key in quote_ids:
            coordinate=self.coordinate(key)
            if coordinate is not None:
                found.append(coordinate)
        required={(tenor,strike) for tenor in self.tenors for strike in self.strikes}
        if len(found)!=len(set(found)):
            raise UnsupportedInputError("duplicate selected cap/floor quote coordinate")
        if set(found)!=required:
            raise UnsupportedInputError(f"missing configured normal cap/floor quotes for {self.currency}/{self.period}")


def capfloor_quote_selections(request: RunRequest) -> tuple[CapFloorQuoteSelection,...]:
    """Retain only the declared normal vol tenors/strikes of used role(s)."""
    selections=[]
    for index,currency,node,_ in _selected_nodes(request):
        tenor_values=tuple(t.strip().upper() for t in (node.findtext("Tenors") or "").split(",") if t.strip())
        strike_values=tuple(float(k.strip()) for k in (node.findtext("Strikes") or "").split(",") if k.strip())
        if (not tenor_values or len(set(tenor_values))!=len(tenor_values)
                or not strike_values or len(set(strike_values))!=len(strike_values)
                or any(not isfinite(k) for k in strike_values)):
            raise UnsupportedInputError("selected cap/floor quote grid must be explicit and unique")
        if (node.findtext("VolatilityType") or "Normal").strip().casefold()!="normal":
            raise UnsupportedInputError("only selected normal cap/floor quote surfaces are supported")
        _include_atm(node)
        selections.append(CapFloorQuoteSelection(
            _quote_currency(node,index,currency), index, index.rsplit("-",1)[-1],
            frozenset(tenor_values),frozenset(strike_values)))
    return tuple(selections)


__all__ = ["capfloor_calibration_specs","capfloor_quote_selections"]
