"""Resolve raw ORE cap/floor volatility configuration into typed inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import xml.etree.ElementTree as ET

from ingot.capfloor import CapFloorCalibrationSpec
from ingot.capfloor.conventions import _period
from ingot.capfloor.quotes import decode_capfloor_quote
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration


def _selected_nodes(request: RunRequest) -> tuple[tuple[str,str,ET.Element,str,str],...]:
    trades={}
    for trade in request.portfolio:
        if not isinstance(trade,CapFloorTrade):
            continue
        try:
            index=resolve_index(trade.index) if trade.in_arrears else resolve_index(trade.index,tenor=trade.index_period)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid cap/floor source index/tenor: {exc}") from exc
        if index.overnight!=trade.in_arrears:
            raise UnsupportedInputError("overnight cap/floor requires in-arrears coupons")
        if index.currency!=trade.currency:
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
        if len(nodes)!=1 or _configured_index(nodes[0])!=index:
            raise UnsupportedInputError(f"selected cap/floor volatility {reference} does not bind index {index}")
        stripping_ref=capfloor_stripping_discount_reference(root,nodes[0],currency)
        selected_yields={ref for role_name in ("DiscountingCurves","IndexForwardingCurves","YieldCurves")
                         for ref in role.objects[role_name].values.values()}
        if stripping_ref not in selected_yields:
            raise UnsupportedInputError("cap/floor stripping DiscountCurve is not selected in the source market")
        projection_ref=role.objects["IndexForwardingCurves"].values.get(index, "")
        projection_parts=projection_ref.split("/")
        if len(projection_parts)!=3 or projection_parts[:2]!=["Yield",currency] or not projection_parts[-1]:
            raise UnsupportedInputError("cap/floor projection reference is not the selected index yield curve")
        result.append((index,currency,nodes[0],stripping_ref,projection_ref))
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


def _setting(node, name, default=None):
    rows = node.findall(name)
    if not rows and default is not None:
        return default
    if (len(rows) != 1 or not (rows[0].text or "").strip() or rows[0].attrib or len(rows[0])):
        raise UnsupportedInputError(f"empty or ambiguous cap/floor {name}")
    return rows[0].text.strip()


def _configured_index(node):
    # ORE retains deprecated IborIndex; conflicting definitions are rejected.
    names = [name for name in ("Index", "IborIndex") if node.find(name) is not None]
    if len(names) != 1:
        raise UnsupportedInputError("cap/floor Index (or deprecated IborIndex) must be explicit and unique")
    return _setting(node, names[0]).upper()


def _flag(node, name, default="false"):
    value = _setting(node, name, default).casefold()
    if value not in {"true", "false", "y", "n", "1", "0"}:
        raise UnsupportedInputError(f"invalid cap/floor {name} flag")
    return value in {"true", "y", "1"}


def _selected_axes(node):
    tenor_values = tuple(t.strip().upper() for t in _setting(node,"Tenors").split(","))
    strike_text = _setting(node,"Strikes","")
    if not strike_text:
        raise UnsupportedInputError("ATM-only cap/floor surfaces are outside absolute-strike scope")
    try:
        strike_values = tuple(float(k.strip()) for k in strike_text.split(","))
    except ValueError as exc:
        raise UnsupportedInputError("invalid cap/floor strike axis") from exc
    if (not all(tenor_values) or len(set(tenor_values))!=len(tenor_values)
            or len(set(strike_values))!=len(strike_values)
            or any(not isfinite(k) for k in strike_values)):
        raise UnsupportedInputError("selected cap/floor quote grid must be explicit and unique")
    for tenor in tenor_values:
        _period(tenor)
    return tenor_values, strike_values


def _source_spec(index, currency, node, stripping_ref, projection_ref, *,
                 at_par_coupons, portfolio=()):
    allowed = {"CurveId", "CurveDescription", "VolatilityType", "OutputVolatilityType", "Extrapolation",
               "InterpolateOn", "InputType", "TimeInterpolation", "StrikeInterpolation", "InterpolationMethod",
               "IncludeAtm", "AtmTenors", "Calendar", "BusinessDayConvention", "DayCounter", "Tenors", "Strikes",
               "Index", "IborIndex", "Currency", "DiscountCurve", "QuoteIncludesIndexName", "OptionalQuotes",
               "SettlementDays", "RateComputationPeriod", "ONCapSettlementDays", "ModelShift", "OutputShift", "Report"}
    tags = tuple(child.tag for child in node)
    if len(set(tags)) != len(tags) or set(tags)-allowed:
        raise UnsupportedInputError(f"unsupported or ambiguous cap/floor configuration: {sorted(set(tags)-allowed)}")
    _selected_axes(node)
    if _flag(node,"OptionalQuotes"):
        raise UnsupportedInputError("optional/sparse cap/floor quote grids are unsupported")
    index_convention=resolve_index(index)
    rate_computation_period=_setting(node,"RateComputationPeriod","0D")
    input_type = _setting(node,"InputType","TermVolatilities")
    interpolate_on = _setting(node,"InterpolateOn","TermVolatilities")
    if interpolate_on not in {"TermVolatilities","OptionletVolatilities"}:
        raise UnsupportedInputError("unsupported cap/floor InterpolateOn")
    # ORE ignores InterpolateOn for direct optionlet input.
    if input_type == "OptionletVolatilities":
        interpolate_on = "OptionletVolatilities"
    extrapolation = _setting(node,"Extrapolation")
    if extrapolation not in {"None","Flat","Linear"}:
        raise UnsupportedInputError("unsupported cap/floor Extrapolation")
    if input_type=="TermVolatilities" and _setting(node,"InterpolationMethod","BicubicSpline") not in {"Bilinear","BicubicSpline"}:
        raise UnsupportedInputError("unsupported cap/floor term surface InterpolationMethod")
    time_interp = _setting(node,"TimeInterpolation","LinearFlat")
    strike_interp = _setting(node,"StrikeInterpolation","LinearFlat")
    if interpolate_on == "TermVolatilities":
        if _setting(node,"InterpolationMethod","BicubicSpline") != "BicubicSpline" or extrapolation != "Linear":
            raise UnsupportedInputError("only normal bicubic cap/floor term vols with Linear extrapolation are supported")
        if node.find("TimeInterpolation") is not None or node.find("StrikeInterpolation") is not None:
            raise UnsupportedInputError("explicit optionlet interpolation settings in term-vol config are unsupported")
    try:
        settlement = int(_setting(node,"SettlementDays","0"))
        on_settlement = int(_setting(node,"ONCapSettlementDays","0"))
        model_shift = float(_setting(node,"ModelShift")) if node.find("ModelShift") is not None else None
        output_shift = float(_setting(node,"OutputShift")) if node.find("OutputShift") is not None else None
    except ValueError as exc:
        raise UnsupportedInputError("invalid cap/floor SettlementDays or shift configuration") from exc
    if index_convention.overnight:
        if input_type != "OptionletVolatilities" or rate_computation_period == "0D":
            raise UnsupportedInputError("overnight cap/floor requires direct OptionletVolatilities and RateComputationPeriod")
        from ingot.capfloor.overnight import require_overnight_optionlet_bindings
        require_overnight_optionlet_bindings()
        for trade in portfolio:
            if isinstance(trade,CapFloorTrade) and trade.index.upper()==index:
                if _period(trade.index_period)!=_period(rate_computation_period):
                    raise UnsupportedInputError("overnight cap/floor coupon tenor differs from source RateComputationPeriod")
    return CapFloorCalibrationSpec(index, _setting(node,"CurveId"), "1D" if index_convention.overnight else index_convention.tenor,
        _setting(node,"Calendar"), _setting(node,"BusinessDayConvention"), _setting(node,"DayCounter"),
        settlement_days=settlement, input_type=input_type, volatility_type=_setting(node,"VolatilityType"),
        interpolate_on=interpolate_on, include_atm=_include_atm(node), quote_currency=_quote_currency(node,index,currency),
        stripping_discount_reference=stripping_ref, projection_reference=projection_ref, at_par_coupons=at_par_coupons,
        output_volatility_type=_setting(node,"OutputVolatilityType","Normal"), time_interpolation=time_interp,
        strike_interpolation=strike_interp, quote_includes_index_name=_flag(node,"QuoteIncludesIndexName"),
        # ORE enables extrapolation on the final constructed adapter. For
        # optionlet interpolation, Linear/LinearFlat are the actual policies.
        allow_extrapolation=True, rate_computation_period=None if rate_computation_period == "0D" else rate_computation_period,
        on_cap_settlement_days=on_settlement, source_model_shift=model_shift, source_output_shift=output_shift)


def capfloor_calibration_specs(request: RunRequest) -> dict[str, CapFloorCalibrationSpec]:
    """Read the same validated selected configuration used by quote closure."""
    return {index: _source_spec(index,currency,node,strip_ref,projection_ref,
                               at_par_coupons=request.use_at_par_coupons_curves,
                               portfolio=request.portfolio)
            for index,currency,node,strip_ref,projection_ref in _selected_nodes(request)}


@dataclass(frozen=True,slots=True)
class CapFloorQuoteSelection:
    """Configured raw quote axes and optional shift for one selected surface."""
    currency: str
    index: str
    period: str
    tenors: frozenset[str]
    strikes: frozenset[float]
    volatility_type: str = "Normal"
    quote_includes_index_name: bool = False

    def __post_init__(self):
        try:
            index=resolve_index(self.index) if self.period=="1D" else resolve_index(self.index,tenor=self.period)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid cap/floor quote index/tenor: {exc}") from exc
        if (self.volatility_type not in {"Normal","Lognormal","ShiftedLognormal"}
                or type(self.quote_includes_index_name) is not bool
                or index.overnight!=(self.period=="1D") or index.currency!=self.currency or not self.tenors or not self.strikes
                or any(not isfinite(k) for k in self.strikes)):
            raise UnsupportedInputError("invalid selected absolute cap/floor quote grid or currency")

    def coordinate(self,quote_id: str):
        coordinate=decode_capfloor_quote(quote_id,currency=self.currency,index=self.index,
            rate_period=self.period,volatility_type=self.volatility_type,
            quote_includes_index_name=self.quote_includes_index_name)
        if coordinate is None:
            return None
        if coordinate == ("SHIFT",0.):
            return coordinate
        tenor,strike=coordinate
        return coordinate if tenor in self.tenors and strike in self.strikes else None

    def validate_quotes(self,quote_ids):
        found=[]
        for key in quote_ids:
            coordinate=self.coordinate(key)
            if coordinate is not None:
                found.append(coordinate)
        required={(tenor,strike) for tenor in self.tenors for strike in self.strikes}
        if self.volatility_type == "ShiftedLognormal":
            required.add(("SHIFT",0.))
        if len(found)!=len(set(found)):
            raise UnsupportedInputError("duplicate selected cap/floor quote coordinate")
        if set(found)!=required:
            raise UnsupportedInputError(f"missing configured {self.volatility_type.lower()} cap/floor quotes for {self.currency}/{self.period}")


def capfloor_quote_selections(request: RunRequest) -> tuple[CapFloorQuoteSelection,...]:
    """Retain declared quote type, tenor/strike axes and input shift of used roles."""
    selections=[]
    for index,currency,node,strip_ref,projection_ref in _selected_nodes(request):
        spec = _source_spec(index,currency,node,strip_ref,projection_ref,
                               at_par_coupons=request.use_at_par_coupons_curves,
                               portfolio=request.portfolio)
        tenor_values,strike_values=_selected_axes(node)
        selections.append(CapFloorQuoteSelection(
            _quote_currency(node,index,currency), index, spec.rate_period,
            frozenset(tenor_values),frozenset(strike_values),spec.volatility_type,spec.quote_includes_index_name))
    return tuple(selections)


__all__ = ["capfloor_calibration_specs","capfloor_quote_selections"]
