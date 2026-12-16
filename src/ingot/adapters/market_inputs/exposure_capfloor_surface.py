"""Resolve selected, independently stripped per-index static optionlet surfaces."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping
from types import MappingProxyType
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_capfloor_vol import (CapFloorQuoteSelection, capfloor_stripping_discount_reference,
                                             _include_atm, _quote_currency)
from ingot.adapters.ore_capfloor_vol import _flag
from ingot.adapters.ore_exposure_source import require_static_simulation_volatility
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar, _day_counter, _market_quotes, _one
from ingot.capfloor import CapFloorCalibrationSpec, CapFloorMarket, build_optionlet_market
from ingot.capfloor.cubic_stripping import CubicOptionletGrid, strip_cubic_normal_optionlets
from ingot.capfloor.surface import NormalOptionletSurface, OptionletSurface
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday
from ingot.products.capfloor import CapFloorContract


def supports_legacy_usd_cubic_diagnostic(requirements, roles, curve_config: Path) -> bool:
    """Recognize the bounded selected USD term-volatility diagnostic.

    This selector belongs beside the source optionlet surface builder; it does
    not widen the ordinary cap/floor path or admit an unselected surface.
    """
    if (requirements.kinds != {"CapFloor"}
            or requirements.currencies != {"USD"}
            or requirements.indexes != {"USD-LIBOR-3M"}):
        return False
    mapping = roles["pricing"].objects["CapFloorVolatilities"].values
    reference = mapping.get("USD", "")
    parts = reference.split("/")
    if len(parts) != 3 or parts[:2] != ["CapFloorVolatility", "USD"]:
        return False
    root = ET.parse(curve_config).getroot()
    nodes = [node for node in root.findall("./CapFloorVolatilities/CapFloorVolatility")
             if (node.findtext("CurveId") or "").strip() == parts[2]]
    if len(nodes) != 1:
        return False
    node = nodes[0]
    selected_index = (node.findtext("IborIndex") or node.findtext("Index") or "").strip()
    return (selected_index == "USD-LIBOR-3M"
            and (node.findtext("VolatilityType") or "").strip() == "Normal"
            and (node.findtext("InputType") or "TermVolatilities").strip() == "TermVolatilities")


@dataclass(frozen=True, slots=True)
class SelectedExposureOptionlets:
    index: str
    currency: str
    reference: str
    projection_reference: str
    stripping_discount_reference: str
    grid: CubicOptionletGrid | None
    source_quote_keys: tuple[str, ...]
    decay: str
    term_expiry_dates: tuple[date, ...]
    term_quote_ids: tuple[tuple[tuple[float,str], ...], ...]
    asof: date | None = None
    optionlet_surface: OptionletSurface | None = None

    def __post_init__(self):
        if self.decay != "ConstantVariance" or not self.source_quote_keys:
            raise UnsupportedInputError("unsupported source optionlet volatility decay or empty quote grid")

    def ordinary_surface(self) -> OptionletSurface:
        """Build a normal source surface on its original term grid/vol clock."""
        if self.optionlet_surface is not None:
            return self.optionlet_surface
        if self.grid is None:
            raise UnsupportedInputError("cap/floor surface has no resolved optionlet grid")
        grid = self.grid
        fixing_dates = tuple(day.to_date() for day in grid.fixing_dates)
        source_rows = tuple(tuple(quote_id for _,quote_id in self.term_quote_ids[min(
            range(len(self.term_expiry_dates)),key=lambda j:abs((self.term_expiry_dates[j]-day).days))])
            for day in fixing_dates)
        return NormalOptionletSurface(self.index,fixing_dates,grid.fixing_times,
            (grid.strikes,)*len(fixing_dates),grid.vols,source_rows,self.term_expiry_dates,
            self.term_quote_ids,";".join(self.source_quote_keys),grid,grid.day_counter.name(),
            allow_extrapolation=True)

    def stddev(self, today: date, fixing: date, strike: float) -> float:
        asof = self.asof or (self.grid.asof.to_date() if self.grid is not None else None)
        if asof is None or not asof <= today < fixing:
            raise UnsupportedInputError("source optionlet decay requires valuation before fixing")
        if self.grid is not None:
            t = self.grid.day_counter.yearFraction(ql.Date.from_date(today), ql.Date.from_date(fixing))
            return self.grid.volatility_at_time(t, strike, extrapolate=True) * sqrt(t)
        surface = self.optionlet_surface
        if surface is None:
            raise UnsupportedInputError("source optionlet surface is unavailable")
        source_expiry = asof + (fixing-today)
        t = _day_counter(surface.day_counter).yearFraction(
            ql.Date.from_date(asof), ql.Date.from_date(source_expiry))
        return surface.volatility(source_expiry, strike, extrapolate=True) * sqrt(max(t, 0.0))

    @property
    def volatility_type(self) -> str:
        return "Normal" if self.optionlet_surface is None else self.optionlet_surface.volatility_type

    @property
    def displacement(self) -> float:
        return 0.0 if self.optionlet_surface is None else self.optionlet_surface.displacement


def _resolve_interpolated_optionlet_surface(assembly, node, *, index, currency, contract,
                                            projection_ref, stripping_ref, at_par):
    """Use the shared source-calibration kernel for direct/linear source grids."""
    input_type = _one(node, "InputType", required=False) or "TermVolatilities"
    volatility_type = _one(node, "VolatilityType")
    interpolate_on = ("OptionletVolatilities" if input_type == "OptionletVolatilities"
                      else _one(node, "InterpolateOn", required=False) or "TermVolatilities")
    if input_type != "OptionletVolatilities" and interpolate_on != "OptionletVolatilities":
        raise UnsupportedInputError("cap/floor source requires normal bicubic term stripping or optionlet interpolation")
    time_interpolation = _one(node, "TimeInterpolation", required=False) or "LinearFlat"
    strike_interpolation = _one(node, "StrikeInterpolation", required=False) or "LinearFlat"
    if _include_atm(node):
        raise UnsupportedInputError("ATM cap/floor surfaces are outside absolute-strike scenario scope")
    quote_includes_index = _flag(node, "QuoteIncludesIndexName", "false")
    expiries = _csv(_one(node, "Tenors"), "expiries")
    strikes = tuple(float(x) for x in _one(node, "Strikes").split(","))
    if (not strikes or len(set(strikes)) != len(strikes)
            or any(not isfinite(x) for x in strikes)
            or tuple(sorted(strikes)) != strikes):
        raise UnsupportedInputError("cap/floor strike grid must be finite and strictly increasing")
    overnight = resolve_index(index).overnight
    quote_period = "1D" if overnight else contract.tenor
    rate_computation_period = _one(node, "RateComputationPeriod", required=False) or None
    if overnight and (input_type != "OptionletVolatilities" or not rate_computation_period):
        raise UnsupportedInputError("overnight scenario caps require direct optionlets and RateComputationPeriod")
    if overnight and ql.Period(rate_computation_period) != ql.Period(contract.tenor):
        raise UnsupportedInputError("overnight cap/floor coupon period differs from selected RateComputationPeriod")
    if not overnight and rate_computation_period:
        raise UnsupportedInputError("RateComputationPeriod is restricted to overnight surfaces")
    selection = CapFloorQuoteSelection(currency, index, quote_period,
        frozenset(expiries), frozenset(strikes), volatility_type, quote_includes_index)
    quote_ids = []
    market_path = assembly.source_files["marketDataFile"]
    for line in market_path.read_text(encoding="utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if len(fields) == 3 and fields[0] == assembly.asof.strftime("%Y%m%d"):
            if selection.coordinate(fields[1]) is not None:
                quote_ids.append(fields[1])
    selection.validate_quotes(quote_ids)
    quotes = _market_quotes(market_path, assembly.asof, set(quote_ids),
                            nonnegative=frozenset(quote_ids))
    model_shift_text = _one(node, "ModelShift", required=False)
    output_shift_text = _one(node, "OutputShift", required=False)
    spec = CapFloorCalibrationSpec(
        index=index, curve_id=_one(node, "CurveId"), rate_period=quote_period,
        calendar=_one(node, "Calendar"), business_day_convention=_one(node, "BusinessDayConvention"),
        day_counter=_one(node, "DayCounter"),
        settlement_days=int(_one(node, "SettlementDays", required=False) or "0"),
        input_type=input_type, volatility_type=volatility_type, interpolate_on=interpolate_on,
        include_atm=False, quote_currency=_quote_currency(node, index, currency),
        stripping_discount_reference=stripping_ref, at_par_coupons=at_par,
        output_volatility_type=_one(node, "OutputVolatilityType", required=False) or "Normal",
        time_interpolation=time_interpolation, strike_interpolation=strike_interpolation,
        allow_extrapolation=True, quote_includes_index_name=quote_includes_index,
        projection_reference=projection_ref,
        rate_computation_period=rate_computation_period,
        on_cap_settlement_days=int(_one(node, "ONCapSettlementDays", required=False) or "0"),
        source_model_shift=None if not model_shift_text else float(model_shift_text),
        source_output_shift=None if not output_shift_text else float(output_shift_text),
    )
    pricing = assembly.roles["pricing"]
    pricing_curve_id = pricing.selector.objects["DiscountingCurves"].values[currency]
    projection_id = projection_ref.rsplit("/", 1)[-1]
    stripping_id = stripping_ref.rsplit("/", 1)[-1]
    digest = assembly.source_sha256
    snapshot = SimpleNamespace(
        asof=assembly.asof, quote_values=quotes, source_sha256=digest,
        currency_discount_curves={currency: pricing_curve_id},
        capfloor_stripping_curves={index: stripping_id},
        index_forward_curves={index: projection_id},
    )
    built_market = SimpleNamespace(
        asof=assembly.asof,
        discount_curves={currency: pricing.discount_curves[currency]},
        forwarding_curves={index: pricing.index_curves[index]},
        capfloor_stripping_curves={index: assembly.available_curves[stripping_ref]},
        index_overrides={index: contract.index_override} if contract.index_override else {},
        provenance={
            f"discount:{currency}": {"curve_id": pricing_curve_id, "source_sha256": digest},
            f"capfloor-stripping:{index}": {"curve_id": stripping_id,
                "object_reference": stripping_ref, "source_sha256": digest},
            f"forward:{index}": {"curve_id": projection_id,
                "object_reference": projection_ref, "source_sha256": digest},
        },
    )
    return build_optionlet_market(snapshot, built_market, spec).surface(index)


def _csv(text: str, label: str) -> tuple[str, ...]:
    values = tuple(x.strip() for x in text.split(","))
    if not all(values) or len(values) != len(set(values)):
        raise UnsupportedInputError(f"invalid selected cap/floor {label}")
    return values


def resolve_exposure_optionlets(assembly, contracts: tuple[CapFloorContract, ...]) -> Mapping[str, SelectedExposureOptionlets]:
    """Read actual roles and raw term quotes; separate stripping and pricing curves."""
    assembly.assert_sources_unchanged()
    roles = assembly.roles
    pricing = roles["pricing"].selector
    simulation = roles["simulation"].selector
    files = assembly.source_files
    root = ET.fromstring(files["curveConfigFile"].read_bytes())
    run = ET.fromstring(assembly.entrypoint.read_bytes())
    at_par = _use_at_par_coupons_curves(run.find("Setup"))
    market = ET.fromstring(files["simulationFile"].read_bytes()).find("Market")
    vol = require_static_simulation_volatility(market, "CapFloorVolatilities")
    if vol is None or _one(vol, "ReactionToTimeDecay") != "ConstantVariance":
        raise UnsupportedInputError("mixed optionlets require source static ConstantVariance decay")
    currencies = {node.text for node in vol.findall("./Currencies/Currency")}
    result = {}
    for contract in contracts:
        index, currency = contract.index_name, contract.currency
        if index in result:
            continue
        if currency not in currencies:
            raise UnsupportedInputError("source simulation omits cap/floor currency")
        ref = pricing.objects["CapFloorVolatilities"].values.get(currency)
        projection = pricing.objects["IndexForwardingCurves"].values.get(index)
        if (not ref or ref != simulation.objects["CapFloorVolatilities"].values.get(currency)
                or not projection or projection != simulation.objects["IndexForwardingCurves"].values.get(index)
                or len(ref.split("/")) != 3 or ref.split("/")[:2] != ["CapFloorVolatility", currency]):
            raise UnsupportedInputError("selected cap/floor pricing/simulation surface or projection roles differ")
        nodes = [node for node in root.findall("./CapFloorVolatilities/CapFloorVolatility")
                 if node.findtext("CurveId") == ref.rsplit("/", 1)[-1]]
        if len(nodes) != 1:
            raise UnsupportedInputError("selected cap/floor surface is missing or ambiguous")
        node = nodes[0]
        allowed = {"CurveId", "CurveDescription", "VolatilityType", "OutputVolatilityType", "Extrapolation",
                   "InterpolationMethod", "InterpolateOn", "InputType", "TimeInterpolation",
                   "StrikeInterpolation", "IncludeAtm", "DayCounter", "Calendar", "BusinessDayConvention",
                   "Tenors", "Strikes", "IborIndex", "Index", "DiscountCurve", "Currency",
                   "QuoteIncludesIndexName", "SettlementDays", "ONCapSettlementDays",
                   "RateComputationPeriod", "ModelShift", "OutputShift"}
        tags = [item.tag for item in node]
        input_type = _one(node,"InputType",required=False) or "TermVolatilities"
        volatility_type = _one(node,"VolatilityType")
        interpolate_on = ("OptionletVolatilities" if input_type == "OptionletVolatilities" else
                          _one(node,"InterpolateOn",required=False) or "TermVolatilities")
        legacy_cubic = (input_type == "TermVolatilities" and interpolate_on == "TermVolatilities"
            and volatility_type == "Normal" and _one(node,"Extrapolation") == "Linear"
            and (_one(node,"InterpolationMethod",required=False) or "BicubicSpline") == "BicubicSpline")
        if (len(tags) != len(set(tags)) or set(tags) - allowed
                or not (legacy_cubic or input_type == "OptionletVolatilities"
                        or interpolate_on == "OptionletVolatilities")
                or _include_atm(node) or _one(node,"IborIndex",required=False) != index
                and _one(node,"Index",required=False) != index):
            raise UnsupportedInputError("unsupported selected cap/floor source surface configuration")
        strip_ref = capfloor_stripping_discount_reference(root, node, currency)
        if strip_ref not in assembly.available_curves or projection not in assembly.available_curves:
            raise UnsupportedInputError("selected optionlet stripping/forwarding curves are not built")
        if not legacy_cubic:
            surface = _resolve_interpolated_optionlet_surface(
                assembly,node,index=index,currency=currency,contract=contract,
                projection_ref=projection,stripping_ref=strip_ref,at_par=at_par)
            quote_ids = tuple(surface.calibration_input_quote_ids)
            term_dates = tuple(surface.term_expiry_dates)
            result[index] = SelectedExposureOptionlets(
                index,currency,ref,projection,strip_ref,None,quote_ids,"ConstantVariance",
                term_dates,tuple(surface.term_quote_ids),assembly.asof,surface)
            continue
        index_handle = make_index(index, forwarding_curve=assembly.available_curves[projection],
                                  override=contract.index_override)
        expiries = _csv(_one(node,"Tenors"), "expiries")
        strikes = tuple(float(k) for k in _csv(_one(node,"Strikes"), "strikes"))
        if any(not isfinite(k) for k in strikes) or any(b <= a for a,b in zip(strikes,strikes[1:])):
            raise UnsupportedInputError("selected cap/floor strikes must be finite and strictly increasing")
        selection = CapFloorQuoteSelection(_quote_currency(node,index,currency), index, str(index_handle.tenor()),
                                           frozenset(expiries), frozenset(strikes))
        by_coord = {}
        asof = assembly.asof.strftime("%Y%m%d")
        for line in files["marketDataFile"].read_text().splitlines():
            fields = line.partition("#")[0].split()
            if len(fields) == 3 and fields[0] == asof:
                coord = selection.coordinate(fields[1])
                if coord is not None:
                    if coord in by_coord:
                        raise UnsupportedInputError("duplicate selected source optionlet quote coordinate")
                    by_coord[coord] = fields[1]
        selection.validate_quotes(by_coord.values())
        keys = tuple(by_coord[e,k] for e in expiries for k in strikes)
        quotes = _market_quotes(files["marketDataFile"], assembly.asof, set(keys))
        calendar = _calendar(_one(node,"Calendar"))
        convention = _bday(_one(node,"BusinessDayConvention"))
        grid = strip_cubic_normal_optionlets(asof=ql.Date.from_date(assembly.asof),
            calendar=calendar, convention=convention,
            day_counter=_day_counter(_one(node,"DayCounter")), index=index_handle,
            discount_curve=assembly.available_curves[strip_ref], expiries=expiries, strikes=strikes,
            term_vols=tuple(tuple(quotes[by_coord[e,k]] for k in strikes) for e in expiries), at_par=at_par)
        term_dates = tuple(calendar.advance(grid.asof,ql.Period(e),convention).to_date() for e in expiries)
        quote_ids = tuple(tuple((k,by_coord[e,k]) for k in strikes) for e in expiries)
        result[index] = SelectedExposureOptionlets(index,currency,ref,projection,strip_ref,grid,keys,
                                                  "ConstantVariance",term_dates,quote_ids,assembly.asof)
    assembly.assert_sources_unchanged()
    return MappingProxyType(result)
