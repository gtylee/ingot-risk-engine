"""Resolve selected, independently stripped per-index static optionlet surfaces."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from typing import Mapping
from types import MappingProxyType
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_capfloor_vol import (CapFloorQuoteSelection, capfloor_stripping_discount_reference,
                                             _include_atm, _quote_currency)
from ingot.adapters.ore_exposure_source import require_static_simulation_volatility
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar, _day_counter, _market_quotes, _one
from ingot.capfloor.cubic_stripping import CubicOptionletGrid, strip_cubic_normal_optionlets
from ingot.capfloor.surface import NormalOptionletSurface
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday
from ingot.products.capfloor import CapFloorContract


@dataclass(frozen=True, slots=True)
class SelectedExposureOptionlets:
    index: str
    currency: str
    reference: str
    projection_reference: str
    stripping_discount_reference: str
    grid: CubicOptionletGrid
    source_quote_keys: tuple[str, ...]
    decay: str
    term_expiry_dates: tuple[date, ...]
    term_quote_ids: tuple[tuple[tuple[float,str], ...], ...]

    def __post_init__(self):
        if self.decay != "ConstantVariance" or not self.source_quote_keys:
            raise UnsupportedInputError("unsupported source optionlet volatility decay or empty quote grid")

    def ordinary_surface(self) -> NormalOptionletSurface:
        """Build a normal source surface on its original term grid/vol clock."""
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
        if not self.grid.asof.to_date() <= today < fixing:
            raise UnsupportedInputError("source optionlet decay requires valuation before fixing")
        t = self.grid.day_counter.yearFraction(ql.Date.from_date(today), ql.Date.from_date(fixing))
        return self.grid.volatility_at_time(t, strike, extrapolate=True) * sqrt(t)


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
        allowed = {"CurveId", "CurveDescription", "VolatilityType", "Extrapolation", "InterpolationMethod",
                   "InterpolateOn", "IncludeAtm", "DayCounter", "Calendar", "BusinessDayConvention",
                   "Tenors", "Strikes", "IborIndex", "DiscountCurve", "Currency"}
        tags = [item.tag for item in node]
        if (len(tags) != len(set(tags)) or set(tags) - allowed or _one(node,"VolatilityType") != "Normal"
                or _one(node,"Extrapolation") != "Linear"
                or (_one(node,"InterpolationMethod",required=False) or "BicubicSpline") != "BicubicSpline"
                or (_one(node,"InterpolateOn",required=False) or "TermVolatilities") != "TermVolatilities"
                or _include_atm(node) or _one(node,"IborIndex") != index):
            raise UnsupportedInputError("mixed exposure requires selected normal bicubic absolute term-vol configuration")
        strip_ref = capfloor_stripping_discount_reference(root, node, currency)
        if strip_ref not in assembly.available_curves or projection not in assembly.available_curves:
            raise UnsupportedInputError("selected optionlet stripping/forwarding curves are not built")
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
                                                  "ConstantVariance",term_dates,quote_ids)
    assembly.assert_sources_unchanged()
    return MappingProxyType(result)
