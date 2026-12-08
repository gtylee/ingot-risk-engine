"""Original source normal term-vol stripping and simulated optionlet risk nodes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar, _day_counter, _market_quotes, _one, _period
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_capfloor_vol import CapFloorQuoteSelection, capfloor_stripping_discount_reference, _quote_currency
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.risk_inputs.market_risk_fx_volatility import _csv
from ingot.adapters.risk_inputs.ore_cross_currency_dependencies import build_dependencies
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.capfloor.cubic_stripping import CubicOptionletGrid, strip_cubic_normal_optionlets
from ingot.conventions.indices import make_index, resolve_index
from ingot.market.ql_conventions import _bday
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


def _ordered_numbers(value, label):
    values=tuple(float(x) for x in _csv(value,label))
    if not all(map(isfinite,values)) or any(b<=a for a,b in zip(values,values[1:])):
        raise UnsupportedSensitivityError(f"{label} must increase")
    return values


def _flag(node, name, default=False):
    value=node.findtext(name,"true" if default else "false").strip().casefold()
    if value not in {"true","false","y","n","1","0"}:
        raise UnsupportedSensitivityError(f"invalid {name} flag")
    return value in {"true","y","1"}


@dataclass(frozen=True, slots=True)
class OptionletRiskSurface:
    currency: str
    index_name: str
    source_reference: str
    stripping_discount_reference: str
    source_quote_keys: tuple[str, ...]
    source_grid: CubicOptionletGrid
    simulation_dates: tuple[ql.Date, ...]
    simulation_times: tuple[float, ...]
    unadjusted_sim_times: tuple[float, ...]
    simulation_strikes: tuple[float, ...]
    simulation_vols: tuple[tuple[float, ...], ...]
    shifts: tuple[ResolvedShift, ...]
    shift_times: tuple[float, ...]
    shift_strikes: tuple[float, ...]
    base_nodes: Mapping[RiskFactorKey,float]
    reported_shift_overrides: Mapping[RiskFactorKey,float]
    reported_base_overrides: Mapping[RiskFactorKey,float]

    def scenario_vols(self, nodes: Mapping[RiskFactorKey,float]) -> np.ndarray:
        """Apply the native two-dimensional piecewise-linear shift hats."""
        base=np.asarray(self.simulation_vols)
        vols=base.copy()
        nstrike=len(self.shift_strikes)
        for idx,shift in enumerate(self.shifts):
            difference=nodes[shift.key]-self.base_nodes[shift.key]
            if difference==0.: continue
            i,j=divmod(idx,nstrike)
            tw=np.interp(self.unadjusted_sim_times,self.shift_times,[float(i==k) for k in range(len(self.shift_times))])
            kw=np.interp(self.simulation_strikes,self.shift_strikes,[float(j==k) for k in range(nstrike)])
            weight=tw[:,None]*kw[None,:]
            vols+=weight*difference if shift.kind=="absolute" else weight*base*difference/self.base_nodes[shift.key]
        if not np.isfinite(vols).all() or np.any(vols<=0):
            raise UnsupportedSensitivityError("optionlet scenario volatilities must remain finite and positive")
        return vols

    def volatility(self, fixing_date: ql.Date, strike: float, vols: np.ndarray) -> float:
        """ScenarioSimMarket's StrippedOptionletAdapter<LinearFlat,LinearFlat>."""
        t=self.source_grid.day_counter.yearFraction(self.source_grid.asof,fixing_date)
        if t<0 or not isfinite(strike):
            raise UnsupportedSensitivityError("invalid optionlet fixing date or strike")
        row=np.array([np.interp(strike,self.simulation_strikes,values) for values in vols])
        return float(np.interp(t,self.simulation_times,row))


def _source_surface(scope, raw, currency, index_name):
    request=scope.request
    roles=resolve_market_roles(ET.parse(scope.entrypoint).getroot(),request.market_config_file)
    role=roles.get("sensitivity",roles["pricing"])
    ref=role.objects["CapFloorVolatilities"].values.get(currency)
    if not ref or any(roles[r].objects["CapFloorVolatilities"].values.get(currency)!=ref
                     for r in ("pricing","simulation")):
        raise UnsupportedSensitivityError("pricing, simulation and sensitivity cap/floor vol roles differ")
    parts=ref.split("/")
    if len(parts)!=3 or parts[:2]!=["CapFloorVolatility",currency]:
        raise UnsupportedSensitivityError("cap/floor volatility source role/currency mismatch")
    config_root=ET.parse(request.curve_config_file).getroot()
    matches=[row for row in config_root.findall("./CapFloorVolatilities/CapFloorVolatility")
             if row.findtext("CurveId")==parts[-1]]
    if len(matches)!=1:
        raise UnsupportedSensitivityError("selected cap/floor term-volatility curve is missing or ambiguous")
    config=matches[0]
    allowed={"CurveId","CurveDescription","VolatilityType","Extrapolation","InterpolationMethod","InterpolateOn",
             "IncludeAtm","DayCounter","Calendar","BusinessDayConvention","Tenors","Strikes","IborIndex","DiscountCurve","Currency"}
    if (len(set(n.tag for n in config))!=len(config) or set(n.tag for n in config)-allowed
            or _one(config,"VolatilityType")!="Normal" or _one(config,"Extrapolation")!="Linear"
            or (_one(config,"InterpolationMethod",required=False) or "BicubicSpline")!="BicubicSpline"
            or (_one(config,"InterpolateOn",required=False) or "TermVolatilities")!="TermVolatilities"
            or _flag(config,"IncludeAtm") or _one(config,"IborIndex")!=index_name):
        raise UnsupportedSensitivityError("only configured normal bicubic term vols without ATM proxies are supported")
    _quote_currency(config,index_name,currency)
    discount_ref=capfloor_stripping_discount_reference(config_root,config,currency).split("/")
    market=raw.market
    if index_name not in market.forwarding_curves or currency not in market.discount_curves:
        raise UnsupportedSensitivityError("aligned curve universe omits the source cap/floor index/currency")
    if market.provenance[f"discount:{currency}"]["curve_id"]==discount_ref[-1]:
        stripping_discount=market.discount_curves[currency]
    else:
        # The stripping discount curve is explicitly configured and may be
        # distinct from the cross-currency pricing discount. Resolve its own
        # source dependency closure, using raw quotes already in the scope.
        specs={}; pending={discount_ref[-1]}
        while pending:
            resolved=resolve_curve_specs(request,pending)
            if set(resolved)!=pending:
                raise UnsupportedSensitivityError("stripping discount source is not configured")
            specs.update(resolved)
            pending={item.discount_curve_id for item in specs.values() if item.discount_curve_id} - specs.keys()
        curves,_=build_dependencies(request.context.asof,specs,raw.risk_snapshot.quote_values)
        stripping_discount=curves[discount_ref[-1]]
    index=make_index(index_name,forwarding_curve=market.forwarding_curves[index_name],override=market.index_overrides.get(index_name))
    if index.currency().code()!=currency or resolve_index(index_name).overnight:
        raise UnsupportedSensitivityError("cap/floor source index must be a term index in selected currency")
    expiries=_csv(_one(config,"Tenors"),"source term expiries")
    strikes=_ordered_numbers(_one(config,"Strikes"),"source term strikes")
    tenor=str(index.tenor())
    # Share the ordinary source closure's strict decoder. The exact market
    # IDs are retained even if an absolute quote explicitly names its index.
    selection=CapFloorQuoteSelection(currency,index_name,tenor,frozenset(expiries),frozenset(strikes))
    by_coordinate={}
    asof_text=request.context.asof.strftime("%Y%m%d")
    for line in request.market_data_file.read_text(encoding="utf-8").splitlines():
        fields=line.partition("#")[0].split()
        if len(fields)!=3 or fields[0]!=asof_text:
            continue
        coordinate=selection.coordinate(fields[1])
        if coordinate is not None:
            if coordinate in by_coordinate:
                raise UnsupportedSensitivityError("duplicate selected source cap/floor quote coordinate")
            by_coordinate[coordinate]=fields[1]
    selection.validate_quotes(by_coordinate.values())
    keys=tuple(by_coordinate[expiry,strike] for expiry in expiries for strike in strikes)
    actual=_market_quotes(request.market_data_file,request.context.asof,set(keys))
    term_vols=tuple(tuple(actual[keys[i*len(strikes)+j]] for j in range(len(strikes))) for i in range(len(expiries)))
    calendar=_calendar(_one(config,"Calendar")); dc=_day_counter(_one(config,"DayCounter"))
    convention=_bday(_one(config,"BusinessDayConvention"))
    grid=strip_cubic_normal_optionlets(asof=ql.Date.from_date(request.context.asof),calendar=calendar,
        convention=convention,day_counter=dc,index=index,discount_curve=stripping_discount,expiries=expiries,
        strikes=strikes,term_vols=term_vols,at_par=_coupon_policy(scope.entrypoint,"useAtParCouponsCurves"))
    return ref,"/".join(discount_ref),keys,grid,calendar,convention,index


def build_market_risk_optionlet_surface(scope, raw, currency, index_name):
    """Sample the source cubic surface, then create native simulated grid axes."""
    ref,strip_ref,keys,grid,calendar,convention,index=_source_surface(scope,raw,currency,index_name)
    sim=ET.parse(scope.simulation_file).getroot().find("./Market/CapFloorVolatilities")
    if (sim is None or not _flag(sim,"Simulate") or _flag(sim,"AdjustOptionletPillars") or _flag(sim,"UseCapAtm")
            or set(n.tag for n in sim)-{"Simulate","ReactionToTimeDecay","Currencies","Expiries","Strikes",
                                      "AdjustOptionletPillars","UseCapAtm"}
            or currency not in {r.text for r in sim.findall("./Currencies/Currency")}):
        raise UnsupportedSensitivityError("unsupported simulated optionlet surface layout")
    risk=ET.parse(scope.sensitivity_file).getroot()
    if _flag(risk,"UseSpreadedTermStructures"):
        raise UnsupportedSensitivityError("spreaded optionlet risk surface unsupported")
    shifts=[row for row in risk.findall("./CapFloorVolatilities/CapFloorVolatility") if row.get("ccy")==currency]
    if len(shifts)!=1:
        raise UnsupportedSensitivityError("currency optionlet shift data missing or ambiguous")
    row=shifts[0]
    if (set(n.tag for n in row)!={"ShiftType","ShiftSize","ShiftScheme","ShiftExpiries","ShiftStrikes","Index"}
            or len(row)!=6 or _one(row,"Index")!=index_name):
        raise UnsupportedSensitivityError("optionlet shift source index or fields differ")
    kind,scheme,size=_one(row,"ShiftType").casefold(),_one(row,"ShiftScheme").casefold(),float(_one(row,"ShiftSize"))
    if kind!="absolute" or scheme!="forward" or not isfinite(size) or size<=0:
        raise UnsupportedSensitivityError("optionlet risk requires positive absolute forward shifts")
    shift_exp=_csv(_one(row,"ShiftExpiries"),"optionlet shift expiries")
    shift_strikes=_ordered_numbers(_one(row,"ShiftStrikes"),"optionlet shift strikes")
    sim_exp=shift_exp if scope.align_pillars else _csv(_one(sim,"Expiries"),"simulation optionlet expiries")
    sim_strikes=_ordered_numbers(_one(sim,"Strikes"),"simulation optionlet strikes")
    asof,dc=grid.asof,grid.day_counter
    sim_dates=tuple(index.fixingCalendar().adjust(calendar.advance(asof,_period(exp),convention)) for exp in sim_exp)
    sim_times=tuple(dc.yearFraction(asof,d) for d in sim_dates)
    unadjusted=tuple(dc.yearFraction(asof,asof+_period(exp)) for exp in sim_exp)
    shift_times=tuple(dc.yearFraction(asof,asof+_period(exp)) for exp in shift_exp)
    if any(any(b<=a for a,b in zip(xs,xs[1:])) or xs[0]<=0 for xs in (sim_times,unadjusted,shift_times)):
        raise UnsupportedSensitivityError("optionlet expiry grids must increase")
    vols=tuple(tuple(grid.volatility(d,k,extrapolate=True) for k in sim_strikes) for d in sim_dates)
    if any(not isfinite(v) or v<=0 for values in vols for v in values):
        raise UnsupportedSensitivityError("sampled simulated optionlet grid is invalid")
    axes=[]; nodes={}; display_shifts={}; display_bases={}
    # Native storeShiftData uses simulated flattened keys, while scenario
    # descriptions use sensitivity flattened keys. Preserve that display
    # convention separately from the economically meaningful shift axes.
    stored={i*len(sim_strikes)+j:vols[i][j] for i,t in enumerate(unadjusted) for j,k in enumerate(sim_strikes)
            if t in shift_times and k in shift_strikes} if set(shift_times)<=set(unadjusted) and set(shift_strikes)<=set(sim_strikes) else {}
    for i,expiry in enumerate(shift_exp):
        for j,strike in enumerate(shift_strikes):
            label_index=i*len(shift_strikes)+j
            key=RiskFactorKey("OPTIONLET_VOLATILITY",currency,{"expiry":expiry,"strike":f"{strike:g}"})
            axes.append(ResolvedShift(key,OREFactorLabel("OptionletVolatility",currency,label_index),
                BuiltNodeKey(f"optionlet-volatility/{ref}/{expiry}/{strike:g}"),"CapFloorVolatilities",
                "normal_volatility","decimal",currency,"interest_rate",size,kind,scheme))
            nodes[key]=float(np.interp(shift_times[i],sim_times,[np.interp(strike,sim_strikes,v) for v in vols]))
            display_shifts[key]=size if label_index in stored else 0.
            display_bases[key]=stored.get(label_index,0.)
    return OptionletRiskSurface(currency,index_name,ref,strip_ref,keys,grid,sim_dates,sim_times,unadjusted,sim_strikes,vols,
        tuple(axes),shift_times,shift_strikes,MappingProxyType(nodes),MappingProxyType(display_shifts),MappingProxyType(display_bases))
