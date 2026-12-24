"""Original terms cap/floor risk on the shared aligned simulation market."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import fsum, sqrt
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_trade_input import _parse_portfolio
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.market_risk_source_identity import assert_market_risk_sources_unchanged
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, MarketRiskRatesFxTrade, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates, par_risk_trade
from ingot.adapters.risk_inputs.market_risk_capfloor_volatility import OptionletRiskSurface, build_market_risk_optionlet_surface
from ingot.capfloor.contracts import CapFloorContract, CapFloorOptionlet
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain import CapFloorTrade
from ingot.market.contracts import compile_capfloor_contracts
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult, ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True,slots=True)
class MarketRiskCapFloorValuation:
    aligned: MarketRiskRatesFxValuation
    trades: tuple[MarketRiskRatesFxTrade,...]
    surfaces: tuple[OptionletRiskSurface,...]
    shifts: tuple[ResolvedShift,...]
    base_nodes: Mapping[RiskFactorKey,float]
    source_sha256: tuple[tuple[str,str],...]
    scenario_repricing: Mapping[str, RepricingResult] = MappingProxyType({})
    par_complete: bool = False

    @property
    def reported_shift_overrides(self):
        return MappingProxyType({key:value for v in self.surfaces for key,value in v.reported_shift_overrides.items()})

    @property
    def reported_base_overrides(self):
        return MappingProxyType({key:value for v in self.surfaces for key,value in v.reported_base_overrides.items()})


@dataclass(frozen=True,slots=True)
class _Coupon:
    row: CapFloorOptionlet
    fixing: ql.Date
    payment: ql.Date
    forward_start: ql.Date
    forward_end: ql.Date
    index_accrual: float


def _read_contracts(aligned,trade_ids):
    scope=aligned.scope
    setup=_parameters(ET.parse(scope.entrypoint).getroot().find("./Setup"),"Setup")
    portfolio=_safe_input_file(scope.request.input_dir,setup["portfolioFile"],"selected portfolio")
    engine=_safe_input_file(scope.request.input_dir,setup["pricingEnginesFile"],"selected pricing engines")
    controls=dict(scope.sensitivity_controls)
    if _safe_input_file(scope.request.input_dir,controls.get("pricingEnginesFile",setup["pricingEnginesFile"]),"sensitivity engines")!=engine:
        raise UnsupportedSensitivityError("cap/floor pricing and sensitivity engines differ")
    rows=ET.parse(engine).getroot().findall("./Product[@type='CapFloor']")
    if (len(rows)!=1 or rows[0].findtext("Model")!="IborCapModel" or rows[0].findtext("Engine")!="IborCapEngine"
            or rows[0].findall("./ModelParameters/Parameter") or any(n.get("name")!="SensitivityTemplate" for n in rows[0].findall("./EngineParameters/Parameter"))):
        raise UnsupportedSensitivityError("cap/floor risk requires IborCapModel/IborCapEngine")
    source=ET.parse(portfolio).getroot()
    ids=tuple(n.get("id") for n in source.findall("./Trade") if n.findtext("TradeType")=="CapFloor")
    if (not ids or not all(ids) or len(ids)!=len(set(ids)) or trade_ids is not None and
            (not set(trade_ids)<=set(ids) or len(trade_ids)!=len(set(trade_ids)))):
        raise UnsupportedSensitivityError("cap/floor trade IDs must be unique and source-selected")
    selected=_parse_portfolio(portfolio,trade_ids=ids if trade_ids is None else trade_ids)
    if not all(isinstance(t,CapFloorTrade) for t in selected):
        raise UnsupportedSensitivityError("only source caps/floors can enter this risk scope")
    contracts=compile_capfloor_contracts(scope.request.context,selected,index_overrides=aligned.market.market.index_overrides)
    hashes=tuple((str(p),sha256(p.read_bytes()).hexdigest()) for p in (portfolio,engine))
    return contracts,hashes


def _prepare(contract,market,at_par):
    index=make_index(contract.index,override=market.index_overrides.get(contract.index))
    coupons=[]
    for row in contract.optionlets:
        if row.pay_date<=market.asof: continue
        fixing=ql.Date.from_date(row.fixing_date)
        start,end,accrual=ql_ibor_coupon_projection_period(index,fixing,ql.Date.from_date(row.coupon_end),
            fixing_days=contract.fixing_days,at_par=at_par)
        coupons.append(_Coupon(row,fixing,ql.Date.from_date(row.pay_date),start,end,accrual))
    return tuple(coupons)


def _value(contract,coupons,market,surface,vols):
    projection=market.forwarding_curves[contract.index]
    discount=market.discount_curves[contract.currency]
    values=[]
    for coupon in coupons:
        row=coupon.row
        if row.fixing_date<=market.asof:
            fixing=market.fixings.get((contract.index,row.fixing_date))
            if fixing is None:
                if row.fixing_date<market.asof:
                    raise UnsupportedSensitivityError(f"missing source cap/floor fixing {contract.index} {row.fixing_date}")
                fixing=(projection.discount(coupon.forward_start)/projection.discount(coupon.forward_end)-1.)/coupon.index_accrual
            stddev=0.
        else:
            fixing=(projection.discount(coupon.forward_start)/projection.discount(coupon.forward_end)-1.)/coupon.index_accrual
            t=surface.source_grid.day_counter.yearFraction(surface.source_grid.asof,coupon.fixing)
            stddev=surface.volatility(coupon.fixing,(row.strike-row.spread)/row.gearing,vols)*sqrt(t)
        cp=ql.Option.Call if (contract.option_type=="cap")==(row.gearing>0) else ql.Option.Put
        payoff=ql.bachelierBlackFormula(cp,(row.strike-row.spread)/row.gearing,fixing,stddev)
        values.append(contract.position*row.notional*row.coupon_accrual*abs(row.gearing)*payoff*discount.discount(coupon.payment))
    return fsum(values)*fx_spot_conversion_factor(market.fx_spots_asof,contract.currency,market.base_currency)


def reprice_market_risk_capfloor(ore_xml:Path,*,aligned:MarketRiskRatesFxValuation|None=None,
                                 trade_ids:tuple[str,...]|None=None)->MarketRiskCapFloorValuation:
    """Reprice configured source cap/floor raw risk; par-vol conversion separate."""
    entrypoint=Path(ore_xml).resolve()
    if aligned is None:
        root=ET.parse(entrypoint).getroot()
        setup=_parameters(root.find("./Setup"),"Setup")
        case_root=entrypoint.parent.parent if entrypoint.parent.name.casefold()=="input" else entrypoint.parent
        input_dir=(case_root/setup.get("inputPath","Input")).resolve()
        portfolio=_safe_input_file(input_dir,setup.get("portfolioFile",""),"selected portfolio")
        trades=ET.parse(portfolio).getroot().findall("./Trade")
        sensitivity=next((node for node in root.findall("./Analytics/Analytic")
                          if node.get("type")=="sensitivity"),None)
        controls=_parameters(sensitivity,"sensitivity analytic")
        par,_=par_controls(controls)
        capfloor_only=bool(trades) and all(node.findtext("TradeType")=="CapFloor" for node in trades) and not par
        additional_indices=()
        if capfloor_only:
            sensitivity_file=_safe_input_file(
                input_dir,controls.get("sensitivityConfigFile",""),"sensitivity config")
            configured=tuple(dict.fromkeys(
                (node.get("index") or "").strip()
                for node in ET.parse(sensitivity_file).getroot().findall("./IndexCurves/IndexCurve")
                if (node.get("index") or "").strip()))
            currencies={(node.findtext("./CapFloorData/LegData/Currency") or "").strip()
                        for node in trades if node.findtext("TradeType")=="CapFloor"}
            additional_indices=tuple(name for name in configured if resolve_index(name).currency in currencies)
        aligned=reprice_market_risk_rates_fx_scope(
            entrypoint,capfloor_only=capfloor_only,additional_index_names=additional_indices)
    if not isinstance(aligned,MarketRiskRatesFxValuation) or aligned.scope.entrypoint!=entrypoint:
        raise UnsupportedSensitivityError("cap/floor extension needs same source entrypoint")
    assert_market_risk_sources_unchanged(aligned)
    scope=aligned.scope; market=aligned.market.market
    contracts,hashes=_read_contracts(aligned,trade_ids)
    if any(t.index not in market.forwarding_curves or t.currency not in market.discount_curves for t in contracts):
        raise UnsupportedSensitivityError("aligned market omits required cap/floor curve roles")
    for pair in ET.parse(scope.sensitivity_file).getroot().findall("./CrossGammaFilter/Pair"):
        if any(part.strip().startswith("OptionletVolatility") for part in (pair.text or "").split(",")):
            raise UnsupportedSensitivityError("optionlet volatility cross gamma filter unsupported")
    source=build_market_risk_cross_currency_market(entrypoint,scope.request,scope.sensitivity.shifts)
    vols={}
    for t in contracts:
        if t.currency in vols and vols[t.currency].index_name!=t.index:
            raise UnsupportedSensitivityError("multiple optionlet projection roles per currency unsupported")
        if t.currency not in vols:
            vols[t.currency]=build_market_risk_optionlet_surface(scope,source,t.currency,t.index)
    all_shifts=tuple(scope.sensitivity.shifts)+tuple(s for v in vols.values() for s in v.shifts)
    all_nodes={**aligned.base_nodes,**{key:value for v in vols.values() for key,value in v.base_nodes.items()}}
    results=[]; scenario_results={}; at_par=_coupon_policy(entrypoint,"useAtParCouponsTrades")
    for contract in contracts:
        surface=vols[contract.currency]
        strikes={row.strike for row in contract.optionlets}
        if scope.capfloor_only and len(strikes)!=1:
            raise UnsupportedSensitivityError("cap/floor scenario closure requires one source strike per contract")
        contract_strike=next(iter(strikes)) if strikes else 0.0
        coupons=_prepare(contract,market,at_par)
        needed=tuple(s.key for s in scope.sensitivity.shifts if
            (s.key.kind=="DISCOUNT_CURVE" and s.key.qualifier==contract.currency)
            or (s.key.kind=="INDEX_CURVE" and s.key.qualifier==contract.index)
            or (s.key.kind=="FX_SPOT" and (
                not scope.capfloor_only or contract.currency!=market.base_currency
                and frozenset(s.key.qualifier.split("/"))==frozenset((market.base_currency,contract.currency)))))
        states=AlignedRiskStates(aligned,needed)
        trade_shifts=(tuple(s for s in all_shifts if
            (s.key.kind=="OPTIONLET_VOLATILITY" and s.key.qualifier==contract.currency
             and s.key.coordinate_value("strike")==f"{contract_strike:g}") or s.key in needed)
            if scope.capfloor_only else all_shifts)
        trade_nodes={s.key:all_nodes[s.key] for s in trade_shifts}
        trade_keys={s.key for s in trade_shifts}
        trade_cross_pairs=(tuple((left,right) for left,right in scope.sensitivity.cross_pairs
                                 if left in trade_keys and right in trade_keys)
                           if scope.capfloor_only else scope.sensitivity.cross_pairs)
        values={}; vol_cache={}
        def evaluate(nodes):
            vol_coord=tuple(nodes.get(s.key,surface.base_nodes[s.key]) for s in surface.shifts)
            coord=states.coordinates(nodes),vol_coord
            identity=stable_digest((states.identity,contract.trade_id,hashes,coord))
            if coord in values: return ScenarioValuation(values[coord],identity,reused=1)
            if vol_coord not in vol_cache:
                vol_nodes={s.key:nodes.get(s.key,surface.base_nodes[s.key]) for s in surface.shifts}
                vol_cache[vol_coord]=surface.scenario_vols(vol_nodes)
            value=_value(contract,coupons,states.state(nodes).market,surface,vol_cache[vol_coord])
            values[coord]=value
            return ScenarioValuation(value,identity,rebuilt=1)
        raw=reprice_factor_sensitivities(shifts=trade_shifts,base_values=trade_nodes,evaluate=evaluate,
            compute_gamma=scope.sensitivity.compute_gamma,cross_pairs=trade_cross_pairs)
        results.append(par_risk_trade(aligned,contract.trade_id,contract.currency,raw))
        if scope.capfloor_only:
            scenario_shifts=tuple(s for s in all_shifts if
                (s.key.kind in {"DISCOUNT_CURVE","INDEX_CURVE"}
                 and (s.key.kind=="DISCOUNT_CURVE" and s.key.qualifier==contract.currency
                      or s.key.kind=="INDEX_CURVE" and resolve_index(s.key.qualifier).currency==contract.currency))
                or s.key in needed
                or (s.key.kind=="OPTIONLET_VOLATILITY" and s.key.qualifier==contract.currency
                    and s.key.coordinate_value("strike")==f"{contract_strike:g}"))
            scenario_keys={s.key for s in scenario_shifts}
            scenario_nodes={key:all_nodes[key] for key in scenario_keys}
            scenario_state_keys=tuple(key for key in scenario_keys
                                      if key.kind in {"DISCOUNT_CURVE","INDEX_CURVE","FX_SPOT"})
            scenario_states=AlignedRiskStates(aligned,scenario_state_keys)
            scenario_pairs=tuple((left,right) for left,right in scope.sensitivity.cross_pairs
                                 if left in scenario_keys and right in scenario_keys)
            scenario_values={}; scenario_vol_cache={}
            def evaluate_scenario(nodes):
                vol_coord=tuple(nodes.get(s.key,surface.base_nodes[s.key]) for s in surface.shifts)
                coord=scenario_states.coordinates(nodes),vol_coord
                identity=stable_digest((scenario_states.identity,contract.trade_id,hashes,coord))
                if coord in scenario_values:
                    return ScenarioValuation(scenario_values[coord],identity,reused=1)
                if vol_coord not in scenario_vol_cache:
                    vol_nodes={s.key:nodes.get(s.key,surface.base_nodes[s.key]) for s in surface.shifts}
                    scenario_vol_cache[vol_coord]=surface.scenario_vols(vol_nodes)
                value=_value(contract,coupons,scenario_states.state(nodes).market,
                             surface,scenario_vol_cache[vol_coord])
                scenario_values[coord]=value
                return ScenarioValuation(value,identity,rebuilt=1)
            scenario_results[contract.trade_id]=reprice_factor_sensitivities(
                shifts=scenario_shifts,base_values=scenario_nodes,evaluate=evaluate_scenario,
                compute_gamma=scope.sensitivity.compute_gamma,cross_pairs=scenario_pairs)
    assert_market_risk_sources_unchanged(aligned)
    if any(sha256(Path(path).read_bytes()).hexdigest()!=digest for path,digest in hashes):
        raise UnsupportedSensitivityError("cap/floor legal or engine sources changed during repricing")
    return MarketRiskCapFloorValuation(
        aligned,tuple(results),tuple(vols.values()),all_shifts,MappingProxyType(all_nodes),hashes,
        MappingProxyType(scenario_results))


def build_configured_optionlet_surfaces(ore_xml: Path, aligned: MarketRiskRatesFxValuation):
    """Build selected simulation optionlet surfaces even without cap trades."""
    entrypoint = Path(ore_xml).resolve()
    if not isinstance(aligned, MarketRiskRatesFxValuation) or aligned.scope.entrypoint != entrypoint:
        raise UnsupportedSensitivityError("optionlet inventory needs the same selected rate source")
    scope = aligned.scope
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/CapFloorVolatilities")
    if simulation is None:
        return ()
    flag = simulation.findtext("Simulate", "false").strip().casefold()
    if flag not in {"true", "false", "y", "n", "1", "0"}:
        raise UnsupportedSensitivityError("invalid simulated optionlet flag")
    if flag not in {"true", "y", "1"}:
        return ()
    currencies = tuple(dict.fromkeys((node.text or "").strip()
        for node in simulation.findall("./Currencies/Currency") if (node.text or "").strip()))
    if not currencies:
        return ()
    raw = build_market_risk_cross_currency_market(entrypoint, scope.request, scope.sensitivity.shifts)
    risk = ET.parse(scope.sensitivity_file).getroot()
    surfaces = []
    for currency in currencies:
        rows = [row for row in risk.findall("./CapFloorVolatilities/CapFloorVolatility")
                if row.get("ccy") == currency]
        if len(rows) != 1:
            raise UnsupportedSensitivityError(f"optionlet source for {currency} is missing or ambiguous")
        index_name = (rows[0].findtext("Index") or "").strip()
        if not index_name:
            raise UnsupportedSensitivityError(f"optionlet source index for {currency} is missing")
        surfaces.append(build_market_risk_optionlet_surface(scope, raw, currency, index_name))
    assert_market_risk_sources_unchanged(aligned)
    return tuple(surfaces)


def build_configured_optionlet_surfaces(ore_xml: Path, aligned: MarketRiskRatesFxValuation):
    """Build selected simulation surfaces for inventory, independent of trades."""
    entrypoint = Path(ore_xml).resolve()
    if (not isinstance(aligned, MarketRiskRatesFxValuation)
            or aligned.scope.entrypoint != entrypoint):
        raise UnsupportedSensitivityError("optionlet inventory needs the same selected rate source")
    scope = aligned.scope
    simulation = ET.parse(scope.simulation_file).getroot().find("./Market/CapFloorVolatilities")
    if simulation is None:
        return ()
    simulate = simulation.findtext("Simulate", "false").strip().casefold()
    if simulate not in {"true", "false", "y", "n", "1", "0"}:
        raise UnsupportedSensitivityError("invalid simulated optionlet flag")
    if simulate not in {"true", "y", "1"}:
        return ()
    currencies = tuple(dict.fromkeys((node.text or "").strip()
        for node in simulation.findall("./Currencies/Currency") if (node.text or "").strip()))
    if not currencies:
        return ()
    source = build_market_risk_cross_currency_market(
        entrypoint, scope.request, scope.sensitivity.shifts)
    risk = ET.parse(scope.sensitivity_file).getroot()
    surfaces = []
    for currency in currencies:
        rows = [row for row in risk.findall("./CapFloorVolatilities/CapFloorVolatility")
                if row.get("ccy") == currency]
        if len(rows) != 1:
            raise UnsupportedSensitivityError(
                f"selected optionlet source for {currency} is missing or ambiguous")
        index_name = (rows[0].findtext("Index") or "").strip()
        if not index_name:
            raise UnsupportedSensitivityError(f"optionlet source index for {currency} is missing")
        surfaces.append(build_market_risk_optionlet_surface(scope, source, currency, index_name))
    assert_market_risk_sources_unchanged(aligned)
    return tuple(surfaces)
