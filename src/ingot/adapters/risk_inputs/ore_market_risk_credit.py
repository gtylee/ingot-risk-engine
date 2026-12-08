"""Independent source-bound CDS and basket credit MarketRisk node valuation."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import _build_curve_closure
from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    read_credit_risk_source, build_source_hazard, _bool,
)
from ingot.adapters.risk_inputs.ore_credit_risk_nodes import (
    shifts_for, credit_grid, shifted_credit_curve,
)
from ingot.adapters.risk_inputs.ore_market import RawPricingSensitivity, _coupon_policy
from ingot.adapters.risk_inputs.ore_par_instruments import (
    resolve_par_instruments, par_quotes_and_pillars, par_controls,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    build_ore_sensitivity_market, ore_discount_zero_rate,
    bump_ore_discount_curve, OREDiscountCurveBump,
)
from ingot.market_types import BuiltMarket
from ingot.products.cds import price_midpoint_cds
from ingot.market_graph.cache import stable_digest
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.risk_factors import RiskFactorKey
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class MarketRiskCreditValuation:
    """One source CDS trade and its typed node risk; par conversion separate."""
    pricing: RawPricingSensitivity
    ordinary_npv: float
    currency: str
    source_sha256: tuple[tuple[str,str],...]
    par_gap: str | None
    base_nodes: Mapping[RiskFactorKey, float]


def _entry(root,section,tag,attribute,value,required=True):
    nodes=[n for n in root.findall(f"{section}/{tag}") if n.get(attribute)==value]
    if len(nodes)!=1 and (nodes or required):
        raise UnsupportedInputError(f"selected {section}/{value} risk configuration not unique")
    return nodes[0] if nodes else None


def _cross_pairs(shifts,sensitivity):
    pairs=[]
    names={s.key:f"{s.label.ore_type}/{s.label.name}" for s in shifts}
    for a,b in combinations(names,2):
        for item in sensitivity.findall("CrossGammaFilter/Pair"):
            filters=tuple(x.strip() for x in (item.text or "").split(","))
            if len(filters)!=2:raise UnsupportedInputError("invalid credit risk cross gamma filter")
            if ((names[a].startswith(filters[0]) and names[b].startswith(filters[1]))
                    or (names[b].startswith(filters[0]) and names[a].startswith(filters[1]))):
                pairs.append((a,b));break
    return tuple(pairs)


def reprice_market_risk_credit_scope(ore_xml: Path) -> tuple[MarketRiskCreditValuation,...]:
    """Price original single-name and linear underlying-basket CDS only.

    Curves and sensitivities come from the selected raw market. Native-style
    simulation grids use par-helper pillars when configured; already built
    average hazard nodes are bumped independently, not recalibrated quotes.
    Unsupported tranche/option and credit par conversion remain separate.
    """
    source=read_credit_risk_source(ore_xml)
    sensitivity=ET.parse(source.paths["sensitivityFile"]).getroot()
    simulation=ET.parse(source.paths["simulationFile"]).getroot()
    compute_gamma=_bool(sensitivity.findtext("ComputeGamma") or "true")
    if _bool(sensitivity.findtext("UseSpreadedTermStructures") or "false"):
        raise UnsupportedInputError("spreaded credit sensitivity market is outside this scope")
    if sensitivity.find("ParSensiRemoveFixing") is not None:
        raise UnsupportedInputError("unsupported source credit par fixing control")
    par,align=par_controls(source.sensitivity_parameters)
    if not _coupon_policy(ore_xml,"useAtParCouponsCurves"):
        raise UnsupportedInputError("non-default curve coupon policy outside this credit risk scope")
    currency=source.base_currency
    role=source.role.objects["DiscountingCurves"].values
    ref=role[currency]
    curves,blockers,_,_=_build_curve_closure((ref,),source.paths,source.asof,{}, {})
    if blockers or ref not in curves:raise UnsupportedInputError(f"credit discount source unavailable: {blockers}")
    discount=curves[ref]
    source_market=BuiltMarket(source.asof,currency,{currency:discount},{},{},{},{})
    raw_credits={name:build_source_hazard(source,name) for name in sorted(
        {name for contract,_ in source.contracts for name,_ in contract.components})}
    config=_entry(sensitivity,"DiscountCurves","DiscountCurve","ccy",currency)
    result=[]
    for contract,template in source.contracts:
        rate_shifts=shifts_for(config,family="DISCOUNT_CURVE",name=currency,currency=currency,template=template)
        aligned={}
        if align:
            instruments=resolve_par_instruments(source.paths["sensitivityFile"],source.paths["conventionsFile"],
                                                rate_shifts,{})
            _,dates=par_quotes_and_pillars(instruments,source_market,at_par=_coupon_policy(ore_xml,"useAtParCouponsTrades"),value=False)
            aligned={currency:{s.key.coordinate_value("pillar"):dates[s.key] for s in rate_shifts}}
        market=build_ore_sensitivity_market(source.paths["simulationFile"],source_market,
            curve_coupon_mode=_coupon_policy(ore_xml,"useAtParCouponsCurves"),
            aligned_discount_dates=aligned,required_index_names=())
        rate_values={s.key:ore_discount_zero_rate(market,currency,s.key.coordinate_value("pillar")) for s in rate_shifts}
        credit_shifts={};grids={}
        credit_values={}
        for name,_ in contract.components:
            entry=_entry(sensitivity,"CreditCurves","CreditCurve","name",name,required=False)
            grid=credit_grid(source,name,*raw_credits[name],simulation=simulation,config=entry,align=align)
            grids[name]=grid
            if entry is not None:
                specs=shifts_for(entry,family="SURVIVAL_PROBABILITY",name=name,
                                 currency=_entry_currency(entry),template=template)
                credit_shifts[name]=specs
                credit_values.update({s.key:grid.averages[grid.tenors.index(s.key.coordinate_value("pillar"))] for s in specs})
        specs=tuple(rate_shifts)+tuple(s for group in credit_shifts.values() for s in group)
        base={**rate_values,**credit_values}
        fingerprint=stable_digest((source.source_sha256,contract.trade_id,template,
                            tuple((s.key.kind,s.key.qualifier,s.key.coordinate,s.size,s.kind,s.scheme) for s in specs)))
        original=price_midpoint_cds(contract,asof=source.asof,discount=discount,
                                    credit={name:raw_credits[name] for name,_ in contract.components})
        def evaluate(values):
            scenario=market
            for shift in rate_shifts:
                old=base[shift.key];diff=values[shift.key]-old
                if not diff:continue
                if shift.kind=="relative" and old<=0:
                    raise UnsupportedInputError("relative credit-trade discount shift requires positive base zero rate")
                bump=abs(diff)/old if shift.kind=="relative" else abs(diff)
                scenario=bump_ore_discount_curve(scenario,OREDiscountCurveBump(currency,
                    shift.key.coordinate_value("pillar"),tuple(s.key.coordinate_value("pillar") for s in rate_shifts),
                    bump,shift.kind,"up" if diff>0 else "down"))
            credits={}
            for name,grid in grids.items():
                group=credit_shifts.get(name,())
                changes={s.key:values[s.key]-base[s.key] for s in group}
                credits[name]=(shifted_credit_curve(grid,group,changes),grid.recovery)
            npv=price_midpoint_cds(contract,asof=source.asof,
                                    discount=scenario.market.discount_curves[currency],credit=credits)
            return ScenarioValuation(npv,stable_digest((fingerprint,tuple(
                (s.key.kind,s.key.qualifier,s.key.coordinate,values[s.key]) for s in specs))),rebuilt=1)
        sensitivity_result=reprice_factor_sensitivities(shifts=specs,base_values=base,
            compute_gamma=compute_gamma,evaluate=evaluate,cross_pairs=_cross_pairs(specs,sensitivity))
        result.append(MarketRiskCreditValuation(RawPricingSensitivity(source.asof,currency,
                    (contract.trade_id,),sensitivity_result),original,currency,source.source_sha256,
                    "credit and rate par Jacobian conversion not independently reconciled" if par else None,
                    MappingProxyType(dict(base))))
    source.assert_unchanged()
    return tuple(result)


def _entry_currency(entry):
    currency=(entry.findtext("Currency") or "").strip()
    if len(currency)!=3:raise UnsupportedInputError("selected par credit risk currency missing")
    return currency
