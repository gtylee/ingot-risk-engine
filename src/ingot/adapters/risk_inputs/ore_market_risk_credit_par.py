"""Source-derived CDS par helpers and the coupled rate/credit conversion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    read_credit_risk_source, build_source_hazard, _bool, _required,
)
from ingot.adapters.risk_inputs.ore_credit_risk_nodes import credit_grid, shifted_credit_curve
from ingot.adapters.risk_inputs.ore_market_risk_credit import (
    MarketRiskCreditValuation, reprice_market_risk_credit_scope,
)
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    bump_ore_discount_curve, OREDiscountCurveBump,
)
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class CreditParHelper:
    name: str
    tenor: str
    discount_currency: str
    coupon_period: ql.Period
    settles_accrual: bool
    pays_at_default: bool
    day_count: ql.DayCounter
    maturity: ql.Date


@dataclass(frozen=True, slots=True)
class MarketRiskCreditParResult:
    """Coupled raw-row / par-column axes with source-identified finite differences."""
    raw_keys: tuple[RiskFactorKey,...]
    par_keys: tuple[RiskFactorKey,...]
    values: tuple[tuple[float,...],...]
    shifts: tuple[ResolvedShift,...]
    par_rates: Mapping[RiskFactorKey,float]
    par_delta_pnl: Mapping[str,Mapping[RiskFactorKey,float]]
    credit_discount_dependencies: Mapping[str,str]
    condition: float
    maximum_linear_residual: float
    source_sha256: tuple[tuple[str,str],...]


def _helper_specs(source, entry, credit_shifts):
    par=entry.find("ParConversion")
    if par is None or set(child.tag for child in par)-{"Instruments","SingleCurve","Conventions"}:
        raise UnsupportedInputError("credit par helpers have unsupported controls")
    labels=tuple(s.key.coordinate_value("pillar") for s in credit_shifts)
    if tuple(t.strip() for t in _required(par,"Instruments").split(","))!=("CDS",)*len(labels):
        raise UnsupportedInputError("credit par helper requires CDS instruments")
    if not _bool(_required(par,"SingleCurve")):
        raise UnsupportedInputError("credit par helper requires source single curve")
    ref=_required(par,"Conventions/Convention[@id='CDS']")
    raw=ET.parse(source.paths["conventionsFile"]).getroot()
    nodes=[n for n in raw.findall("CDS") if n.findtext("Id")==ref]
    if len(nodes)!=1:raise UnsupportedInputError("source CDS convention not unique")
    conv=nodes[0]
    dc=day_counter(_required(conv,"DayCounter"))
    # ORE's MakeCreditDefaultSwap uses its fixed WeekendsOnly schedule and
    # ACT/360 inclusive-last convention. Only the selected standard CDS
    # convention is supported; no silently changed date or accrual semantics.
    if _required(conv,"Rule")!="CDS2015" or dc!=ql.Actual360():
        raise UnsupportedInputError("unsupported source CDS helper rule or accrual")
    freq={"Quarterly":"3M","Semiannual":"6M","Annual":"1Y","Monthly":"1M"}.get(
        _required(conv,"Frequency"))
    if freq is None:raise UnsupportedInputError("unsupported source CDS helper coupon frequency")
    currency=_required(entry,"Currency")
    anchor=ql.Date.from_date(source.asof)
    name=entry.attrib["name"]
    return tuple(CreditParHelper(name,t,currency,ql.Period(freq),
         _bool(_required(conv,"SettlesAccrual")),_bool(_required(conv,"PaysAtDefaultTime")),
         dc,ql.cdsMaturity(anchor,ql.Period(t),ql.DateGeneration.CDS2015)) for t in labels)


def _fair_spread(helper,asof,discount,curve,recovery):
    """Native MakeCreditDefaultSwap: zero upfront, explicit trade date."""
    q=ql.Date.from_date(asof)
    settings=ql.Settings.instance();previous=settings.evaluationDate
    try:
        settings.evaluationDate=q
        cal=ql.WeekendsOnly()
        upfront=cal.advance(q,3,ql.Days)
        schedule=ql.Schedule(q,helper.maturity,helper.coupon_period,cal,
                             ql.Following,ql.Unadjusted,ql.DateGeneration.CDS2015,False)
        cds=ql.CreditDefaultSwap(ql.Protection.Buyer,1.,0.,.1,schedule,ql.Following,
            helper.day_count,helper.settles_accrual,helper.pays_at_default,q,upfront,None,
            ql.Actual360(True),True,q,3)
        cds.setPricingEngine(ql.MidPointCdsEngine(ql.DefaultProbabilityTermStructureHandle(curve),
            recovery,ql.YieldTermStructureHandle(discount)))
        return float(cds.fairSpread())
    finally:
        settings.evaluationDate=previous


def build_market_risk_credit_par(
    ore_xml: Path, *, rates: MarketRiskRatesFxValuation | None = None,
    credit: Sequence[MarketRiskCreditValuation] | None = None,
) -> MarketRiskCreditParResult:
    """Extend the validated rate Jacobian by actual source CDS fair-spread rows.

    Credit helper discount curves follow the source sensitivity configuration,
    not the trade's coupon currency. In particular an index CDS can introduce
    foreign discount/projection par risk even with domestic coupon cashflows.
    Only the credit factors used by the priced contracts enter this block;
    unused credit par quotes have zero payoff gradient and are not fabricated.
    """
    source=read_credit_risk_source(ore_xml)
    par,align=par_controls(source.sensitivity_parameters)
    if not par or not align:
        raise UnsupportedInputError("coupled CDS par risk requires selected aligned par sensitivity")
    rates=rates if rates is not None else reprice_market_risk_rates_fx_scope(ore_xml)
    credit=tuple(credit) if credit is not None else reprice_market_risk_credit_scope(ore_xml)
    if (rates.scope.entrypoint.resolve()!=Path(ore_xml).resolve()
            or rates.market.market.asof!=source.asof
            or any(v.source_sha256!=source.source_sha256 for v in credit)
            or {v.pricing.trade_ids[0] for v in credit}!={t.trade_id for t,_ in source.contracts}):
        raise UnsupportedInputError("coupled risk source provenance differs")
    rate_jac=rates.jacobian
    rate_keys=rate_jac.raw_keys
    if (rate_keys!=rate_jac.par_keys or rate_jac.selected_configuration!=source.role.selected_configuration
            or set(rates.par_rates)!=set(rate_keys)):
        raise UnsupportedInputError("coupled rate Jacobian requires matching axes, quotes and market configuration")
    # Compare all resolved raw file hashes, not merely the entrypoint path;
    # a cached rates result must not be reused after any source mutation.
    source_keys = {
        "entrypoint":"ore_xml", "portfolioFile":"portfolio_file",
        "pricingEnginesFile":"pricing_engines_file", "sensitivityFile":"sensitivity_file",
        "simulationFile":"simulation_file", "curveConfigFile":"curve_config_file",
        "conventionsFile":"conventions_file", "marketConfigFile":"market_config_file",
        "marketDataFile":"market_data_file", "fixingDataFile":"fixing_data_file",
    }
    expected = {source_keys[key]:value for key,value in source.source_sha256}
    if dict(rates.source_sha256) != expected:
        raise UnsupportedInputError("coupled rate-source hashes differ")
    rate_shifts={s.key:s for s in rates.scope.sensitivity.shifts if s.key in set(rate_keys)}
    if (set(rate_shifts)!=set(rate_keys) or any(s.kind!="absolute" or s.scheme!="forward"
            for s in rate_shifts.values())):
        raise UnsupportedInputError("coupled par rate factors require explicit absolute forward shifts")
    credit_shifts={}
    for trade in credit:
        for f in trade.pricing.result.factors:
            s=f.shift
            if s.key.kind!="SURVIVAL_PROBABILITY":continue
            if s.key in credit_shifts and credit_shifts[s.key]!=s:
                raise UnsupportedInputError("different credit risk shift templates share a factor")
            credit_shifts[s.key]=s
    if any(s.kind!="absolute" or s.scheme!="forward" for s in credit_shifts.values()):
        raise UnsupportedInputError("coupled par credit factors require absolute forward shifts")
    groups={}
    for s in credit_shifts.values():groups.setdefault(s.key.qualifier,[]).append(s)
    sensitivity=ET.parse(source.paths["sensitivityFile"]).getroot()
    simulation=ET.parse(source.paths["simulationFile"]).getroot()
    grids={};helpers={};dependencies={}
    for name,specs in groups.items():
        entries=[n for n in sensitivity.findall("./CreditCurves/CreditCurve") if n.get("name")==name]
        if len(entries)!=1:raise UnsupportedInputError("source credit par curve not unique")
        entry=entries[0]
        grids[name]=credit_grid(source,name,*build_source_hazard(source,name),simulation=simulation,
                                 config=entry,align=True)
        helpers[name]=_helper_specs(source,entry,specs)
        dependencies[name]=helpers[name][0].discount_currency
        if dependencies[name] not in rates.market.market.discount_curves:
            raise UnsupportedInputError(f"credit par dependency {dependencies[name]} discount curve is absent")
    credit_keys=tuple(credit_shifts)
    keys=rate_keys+credit_keys
    axis={key:i for i,key in enumerate(keys)}
    if len(axis)!=len(keys):raise UnsupportedInputError("coupled par axes overlap")
    matrix=np.zeros((len(keys),len(keys)),dtype=float)
    matrix[:len(rate_keys),:len(rate_keys)]=rate_jac.values
    par_rates=dict(rates.par_rates)
    for name,specs in groups.items():
        grid=grids[name]
        currency=dependencies[name]
        base_discount=rates.market.market.discount_curves[currency]
        base_curve=grid.curve()
        cols=[axis[s.key] for s in specs]
        def quotes(discount,curve):
            return np.asarray([_fair_spread(h,source.asof,discount,curve,grid.recovery)
                               for h in helpers[name]],dtype=float)
        base=quotes(base_discount,base_curve)
        par_rates.update({s.key:float(value) for s,value in zip(specs,base,strict=True)})
        # Credit-to-credit block; independent constituent spread helpers.
        for shift in specs:
            bumped=shifted_credit_curve(grid,specs,{shift.key:shift.size})
            matrix[axis[shift.key],cols]=(quotes(base_discount,bumped)-base)/shift.size
        # Rate-to-credit block, source-declared discount-currency dependency.
        discount_shifts=[rate_shifts[key] for key in rate_keys
                         if key.kind=="DISCOUNT_CURVE" and key.qualifier==currency]
        if not discount_shifts:
            raise UnsupportedInputError("credit par helper dependency has no source discount risk nodes")
        tenors=tuple(s.key.coordinate_value("pillar") for s in discount_shifts)
        for shift in discount_shifts:
            bumped=bump_ore_discount_curve(rates.market,OREDiscountCurveBump(currency,
                shift.key.coordinate_value("pillar"),tenors,shift.size,"absolute","up"))
            discount=bumped.market.discount_curves[currency]
            matrix[axis[shift.key],cols]=(quotes(discount,base_curve)-base)/shift.size
    if not np.isfinite(matrix).all():
        raise UnsupportedInputError("nonfinite source coupled Jacobian")
    condition=float(np.linalg.cond(matrix))
    if not np.isfinite(condition) or condition>1e10:
        raise UnsupportedInputError("source coupled par matrix is singular or ill-conditioned")
    all_shifts={**rate_shifts,**credit_shifts}
    steps=np.asarray([all_shifts[key].size for key in keys])
    pnl={};max_residual=0.
    for trade in credit:
        gradients=np.zeros(len(keys))
        for f in trade.pricing.result.factors:
            if f.shift.key not in axis:
                raise UnsupportedInputError("trade raw risk absent from coupled par axes")
            if not np.isclose(f.target_shift,steps[axis[f.shift.key]],rtol=0,atol=1e-14):
                raise UnsupportedInputError("trade raw risk target differs from coupled quote shift")
            gradients[axis[f.shift.key]]=f.delta_pnl/f.target_shift
        solution=np.linalg.solve(matrix,gradients)
        residual=float(np.max(np.abs(matrix@solution-gradients)))
        max_residual=max(max_residual,residual)
        if not np.isfinite(solution).all() or residual>1e-7:
            raise UnsupportedInputError("coupled par linear conversion does not reconcile")
        pnl[trade.pricing.trade_ids[0]]=MappingProxyType(
            {k:float(x) for k,x in zip(keys,solution*steps,strict=True)})
    source.assert_unchanged()
    return MarketRiskCreditParResult(keys,keys,tuple(tuple(float(x) for x in row) for row in matrix),
         tuple(all_shifts[k] for k in keys),MappingProxyType(par_rates),
         MappingProxyType(pnl),MappingProxyType(dependencies),condition,max_residual,source.source_sha256)
