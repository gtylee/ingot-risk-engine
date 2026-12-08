"""Original cap/floor term-volatility par conversion with coupled rate axes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite,sqrt
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_capfloor import MarketRiskCapFloorValuation
from ingot.adapters.risk_inputs.market_risk_source_identity import assert_market_risk_sources_unchanged
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates
from ingot.conventions.indices import make_index
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True,slots=True)
class MarketRiskCapFloorParResult:
    """Full raw-row/par-column rate and cap-volatility block, from one source."""
    raw_keys: tuple[RiskFactorKey,...]
    par_keys: tuple[RiskFactorKey,...]
    values: tuple[tuple[float,...],...]
    shifts: tuple[ResolvedShift,...]
    par_rates: Mapping[RiskFactorKey,float]
    par_delta_pnl: Mapping[str,Mapping[RiskFactorKey,float]]
    optionlet_dependencies: Mapping[str,tuple[str,str]]
    condition: float
    maximum_linear_residual: float
    source_sha256: Mapping[str,str]


def _helpers(surface,market, *, choices=None):
    """Make native par helper instruments with source term index/discount."""
    index=make_index(surface.index_name,forwarding_curve=market.forwarding_curves[surface.index_name],
                     override=market.index_overrides.get(surface.index_name))
    discount=market.discount_curves[surface.currency]
    result=[]
    for i,shift in enumerate(surface.shifts):
        term=ql.Period(shift.key.coordinate_value("expiry")); strike=float(shift.key.coordinate_value("strike"))
        if choices is None:
            dummy=ql.MakeCapFloor(ql.CapFloor.Cap,term,index,.03)
            kind=ql.CapFloor.Cap if strike>=dummy.atmRate(discount) else ql.CapFloor.Floor
        else:
            kind=choices[i]
        instrument=ql.MakeCapFloor(kind,term,index,strike)
        coupons=tuple(ql.as_floating_rate_coupon(cf) for cf in instrument.floatingLeg())
        if not coupons:
            raise UnsupportedSensitivityError("source par cap/floor helper has no optionlets")
        terms=tuple((c.fixingDate(),float(c.indexFixing()),float(c.accrualPeriod())*float(c.nominal())*
                     float(discount.discount(c.date()))) for c in coupons)
        result.append((kind,strike,instrument,terms))
    return tuple(result),ql.YieldTermStructureHandle(discount)


def _quotes(surface,helpers,discount,vols):
    """Native implied flat normal volatility, with its documented solver bounds."""
    dc=surface.source_grid.day_counter;asof=surface.source_grid.asof
    values=[]
    for kind,strike,instrument,terms in helpers:
        cp=ql.Option.Call if kind==ql.CapFloor.Cap else ql.Option.Put
        target=sum(weight*ql.bachelierBlackFormula(cp,strike,forward,
            surface.volatility(fixing,strike,vols)*sqrt(max(dc.yearFraction(asof,fixing),0.)))
            for fixing,forward,weight in terms)
        # The native utility uses NewtonSafe, 1e-6 x-accuracy and initial
        # guess .01, first [1e-7,.05], then the documented wider bound.
        for lo,hi in ((1e-7,.05),(1e-9,5.)):
            try:
                implied=instrument.impliedVolatility(target,discount,.01,1e-6,100,lo,hi,ql.Normal,0.)
                break
            except RuntimeError:
                continue
        else:
            # Unlike native's final fallback guess, do not silently fabricate
            # an implied quote when both root brackets fail.
            raise UnsupportedSensitivityError("source normal par cap/floor implied-vol solver failed")
        values.append(implied)
    return np.asarray(values)


def build_market_risk_capfloor_par(result:MarketRiskCapFloorValuation)->MarketRiskCapFloorParResult:
    """Build the native triangular rate/optionlet par block, then solve P&L.

    Each cap helper depends only on its own simulated discount/projection
    curves and same-currency optionlet surface. Rates have no optionlet
    dependency, and no disjoint asset family can affect these helper quotes.
    """
    if not isinstance(result,MarketRiskCapFloorValuation):
        raise UnsupportedSensitivityError("source cap/floor raw valuation required")
    aligned=result.aligned; assert_market_risk_sources_unchanged(aligned)
    rate_keys=aligned.jacobian.raw_keys
    if rate_keys!=aligned.jacobian.par_keys:
        raise UnsupportedSensitivityError("mixed optionlet par conversion requires aligned rate axes")
    scope=aligned.scope
    sensi=ET.parse(scope.sensitivity_file).getroot()
    if "OptionletVolatility" in {n.text for n in sensi.findall("./ParConversionExcludes/Type")}:
        raise UnsupportedSensitivityError("source excludes optionlet par conversion")
    regularisation=sensi.findtext("ParConversionMatrixRegularisation","Silent")
    if regularisation not in {"Silent","Warning","Error"}:
        raise UnsupportedSensitivityError("unsupported source par regularisation")
    shift_map={s.key:s for s in result.shifts}
    vol_keys=tuple(s.key for surface in result.surfaces for s in surface.shifts)
    keys=rate_keys+vol_keys;index={key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys) or any(shift_map[k].kind!="absolute" or shift_map[k].scheme!="forward" for k in keys):
        raise UnsupportedSensitivityError("mixed optionlet par axes require unique absolute forward shifts")
    matrix=np.zeros((len(keys),len(keys)),dtype=float)
    n=len(rate_keys);matrix[:n,:n]=aligned.jacobian.values
    par_rates=dict(aligned.par_rates);dependencies={}
    settings=ql.Settings.instance();old_date,old_mode=settings.evaluationDate,ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=ql.Date.from_date(scope.request.context.asof)
        at_par=_coupon_policy(scope.entrypoint,"useAtParCouponsTrades")
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()
        for surface in result.surfaces:
            dependencies[surface.currency]=(surface.currency,surface.index_name)
            needed=tuple(k for k in rate_keys if k.kind=="DISCOUNT_CURVE" and k.qualifier==surface.currency
                         or k.kind=="INDEX_CURVE" and k.qualifier==surface.index_name)
            if not any(k.kind=="DISCOUNT_CURVE" for k in needed) or not any(k.kind=="INDEX_CURVE" for k in needed):
                raise UnsupportedSensitivityError("optionlet par helper discount/projection dependencies absent")
            cols=[index[s.key] for s in surface.shifts]
            states=AlignedRiskStates(aligned,needed)
            base_nodes=dict(result.base_nodes)
            base_vols=surface.scenario_vols(base_nodes)
            helpers,discount=_helpers(surface,states.state(base_nodes).market)
            choices=tuple(h[0] for h in helpers)
            base=_quotes(surface,helpers,discount,base_vols)
            par_rates.update({s.key:float(v) for s,v in zip(surface.shifts,base)})
            for shift in surface.shifts:
                nodes={**base_nodes,shift.key:base_nodes[shift.key]+shift.size}
                shifted=surface.scenario_vols(nodes)
                row=(_quotes(surface,helpers,discount,shifted)-base)/shift.size
                axis=index[shift.key]
                diagonal=cols.index(axis)
                if abs(row[diagonal])<.01:
                    if regularisation=="Error":raise UnsupportedSensitivityError("optionlet par Jacobian diagonal too small")
                    row[diagonal]=.01
                matrix[axis,cols]=row
            for key in needed:
                shift=shift_map[key]
                nodes={**base_nodes,key:base_nodes[key]+shift.size}
                bumped,discount_shifted=_helpers(surface,states.state(nodes).market,choices=choices)
                matrix[index[key],cols]=(_quotes(surface,bumped,discount_shifted,base_vols)-base)/shift.size
    finally:
        settings.evaluationDate=old_date
        (ql.IborCoupon.createAtParCoupons if old_mode else ql.IborCoupon.createIndexedCoupons)()
    condition=float(np.linalg.cond(matrix))
    if not np.isfinite(matrix).all() or not isfinite(condition) or condition>1e10:
        raise UnsupportedSensitivityError("source coupled cap/floor par matrix ill-conditioned")
    steps=np.asarray([shift_map[k].size for k in keys]);pnl={};max_residual=0.
    for trade in result.trades:
        factor_map={f.shift.key:f for f in trade.repricing.factors}
        gradients=np.asarray([factor_map[k].delta_pnl/factor_map[k].target_shift for k in keys])
        solution=np.linalg.solve(matrix,gradients)
        residual=float(np.max(np.abs(matrix@solution-gradients)))
        max_residual=max(max_residual,residual)
        if not np.isfinite(solution).all() or residual>1e-7:
            raise UnsupportedSensitivityError("source cap/floor par linear conversion does not reconcile")
        converted={k:float(v) for k,v in zip(keys,solution*steps)}
        converted.update({k:f.delta_pnl for k,f in factor_map.items() if k not in index})
        pnl[trade.trade_id]=MappingProxyType(converted)
    assert_market_risk_sources_unchanged(aligned)
    return MarketRiskCapFloorParResult(keys,keys,tuple(tuple(float(v) for v in row) for row in matrix),
        tuple(shift_map[k] for k in keys),MappingProxyType(par_rates),MappingProxyType(pnl),
        MappingProxyType(dependencies),condition,max_residual,aligned.source_sha256)
