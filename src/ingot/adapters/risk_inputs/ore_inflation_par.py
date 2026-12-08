"""Source-derived ZIS/YYS and nominal par helpers on aligned inflation scenarios."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import _text
from ingot.adapters.risk_inputs.ore_inflation_risk_axes import (
    InflationRiskAxes, InflationRiskStates, InflationNodeState,
)
from ingot.adapters.risk_inputs.ore_inflation_risk_config import _shift_node
from ingot.adapters.risk_inputs.ore_inflation_risk_types import SourceInflationRiskMarket
from ingot.adapters.risk_inputs.ore_inflation_risk_valuation import InflationRawTradeRisk
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationCurve
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class InflationParHelper:
    key: RiskFactorKey
    reference: str
    tenor: str
    instrument: str
    discount_currency: str
    convention_id: str
    fixing_calendar: str
    fixing_convention: str
    inflation_calendar: str
    inflation_convention: str
    day_count: str
    observation_lag: str


@dataclass(frozen=True, slots=True)
class InflationParDependency:
    """A source-proven par helper family and its complete raw dependencies."""

    par_keys: tuple[RiskFactorKey, ...]
    raw_keys: tuple[RiskFactorKey, ...]
    proof: str


@dataclass(frozen=True, slots=True)
class InflationParResult:
    """Raw-row / par-column matrix, including actual nominal-to-YY coupling."""

    raw_keys: tuple[RiskFactorKey, ...]
    par_keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]
    shifts: tuple[ResolvedShift, ...]
    par_rates: Mapping[RiskFactorKey, float]
    par_delta_pnl: Mapping[str, Mapping[RiskFactorKey, float]]
    dependencies: tuple[InflationParDependency, ...]
    condition: float
    maximum_linear_residual: float

    def __post_init__(self):
        if (self.raw_keys != self.par_keys or len(set(self.raw_keys)) != len(self.raw_keys)
                or tuple(s.key for s in self.shifts) != self.raw_keys
                or set(self.par_rates) != set(self.par_keys)):
            raise ValueError("inflation par source axes are inconsistent")
        matrix = np.asarray(self.values,dtype=float)
        if matrix.shape != (len(self.raw_keys),len(self.par_keys)) or not np.isfinite(matrix).all():
            raise ValueError("inflation par matrix shape or values are invalid")
        ownership = {k: dep for dep in self.dependencies for k in dep.par_keys}
        if len(ownership)!=sum(len(dep.par_keys) for dep in self.dependencies) or set(ownership)!=set(self.par_keys):
            raise ValueError("inflation par dependency proof does not cover every helper")
        for column,key in enumerate(self.par_keys):
            allowed=set(ownership[key].raw_keys)
            if not allowed <= set(self.raw_keys) or any(
                    matrix[i,column]!=0 for i,raw in enumerate(self.raw_keys) if raw not in allowed):
                raise ValueError("inflation par matrix contains unsupported cross dependencies")
        object.__setattr__(self,"par_rates",MappingProxyType(dict(self.par_rates)))
        object.__setattr__(self,"par_delta_pnl",MappingProxyType(
            {k:MappingProxyType(dict(v)) for k,v in self.par_delta_pnl.items()}))


def _helper_specs(state: SourceInflationRiskMarket, axes: InflationRiskAxes):
    sensitivity = ET.parse(state.source_paths["sensitivity_file"]).getroot()
    conventions = ET.parse(state.source_paths["conventions_file"]).getroot()
    result = []
    for reference, grid in state.inflation_grids.items():
        curve = grid.curve
        family = "ZeroInflationCurve" if curve.kind == "ZC" else "YoYInflationCurve"
        instrument = "ZIS" if curve.kind == "ZC" else "YYS"
        entry = _shift_node(sensitivity,family,curve.index_name)
        par = entry.find("ParConversion")
        if par is None or set(n.tag for n in par)-{"Instruments","SingleCurve","Conventions"}:
            raise UnsupportedInputError("inflation par helper has unsupported explicit discount/control")
        if (_text(par,"SingleCurve").casefold() not in {"true","false","y","n","0","1"}
                or tuple(t.strip() for t in _text(par,"Instruments").split(","))!=(instrument,)*len(grid.tenors)):
            raise UnsupportedInputError("inflation par helper requires source ZIS/YYS instruments")
        conv_ids = [n.text.strip() for n in par.findall("./Conventions/Convention") if n.get("id")==instrument]
        configs = [n for n in conventions.findall("InflationSwap") if len(conv_ids)==1 and n.findtext("Id")==conv_ids[0]]
        if len(configs)!=1:
            raise UnsupportedInputError("inflation par convention is missing or ambiguous")
        conv=configs[0]
        supported={"Id","Index","DayCounter","FixCalendar","FixConvention","ObservationLag",
                   "Interpolated","AdjustInflationObservationDates","InflationCalendar","InflationConvention"}
        if (any(n.tag not in supported for n in conv) or _text(conv,"Index")!=curve.index_name
                or (conv.findtext("Interpolated") or "false").strip().casefold() not in {"false","n","0"}
                or (conv.findtext("AdjustInflationObservationDates") or "false").strip().casefold() not in {"false","n","0"}):
            raise UnsupportedInputError("inflation par conversion requires plain non-interpolated monthly helpers")
        if curve.currency not in state.nominal.market.discount_curves:
            raise UnsupportedInputError("inflation par helper lacks selected nominal discount")
        for key, ref in axes.inflation_references.items():
            if ref!=reference:
                continue
            result.append(InflationParHelper(
                key,reference,key.coordinate_value("tenor"),instrument,curve.currency,conv_ids[0],
                _text(conv,"FixCalendar"),_text(conv,"FixConvention"),
                _text(conv,"InflationCalendar"),_text(conv,"InflationConvention"),
                _text(conv,"DayCounter"),_text(conv,"ObservationLag")))
    return tuple(result)


def _fair_rate(helper: InflationParHelper, curve: InflationCurve, discount):
    """Pinned ORE makeZeroInflationSwap/makeYoyInflationSwap conventions."""
    asof = ql.Date.from_date(curve.asof)
    maturity = asof + ql.Period(helper.tenor)
    lag = ql.Period(helper.observation_lag)
    cal, bdc = _calendar(helper.inflation_calendar), _convention(helper.inflation_convention)
    clock = day_counter(helper.day_count)
    with inflation_fixing_scope(curve.asof, curve.index_name, curve.history) as bare:
        ts = curve.to_quantlib()
        handle = ql.YieldTermStructureHandle(discount)
        swap = index = pricer = None
        try:
            if helper.instrument == "ZIS":
                index = inflation_index(curve.index_name, ql.ZeroInflationTermStructureHandle(ts))
                swap = ql.ZeroCouponInflationSwap(ql.Swap.Payer, 1.0, asof, maturity,
                    cal, bdc, clock, 0.0, index, lag, ql.CPI.Flat)
            elif helper.instrument == "YYS":
                index = ql.YoYInflationIndex(bare,ql.YoYInflationTermStructureHandle(ts))
                fixed = ql.MakeSchedule(asof,maturity,tenor=ql.Period("1Y"),
                    calendar=_calendar(helper.fixing_calendar),convention=_convention(helper.fixing_convention))
                yoy = ql.MakeSchedule(asof,maturity,tenor=ql.Period("1Y"),calendar=cal,convention=bdc)
                swap = ql.YearOnYearInflationSwap(ql.Swap.Payer,1.0,fixed,0.0,clock,yoy,index,
                                                  lag,ql.CPI.Flat,0.0,clock,cal)
                pricer = ql.BlackYoYInflationCouponPricer(ql.YoYOptionletVolatilitySurfaceHandle(),handle)
                ql.setCouponPricer(swap.yoyLeg(),pricer)
            else:
                raise UnsupportedInputError("unknown inflation par helper")
            swap.setPricingEngine(ql.DiscountingSwapEngine(handle))
            return float(swap.fairRate())
        finally:
            # Clear live observer objects before restoring QL evaluation date.
            swap = index = pricer = None


def build_inflation_par_result(
    state: SourceInflationRiskMarket, axes: InflationRiskAxes, trades: tuple[InflationRawTradeRisk, ...],
) -> InflationParResult:
    if not state.aligned_pillars or not state.par_instruments:
        raise UnsupportedInputError("inflation par conversion requires selected aligned source par helpers")
    shifts=tuple(s for s in axes.shifts if s.key.kind!="FX_SPOT")
    if any(s.kind!="absolute" or s.scheme!="forward" for s in shifts):
        raise UnsupportedInputError("inflation par conversion requires absolute forward shift axes")
    keys=tuple(s.key for s in shifts)
    index={key:i for i,key in enumerate(keys)}
    groups={}
    helpers={}
    for helper in state.par_instruments:
        if not isinstance(helper,RateParInstrument):
            raise UnsupportedInputError("inflation nominal par conversion requires DEP/OIS/IRS source helpers")
        key=helper.key
        if key.kind=="DISCOUNT_CURVE":
            if not helper.single_curve:
                raise UnsupportedInputError("inflation discount par helper requires explicit single-curve scope")
            raw=tuple(k for k in keys if k.kind=="DISCOUNT_CURVE" and k.qualifier==key.qualifier)
        else:
            if key.kind!="INDEX_CURVE":
                raise UnsupportedInputError("unknown nominal par helper kind")
            raw=tuple(k for k in keys if (k.kind=="INDEX_CURVE" and k.qualifier==key.qualifier
                      or not helper.single_curve and k.kind=="DISCOUNT_CURVE" and k.qualifier==helper.currency))
        groups.setdefault((raw,"nominal"),[]).append(key)
        helpers[key]=helper
    for helper in _helper_specs(state,axes):
        key=helper.key
        raw=tuple(k for k in keys if axes.inflation_references.get(k)==helper.reference
                  or helper.instrument=="YYS" and k.kind=="DISCOUNT_CURVE"
                  and k.qualifier==helper.discount_currency)
        groups.setdefault((raw,helper.instrument),[]).append(key)
        helpers[key]=helper
    if set(helpers)!=set(keys):
        raise UnsupportedInputError("inflation par helpers do not match the complete source node grid")
    proofs={
        "nominal":"Selected DEP/OIS/IRS consume their explicitly named discount/projection role",
        "ZIS":"Zero coupon inflation swap has one maturity exchange; nominal discount cancels",
        "YYS":"Year-on-year swap helper consumes its named inflation curve and source currency discount curve",
    }
    dependencies=tuple(InflationParDependency(tuple(par),raw,proofs[kind])
                       for (raw,kind),par in groups.items())
    states=InflationRiskStates(state,axes)
    baseline=states.state({})
    policy=state.portfolio.trades[0].market.use_at_par_coupons_trades
    def fair(scenario:InflationNodeState, selected):
        nominal=tuple(helpers[k] for k in selected if isinstance(helpers[k],RateParInstrument))
        rates=par_quotes_and_pillars(nominal,scenario.nominal.market,at_par=policy)[0] if nominal else {}
        for k in selected:
            helper=helpers[k]
            if isinstance(helper,InflationParHelper):
                rates[k]=_fair_rate(helper,scenario.inflation_curves[helper.reference],
                                    scenario.nominal.market.discount_curves[helper.discount_currency])
        return rates
    par_rates=fair(baseline,keys)
    matrix=np.zeros((len(keys),len(keys)),dtype=float)
    for shift in shifts:
        key=shift.key
        affected=tuple(k for dep in dependencies if key in dep.raw_keys for k in dep.par_keys)
        if not affected:
            raise UnsupportedInputError("source raw par axis has no helper dependency")
        scenario=states.state({key:axes.base_nodes[key]+shift.size})
        rates=fair(scenario,affected)
        row=index[key]
        for other in affected:
            matrix[row,index[other]]=(rates[other]-par_rates[other])/shift.size
    condition=float(np.linalg.cond(matrix))
    if not np.isfinite(matrix).all() or not np.isfinite(condition) or condition>1e10:
        raise UnsupportedInputError("inflation par source matrix is singular or ill-conditioned")
    steps=np.asarray([s.size for s in shifts])
    deltas={};max_residual=0.
    for trade in trades:
        raw=np.zeros(len(keys),dtype=float)
        passthrough={}
        for factor in trade.repricing.factors:
            key=factor.shift.key
            if key not in index:
                if key.kind!="FX_SPOT":
                    raise UnsupportedInputError("unexpected non-par inflation payoff dependency")
                passthrough[key]=factor.delta_pnl
                continue
            i=index[key]
            if not np.isclose(factor.target_shift,steps[i],rtol=0,atol=1e-14):
                raise UnsupportedInputError("inflation raw shift differs from configured par axis")
            raw[i]=factor.delta_pnl/factor.target_shift
        solution=np.linalg.solve(matrix,raw)
        residual=float(np.max(np.abs(matrix@solution-raw)))
        max_residual=max(max_residual,residual)
        if residual>1e-7 or not np.isfinite(solution).all():
            raise UnsupportedInputError("inflation coupled par conversion did not reconcile")
        deltas[trade.trade.contract.trade_id]={**{k:float(x) for k,x in zip(keys,solution*steps,strict=True)},
                                               **passthrough}
    return InflationParResult(keys,keys,tuple(tuple(float(x) for x in r) for r in matrix),
                              shifts,par_rates,deltas,dependencies,condition,max_residual)
