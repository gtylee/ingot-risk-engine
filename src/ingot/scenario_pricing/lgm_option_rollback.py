"""Native-style local LGM multi-leg continuation for the supported Ibor slice.

Each original exposure scenario provides a fresh discount/projection curve.
The trade's independently calibrated model is applied on its local time axis,
not by treating the cross-asset scenario state as its pricing-model state.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping
from typing import Sequence

import numpy as np
import QuantLib as ql

from ingot.scenario_pricing.lgm_convolution import LgmConvolution
from ingot.scenario_pricing.lgm_fd import LgmFDSolver
from ingot.scenario_pricing.exercise_coupon_fraction import coupon_fraction
from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings, _index_period
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class BermudanOvernightCouponBinding:
    """Explicit compounded-ON geometry for the local Bermudan rollback.

    The scenario identity pins this small coupon book to the ORE path set.
    It is deliberately separate from the daily-grid swap-mark book: option
    rollback prices the entire coupon conditionally on its own LGM event grid.
    """

    coupons: tuple[OvernightPathCoupon, ...]
    index: ql.OvernightIndex
    index_name: str
    observed_fixings: Mapping[tuple[str, date], float]
    scenario_identity: ScenarioIdentity

    def __post_init__(self):
        coupons = tuple(self.coupons)
        history = {(str(name), day): float(value)
                   for (name, day), value in self.observed_fixings.items()}
        if (not coupons or not isinstance(self.index, ql.OvernightIndex)
                or not self.index_name or not isinstance(self.scenario_identity,ScenarioIdentity)
                or any(not isinstance(item, OvernightPathCoupon) for item in coupons)
                or any(item.index != self.index_name for item in coupons)
                or any(not isfinite(value) for value in history.values())):
            raise ValueError("Bermudan overnight binding requires compounded ON coupons and finite source fixings")
        keys = [(item.trade_id, item.leg_no, item.cashflow_no) for item in coupons]
        if len(keys) != len(set(keys)):
            raise ValueError("Bermudan overnight coupon identities must be unique")
        object.__setattr__(self, "coupons", coupons)
        object.__setattr__(self, "observed_fixings", MappingProxyType(history))


def _curve_discount(times, log_nodes, maturity):
    """Native log-linear term-structure query by numeric time, flat fwd tail."""
    index = min(len(times)-2, max(0, int(np.searchsorted(times, maturity, side="right"))-1))
    weight = (maturity-times[index])/(times[index+1]-times[index])
    return np.exp((1-weight)*log_nodes[:, index] + weight*log_nodes[:, index+1])


def _rollback_option_observation(*, flows, valuation, periods, notices, solver,
        model_clock, paths, disc, proj, known_rate, notice_days, mid_coupon,
        notice_calendar, notice_convention, rebates, american_steps_per_year,
        overnight_coupons=(), overnight_fixings=None, overnight_cashflow_ids=()):
    """Shared LGM rollback on one observation, with independent curve queries."""
    american = american_steps_per_year is not None
    model = solver.model
    q = ql.Date.from_date
    qv=q(valuation)
    def time(day):
        return float(model_clock.yearFraction(qv,q(day)))
    if american:
        # Native NumericLgmMultiLegOptionEngine builds a dense numeric
        # grid on the remaining interval, not contractual calendar dates.
        first,last=max(0.,time(notices[0])),time(notices[-1])
        steps=max(1,int((last-first)*american_steps_per_year))
        events=tuple((i,float(t)) for i,t in enumerate(np.linspace(first,last,steps+1)))
    else:
        events=tuple((i,time(d)) for i,d in enumerate(notices) if d>valuation)
    if not events:
        return np.zeros(paths)
    def reduced(t, maturity, state, view):
        maturity=max(t,maturity)
        h=model.H(maturity)
        return view(maturity)[:,None] * np.exp(-h*state[None,:]-.5*model.zeta(t)*h*h)
    active = {i:f for i,f in enumerate(flows) if f.pay_date>valuation}
    overnight_coupons = tuple(c for c in overnight_coupons if c.pay_date > valuation)
    overnight_fixings = overnight_fixings or {}
    limit = {}
    for i,f in active.items():
        cutoff = f.accrual_start
        if american:
            cutoff = f.accrual_end
        elif mid_coupon:
            qcut=notice_calendar.advance(q(f.accrual_end),-notice_days,ql.Days,notice_convention)
            cutoff=date(qcut.year(),qcut.month(),qcut.dayOfMonth())
        limit[i]=time(cutoff)
    overnight_limit = {i: time(c.accrual_start) for i,c in enumerate(overnight_coupons)}
    underlying=np.zeros((paths,solver.size))
    option=np.zeros_like(underlying)
    cached={}
    overnight_cached={}
    completed=set()
    for pos,(event,t) in enumerate(reversed(events)):
        state=solver.state(t)
        provisional=np.zeros_like(underlying)
        for i,f in active.items():
            if (f.trade_id,f.leg_no,f.cashflow_no) in overnight_cashflow_ids:
                continue
            if i in completed or t>limit[i]+1e-13:
                continue
            fraction=coupon_fraction(start=time(f.accrual_start),end=time(f.accrual_end),
                                      notice=t,notice_days=notice_days)
            if i in cached:
                pv=cached[i]
            else:
                payment=time(f.pay_date)
                factor=f.notional*f.accrual*(-1. if f.payer else 1.)
                if f.fixed_rate is not None:
                    rate=f.fixed_rate
                elif f.fixing_date <= valuation:
                    rate=f.gearing * known_rate(f) + f.spread
                else:
                    period=periods[f.cashflow_no]
                    p1=reduced(t,time(period.value_date),state,proj)
                    p2=reduced(t,time(period.maturity_date),state,proj)
                    rate=f.gearing * ((p1/p2-1.)/period.accrual) + f.spread
                pv=factor*rate*reduced(t,payment,state,disc)
            can_estimate = f.fixed_rate is not None or t<=time(f.fixing_date)+1e-13
            if i in cached or can_estimate:
                if fraction<1.-1e-13:
                    cached[i]=pv
                    provisional+=pv*fraction
                else:
                    underlying+=pv
                    cached.pop(i,None)
                    completed.add(i)
            else:
                provisional+=pv*fraction
        for i,coupon in enumerate(overnight_coupons):
            coupon_id=("overnight",i)
            if coupon_id in completed or t>overnight_limit[i]+1e-13:
                continue
            fraction=coupon_fraction(start=time(coupon.accrual_start),
                                      end=time(coupon.accrual_end),
                                      notice=t,notice_days=notice_days)
            if i in overnight_cached:
                pv=overnight_cached[i]
            else:
                payment=time(coupon.pay_date)
                compound=np.ones((paths,solver.size))
                first_future=0
                while (first_future < len(coupon.fixing_dates)
                       and coupon.fixing_dates[first_future] <= valuation):
                    key=(coupon.index,coupon.fixing_dates[first_future])
                    if key not in overnight_fixings:
                        raise ValueError(f"missing source historical Bermudan overnight fixing {key}")
                    known=np.asarray(overnight_fixings[key],dtype=float)
                    if known.ndim==1:
                        known=known[:,None]
                    compound *= 1.0 + known*coupon.weights[first_future]
                    first_future+=1
                for j in range(first_future,len(coupon.weights)):
                    start_date,end_date=coupon.value_dates[j:j+2]
                    start=time(start_date); end=time(end_date)
                    start_lgm=start+max(0.,t-start)
                    end_lgm=end+max(0.,t-start)
                    start_df=reduced(t,start_lgm,state,proj)*(
                        proj(start)[:,None]/proj(start_lgm)[:,None])
                    end_df=reduced(t,end_lgm,state,proj)*(
                        proj(end)[:,None]/proj(end_lgm)[:,None])
                    compound *= start_df/end_df
                rate=coupon.gearing*(compound-1.)/coupon.rate_accrual+coupon.spread
                factor=coupon.notional*coupon.accrual*(-1. if coupon.payer else 1.)
                pv=factor*rate*reduced(t,payment,state,disc)
            can_estimate=t<=time(coupon.fixing_dates[0])+1e-13
            if i in overnight_cached or can_estimate:
                if fraction<1.-1e-13:
                    overnight_cached[i]=pv
                    provisional+=pv*fraction
                else:
                    underlying+=pv
                    overnight_cached.pop(i,None)
                    completed.add(coupon_id)
            else:
                provisional+=pv*fraction
        rebate=0.
        if rebates:
            pay,amount=rebates[event]
            rebate=amount*reduced(t,time(pay),state,disc)
        option=np.maximum(option,underlying+provisional+rebate)
        remaining=len(events)-pos-1
        earlier=events[remaining-1][1] if remaining else 0.
        if t>earlier:
            matrix=solver.rollback_matrix(t,earlier).T
            option=option @ matrix
            underlying=underlying @ matrix
            cached={key:value @ matrix for key,value in cached.items()}
            overnight_cached={key:value @ matrix for key,value in overnight_cached.items()}
            if american and earlier==0.:
                option=solver.collapse(option)
                underlying=solver.collapse(underlying)
                cached={key:solver.collapse(value) for key,value in cached.items()}
    return option[:,0]


def native_lgm_option_continuation(*, bindings: LgmSwapPathBindings, trade_id: str,
        notices: Sequence[date], solver: LgmConvolution | LgmFDSolver, model_clock: ql.DayCounter,
        notice_days: int=0, mid_coupon: bool=False, notice_calendar: ql.Calendar | None=None,
        notice_convention=ql.Unadjusted, rebates: Sequence[tuple[date,float]]=(),
        american_steps_per_year: int | None=None,
        overnight_binding: BermudanOvernightCouponBinding | None=None) -> np.ndarray:
    """Calculate unsigned holder continuation via native Bermudan or American rollback.

    American FD uses a floating numeric exercise grid and broken-coupon ratios;
    Bermudan convolution uses contractual notice dates. Rebates
    are separately dated, signed amounts paid upon a selected exercise. This
    function values the option contract only, not its physical delivered leg
    or its cashflow ledger.
    """
    american = american_steps_per_year is not None
    if american and (type(american_steps_per_year) is not int or american_steps_per_year <= 0
            or not isinstance(solver,LgmFDSolver) or len(notices)!=2 or rebates or notice_days):
        raise ValueError("American FD rollback needs two endpoints, positive grid, zero lag and no fees")
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    asof, currency = dates[0], market.measure_currency
    notices, rebates = tuple(notices), tuple(rebates)
    if (not notices or notices[0] <= asof or any(x>=y for x,y in zip(notices,notices[1:]))
            or (rebates and len(rebates)!=len(notices))
            or any(d<n or not isfinite(v) for n,(d,v) in zip(notices,rebates))
            or (mid_coupon and notice_calendar is None)):
        raise ValueError("invalid ordered exercise notices, rebate or notice calendar")
    flows = tuple(f for f in bindings.cashflows if f.trade_id == trade_id)
    if not flows or any(f.currency != currency for f in flows):
        raise ValueError("native convolution requires bounded same-currency fixed/Ibor flows")
    overnight = ()
    overnight_fixings = {}
    if overnight_binding is not None:
        if overnight_binding.scenario_identity != market.paths.identity:
            raise ValueError("Bermudan overnight binding scenario identity differs from the selected path set")
        if any(c.trade_id != trade_id or c.currency != currency for c in overnight_binding.coupons):
            raise ValueError("Bermudan overnight coupons must match the selected trade and measure currency")
        overnight = overnight_binding.coupons
        overnight_fixings = overnight_binding.observed_fixings
    names = {f.index for f in flows if f.index is not None}
    if overnight_binding is not None:
        names.add(overnight_binding.index_name)
    if len(names)!=1:
        raise ValueError("native convolution requires one explicit underlying index")
    index_name = next(iter(names))
    index = bindings.ibor_indices[index_name]
    if overnight_binding is not None and (
            index_name != overnight_binding.index_name or index != overnight_binding.index):
        raise ValueError("Bermudan overnight index differs from the selected coupon binding")
    projection = market.conditional_projection_curves.get(index_name,
                    market.projection_curves[index_name].curve)
    grid = market.conditional_curve_grid
    if grid is None:
        raise ValueError("native Bermudan requires source moving-curve grid")
    paths = len(market.paths.path_ids)
    result = np.zeros((len(dates),paths))
    on_ids={(c.trade_id,c.leg_no,c.cashflow_no) for c in overnight}
    periods = {f.cashflow_no: _index_period(index,f.fixing_date) for f in flows
               if f.index is not None and f.fixing_date is not None
               and (f.trade_id,f.leg_no,f.cashflow_no) not in on_ids}
    backfills = {}
    for f in flows:
        if f.index is None or (f.trade_id,f.leg_no,f.cashflow_no) in on_ids:
            continue
        key = f.trade_id,f.leg_no,f.cashflow_no
        update = bindings.index_backfills.get(key)
        if update is not None:
            period = update.period
            backfills[key] = market.forward_rate(index_name, update.update_date,
                            period.value_date,period.maturity_date,period.accrual)
    def q(d): return ql.Date.from_date(d)

    for row, valuation in enumerate(dates):
        if valuation >= notices[-1]:
            continue
        qv=q(valuation)
        # ORE local LGM functions query curves by numeric time on the LGM
        # parameterisation clock; the curve node clocks remain separately bound.
        def curve_view(curve, source):
            nodes = market.moving_curve_discount_nodes(currency, valuation, curve=curve)
            clock = source.term_structure.dayCounter()
            node_times = np.array([clock.yearFraction(qv,q(d)) for d in grid.node_dates(valuation)])
            logs = np.log(nodes)
            return lambda maturity: _curve_discount(node_times, logs, maturity)
        disc = curve_view(None,market.discount_curves[currency].curve)
        proj = curve_view(projection,market.projection_curves[index_name].curve)

        row_overnight_fixings=dict(overnight_fixings)
        if overnight:
            previous=dates[row-1] if row else asof
            for coupon in overnight:
                if coupon.pay_date<=valuation:
                    continue
                for fixing_no,fixing_date in enumerate(coupon.fixing_dates):
                    key=(coupon.index,fixing_date)
                    if fixing_date<=asof:
                        if key not in row_overnight_fixings:
                            raise ValueError(f"missing source historical Bermudan overnight fixing {key}")
                    elif previous < fixing_date <= valuation:
                        start_date,end_date=coupon.value_dates[fixing_no:fixing_no+2]
                        tau=coupon.weights[fixing_no]
                        start_df=proj(float(model_clock.yearFraction(qv,q(start_date))))
                        end_df=proj(float(model_clock.yearFraction(qv,q(end_date))))
                        row_overnight_fixings[key]=(start_df/end_df-1.)/tau

        def known_rate(f):
            if f.fixing_date <= asof:
                return bindings.observed_fixings[(index_name,f.fixing_date)]
            if f.fixing_date < valuation:
                key = f.trade_id,f.leg_no,f.cashflow_no
                if key not in backfills:
                    raise ValueError("missing source historical Bermudan fixing")
                return backfills[key][:,None]
            period = periods[f.cashflow_no]
            return market.forward_rate(index_name, valuation, period.value_date,
                period.maturity_date, period.accrual)[:,None]

        result[row] = _rollback_option_observation(
            flows=flows, valuation=valuation, periods=periods, notices=notices,
            solver=solver, model_clock=model_clock, paths=paths,
            disc=disc, proj=proj, known_rate=known_rate, notice_days=notice_days,
            mid_coupon=mid_coupon, notice_calendar=notice_calendar,
            notice_convention=notice_convention, rebates=rebates,
            american_steps_per_year=american_steps_per_year,
            overnight_coupons=overnight, overnight_fixings=row_overnight_fixings,
            overnight_cashflow_ids=on_ids)
    return result


def price_lgm_option_on_curves(*, asof: date, flows, index: ql.IborIndex,
        discount_curve: ql.YieldTermStructure, projection_curve: ql.YieldTermStructure,
        observed_fixings, notices: Sequence[date], solver: LgmConvolution | LgmFDSolver,
        model_clock: ql.DayCounter, american_steps_per_year: int | None = None,
        notice_days: int = 0, mid_coupon: bool = False, notice_calendar: ql.Calendar | None = None,
        notice_convention=ql.Unadjusted, rebates: Sequence[tuple[date,float]] = ()) -> float:
    """Price a source numerical swaption directly on the selected pricing curves.

    The engine shares the native local rollback with the scenario route but
    never samples today's-market curves on a simulation tenor grid.
    """
    flows, notices, rebates = tuple(flows), tuple(notices), tuple(rebates)
    qasof = ql.Date.from_date(asof)
    if (not flows or not notices or notices[0] <= asof
            or any(a >= b for a,b in zip(notices,notices[1:]))
            or any(curve.referenceDate() != qasof for curve in (discount_curve, projection_curve))
            or len({flow.currency for flow in flows}) != 1
            or len({flow.index for flow in flows if flow.index is not None}) != 1):
        raise ValueError("direct numerical swaption requires same-currency priced source curves and future notices")
    if (type(notice_days) is not int or notice_days < 0
            or (mid_coupon and notice_calendar is None)
            or (rebates and len(rebates) != len(notices))
            or any(day < notice or not isfinite(amount) for notice,(day,amount) in zip(notices,rebates))):
        raise ValueError("invalid numerical swaption notice or rebate terms")
    if american_steps_per_year is not None and (
            notice_days or rebates or mid_coupon or len(notices) != 2 or type(american_steps_per_year) is not int
            or american_steps_per_year <= 0 or not isinstance(solver, LgmFDSolver)):
        raise ValueError("direct American FD pricing requires interval and configured step rate")
    periods = {f.cashflow_no: _index_period(index, f.fixing_date) for f in flows if f.index is not None}

    def known_rate(f):
        key = (f.index, f.fixing_date)
        if key not in observed_fixings:
            raise ValueError(f"missing source pricing fixing {key}")
        return float(observed_fixings[key])

    return float(_rollback_option_observation(
        flows=flows, valuation=asof, periods=periods, notices=notices,
        solver=solver, model_clock=model_clock, paths=1,
        disc=lambda t: np.asarray([discount_curve.discount(t)]),
        proj=lambda t: np.asarray([projection_curve.discount(t)]),
        known_rate=known_rate, notice_days=notice_days, mid_coupon=mid_coupon,
        notice_calendar=notice_calendar, notice_convention=notice_convention, rebates=rebates,
        american_steps_per_year=american_steps_per_year)[0])
