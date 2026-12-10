"""Native-style local LGM multi-leg continuation for the supported Ibor slice.

Each original exposure scenario provides a fresh discount/projection curve.
The trade's independently calibrated model is applied on its local time axis,
not by treating the cross-asset scenario state as its pricing-model state.
"""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Sequence

import numpy as np
import QuantLib as ql

from ingot.scenario_pricing.lgm_convolution import LgmConvolution
from ingot.scenario_pricing.lgm_fd import LgmFDSolver
from ingot.scenario_pricing.exercise_coupon_fraction import coupon_fraction
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings, _index_period


def _curve_discount(times, log_nodes, maturity):
    """Native log-linear term-structure query by numeric time, flat fwd tail."""
    index = min(len(times)-2, max(0, int(np.searchsorted(times, maturity, side="right"))-1))
    weight = (maturity-times[index])/(times[index+1]-times[index])
    return np.exp((1-weight)*log_nodes[:, index] + weight*log_nodes[:, index+1])


def _rollback_option_observation(*, flows, valuation, periods, notices, solver,
        model_clock, paths, disc, proj, known_rate, notice_days, mid_coupon,
        notice_calendar, notice_convention, rebates, american_steps_per_year):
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
    limit = {}
    for i,f in active.items():
        cutoff = f.accrual_start
        if american:
            cutoff = f.accrual_end
        elif mid_coupon:
            qcut=notice_calendar.advance(q(f.accrual_end),-notice_days,ql.Days,notice_convention)
            cutoff=date(qcut.year(),qcut.month(),qcut.dayOfMonth())
        limit[i]=time(cutoff)
    underlying=np.zeros((paths,solver.size))
    option=np.zeros_like(underlying)
    cached={}
    completed=set()
    for pos,(event,t) in enumerate(reversed(events)):
        state=solver.state(t)
        provisional=np.zeros_like(underlying)
        for i,f in active.items():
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
            if american and earlier==0.:
                option=solver.collapse(option)
                underlying=solver.collapse(underlying)
                cached={key:solver.collapse(value) for key,value in cached.items()}
    return option[:,0]


def native_lgm_option_continuation(*, bindings: LgmSwapPathBindings, trade_id: str,
        notices: Sequence[date], solver: LgmConvolution | LgmFDSolver, model_clock: ql.DayCounter,
        notice_days: int=0, mid_coupon: bool=False, notice_calendar: ql.Calendar | None=None,
        notice_convention=ql.Unadjusted, rebates: Sequence[tuple[date,float]]=(),
        american_steps_per_year: int | None=None) -> np.ndarray:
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
    names = {f.index for f in flows if f.index is not None}
    if len(names)!=1:
        raise ValueError("native convolution requires one explicit underlying index")
    index_name = next(iter(names))
    index = bindings.ibor_indices[index_name]
    projection = market.conditional_projection_curves.get(index_name,
                    market.projection_curves[index_name].curve)
    grid = market.conditional_curve_grid
    if grid is None:
        raise ValueError("native Bermudan requires source moving-curve grid")
    paths = len(market.paths.path_ids)
    result = np.zeros((len(dates),paths))
    periods = {f.cashflow_no: _index_period(index,f.fixing_date) for f in flows
               if f.index is not None and f.fixing_date is not None}
    backfills = {}
    for f in flows:
        if f.index is None:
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
            american_steps_per_year=american_steps_per_year)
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
