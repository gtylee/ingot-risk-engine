"""Native-style effective-observation exercise and residual swap marks.

The source contract notice and simulation exercise observation are distinct.
The latter is the first configured observation not earlier than notice;
physical delivery then replaces the option mark by the selected residual swap.
This is separate from the exact-date independent stopping-policy route.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from typing import Sequence

import numpy as np
import QuantLib as ql

from ingot.domain.cashflows import CashflowSpec
from ingot.cashflows.native_path_book import OvernightPathCoupon, _ql_compounded_rate_basis
from ingot.products.bermudan_swaption import BermudanUnderlying, _schedules
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_option_rollback import _curve_discount


def _pydate(day):
    return date(day.year(), day.month(), day.dayOfMonth())


def _qldate(day):
    return ql.Date(day.day, day.month, day.year)


@dataclass(frozen=True, slots=True)
class ObservationExerciseMarks:
    dates: tuple[date, ...]
    notice_dates: tuple[date, ...]
    effective_dates: tuple[date | None, ...]
    exercise_event_by_path: tuple[int, ...]
    marks: np.ndarray


def effective_exercise_rows(dates: Sequence[date], notices: Sequence[date]) -> tuple[int | None, ...]:
    """Apply ORE OptionWrapper's lower_bound valuation-grid rule."""
    dates, notices = tuple(dates), tuple(notices)
    if (not dates or not notices or any(a >= b for a, b in zip(dates, dates[1:]))
            or any(a >= b for a, b in zip(notices, notices[1:])) or notices[0] <= dates[0]):
        raise ValueError("exercise notices must be ordered future dates on a valuation grid")
    rows = tuple(bisect_left(dates, notice) if notice <= dates[-1] else None for notice in notices)
    present = tuple(row for row in rows if row is not None)
    if len(set(present)) != len(present):
        raise ValueError("multiple contractual notices map to one observation; explicit source ordering needed")
    return rows


def apply_observation_exercise(*, dates: Sequence[date], notices: Sequence[date],
                               continuation: np.ndarray, residual_marks: Sequence[np.ndarray],
                               long: bool) -> ObservationExerciseMarks:
    """Compare holder residual marks to live continuation on the effective rows.

    Inputs are unsigned holder option marks (nonnegative continuation before
    exercise) and signed holder underlying marks per event. Short positions
    reverse only the output, not the exercise decision.
    """
    dates, notices = tuple(dates), tuple(notices)
    values = np.array(continuation, dtype=float, copy=True)
    residual = tuple(np.asarray(row, dtype=float) for row in residual_marks)
    if (values.ndim != 2 or values.shape[0] != len(dates) or not values.shape[1]
            or len(residual) != len(notices) or any(row.shape != values.shape for row in residual)
            or not np.isfinite(values).all() or np.any(values < 0)
            or any(not np.isfinite(row).all() for row in residual) or type(long) is not bool):
        raise ValueError("exercise needs aligned nonnegative continuation and signed residual marks")
    rows = effective_exercise_rows(dates, notices)
    selected = np.full(values.shape[1], -1, dtype=int)
    for event, row in enumerate(rows):
        if row is None:
            continue
        # The source continuation pricer excludes dates which have elapsed
        # when the observation rolls beyond contractual exercise.
        intrinsic = residual[event][row]
        decision = (selected < 0) & (intrinsic > 0) & (intrinsic > values[row])
        selected[decision] = event
        values[row:, decision] = residual[event][row:, decision]
    values *= 1.0 if long else -1.0
    values.setflags(write=False)
    return ObservationExerciseMarks(dates, notices, tuple(dates[row] if row is not None else None for row in rows),
                                    tuple(int(value) for value in selected), values)


def compile_observation_swap_flows(underlying: BermudanUnderlying, trade_id: str, *, payer: bool,
                                   cutoff: date | None = None, retain_previous: bool = False
                                   ) -> tuple[CashflowSpec, ...]:
    """Compile exact QL coupon dates and accruals for the ordinary source swap lane.

    ORE's option-engine coupon selection uses start >= contractual notice;
    `Swaption::buildUnderlyingSwaps` retains one preceding coupon per leg for
    the delivered residual instrument, allowing its unsettled amount to remain.
    """
    u = underlying
    fixed, floating = _schedules(u, allow_resolved=True)
    ql_legs = coupon_legs(build_nonstandard_swap(u, fixed, floating, payer=payer))
    rates = u.fixed_rates or (u.fixed_rate,) * len(ql_legs[0])
    gearings = u.floating_gearings or (1.0,) * len(ql_legs[1])
    spreads = u.floating_spreads or (0.0,) * len(ql_legs[1])
    result = []
    for leg_no, leg in enumerate(ql_legs):
        first = 0
        if cutoff is not None:
            first = next((i for i, c in enumerate(leg) if _pydate(c.accrualStartDate()) >= cutoff), len(leg))
            if retain_previous and first > 0:
                first -= 1
        lag = u.fixed_payment_lag if leg_no == 0 else u.floating_payment_lag
        convention = (u.fixed_payment_convention if leg_no == 0
                      else u.floating_payment_convention)
        payment_calendar = ((u.fixed_payment_calendar or fixed.calendar()) if leg_no == 0
                            else (u.floating_payment_calendar or floating.calendar()))
        for i, coupon in enumerate(leg[first:], start=first):
            start, end = map(_pydate, (coupon.accrualStartDate(), coupon.accrualEndDate()))
            payment_date = payment_calendar.advance(
                coupon.date(), lag, ql.Days,
                convention if convention is not None else
                (u.payment_convention if u.payment_convention is not None else ql.Unadjusted))
            pay = _pydate(payment_date)
            spec = dict(trade_id=trade_id, leg_no=leg_no, cashflow_no=i, pay_date=pay,
                        accrual_start=start, accrual_end=end, accrual=float(coupon.accrualPeriod()),
                        notional=float(coupon.nominal()), payer=payer if leg_no == 0 else not payer,
                        currency=u.currency)
            if leg_no == 0:
                spec['fixed_rate'] = rates[i]
            else:
                spec.update(index=u.projection_index_id, gearing=gearings[i], spread=spreads[i],
                            fixing_date=_pydate(u.index.fixingDate(floating[i])))
            result.append(CashflowSpec(**spec))
    return tuple(result)


def compile_observation_swap_overnight_coupons(underlying: BermudanUnderlying,
        floating_flows: Sequence[CashflowSpec], *, trade_id: str) -> tuple[OvernightPathCoupon, ...]:
    """Compile source QL daily observation geometry for compounded ON coupons.

    The source schedule/payment dates come from the same coupon compiler used
    by the term leg. Averaging, lookback, lockout and spread-in-compounding are
    outside this minimal Bermudan binding.
    """
    u=underlying
    if not isinstance(u.index,ql.OvernightIndex) or not floating_flows:
        raise ValueError("Bermudan ON geometry requires a named overnight index and floating coupons")
    rate_basis=_ql_compounded_rate_basis(u.index)
    day_counter=u.floating_day_counter or ql.Actual360()
    result=[]
    for flow in floating_flows:
        start,end,pay=map(_qldate,(flow.accrual_start,flow.accrual_end,flow.pay_date))
        coupon=ql.OvernightIndexedCoupon(pay,flow.notional,start,end,u.index,
            flow.gearing,flow.spread,dayCounter=day_counter)
        fixings,values,weights=tuple(coupon.fixingDates()),tuple(coupon.valueDates()),tuple(coupon.dt())
        if (not fixings or len(values)!=len(weights)+1 or len(fixings)!=len(weights)
                or values[0]!=start or values[-1]!=end
                or any(not u.index.isValidFixingDate(d) for d in fixings)
                or any(u.index.valueDate(f)!=a or u.index.maturityDate(a)!=b
                       or not np.isclose(u.index.dayCounter().yearFraction(a,b),w,rtol=0.,atol=1e-13)
                       for f,a,b,w in zip(fixings,values[:-1],values[1:],weights,strict=True))):
            raise ValueError("Bermudan compounded ON coupon has unsupported daily fixing geometry")
        rate_accrual=(u.index.dayCounter().yearFraction(values[0],values[-1])
                      if rate_basis=="index" else coupon.accrualPeriod())
        result.append(OvernightPathCoupon(trade_id,flow.leg_no,flow.cashflow_no,
            flow.pay_date,flow.accrual_start,flow.accrual_end,float(coupon.accrualPeriod()),
            float(rate_accrual),rate_basis,flow.notional,flow.payer,flow.currency,
            u.projection_index_id,flow.spread,
            tuple(_pydate(d) for d in fixings),tuple(_pydate(d) for d in values),
            tuple(float(w) for w in weights),flow.gearing))
    return tuple(result)


def mark_observation_overnight_coupons(coupons, dates, market, observed_fixings):
    """Mark simple compounded ON coupons with ORE's next-update fixing policy.

    A fixing released between two observation dates is resolved from the next
    observation's moved projection curve and retained in the coupon prefix.
    Only the unresolved suffix is forecast from the current moved curve.
    """
    coupons,dates=tuple(coupons),tuple(dates)
    count=len(market.paths.path_ids)
    marks={trade:np.zeros((len(dates),count)) for trade in dict.fromkeys(c.trade_id for c in coupons)}
    known={}
    for row,valuation in enumerate(dates):
        previous=dates[row-1] if row else dates[0]
        qv=_qldate(valuation)
        for coupon_no,coupon in enumerate(coupons):
            if coupon.pay_date<=valuation:
                continue
            key=(coupon.trade_id,coupon.leg_no,coupon.cashflow_no)
            rates=known.setdefault(key,{})
            for i,fixing in enumerate(coupon.fixing_dates):
                if fixing<=dates[0]:
                    history_key=(coupon.index,fixing)
                    if history_key not in observed_fixings:
                        raise ValueError(f"missing source historical Bermudan overnight fixing {history_key}")
                    rates.setdefault(i,float(observed_fixings[history_key]))
        if row:
            for coupon in coupons:
                if coupon.pay_date<=valuation:
                    continue
                key=(coupon.trade_id,coupon.leg_no,coupon.cashflow_no)
                rates=known[key]
                binding=market.projection_curves.get(coupon.index)
                grid=market.conditional_curve_grid
                if binding is None or grid is None:
                    raise ValueError("Bermudan ON marks require the selected moved projection curve grid")
                projection=market.conditional_projection_curves.get(coupon.index,binding.curve)
                nodes=market.moving_curve_discount_nodes(coupon.currency,valuation,curve=projection)
                clock=binding.curve.term_structure.dayCounter()
                node_times=np.array([clock.yearFraction(qv,_qldate(d)) for d in grid.node_dates(valuation)])
                logs=np.log(nodes)
                view=lambda t,nt=node_times,ln=logs:_curve_discount(nt,ln,t)
                for i,fixing in enumerate(coupon.fixing_dates):
                    if previous < fixing <= valuation and i not in rates:
                        start,end=coupon.value_dates[i:i+2]
                        t1=clock.yearFraction(qv,_qldate(start))
                        t2=clock.yearFraction(qv,_qldate(end))
                        rates[i]=(view(t1)/view(t2)-1.)/coupon.weights[i]
        for coupon in coupons:
            if coupon.pay_date<=valuation:
                continue
            key=(coupon.trade_id,coupon.leg_no,coupon.cashflow_no)
            rates=known[key]
            if coupon.pay_date<=valuation:
                continue
            fixed_count=0
            while fixed_count<len(coupon.fixing_dates) and coupon.fixing_dates[fixed_count]<=valuation:
                if fixed_count not in rates:
                    raise ValueError("Bermudan ON fixing is missing its source update forecast")
                fixed_count+=1
            realized=1.
            for i in range(fixed_count):
                realized=realized*(1.+np.asarray(rates[i])*coupon.weights[i])
            remaining=1.
            if fixed_count<len(coupon.weights):
                binding=market.projection_curves[coupon.index]
                grid=market.conditional_curve_grid
                projection=market.conditional_projection_curves.get(coupon.index,binding.curve)
                nodes=market.moving_curve_discount_nodes(coupon.currency,valuation,curve=projection)
                clock=binding.curve.term_structure.dayCounter()
                node_times=np.array([clock.yearFraction(qv,_qldate(d)) for d in grid.node_dates(valuation)])
                logs=np.log(nodes)
                view=lambda t,nt=node_times,ln=logs:_curve_discount(nt,ln,t)
                start=clock.yearFraction(qv,_qldate(coupon.value_dates[fixed_count]))
                end=clock.yearFraction(qv,_qldate(coupon.value_dates[-1]))
                remaining=view(start)/view(end)
            rate=coupon.gearing*(realized*remaining-1.)/coupon.rate_accrual+coupon.spread
            scale=coupon.notional*coupon.accrual*(-1. if coupon.payer else 1.)
            marks[coupon.trade_id][row]+=market.cashflow_mark(
                coupon.currency,scale*rate,valuation,coupon.pay_date)
    return marks


def normal_option_continuation(underlying_marks: np.ndarray, fixed_annuity: np.ndarray,
                               normal_std_dev: Sequence[float]) -> np.ndarray:
    """Normal Bachelier option PV on the PV-sized payoff, using QL formula."""
    swap, annuity = np.asarray(underlying_marks), np.asarray(fixed_annuity)
    stddev = np.asarray(normal_std_dev)
    if (swap.ndim != 2 or annuity.shape != swap.shape or stddev.shape != (swap.shape[0],)
            or not np.isfinite(swap).all() or not np.isfinite(annuity).all()
            or np.any(annuity < 0) or not np.isfinite(stddev).all() or np.any(stddev < 0)):
        raise ValueError("invalid normal option mark, annuity or variance inputs")
    result = np.empty_like(swap, dtype=float)
    for row in range(swap.shape[0]):
        for path in range(swap.shape[1]):
            sigma_pv = float(annuity[row, path] * stddev[row])
            result[row,path] = (max(float(swap[row,path]),0.0) if sigma_pv <= 0 else
                ql.bachelierBlackFormula(ql.Option.Call, 0.0, float(swap[row,path]), sigma_pv, 1.0))
    return result


def rolled_normal_stddev(surface, *, valuation: date, expiry: date, swap_length: float,
                         decay_mode: str) -> float:
    """ORE DynamicSwaptionVolatilityMatrix's full forward-variance rule."""
    if surface.volatilityType() != ql.Normal or decay_mode not in {"ForwardVariance", "ConstantVariance"}:
        raise ValueError("native observation lane supports explicit normal ATM variance decay only")
    if not isfinite(swap_length) or swap_length <= 0:
        raise ValueError("positive swap length required")
    if valuation >= expiry:
        return 0.0
    start = float(surface.timeFromReference(_qldate(valuation)))
    end = float(surface.timeFromReference(_qldate(expiry)))
    remaining = end - start
    if start < 0 or remaining <= 0:
        raise ValueError("invalid source volatility observation clock")
    if decay_mode == "ConstantVariance":
        return sqrt(float(surface.blackVariance(remaining, swap_length, 0., True)))
    total = float(surface.blackVariance(end, swap_length, 0., True))
    elapsed = float(surface.blackVariance(start, swap_length, 0., True)) if start > 0 else 0.0
    return sqrt(max(total-elapsed, remaining * 1e-6))


def fixed_annuity_paths(flows, market: LgmScenarioMarket, *, until: date) -> np.ndarray:
    """Discount the actual eligible fixed coupon accruals on every alive observation."""
    dates = market.paths.grid.calendar_dates
    values = np.zeros((len(dates), len(market.paths.path_ids)))
    for row, valuation in enumerate(dates):
        if valuation >= until:
            break
        for flow in flows:
            if flow.fixed_rate is not None and flow.pay_date > valuation:
                values[row] += market.cashflow_mark(flow.currency, flow.notional * flow.accrual,
                                                   valuation, flow.pay_date)
    return values
