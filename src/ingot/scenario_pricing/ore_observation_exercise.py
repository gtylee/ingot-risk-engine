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
from ingot.products.bermudan_swaption import BermudanUnderlying, _schedules
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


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
