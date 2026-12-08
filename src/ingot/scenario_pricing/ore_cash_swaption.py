"""Immediate cash-settled swaption values on an ORE observation grid.

Par-yield cash settlement uses the effective forward and fixed-leg day count
to construct a separate annuity. Cash delivery does not leave a residual swap.
This models ex-payment exposure, not the intervening contractual cash ledger.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np
import QuantLib as ql

from ingot.domain.cashflows import CashflowSpec
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.ore_observation_exercise import (
    ObservationExerciseMarks, effective_exercise_rows, normal_option_continuation,
)


def _qdate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def cash_par_yield_annuity_paths(
    flows: Sequence[CashflowSpec], market: LgmScenarioMarket, *,
    fixed_day_counter: ql.DayCounter, underlying_marks: np.ndarray,
    physical_annuity: np.ndarray, until: date,
) -> np.ndarray:
    """ORE BlackMultiLegOptionEngine's ParYieldCurve annuity conditional on paths.

    The effective forward strips the source spread from the fair swap rate;
    the same spread correction applies to the option strike. A cash annuity
    is discounted from the earliest eligible coupon accrual start, not expiry.
    """
    fixed = tuple(f for f in flows if f.fixed_rate is not None)
    floating = tuple(f for f in flows if f.index is not None)
    dates = market.paths.grid.calendar_dates
    shape = (len(dates), len(market.paths.path_ids))
    swap, annuity = np.asarray(underlying_marks), np.asarray(physical_annuity)
    if (not fixed or not floating or len(fixed) + len(floating) != len(flows)
            or swap.shape != shape or annuity.shape != shape
            or not np.isfinite(swap).all() or not np.isfinite(annuity).all()
            or not isinstance(fixed_day_counter, ql.DayCounter)):
        raise ValueError("cash par-yield annuity requires aligned fixed/Ibor swap marks and fixed day count")
    if ({f.currency for f in flows} != {market.measure_currency}
            or len({f.payer for f in fixed}) != 1
            or {f.payer for f in floating} != {not fixed[0].payer}):
        raise ValueError("cash par-yield annuity requires two opposing domestic legs")
    start = min(f.accrual_start for f in flows)
    if start < until:
        raise ValueError("cash par-yield settlement requires a forward-starting eligible coupon schedule")
    result = np.zeros(shape, dtype=float)
    fixed_sign = -1.0 if fixed[0].payer else 1.0
    year_fractions = tuple(fixed_day_counter.yearFraction(
        _qdate(min(start, f.pay_date)), _qdate(f.pay_date)) for f in fixed)
    for row, valuation in enumerate(dates):
        if valuation >= until:
            break
        if np.any(annuity[row] <= 0):
            raise ValueError("cash par-yield annuity requires positive live fixed BPS")
        fixed_pv = sum(market.cashflow_mark(f.currency, f.notional * f.accrual * f.fixed_rate,
                       valuation, f.pay_date) for f in fixed)
        spread_pv = sum(market.cashflow_mark(f.currency, f.notional * f.accrual * f.spread,
                        valuation, f.pay_date) for f in floating)
        forward = (fixed_pv - fixed_sign * swap[row] - spread_pv) / annuity[row]
        if not np.isfinite(forward).all() or np.any(forward <= -1.0):
            raise ValueError("cash settlement forward outside annual-compounding domain")
        # InterestRate(effectiveAtmForward, fixedDayCount, Compounded, Annual).
        annuity_at_start = sum(f.notional * f.accrual * np.power(1.0 + forward, -yf)
                               for f, yf in zip(fixed, year_fractions, strict=True))
        result[row] = annuity_at_start * market.cashflow_mark(market.measure_currency, 1., valuation, start)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("cash par-yield annuity must be finite and nonnegative")
    return result


def cash_european_continuation(
    underlying_marks: np.ndarray, physical_annuity: np.ndarray,
    cash_annuity: np.ndarray, normal_stddev: Sequence[float],
) -> np.ndarray:
    """Price the holder's Bachelier payoff with the selected cash annuity."""
    physical = np.asarray(physical_annuity)
    cash = np.asarray(cash_annuity)
    if cash.shape != physical.shape or not np.isfinite(cash).all() or np.any(cash < 0):
        raise ValueError("invalid cash settlement annuity")
    if np.any((physical == 0) & (cash != 0)):
        raise ValueError("cash annuity requires a live underlying annuity")
    ratio = np.divide(cash, physical, out=np.zeros_like(cash, dtype=float), where=physical > 0)
    return normal_option_continuation(underlying_marks, physical, normal_stddev) * ratio


def apply_cash_observation_exercise(*, dates: Sequence[date], notices: Sequence[date],
                                    payment_dates: Sequence[date], continuation: np.ndarray,
                                    residual_marks: Sequence[np.ndarray], long: bool) -> ObservationExerciseMarks:
    """Report native immediate cash exercise on the observation grid.

    ORE maps each notice to lower_bound(grid), tests the residual holder NPV
    against live continuation, and reports zero option exposure once the
    same-date payment has occurred. Subsequent notices are no longer active
    for exercised paths. No settlement payment is fabricated from a next-grid
    residual mark or a cached previous-observation value.
    """
    dates, notices = tuple(dates), tuple(notices)
    if tuple(payment_dates) != notices:
        raise ValueError("cash observation exercise only represents immediate settlement")
    values = np.array(continuation, dtype=float, copy=True)
    residual = tuple(np.asarray(value, dtype=float) for value in residual_marks)
    if (values.ndim != 2 or values.shape[0] != len(dates) or not values.shape[1]
            or len(residual) != len(notices)
            or any(value.shape != values.shape or not np.isfinite(value).all() for value in residual)
            or not np.isfinite(values).all() or np.any(values < 0)
            or type(long) is not bool):
        raise ValueError("cash exercise requires aligned nonnegative option and signed residual marks")
    rows = effective_exercise_rows(dates, notices)
    if rows[-1] is not None and np.any(values[rows[-1]:] != 0):
        raise ValueError("cash option continuation must be zero after its last notice")
    selected = np.full(values.shape[1], -1, dtype=int)
    for event, row in enumerate(rows):
        if row is None:
            continue
        intrinsic = residual[event][row]
        decision = (selected < 0) & (intrinsic > 0) & (intrinsic > values[row])
        selected[decision] = event
        values[row:, decision] = 0
    values *= 1.0 if long else -1.0
    values.setflags(write=False)
    return ObservationExerciseMarks(dates, notices, tuple(dates[row] if row is not None else None for row in rows),
                                    tuple(int(v) for v in selected), values)
