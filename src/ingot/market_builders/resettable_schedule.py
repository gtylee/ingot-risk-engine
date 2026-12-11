"""Resettable basis schedules and reset dates, independent of trial discount curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class PreparedResettableCoupon:
    """Fixed projection coupons with precomputed FX fixing and value dates."""

    reference_coupon: object
    reset_coupon: object
    fixing_date: date
    value_date: date
    end_date: date


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _coupons(index: ql.IborIndex, schedule: ql.Schedule) -> tuple:
    if isinstance(index, ql.OvernightIndex):
        return tuple(ql.as_overnight_indexed_coupon(cashflow)
                     for cashflow in ql.OvernightLeg([1.0], schedule, index))
    return tuple(ql.as_floating_rate_coupon(cashflow)
                 for cashflow in ql.IborLeg([1.0], schedule, index))


@dataclass(frozen=True, slots=True)
class PreparedResettableSchedules:
    """Resolved spread and FX-reset coupons, which may have different tenors."""

    reference_coupons: tuple
    reset_coupons: tuple[PreparedResettableCoupon, ...]


def prepare_resettable_schedule(
    start_date, maturity_date, coupon_tenor, calendar, fx_calendar, roll,
    settlement_days, reference_index, reset_index,
) -> tuple[PreparedResettableCoupon, ...]:
    """Build one schedule while retaining the resolved IborIndex projections."""
    schedule = ql.Schedule(start_date, maturity_date, coupon_tenor, calendar,
                           roll, roll, ql.DateGeneration.Backward, False)
    reference = _coupons(reference_index, schedule)
    reset = _coupons(reset_index, schedule)
    if (not reference or len(reference) != len(reset)
            or any((left.accrualStartDate(), left.accrualEndDate())
                   != (right.accrualStartDate(), right.accrualEndDate())
                   for left, right in zip(reference, reset))):
        raise ValueError("resettable basis legs have incompatible schedules")
    periods = []
    for left, right in zip(reference, reset):
        start = left.accrualStartDate()
        end = left.accrualEndDate()
        fixing = fx_calendar.advance(start, -settlement_days, ql.Days)
        if fx_calendar.advance(fixing, settlement_days, ql.Days) != start:
            raise ValueError("FX fixing does not resolve to its reset value date")
        periods.append(PreparedResettableCoupon(
            left, right, _date(fixing), _date(start), _date(end),
        ))
    return tuple(periods)


def prepare_resettable_schedules(
    start_date, maturity_date, reference_tenor, reset_tenor, calendar,
    fx_calendar, roll, settlement_days, reference_index, reset_index,
) -> PreparedResettableSchedules:
    """Prepare independent coupon grids; FX resets follow the reset leg."""
    def schedule(tenor):
        return ql.Schedule(start_date, maturity_date, tenor, calendar, roll, roll,
                           ql.DateGeneration.Backward, False)

    reference_coupons = _coupons(reference_index, schedule(reference_tenor))
    reset_coupons = _coupons(reset_index, schedule(reset_tenor))
    if not reference_coupons or not reset_coupons:
        raise ValueError("resettable basis legs have empty schedules")
    periods = []
    for coupon in reset_coupons:
        start = coupon.accrualStartDate()
        end = coupon.accrualEndDate()
        fixing = fx_calendar.advance(start, -settlement_days, ql.Days)
        if fx_calendar.advance(fixing, settlement_days, ql.Days) != start:
            raise ValueError("FX fixing does not resolve to its reset value date")
        periods.append(PreparedResettableCoupon(
            None, coupon, _date(fixing), _date(start), _date(end),
        ))
    return PreparedResettableSchedules(reference_coupons, tuple(periods))


__all__ = ["PreparedResettableCoupon", "PreparedResettableSchedules",
           "prepare_resettable_schedule", "prepare_resettable_schedules"]
