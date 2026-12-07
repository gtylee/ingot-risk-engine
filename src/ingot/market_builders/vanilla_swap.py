"""Reusable vanilla-swap valuation primitives for configured market builders."""
from __future__ import annotations

from math import isfinite

import QuantLib as ql


def par_swap_rate(
    *, asof: ql.Date, tenor: ql.Period, calendar: ql.Calendar,
    index: ql.IborIndex, discount: ql.YieldTermStructure,
    fixed_frequency: ql.Period, fixed_convention: int,
    fixed_day_counter: ql.DayCounter,
) -> tuple[float, ql.Date]:
    """Return the floating-indexed par rate and latest payment date.

    Inputs are resolved market conventions and curves. This kernel has no
    knowledge of XML, currencies, curve roles, or quote identifiers.
    """
    ref_date = calendar.adjust(asof)
    fixing_date = index.fixingCalendar().adjust(ref_date, ql.Following)
    start_date = index.valueDate(fixing_date)
    end_date = start_date + tenor
    fixed_schedule = ql.Schedule(
        start_date, end_date, fixed_frequency, calendar,
        fixed_convention, fixed_convention, ql.DateGeneration.Backward, False,
    )
    float_convention = index.businessDayConvention()
    floating_schedule = ql.Schedule(
        start_date, end_date, index.tenor(), calendar,
        float_convention, float_convention, ql.DateGeneration.Backward,
        index.endOfMonth(),
    )
    swap = ql.VanillaSwap(
        ql.VanillaSwap.Payer, 1.0, fixed_schedule, 0.0, fixed_day_counter,
        floating_schedule, index, 0.0, index.dayCounter(), None, None,
    )
    swap.setPricingEngine(ql.DiscountingSwapEngine(
        ql.YieldTermStructureHandle(discount), False))
    rate = float(swap.fairRate())
    if not isfinite(rate):
        raise ArithmeticError("par vanilla-swap rate is nonfinite")
    return rate, max(swap.maturityDate(), floating_schedule[-1])


def swap_pillar_date(
    *, asof: ql.Date, tenor: ql.Period, calendar: ql.Calendar,
    index: ql.IborIndex, fixed_frequency: ql.Period, fixed_convention: int,
) -> ql.Date:
    """Return the latest configured fixed/floating payment date for a swap."""
    ref_date = calendar.adjust(asof)
    fixing_date = index.fixingCalendar().adjust(ref_date, ql.Following)
    start_date = index.valueDate(fixing_date)
    end_date = start_date + tenor
    fixed_schedule = ql.Schedule(
        start_date, end_date, fixed_frequency, calendar,
        fixed_convention, fixed_convention, ql.DateGeneration.Backward, False,
    )
    floating_schedule = ql.Schedule(
        start_date, end_date, index.tenor(), calendar,
        index.businessDayConvention(), index.businessDayConvention(),
        ql.DateGeneration.Backward, index.endOfMonth(),
    )
    return max(fixed_schedule[-1], floating_schedule[-1])


__all__ = ["par_swap_rate", "swap_pillar_date"]
