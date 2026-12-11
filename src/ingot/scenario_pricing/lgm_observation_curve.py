"""Source moving-curve queries and the native ON observation fixing history."""
from __future__ import annotations

import numpy as np
import QuantLib as ql


def curve_discount(times, log_nodes, maturity):
    """Native log-linear term-structure query by numeric time, flat fwd tail."""
    index = min(len(times)-2, max(0, int(np.searchsorted(times, maturity, side="right"))-1))
    weight = (maturity-times[index])/(times[index+1]-times[index])
    return np.exp((1-weight)*log_nodes[:, index] + weight*log_nodes[:, index+1])


def fixed_curve_knots(grid, asof, clock):
    return grid.moving_geometry(asof, clock).times


def update_overnight_fixing_history(*, history, index_name, index, fixing_dates,
        previous, valuation, date_discount):
    """ORE FixingManager: one current fixing for each required date in [start,end)."""
    required = tuple(d for d in fixing_dates if previous <= d < valuation)
    if not required:
        return
    fixing = index.fixingCalendar().adjust(ql.Date.from_date(valuation), ql.Following)
    for _ in range(15):
        if index.isValidFixingDate(fixing):
            break
        fixing += 1
    else:
        raise ValueError("no valid Bermudan ON fixing at the source scenario update")
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    accrual = index.dayCounter().yearFraction(value, maturity)
    if accrual <= 0:
        raise ValueError("Bermudan ON fixing period must have positive accrual")
    rate = (date_discount(value.to_date()) / date_discount(maturity.to_date()) - 1.) / accrual
    for day in required:
        history[index_name, day] = rate


def overnight_prefix(coupon, valuation, history):
    """Realized prefix; today's fixing is known only if published in history."""
    compound = 1.
    i = 0
    while i < len(coupon.fixing_dates):
        day = coupon.fixing_dates[i]
        key = coupon.index, day
        if day > valuation or (day == valuation and key not in history):
            break
        if key not in history:
            raise ValueError(f"missing source historical Bermudan overnight fixing {key}")
        compound = compound * (1. + np.asarray(history[key]) * coupon.weights[i])
        i += 1
    return compound, i


