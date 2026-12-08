"""Exact-date fixed/Ibor live swap marks and signed realized coupons on LGM paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.products.bermudan_swaption import BermudanUnderlying, _schedules
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


def _date(d):
    return date(d.year(), d.month(), d.dayOfMonth())


@dataclass(frozen=True, slots=True)
class LiveSwapPaths:
    marks: np.ndarray
    paid_cashflows: np.ndarray


def price_lgm_live_swap_paths(underlying: BermudanUnderlying, market: LgmScenarioMarket, *,
                              historical_fixings: Mapping[date, float]) -> LiveSwapPaths:
    """Value the source live swap, independently of any exercise option leg."""
    u = underlying
    ccy, index_name = u.currency, u.projection_index_id
    if ccy != market.measure_currency or index_name not in market.projection_curves:
        raise ValueError("live swap requires its selected domestic named-index market")
    dates = market.paths.grid.calendar_dates
    asof, count = dates[0], len(market.paths.path_ids)
    date_rows = {day: row for row, day in enumerate(dates)}
    fixed, floating = _schedules(u, allow_resolved=True)
    fixed_leg, float_leg = coupon_legs(build_nonstandard_swap(u, fixed, floating))
    fixed_rates = u.fixed_rates or (u.fixed_rate,) * len(fixed_leg)
    gearings = u.floating_gearings or (1.0,) * len(float_leg)
    spreads = u.floating_spreads or (0.0,) * len(float_leg)
    fixed_sign, float_sign = (-1., 1.) if u.payer else (1., -1.)
    marks, paid = np.zeros((len(dates), count)), np.zeros((len(dates), count))
    # Resolve immutable amounts, payment dates and realized fixing vectors.
    fixed_rows, float_rows = [], []
    for i, coupon in enumerate(fixed_leg):
        payment = _date(coupon.date())
        if payment <= asof:
            continue
        if payment not in date_rows:
            raise ValueError("live swap payment not on contractual event grid")
        amount = u.fixed_notionals[i] * fixed_rates[i] * coupon.accrualPeriod() * fixed_sign
        paid[date_rows[payment]] += amount
        fixed_rows.append((payment, amount))
    for i, coupon in enumerate(float_leg):
        payment = _date(coupon.date())
        if payment <= asof:
            continue
        if payment not in date_rows:
            raise ValueError("live swap payment not on contractual event grid")
        q_fixing = u.index.fixingDate(floating[i])
        fixing = _date(q_fixing)
        value_date = u.index.valueDate(q_fixing)
        end = u.index.maturityDate(value_date)
        period = (_date(value_date), _date(end), u.index.dayCounter().yearFraction(value_date, end))
        if fixing <= asof:
            if fixing not in historical_fixings or not isfinite(historical_fixings[fixing]):
                raise ValueError(f"live swap requires observed historical fixing {fixing}")
            realized = np.full(count, historical_fixings[fixing])
        else:
            if fixing not in date_rows:
                raise ValueError("live swap needs exact contractual fixing date on event grid")
            realized = market.forward_rate(index_name, fixing, *period)
        multiplier = u.floating_notionals[i] * coupon.accrualPeriod() * float_sign
        paid[date_rows[payment]] += multiplier * (gearings[i] * realized + spreads[i])
        float_rows.append((payment, fixing, period, realized, multiplier, gearings[i], spreads[i]))
    for row, valuation in enumerate(dates):
        for payment, amount in fixed_rows:
            if payment > valuation:
                marks[row] += market.cashflow_mark(ccy, amount, valuation, payment)
        for payment, fixing, period, realized, multiplier, gearing, spread in float_rows:
            if payment <= valuation:
                continue
            rate = realized if fixing <= valuation else market.forward_rate(index_name, valuation, *period)
            marks[row] += market.cashflow_mark(ccy, multiplier * (gearing * rate + spread), valuation, payment)
    marks.setflags(write=False)
    paid.setflags(write=False)
    return LiveSwapPaths(marks, paid)
