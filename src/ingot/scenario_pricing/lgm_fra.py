"""FRA and overnight coupon marks on moved LGM scenario curves."""
from __future__ import annotations

from datetime import date
from math import isfinite

import numpy as np
import QuantLib as ql

from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def price_lgm_fra(
    market: LgmScenarioMarket, fixings: LgmIndexFixings,
    *, currency: str, fixing_date: date, payment_date: date,
    accrual: float, notional: float, strike: float, position: int,
) -> np.ndarray:
    """FRA with a named-index forecast and advance settlement."""
    if not (accrual > 0 and notional > 0 and position in {-1, 1}
            and all(isfinite(x) for x in (accrual, notional, strike))):
        raise ValueError("FRA terms need positive accrual/notional and explicit position")
    index = fixings.index
    value = index.valueDate(ql.Date.from_date(fixing_date))
    maturity = index.maturityDate(value)
    index_tau = float(index.dayCounter().yearFraction(value, maturity))
    dates = market.paths.grid.calendar_dates
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    for row, today in enumerate(dates):
        if today >= payment_date:
            break
        rate = fixings.rate(today, fixing_date, pydate(value), pydate(maturity), index_tau)
        denom = 1.0 + accrual * rate
        if np.any(denom <= 0):
            raise ValueError("FRA advance-settlement denominator must be positive")
        amount = position * notional * accrual * (rate - strike) / denom
        result[row] = market.cashflow_mark(currency, amount, today, payment_date)
    return result


def price_lgm_overnight_coupon(
    market: LgmScenarioMarket, fixings: LgmIndexFixings,
    *, currency: str, value_dates: tuple[date, ...], fixing_dates: tuple[date, ...],
    accrual: float, signed_notional: float, gearing: float, spread: float,
    payment_date: date, averaged: bool,
) -> np.ndarray:
    """Native averaged or compounded overnight payoff, zero rate cutoff.

    AverageONIndexedCouponPricer uses Takada log-growth approximation;
    OvernightIndexedCouponPricer instead multiplies daily accrued factors
    by the remaining projection discount ratio. Both consume the same
    source daily schedule and ORE pseudo-fixing backfill.
    """
    if type(averaged) is not bool:
        raise ValueError("overnight averaging policy must be explicit")
    if (len(value_dates) != len(fixing_dates) + 1 or len(fixing_dates) < 1
            or any(b <= a for a, b in zip(value_dates, value_dates[1:]))
            or any(b <= a for a, b in zip(fixing_dates, fixing_dates[1:]))
            or any(f > v for f, v in zip(fixing_dates, value_dates))
            or payment_date < value_dates[-1] or accrual <= 0):
        raise ValueError("overnight coupon dates/accrual are inconsistent")
    dates = market.paths.grid.calendar_dates
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    dc = fixings.index.dayCounter()
    taus = tuple(float(dc.yearFraction(ql.Date.from_date(a), ql.Date.from_date(b)))
                 for a, b in zip(value_dates, value_dates[1:]))
    rate_tau = sum(taus)
    binding = market.projection_curves[fixings.name]
    projection = (market.conditional_projection_curves or {}).get(fixings.name, binding.curve)
    # Past observations can be advanced incrementally across scenario dates.
    realized = np.zeros(len(market.paths.path_ids)) if averaged else np.ones(len(market.paths.path_ids))
    past = 0
    for row, today in enumerate(dates):
        if today >= payment_date:
            break
        while past < len(fixing_dates) and (fixing_dates[past] < today
                or (fixing_dates[past] == today and today in fixings.history)):
            weighted = taus[past] * fixings.backfill(fixing_dates[past])
            if averaged:
                realized += weighted
            else:
                if np.any(1.0 + weighted <= 0):
                    raise ValueError("nonpositive overnight compound factor")
                realized *= 1.0 + weighted
            past += 1
        remaining = np.zeros_like(realized) if averaged else np.ones_like(realized)
        if past < len(fixing_dates):
            start = market.conditional_bond(currency, today, value_dates[past], curve=projection)
            end = market.conditional_bond(currency, today, value_dates[-1], curve=projection)
            ratio = start / end
            remaining = np.log(ratio) if averaged else ratio
        total_growth = realized + remaining if averaged else realized * remaining - 1.0
        rate = gearing * total_growth / rate_tau + spread
        amount = signed_notional * accrual * rate
        result[row] = market.cashflow_mark(currency, amount, today, payment_date)
    return result
