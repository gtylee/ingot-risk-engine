"""Normal-vol market-engine optionlet marks on a moved LGM curve grid."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Callable

import numpy as np
import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.products.capfloor import CapFloorContract, bachelier_optionlet_unit_value
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def price_lgm_capfloor(contract: CapFloorContract, market: LgmScenarioMarket,
                       fixings: LgmIndexFixings,
                       stddev: Callable[[date, date, float], float]) -> np.ndarray:
    """Reprice an explicit vanilla cap/floor/collar without grid augmentation.

    Uses ORE's at-par Ibor coupon forecast periods before the fixing and
    FixingManager pseudo fixings after it. The supplied normal volatility
    callback selects source strike/time-decay semantics. Marks, not off-grid
    cashflow payment ledgers, are returned in the measure currency.
    """
    if contract.index_name != fixings.name:
        raise ValueError("optionlet contract and fixing index differ")
    dates = market.paths.grid.calendar_dates
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    index = fixings.index
    if contract.fixing_days != index.fixingDays():
        raise ValueError("optionlet coupon fixing lag differs from selected index")
    schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
        ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
        contract.term_convention, contract.schedule_rule, contract.end_of_month)
    coupons = (ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg(
        [contract.notional], schedule, index, contract.day_count, contract.payment_convention,
        [contract.fixing_days], [contract.gearing], [contract.spread], withIndexedCoupons=False))
    specifications = [
        (kind, strike, sign) for kind, strike, sign in (
            (True, contract.cap_strike, 1),
            (False, contract.floor_strike, -1 if contract.cap_strike is not None else 1),
        ) if strike is not None
    ]
    for coupon in coupons:
        fixing, payment = pydate(coupon.fixingDate()), pydate(coupon.date())
        if payment <= dates[0]:
            continue
        begin, end, accrual = ql_ibor_coupon_projection_period(
            index, coupon.fixingDate(), coupon.accrualEndDate(),
            fixing_days=contract.fixing_days, at_par=True,
        )
        for row, today in enumerate(dates):
            if today >= payment:
                break
            rate = fixings.rate(today, fixing, pydate(begin), pydate(end), accrual)
            total = np.zeros_like(rate)
            for call, strike, leg_sign in specifications:
                index_strike = (strike - contract.spread) / contract.gearing
                sigma = (0.0 if today >= fixing else
                         float(stddev(today, fixing, index_strike)))
                if not isfinite(sigma) or sigma < 0:
                    raise ValueError("optionlet normal standard deviation must be finite and nonnegative")
                payoff = bachelier_optionlet_unit_value(
                    contract.gearing * rate + contract.spread,
                    strike, abs(contract.gearing) * sigma, call,
                )
                total += contract.position * leg_sign * contract.notional * coupon.accrualPeriod() * payoff
            result[row] += market.cashflow_mark(contract.currency, total, today, payment)
    return result
