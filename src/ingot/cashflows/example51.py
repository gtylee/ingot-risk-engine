"""Dated Example51 coupons from leg-local fixings and explicit flat curves."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import exp
from collections.abc import Mapping, Sequence

from ingot.adapters.ore_example51 import Example51Leg
from ingot.conventions.daycounts import year_fraction
from .schedules import compile_schedule
from .ql_evaluation import (HistoricalIborCashflow, HistoricalOvernightCashflow,
                            evaluate_historical_ibor, evaluate_historical_eonia)


@dataclass(frozen=True)
class Example51CouponValue:
    trade_id: str
    leg_number: int
    coupon_number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    signed_amount: float
    signed_accrued_amount: float
    signed_npv: float
    settled: bool
    fixing_source: str


def evaluate_example51_leg(
    leg: Example51Leg, *, asof: date,
    global_fixings: Mapping[tuple[str, date], float],
    forward_flat_rate: float, discount_flat_rate: float,
    today_fixing: str, coupon_numbers: Sequence[int] | None = None,
    include_settled_payment: bool = False,
) -> tuple[Example51CouponValue, ...]:
    """Value selected coupons; leg overrides shadow global rates only here."""
    if not isinstance(leg, Example51Leg):
        raise ValueError("Example51Leg required")
    terms = leg.terms
    if terms.index_name == "EUR-EONIA":
        schedule_terms = replace(terms, index_name=None, fixed_rate=0.0)
    else:
        schedule_terms = terms
    coupons = compile_schedule(schedule_terms)
    selected = set(range(1, len(coupons) + 1)) if coupon_numbers is None else set(coupon_numbers)
    if any(not isinstance(n, int) or n < 1 or n > len(coupons) for n in selected):
        raise ValueError("coupon number outside schedule")
    override = dict(leg.historical_overrides)
    index_name = terms.index_name
    history = {day: rate for (name, day), rate in global_fixings.items() if name == index_name}
    history.update(override)
    sign = -1 if terms.payer else 1
    result = []
    for coupon in coupons:
        if coupon.number not in selected:
            continue
        start, end, payment = coupon.accrual_start, coupon.accrual_end, coupon.payment_date
        settled = payment < asof or (payment == asof and not include_settled_payment)
        if index_name is None:
            amount = coupon.signed_amount()
            accrued = (amount * year_fraction(terms.day_count, start, min(asof, end)) /
                       coupon.coupon_accrual if start < asof < end else 0.0)
            npv = 0.0 if settled else amount * exp(-discount_flat_rate * (payment - asof).days / 365)
            source = "fixed"
        elif index_name == "EUR-EURIBOR-6M":
            cashflow = HistoricalIborCashflow(index_name, start, end, payment,
                                              terms.notional, "Actual/360", spread=terms.spread)
            value = evaluate_historical_ibor(cashflow, asof=asof, historical_fixings=history,
                                             forward_flat_rate=forward_flat_rate,
                                             discount_flat_rate=discount_flat_rate,
                                             today_fixing=today_fixing,
                                             include_settled_payment=include_settled_payment)
            amount, npv = sign * value.amount, sign * value.npv
            accrued = sign * value.accrued_amount
            source = "override" if value.fixing_date in override else (
                "global" if value.fixing_date in history else "projected")
        else:
            cashflow = HistoricalOvernightCashflow(start, end, payment, terms.notional, terms.spread)
            value = evaluate_historical_eonia(cashflow, asof=asof,
                                              historical_fixings=history,
                                              forward_flat_rate=forward_flat_rate,
                                              discount_flat_rate=discount_flat_rate,
                                              today_fixing=today_fixing,
                                              include_settled_payment=include_settled_payment)
            amount, accrued, npv = sign * value.amount, sign * value.accrued_amount, sign * value.npv
            source = "override" if any(day in override for day in value.fixing_dates) else (
                "global" if any(day in history for day in value.fixing_dates) else "projected")
        result.append(Example51CouponValue(leg.trade_id, leg.leg_number, coupon.number,
                                           start, end, payment, amount, accrued,
                                           npv, settled, source))
    return tuple(result)
