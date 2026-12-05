"""Dated EUR ORE swap coupons from configured curves and fixing sources."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import exp, log
from bisect import bisect_left
from hashlib import sha256
import json
import QuantLib as ql
from collections.abc import Mapping, Sequence

from ingot.adapters.ore_swap_portfolio import OreSwapLegSpec
from ingot.conventions.daycounts import day_counter
from .schedules import compile_schedule
from .ql_evaluation import (HistoricalIborCashflow, HistoricalOvernightCashflow,
                            DatedDiscountCurveInput, evaluate_historical_ibor,
                            evaluate_historical_eonia)


@dataclass(frozen=True)
class DatedSwapCouponValue:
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
    discount_source_identity: str
    forward_source_identity: str
    coupon_rate: float
    accrual_fraction: float
    notional: float
    fixing_date: date | None
    fixing_value: float | None
    discount_factor: float | None
    overnight_fixing_dates: tuple[date, ...] = ()
    overnight_fixing_values: tuple[float, ...] = ()
    currency: str = "EUR"
    flow_type: str = "Interest"
    native_overnight_accrued_amount: float | None = None


def _discount(curve: DatedDiscountCurveInput, day: date) -> float:
    if day < curve.reference_date:
        raise ValueError("cannot discount before curve reference date")
    dates, dfs = zip(*curve.knots)
    if day > dates[-1] and not curve.extrapolation:
        raise ValueError("payment exceeds discount curve horizon")
    if day == dates[0]:
        return 1.0
    right = min(max(bisect_left(dates, day), 1), len(dates) - 1)
    left = right - 1
    fraction = (day - dates[left]).days / (dates[right] - dates[left]).days
    return exp(log(dfs[left]) + fraction * (log(dfs[right]) - log(dfs[left])))


def _fixed_amount_accrued(coupon, terms, asof: date) -> tuple[float, float, float, float]:
    def qd(day):
        return ql.Date(day.day, day.month, day.year)
    dc = day_counter(terms.coupon_day_count)
    fixed = ql.FixedRateCoupon(qd(coupon.payment_date), terms.notional, terms.fixed_rate,
                               dc, qd(coupon.accrual_start), qd(coupon.accrual_end))
    return (float(fixed.amount()), float(fixed.accruedAmount(qd(asof))),
            float(fixed.rate()), float(fixed.accrualPeriod()))


def _floating_day_count(value: str) -> str:
    key = value.upper().replace(" ", "")
    if key in ("A360", "ACT/360", "ACTUAL/360"):
        return "Actual/360"
    if key in ("A365", "A365F", "ACT/365F", "ACTUAL/365(FIXED)"):
        return "Actual/365 (Fixed)"
    raise ValueError("unsupported EUR swap floating coupon day count")


def dated_inputs_from_market_closure(
    closure,
) -> tuple[DatedDiscountCurveInput, dict[str, DatedDiscountCurveInput]]:
    """Bind configured EUR curve knots and source hashes to cashflow inputs."""
    if (not closure.discount.curve_id or not closure.euribor_6m.curve_id
            or not closure.graph_digest or not closure.source_hashes):
        raise ValueError("expected identified EUR swap market closure")
    source = sha256(json.dumps({"graph": closure.graph_digest,
                               "sources": closure.source_hashes}, sort_keys=True).encode()).hexdigest()
    curves = tuple(DatedDiscountCurveInput(
        closure.asof, snapshot.curve_id,
        f"ore-market:{source}:{snapshot.curve_id}",
        snapshot.day_counter, tuple(snapshot.knots), "LogLinear",
        snapshot.curve_id == closure.discount.curve_id)
        for snapshot in (closure.discount, closure.euribor_6m))
    return curves[0], {"EUR-EURIBOR-6M": curves[1]}


def evaluate_ore_swap_leg(
    leg: OreSwapLegSpec, *, asof: date,
    global_fixings: Mapping[tuple[str, date], float],
    discount_curve: DatedDiscountCurveInput,
    projection_curves: Mapping[str, DatedDiscountCurveInput],
    today_fixing: str, coupon_numbers: Sequence[int] | None = None,
    include_settled_payment: bool = False,
) -> tuple[DatedSwapCouponValue, ...]:
    """Value selected supported EUR coupons on configured dated source curves."""
    if not isinstance(leg, OreSwapLegSpec):
        raise ValueError("ORE swap leg specification required")
    terms = leg.terms
    if discount_curve.reference_date != asof or discount_curve.source_identity == "":
        raise ValueError("dated discount curve at valuation date is required")
    projection_curve = projection_curves.get(terms.index_name) if terms.index_name else None
    if (terms.index_name == "EUR-EURIBOR-6M"
            and (projection_curve is None or projection_curve.reference_date != asof)):
        raise ValueError("configured Euribor 6M projection curve at valuation date is required")
    if terms.index_name not in (None, "EUR-EURIBOR-6M", "EUR-EONIA"):
        raise ValueError(f"unsupported EUR swap index {terms.index_name!r}")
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
            raw_amount, raw_accrued, coupon_rate, accrual = _fixed_amount_accrued(coupon, terms, asof)
            amount, accrued = sign * raw_amount, sign * raw_accrued
            df = None if settled else _discount(discount_curve, payment)
            npv = 0.0 if settled else amount * df
            fixing_date = fixing_value = None
            overnight_dates = overnight_values = ()
            flow_type = "Interest"
            native_accrued = None
            source = "fixed"
        elif index_name == "EUR-EURIBOR-6M":
            cashflow = HistoricalIborCashflow(index_name, start, end, payment,
                                              terms.notional,
                                              _floating_day_count(terms.coupon_day_count), spread=terms.spread)
            assert projection_curve is not None
            value = evaluate_historical_ibor(cashflow, asof=asof, historical_fixings=history,
                                             forward_flat_rate=None,
                                             discount_flat_rate=None,
                                             forward_curve=projection_curve,
                                             discount_curve=discount_curve,
                                             today_fixing=today_fixing,
                                             include_settled_payment=include_settled_payment)
            amount, npv = sign * value.amount, sign * value.npv
            accrued = sign * value.accrued_amount
            coupon_rate, accrual = value.coupon_rate, value.accrual_fraction
            fixing_date, fixing_value = value.fixing_date, value.fixing
            df = value.discount_factor
            overnight_dates = overnight_values = ()
            flow_type = "InterestProjected" if value.fixing_date > asof else "Interest"
            native_accrued = None
            source = "override" if value.fixing_date in override else (
                "global" if value.fixing_date in history else "projected")
        else:
            cashflow = HistoricalOvernightCashflow(start, end, payment, terms.notional,
                                                   terms.spread, _floating_day_count(terms.coupon_day_count))
            value = evaluate_historical_eonia(cashflow, asof=asof,
                                              historical_fixings=history,
                                              forward_flat_rate=None,
                                              discount_flat_rate=None,
                                              forward_curve=discount_curve,
                                              discount_curve=discount_curve,
                                              today_fixing=today_fixing,
                                              include_settled_payment=include_settled_payment)
            amount, accrued, npv = sign * value.amount, sign * value.accrued_amount, sign * value.npv
            coupon_rate, accrual = value.coupon_rate, value.accrual_fraction
            fixing_date, fixing_value = value.fixing_date, value.fixing_value
            df = value.discount_factor
            overnight_dates, overnight_values = value.fixing_dates, value.index_fixings
            flow_type = "InterestProjected" if value.fixing_date > asof else "Interest"
            native_accrued = sign * value.quantlib_accrued_amount
            source = "override" if any(day in override for day in value.fixing_dates) else (
                "global" if any(day in history for day in value.fixing_dates) else "projected")
        forward_source = (projection_curve.source_identity
                          if index_name == "EUR-EURIBOR-6M" and projection_curve is not None
                          else discount_curve.source_identity)
        result.append(DatedSwapCouponValue(leg.trade_id, leg.leg_number, coupon.number,
                                           start, end, payment, amount, accrued,
                                           npv, settled, source,
                                           discount_curve.source_identity,
                                           forward_source,
                                           coupon_rate, accrual, terms.notional,
                                           fixing_date, fixing_value, df,
                                           overnight_dates, overnight_values,
                                           "EUR", flow_type, native_accrued))
    return tuple(result)
