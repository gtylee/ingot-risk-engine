"""Resolved cashflows and bootstrap for resettable cross-currency basis swaps.

The FX quote is units of ``target_currency`` per ``source_currency``. The
source-currency leg has constant notional; the target-currency leg resets at
each coupon start using the FX-index forward from ``reset_reference_date``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
import re
from typing import Sequence

import QuantLib as ql

from ingot.market_builders.basis_cashflows import (
    ResettableBasisCoupon,
    fair_resettable_basis_spread,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.root_finding import solve_bisection


@dataclass(frozen=True, slots=True)
class ResettableBasisQuote:
    key: str
    tenor: str
    quote: float

    def __post_init__(self) -> None:
        if not self.key or not self.tenor or not isfinite(self.quote):
            raise ValueError("resettable basis quote is incomplete")


@dataclass(frozen=True, slots=True)
class ResetPrincipalCashflow:
    fixing_date: date
    value_date: date
    event_date: date
    currency: str
    amount_per_source_unit: float

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        if (len(currency) != 3 or not currency.isalpha()
                or self.fixing_date > self.value_date or self.value_date > self.event_date
                or not isfinite(self.amount_per_source_unit)):
            raise ValueError("reset principal cashflow identity or amount is invalid")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class ResettableBasisValuation:
    fair_spread: float
    principal_cashflows: tuple[ResetPrincipalCashflow, ...]

    def __post_init__(self) -> None:
        rows = tuple(self.principal_cashflows)
        if not isfinite(self.fair_spread) or not rows:
            raise ValueError("resettable basis valuation is incomplete")
        object.__setattr__(self, "principal_cashflows", rows)


@dataclass(frozen=True, slots=True)
class ResettableBasisPillar:
    key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float

    def __post_init__(self) -> None:
        if (not self.key or not all(isfinite(value) for value in
                                    (self.quote, self.implied_quote, self.residual))):
            raise ValueError("resettable basis pillar evidence is invalid")


@dataclass(frozen=True, slots=True)
class ResettableBasisCashflow:
    leg_no: int
    cashflow_no: int
    pay_date: date
    currency: str
    amount: float
    discount_factor: float
    is_coupon: bool
    coupon: float | None = None
    accrual: float | None = None
    accrual_start_date: date | None = None
    accrual_end_date: date | None = None
    accrued_amount: float | None = None
    fixing_date: date | None = None
    fixing_value: float | None = None
    notional: float | None = None

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        numbers = (self.amount, self.discount_factor) + tuple(
            value for value in (self.coupon, self.accrual, self.accrued_amount,
                                self.fixing_value, self.notional)
            if value is not None
        )
        if (self.leg_no not in {0, 1, 2} or self.cashflow_no < 1 or len(currency) != 3
                or not currency.isalpha() or not all(isfinite(value) for value in numbers)
                or self.discount_factor <= 0
                or (self.is_coupon and any(value is None for value in (
                    self.coupon, self.accrual, self.accrual_start_date,
                    self.accrual_end_date, self.fixing_date, self.fixing_value, self.notional)))
                or (not self.is_coupon and any(value is not None for value in (
                    self.coupon, self.accrual, self.accrual_start_date,
                    self.accrual_end_date, self.accrued_amount, self.notional)))):
            raise ValueError("resettable helper cashflow is incomplete")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class ResettableBasisHelperCashflows:
    quote_key: str
    pillar_date: date
    cashflows: tuple[ResettableBasisCashflow, ...]

    def __post_init__(self) -> None:
        rows = tuple(self.cashflows)
        keys = [(row.leg_no, row.cashflow_no) for row in rows]
        if (not self.quote_key or not isinstance(self.pillar_date, date) or not rows
                or len(keys) != len(set(keys))
                or {row.leg_no for row in rows} != {0, 1, 2}):
            raise ValueError("resettable helper cashflow group is incomplete")
        object.__setattr__(self, "cashflows", rows)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _period(value: str) -> ql.Period:
    parts = re.findall(r"([1-9][0-9]*)([DWMY])", value)
    if not parts or "".join(number + unit for number, unit in parts) != value:
        raise ValueError(f"unsupported resettable basis tenor {value!r}")
    periods = [ql.Period(int(number), {"D": ql.Days, "W": ql.Weeks,
                                       "M": ql.Months, "Y": ql.Years}[unit])
               for number, unit in parts]
    result = periods[0]
    for period in periods[1:]:
        result += period
    return result


def _coupons(index: ql.IborIndex, schedule: ql.Schedule) -> tuple:
    return tuple(ql.as_floating_rate_coupon(cashflow)
                 for cashflow in ql.IborLeg([1.0], schedule, index))


def value_resettable_cross_currency_basis(
    *,
    source_currency: str,
    target_currency: str,
    fx_source_currency: str,
    fx_target_currency: str,
    spot_conversion: float,
    reset_reference_date: ql.Date,
    start_date: ql.Date,
    maturity_date: ql.Date,
    settlement_days: int,
    calendar: ql.Calendar,
    fx_calendar: ql.Calendar,
    roll: ql.BusinessDayConvention,
    coupon_tenor: ql.Period,
    reference_index: ql.IborIndex,
    reset_index: ql.IborIndex,
    source_discount: ql.YieldTermStructure,
    target_discount: ql.YieldTermStructure,
) -> ResettableBasisValuation:
    """Resolve ORE-style reset notionals and fair spread from explicit roles."""
    currencies = (source_currency.upper(), target_currency.upper(),
                  fx_source_currency.upper(), fx_target_currency.upper())
    if (len(set(currencies[:2])) != 2 or currencies[0] != currencies[2]
            or currencies[1] != currencies[3] or any(len(code) != 3 for code in currencies)
            or not isfinite(spot_conversion) or spot_conversion <= 0
            or settlement_days < 0 or start_date >= maturity_date
            or reset_reference_date > start_date):
        raise ValueError("resettable basis currency, FX orientation, or date terms are invalid")
    if (reference_index is None or reset_index is None
            or source_discount is None or target_discount is None):
        raise ValueError("resettable basis indices and discount curves are required")
    if (reference_index.currency().code().upper() != currencies[0]
            or reset_index.currency().code().upper() != currencies[1]):
        raise ValueError("resettable basis index currencies differ from the configured FX pair")
    if source_discount.referenceDate() != target_discount.referenceDate():
        raise ValueError("resettable basis discount curves have different reference dates")

    schedule = ql.Schedule(
        start_date, maturity_date, coupon_tenor, calendar, roll, roll,
        ql.DateGeneration.Backward, False,
    )
    reference_coupons = _coupons(reference_index, schedule)
    reset_coupons = _coupons(reset_index, schedule)
    if (not reference_coupons or len(reference_coupons) != len(reset_coupons)
            or any((left.accrualStartDate(), left.accrualEndDate())
                   != (right.accrualStartDate(), right.accrualEndDate())
                   for left, right in zip(reference_coupons, reset_coupons))):
        raise ValueError("resettable basis legs have incompatible schedules")

    ql.IborCoupon.createAtParCoupons()
    source_df = source_discount.discount
    target_df = target_discount.discount
    source_anchor = source_df(reset_reference_date)
    target_anchor = target_df(reset_reference_date)
    resolved: list[ResettableBasisCoupon] = []
    principal: list[ResetPrincipalCashflow] = []
    for reference_coupon, reset_coupon in zip(reference_coupons, reset_coupons):
        start = reference_coupon.accrualStartDate()
        end = reference_coupon.accrualEndDate()
        fixing = fx_calendar.advance(start, -settlement_days, ql.Days)
        if fx_calendar.advance(fixing, settlement_days, ql.Days) != start:
            raise ValueError("FX fixing does not resolve to its reset value date")
        target_notional = (
            spot_conversion * source_df(start) / target_df(start)
            * target_anchor / source_anchor
        )
        if not isfinite(target_notional) or target_notional <= 0:
            raise ValueError("FX reset produced a non-positive target notional")
        principal.extend((
            ResetPrincipalCashflow(_date(fixing), _date(start), _date(start),
                                   currencies[1], -target_notional),
            ResetPrincipalCashflow(_date(fixing), _date(start), _date(end),
                                   currencies[1], target_notional),
        ))
        resolved.append(ResettableBasisCoupon(
            float(reference_coupon.amount()), float(source_df(reference_coupon.date())),
            float(reference_coupon.accrualPeriod()), float(reset_coupon.amount()),
            float(target_df(reset_coupon.date())), float(target_df(start)),
            float(target_df(end)), float(source_df(start)), float(source_anchor),
            float(target_anchor),
        ))
    fair = fair_resettable_basis_spread(
        spot_conversion,
        float(source_df(reference_coupons[0].accrualStartDate())),
        float(source_df(reference_coupons[-1].accrualEndDate())),
        resolved,
    )
    return ResettableBasisValuation(fair, tuple(principal))


def resettable_cross_currency_basis_cashflows(
    *,
    asof: ql.Date,
    quote: ResettableBasisQuote,
    source_currency: str,
    target_currency: str,
    spot_conversion: float,
    reset_reference_date: ql.Date,
    settlement_days: int,
    calendar: ql.Calendar,
    fx_calendar: ql.Calendar,
    roll: ql.BusinessDayConvention,
    coupon_tenor: ql.Period,
    reference_index: ql.IborIndex,
    reset_index: ql.IborIndex,
    source_discount: ql.YieldTermStructure,
    target_discount: ql.YieldTermStructure,
    helper_pillar_date: ql.Date | None = None,
    notional: float = 1.0,
    report_multiplier: float = 1_000_000.0,
) -> ResettableBasisHelperCashflows:
    """Resolve QL coupon and FX-reset ledgers in local currency."""
    if (not isfinite(notional) or notional <= 0 or not isfinite(report_multiplier)
            or report_multiplier <= 0 or asof != source_discount.referenceDate()
            or asof != target_discount.referenceDate()):
        raise ValueError("resettable helper cashflow source context is invalid")
    start = calendar.advance(asof, settlement_days, ql.Days)
    unadjusted_maturity = start + _period(quote.tenor)
    schedule = ql.Schedule(start, unadjusted_maturity, coupon_tenor, calendar,
                           roll, roll, ql.DateGeneration.Backward, False)
    ql.IborCoupon.createAtParCoupons()
    reference_leg = ql.IborLeg(
        [notional], schedule, reference_index, spreads=[quote.quote]
    )
    reference_coupons = tuple(ql.as_floating_rate_coupon(flow) for flow in reference_leg)
    valuation = value_resettable_cross_currency_basis(
        source_currency=source_currency, target_currency=target_currency,
        fx_source_currency=source_currency, fx_target_currency=target_currency,
        spot_conversion=spot_conversion, reset_reference_date=reset_reference_date,
        start_date=start, maturity_date=unadjusted_maturity,
        settlement_days=settlement_days, calendar=calendar, fx_calendar=fx_calendar,
        roll=roll, coupon_tenor=coupon_tenor, reference_index=reference_index,
        reset_index=reset_index, source_discount=source_discount,
        target_discount=target_discount,
    )
    principal_by_period: dict[date, tuple[ResetPrincipalCashflow, ResetPrincipalCashflow]] = {}
    for left, right in zip(valuation.principal_cashflows[::2],
                           valuation.principal_cashflows[1::2]):
        principal_by_period[left.value_date] = (left, right)
    if (len(reference_coupons) != len(principal_by_period)
            or not reference_coupons):
        raise ValueError("resettable helper coupons and FX reset schedule differ")

    target_notionals = tuple(
        -principal_by_period[_date(coupon.accrualStartDate())][0].amount_per_source_unit
        * notional
        for coupon in reference_coupons
    )
    target_leg = ql.IborLeg(target_notionals, schedule, reset_index)
    target_coupons = tuple(ql.as_floating_rate_coupon(flow) for flow in target_leg)
    if len(target_coupons) != len(reference_coupons):
        raise ValueError("resettable helper projected legs have different schedules")

    rows: list[ResettableBasisCashflow] = []

    def add_coupon(leg_no: int, cashflow_no: int, coupon, currency: str,
                   discount: ql.YieldTermStructure, sign: float, wrapped_fx_notional: bool = False) -> None:
        fixing_date = coupon.fixingDate()
        coupon_rate = float(coupon.rate())
        fixing = (float(reset_index.fixing(fixing_date)) if wrapped_fx_notional
                  else (coupon_rate - float(coupon.spread())) / float(coupon.gearing()))
        amount = sign * float(coupon.amount()) * report_multiplier
        rows.append(ResettableBasisCashflow(
            leg_no, cashflow_no, _date(coupon.date()), currency, amount,
            float(discount.discount(coupon.date())), True,
            coupon_rate, float(coupon.accrualPeriod()),
            _date(coupon.accrualStartDate()), _date(coupon.accrualEndDate()),
            sign * float(coupon.accruedAmount(asof)) * report_multiplier,
            _date(fixing_date), fixing,
            float(coupon.nominal()) * report_multiplier,
        ))

    source_schedule_dates = tuple(schedule.dates())
    rows.append(ResettableBasisCashflow(
        0, 1, _date(source_schedule_dates[0]), source_currency,
        -notional * report_multiplier,
        float(source_discount.discount(source_schedule_dates[0])), False,
    ))
    for index, coupon in enumerate(reference_coupons, 2):
        add_coupon(0, index, coupon, source_currency, source_discount, 1.0)
    rows.append(ResettableBasisCashflow(
        0, len(reference_coupons) + 2, _date(source_schedule_dates[-1]),
        source_currency, notional * report_multiplier,
        float(source_discount.discount(source_schedule_dates[-1])), False,
    ))

    for index, coupon in enumerate(target_coupons, 1):
        add_coupon(1, index, coupon, target_currency, target_discount, -1.0, True)

    for index, principal in enumerate(valuation.principal_cashflows, 1):
        fx_rate = -principal_by_period[principal.value_date][0].amount_per_source_unit
        rows.append(ResettableBasisCashflow(
            2, index, principal.event_date, target_currency,
            -principal.amount_per_source_unit * notional * report_multiplier,
            float(target_discount.discount(ql.Date.from_date(principal.event_date))),
            False, fixing_date=principal.fixing_date, fixing_value=fx_rate,
        ))
    return ResettableBasisHelperCashflows(
        quote.key, _date(helper_pillar_date or calendar.adjust(unadjusted_maturity, roll)),
        tuple(rows),
    )


def bootstrap_resettable_cross_currency_basis_curve(
    *,
    asof: ql.Date,
    base_dates: Sequence[ql.Date],
    base_discounts: Sequence[float],
    quotes: Sequence[ResettableBasisQuote],
    source_currency: str,
    target_currency: str,
    fx_source_currency: str,
    fx_target_currency: str,
    spot_conversion: float,
    reset_reference_date: ql.Date,
    settlement_days: int,
    calendar: ql.Calendar,
    fx_calendar: ql.Calendar,
    roll: ql.BusinessDayConvention,
    coupon_tenor: ql.Period,
    reference_index: ql.IborIndex,
    reset_index: ql.IborIndex,
    fixed_source_discount: ql.YieldTermStructure,
    fixed_target_discount: ql.YieldTermStructure,
    calibrate_currency: str,
    day_counter: ql.DayCounter,
    residual_limit: float = 1e-10,
) -> tuple[ql.YieldTermStructure, tuple[ResettableBasisPillar, ...]]:
    """Sequentially calibrate a resettable basis discount curve from raw quotes."""
    dates = tuple(base_dates)
    discounts = tuple(float(value) for value in base_discounts)
    rows = tuple(quotes)
    if (len(dates) < 2 or dates[0] != asof or len(dates) != len(discounts)
            or any(right <= left for left, right in zip(dates, dates[1:]))
            or any(not isfinite(value) or value <= 0 for value in discounts)
            or not rows or len({row.key for row in rows}) != len(rows)
            or any(not isfinite(row.quote) for row in rows)
            or calibrate_currency.upper() not in {source_currency.upper(), target_currency.upper()}
            or fixed_source_discount is None or fixed_target_discount is None
            or residual_limit <= 0 or not isfinite(residual_limit)):
        raise ValueError("resettable basis curve inputs are incomplete")
    if (fixed_source_discount.referenceDate() != asof
            or fixed_target_discount.referenceDate() != asof):
        raise ValueError("fixed resettable basis curves must use the as-of reference date")
    ql.IborCoupon.createAtParCoupons()
    start = calendar.advance(asof, settlement_days, ql.Days)
    pillar_dates = list(dates)
    pillar_discounts = list(discounts)
    evidence: list[ResettableBasisPillar] = []
    for row in rows:
        unadjusted_maturity = start + _period(row.tenor)
        maturity = calendar.adjust(unadjusted_maturity, roll)
        if maturity <= pillar_dates[-1]:
            raise ValueError("resettable basis maturities must increase beyond base curve nodes")

        def residual(last_discount: float) -> float:
            trial = DiscountCurveNodes.from_quantlib(
                pillar_dates + [maturity], pillar_discounts + [last_discount]
            ).to_quantlib(day_counter)
            valuation = value_resettable_cross_currency_basis(
                source_currency=source_currency, target_currency=target_currency,
                fx_source_currency=fx_source_currency,
                fx_target_currency=fx_target_currency,
                spot_conversion=spot_conversion,
                reset_reference_date=reset_reference_date,
                start_date=start, maturity_date=unadjusted_maturity,
                settlement_days=settlement_days, calendar=calendar,
                fx_calendar=fx_calendar, roll=roll, coupon_tenor=coupon_tenor,
                reference_index=reference_index, reset_index=reset_index,
                source_discount=(trial if calibrate_currency.upper() == source_currency.upper()
                                 else fixed_source_discount),
                target_discount=(trial if calibrate_currency.upper() == target_currency.upper()
                                 else fixed_target_discount),
            )
            return valuation.fair_spread - row.quote

        solved, _ = solve_bisection(residual, 1e-6, 3.0, iterations=90)
        gap = residual(solved)
        if not isfinite(gap) or abs(gap) > residual_limit:
            raise ValueError(f"resettable basis quote failed at {row.key}: {gap}")
        pillar_dates.append(maturity)
        pillar_discounts.append(solved)
        evidence.append(ResettableBasisPillar(
            row.key, row.quote, _date(maturity), row.quote + gap, gap
        ))
    curve = DiscountCurveNodes.from_quantlib(
        pillar_dates, pillar_discounts
    ).to_quantlib(day_counter)
    return curve, tuple(evidence)


__all__ = [
    "ResetPrincipalCashflow",
    "ResettableBasisPillar",
    "ResettableBasisQuote",
    "ResettableBasisValuation",
    "bootstrap_resettable_cross_currency_basis_curve",
    "value_resettable_cross_currency_basis",
]
