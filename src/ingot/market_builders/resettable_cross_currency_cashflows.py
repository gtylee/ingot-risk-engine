"""Typed helper cashflow ledgers for resettable cross-currency basis quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.market_builders.resettable_cross_currency import (
    ResetPrincipalCashflow, ResettableBasisQuote, _date, _default_coupon_tenor,
    _leg_coupons, _period, value_resettable_cross_currency_basis,
)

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

def resettable_cross_currency_basis_cashflows(
    *,
    asof: ql.Date,
    quote: ResettableBasisQuote,
    source_currency: str,
    target_currency: str,
    spot_conversion: float,
    reset_reference_date: ql.Date,
    fx_spot_settlement_date: ql.Date | None = None,
    settlement_days: int,
    calendar: ql.Calendar,
    fx_calendar: ql.Calendar,
    roll: ql.BusinessDayConvention,
    coupon_tenor: ql.Period | None = None,
    reference_coupon_tenor: ql.Period | None = None,
    reset_coupon_tenor: ql.Period | None = None,
    reference_index: ql.IborIndex | ql.OvernightIndex,
    reset_index: ql.IborIndex | ql.OvernightIndex,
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
    reference_tenor = _default_coupon_tenor(
        reference_index, reference_coupon_tenor or coupon_tenor)
    reset_tenor = _default_coupon_tenor(reset_index, reset_coupon_tenor or coupon_tenor)
    reference_schedule = ql.Schedule(start, unadjusted_maturity, reference_tenor, calendar,
                           roll, roll, ql.DateGeneration.Backward, False)
    reset_schedule = ql.Schedule(start, unadjusted_maturity, reset_tenor, calendar,
                                 roll, roll, ql.DateGeneration.Backward, False)
    ql.IborCoupon.createAtParCoupons()
    reference_coupons = _leg_coupons(notional, reference_schedule, reference_index, quote.quote)
    valuation = value_resettable_cross_currency_basis(
        source_currency=source_currency, target_currency=target_currency,
        fx_source_currency=source_currency, fx_target_currency=target_currency,
        spot_conversion=spot_conversion, reset_reference_date=reset_reference_date,
        fx_spot_settlement_date=fx_spot_settlement_date,
        start_date=start, maturity_date=unadjusted_maturity,
        settlement_days=settlement_days, calendar=calendar, fx_calendar=fx_calendar,
        roll=roll, reference_coupon_tenor=reference_tenor,
        reset_coupon_tenor=reset_tenor, reference_index=reference_index,
        reset_index=reset_index, source_discount=source_discount,
        target_discount=target_discount,
    )
    principal_by_period: dict[date, tuple[ResetPrincipalCashflow, ResetPrincipalCashflow]] = {}
    for left, right in zip(valuation.principal_cashflows[::2],
                           valuation.principal_cashflows[1::2]):
        principal_by_period[left.value_date] = (left, right)
    reset_coupon_skeleton = _leg_coupons(1.0, reset_schedule, reset_index)
    reset_periods = tuple(_date(coupon.accrualStartDate()) for coupon in reset_coupon_skeleton)
    if (not reset_coupon_skeleton or len(reset_periods) != len(principal_by_period)
            or len(set(reset_periods)) != len(reset_periods)
            or set(reset_periods) != set(principal_by_period)):
        raise ValueError("resettable helper FX principal schedule differs from reset-leg coupons")
    target_notionals = tuple(
        -principal_by_period[_date(coupon.accrualStartDate())][0].amount_per_source_unit
        * notional for coupon in reset_coupon_skeleton)
    target_coupons = _leg_coupons(target_notionals, reset_schedule, reset_index)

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

    source_schedule_dates = tuple(reference_schedule.dates())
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
