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

from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.root_finding import solve_bisection
from ingot.market_builders.resettable_schedule import (
    PreparedResettableCoupon,
    PreparedResettableSchedules,
    _date,
    prepare_resettable_schedule,
    prepare_resettable_schedules,
)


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


def _leg_coupons(notionals, schedule: ql.Schedule, index, spread: float = 0.0) -> tuple:
    if isinstance(notionals, (int, float)):
        notionals = [float(notionals)]
    if isinstance(index, ql.OvernightIndex):
        return tuple(ql.as_overnight_indexed_coupon(flow) for flow in ql.OvernightLeg(
            notionals, schedule, index, spreads=[spread] if spread else []))
    return tuple(ql.as_floating_rate_coupon(flow) for flow in ql.IborLeg(
        notionals, schedule, index, spreads=[spread] if spread else []))


def _default_coupon_tenor(index, explicit: ql.Period | None) -> ql.Period:
    if explicit is not None:
        return explicit
    return ql.Period(3, ql.Months) if isinstance(index, ql.OvernightIndex) else index.tenor()


def value_resettable_cross_currency_basis(
    *,
    source_currency: str,
    target_currency: str,
    fx_source_currency: str,
    fx_target_currency: str,
    spot_conversion: float,
    reset_reference_date: ql.Date,
    fx_spot_settlement_date: ql.Date | None = None,
    start_date: ql.Date,
    maturity_date: ql.Date,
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
    _prepared_schedule: tuple[PreparedResettableCoupon, ...] | None = None,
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

    ql.IborCoupon.createAtParCoupons()
    reference_tenor = _default_coupon_tenor(
        reference_index, reference_coupon_tenor or coupon_tenor)
    reset_tenor = _default_coupon_tenor(reset_index, reset_coupon_tenor or coupon_tenor)
    prepared = _prepared_schedule
    if prepared is None:
        if reference_tenor == reset_tenor:
            prepared = prepare_resettable_schedule(
                start_date, maturity_date, reference_tenor, calendar, fx_calendar, roll,
                settlement_days, reference_index, reset_index,
            )
            reference_coupons = tuple(row.reference_coupon for row in prepared)
        else:
            prepared = prepare_resettable_schedules(
                start_date, maturity_date, reference_tenor, reset_tenor, calendar,
                fx_calendar, roll, settlement_days, reference_index, reset_index,
            )
            reference_coupons = prepared.reference_coupons
    elif isinstance(prepared, PreparedResettableSchedules):
        reference_coupons = prepared.reference_coupons
    else:
        reference_coupons = tuple(row.reference_coupon for row in prepared)
    reset_periods = prepared.reset_coupons if isinstance(
        prepared, PreparedResettableSchedules) else prepared
    source_df = source_discount.discount
    target_df = target_discount.discount
    source_anchor = source_df(reset_reference_date)
    target_anchor = target_df(reset_reference_date)
    reference_value = 0.0
    spread_annuity = 0.0
    for coupon in reference_coupons:
        reference_value += float(coupon.amount()) * float(source_df(coupon.date()))
        spread_annuity += float(coupon.accrualPeriod()) * float(source_df(coupon.date()))
    if not reference_coupons or spread_annuity <= 0:
        raise ValueError("resettable reference leg has no positive spread annuity")
    reference_start = reference_coupons[0].accrualStartDate()
    reference_end = reference_coupons[-1].accrualEndDate()
    reference_value += -float(source_df(reference_start)) + float(source_df(reference_end))
    reset_value = 0.0
    principal: list[ResetPrincipalCashflow] = []
    for period in reset_periods:
        reset_coupon = period.reset_coupon
        start = reset_coupon.accrualStartDate()
        end = reset_coupon.accrualEndDate()
        target_notional = (
            spot_conversion * source_df(start) / target_df(start)
            * target_anchor / source_anchor
        )
        if not isfinite(target_notional) or target_notional <= 0:
            raise ValueError("FX reset produced a non-positive target notional")
        principal.extend((
            ResetPrincipalCashflow(period.fixing_date, period.value_date, period.value_date,
                                   currencies[1], -target_notional),
            ResetPrincipalCashflow(period.fixing_date, period.value_date, period.end_date,
                                   currencies[1], target_notional),
        ))
        reset_value += target_notional * (
            float(reset_coupon.amount()) * float(target_df(reset_coupon.date()))
            - float(target_df(start)) + float(target_df(end)))
    # CrossCcySwapEngine converts the discounted legs at the as-of rate,
    # not at the quoted settlement spot. The FX reset index independently
    # anchors its own projection at reset_reference_date. These anchors
    # coincide only when the FX and CCS settlement conventions coincide.
    market_spot_date = fx_spot_settlement_date or source_discount.referenceDate()
    if market_spot_date < source_discount.referenceDate():
        raise ValueError("FX spot settlement date precedes discount curve reference date")
    spot_asof = spot_conversion * target_df(market_spot_date) / source_df(market_spot_date)
    fair = (reset_value / spot_asof - reference_value) / spread_annuity
    return ResettableBasisValuation(fair, tuple(principal))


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
    if (len(reference_coupons) != len(principal_by_period)
            or not reference_coupons):
        raise ValueError("resettable helper coupons and FX reset schedule differ")

    reset_coupon_skeleton = _leg_coupons(1.0, reset_schedule, reset_index)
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
    reference_tenor = _default_coupon_tenor(
        reference_index, reference_coupon_tenor or coupon_tenor)
    reset_tenor = _default_coupon_tenor(reset_index, reset_coupon_tenor or coupon_tenor)
    pillar_dates = list(dates)
    pillar_discounts = list(discounts)
    evidence: list[ResettableBasisPillar] = []
    for row in rows:
        unadjusted_maturity = start + _period(row.tenor)
        maturity = calendar.adjust(unadjusted_maturity, roll)
        if maturity <= pillar_dates[-1]:
            raise ValueError("resettable basis maturities must increase beyond base curve nodes")
        if reference_tenor == reset_tenor:
            prepared_schedule = prepare_resettable_schedule(
                start, unadjusted_maturity, reference_tenor, calendar, fx_calendar, roll,
                settlement_days, reference_index, reset_index,
            )
        else:
            prepared_schedule = prepare_resettable_schedules(
                start, unadjusted_maturity, reference_tenor, reset_tenor, calendar,
                fx_calendar, roll, settlement_days, reference_index, reset_index,
            )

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
                fx_spot_settlement_date=fx_spot_settlement_date,
                start_date=start, maturity_date=unadjusted_maturity,
                settlement_days=settlement_days, calendar=calendar,
                fx_calendar=fx_calendar, roll=roll,
                reference_coupon_tenor=reference_tenor,
                reset_coupon_tenor=reset_tenor,
                reference_index=reference_index, reset_index=reset_index,
                source_discount=(trial if calibrate_currency.upper() == source_currency.upper()
                                 else fixed_source_discount),
                target_discount=(trial if calibrate_currency.upper() == target_currency.upper()
                                 else fixed_target_discount),
                _prepared_schedule=prepared_schedule,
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
