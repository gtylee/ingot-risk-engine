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
class _CouponValueTerms:
    amount: float
    accrual: float
    payment_date: ql.Date
    start_date: ql.Date
    end_date: ql.Date


@dataclass(frozen=True, slots=True)
class _ResettableValueTerms:
    reference: tuple[_CouponValueTerms, ...]
    reset: tuple[_CouponValueTerms, ...]
    reference_start: ql.Date
    reference_end: ql.Date


def _coupon_value_terms(coupon) -> _CouponValueTerms:
    return _CouponValueTerms(
        float(coupon.amount()), float(coupon.accrualPeriod()), coupon.date(),
        coupon.accrualStartDate(), coupon.accrualEndDate(),
    )


def _prepare_value_terms(reference_coupons, reset_periods) -> _ResettableValueTerms:
    reference = tuple(_coupon_value_terms(coupon) for coupon in reference_coupons)
    reset = tuple(_coupon_value_terms(period.reset_coupon) for period in reset_periods)
    if not reference or not reset:
        raise ValueError("resettable basis valuation terms require both coupon legs")
    return _ResettableValueTerms(
        reference, reset, reference[0].start_date, reference[-1].end_date,
    )


def _discount_accessor(curve, cache: dict[tuple[int, int], float] | None):
    if cache is None:
        return curve.discount
    curve_id = id(curve)

    def discount(day: ql.Date) -> float:
        key = (curve_id, day.serialNumber())
        if key not in cache:
            cache[key] = float(curve.discount(day))
        return cache[key]

    return discount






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
    _value_terms: _ResettableValueTerms | None = None,
    _source_discount_cache: dict[tuple[int, int], float] | None = None,
    _target_discount_cache: dict[tuple[int, int], float] | None = None,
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
    source_df = _discount_accessor(source_discount, _source_discount_cache)
    target_df = _discount_accessor(target_discount, _target_discount_cache)
    source_anchor = source_df(reset_reference_date)
    target_anchor = target_df(reset_reference_date)
    reference_value = 0.0
    spread_annuity = 0.0
    if _value_terms is None:
        for coupon in reference_coupons:
            reference_value += float(coupon.amount()) * float(source_df(coupon.date()))
            spread_annuity += float(coupon.accrualPeriod()) * float(source_df(coupon.date()))
        reference_start = reference_coupons[0].accrualStartDate()
        reference_end = reference_coupons[-1].accrualEndDate()
    else:
        for coupon in _value_terms.reference:
            reference_value += coupon.amount * float(source_df(coupon.payment_date))
            spread_annuity += coupon.accrual * float(source_df(coupon.payment_date))
        reference_start = _value_terms.reference_start
        reference_end = _value_terms.reference_end
    if not reference_coupons or spread_annuity <= 0:
        raise ValueError("resettable reference leg has no positive spread annuity")
    reference_value += -float(source_df(reference_start)) + float(source_df(reference_end))
    reset_value = 0.0
    principal: list[ResetPrincipalCashflow] = []
    for index, period in enumerate(reset_periods):
        reset_coupon = period.reset_coupon
        if _value_terms is None:
            start, end = reset_coupon.accrualStartDate(), reset_coupon.accrualEndDate()
        else:
            start = _value_terms.reset[index].start_date
            end = _value_terms.reset[index].end_date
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
        if _value_terms is None:
            coupon_amount, payment_date = float(reset_coupon.amount()), reset_coupon.date()
        else:
            coupon_amount = _value_terms.reset[index].amount
            payment_date = _value_terms.reset[index].payment_date
        reset_value += target_notional * (
            coupon_amount * float(target_df(payment_date))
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
    fixed_discount_cache: dict[tuple[int, int], float] = {}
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
        if isinstance(prepared_schedule, PreparedResettableSchedules):
            reference_coupons = prepared_schedule.reference_coupons
            reset_periods = prepared_schedule.reset_coupons
        else:
            reference_coupons = tuple(item.reference_coupon for item in prepared_schedule)
            reset_periods = prepared_schedule
        value_terms = _prepare_value_terms(reference_coupons, reset_periods)

        def residual(last_discount: float) -> float:
            trial = DiscountCurveNodes.from_quantlib(
                pillar_dates + [maturity], pillar_discounts + [last_discount]
            ).to_quantlib(day_counter)
            trial_discount_cache: dict[tuple[int, int], float] = {}
            source_trial = calibrate_currency.upper() == source_currency.upper()
            target_trial = calibrate_currency.upper() == target_currency.upper()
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
                source_discount=(trial if source_trial else fixed_source_discount),
                target_discount=(trial if target_trial else fixed_target_discount),
                _prepared_schedule=prepared_schedule,
                _value_terms=value_terms,
                _source_discount_cache=(trial_discount_cache if source_trial
                                        else fixed_discount_cache),
                _target_discount_cache=(trial_discount_cache if target_trial
                                        else fixed_discount_cache),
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
