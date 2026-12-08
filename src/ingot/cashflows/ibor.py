"""Contractual IBOR coupon adapter with separate index and payment clocks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Callable, Mapping

import QuantLib as ql

from ingot.conventions.indices import (IndexDates, IndexOverrideSpec, make_index,
                                       resolve_index_dates)
from ingot.domain import CashflowSpec
from ingot.cashflows.amounts import signed_coupon_amount as _signed_coupon_amount


def _ql_date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _day_count(name: str) -> ql.DayCounter:
    key = name.strip().upper().replace(" ", "")
    if key in {"ACT/360", "A360", "ACTUAL/360"}:
        return ql.Actual360()
    if key in {"ACT/365F", "A365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    raise ValueError(f"unsupported coupon day count {name!r}")


def ql_ibor_coupon_projection_period(index: ql.IborIndex, fixing_date: ql.Date,
                                     accrual_end: ql.Date, *, fixing_days: int,
                                     at_par: bool, in_arrears: bool = False
                                     ) -> tuple[ql.Date, ql.Date, float]:
    """Resolve QuantLib IborCouponPricer forecast dates, not bare index fixing dates.

    QuantLib's coupon pricer advances the fixing on its fixing calendar.
    Some indices' standalone valueDate() additionally adjusts to a joint
    currency calendar; that is correct for index fixings but not coupon
    forecasts. At-par coupons instead forecast to the next coupon's
    fixing-calendar value date and use the resulting accrual fraction.
    """
    if not index.isValidFixingDate(fixing_date) or fixing_days < 0:
        raise ValueError("coupon requires a valid index fixing date and lag")
    calendar = index.fixingCalendar()
    value = calendar.advance(fixing_date, index.fixingDays(), ql.Days)
    if at_par and not in_arrears:
        next_fixing = calendar.advance(accrual_end, -fixing_days, ql.Days)
        end = max(calendar.advance(next_fixing, index.fixingDays(), ql.Days), value + 1)
    else:
        end = index.maturityDate(value)
    accrual = float(index.dayCounter().yearFraction(value, end))
    if not isfinite(accrual) or accrual <= 0:
        raise ValueError("coupon projection period must have positive accrual")
    return value, end, accrual


@dataclass(frozen=True, slots=True)
class IborCoupon:
    """Typed bridge from CashflowSpec to later market or scenario orchestration."""
    spec: CashflowSpec
    index_dates: IndexDates
    coupon_day_count: str
    coupon_accrual: float

    @property
    def fixing_key(self) -> tuple[str, date]:
        return self.index_dates.convention.name, self.index_dates.fixing_date


def compile_ibor_coupon(spec: CashflowSpec, *, coupon_day_count: str,
                        index_tenor: str | None = None,
                        index_override: IndexOverrideSpec | None = None) -> IborCoupon:
    if not isinstance(spec, CashflowSpec) or spec.index is None or spec.fixing_date is None:
        raise ValueError("IBOR adapter requires a floating CashflowSpec")
    dates = resolve_index_dates(spec.index, spec.fixing_date, tenor=index_tenor,
                                 override=index_override)
    if spec.currency != dates.convention.currency:
        raise ValueError("coupon currency differs from index currency")
    ql_index = make_index(dates.convention.name, override=index_override)
    expected_fixing = ql_index.fixingDate(_ql_date(spec.accrual_start))
    if spec.fixing_date != date(expected_fixing.year(), expected_fixing.month(), expected_fixing.dayOfMonth()):
        raise ValueError("coupon fixing date differs from the index fixing calendar and lag")
    if spec.index_maturity_date is not None and spec.index_maturity_date != dates.maturity_date:
        raise ValueError("cashflow index maturity differs from the index convention")
    day_count = _day_count(coupon_day_count)
    payment_accrual = float(day_count.yearFraction(_ql_date(spec.accrual_start), _ql_date(spec.accrual_end)))
    if abs(payment_accrual - spec.accrual) > 1e-12:
        raise ValueError("cashflow accrual differs from the coupon day count")
    if spec.pay_date < spec.accrual_end:
        raise ValueError("payment precedes coupon accrual end")
    return IborCoupon(spec, dates, coupon_day_count, payment_accrual)


def _forward(coupon: IborCoupon, discount: Callable[[date], float]) -> float:
    d = coupon.index_dates
    start, end = float(discount(d.value_date)), float(discount(d.maturity_date))
    if not all(isfinite(x) and x > 0 for x in (start, end)):
        raise ValueError("index discount factors must be finite and positive")
    return (start / end - 1.0) / d.index_accrual


def raw_fixing(coupon: IborCoupon, asof: date,
               history: Mapping[tuple[str, date], float],
               discount: Callable[[date], float], *, today_policy: str = "require") -> float:
    """Return raw index fixing; spread is applied only by signed_coupon_amount."""
    _ql_date(asof)
    if today_policy not in {"require", "project"}:
        raise ValueError("today_policy must be require or project")
    key = coupon.fixing_key
    fixing_date = key[1]
    if fixing_date <= asof and key in history:
        value = float(history[key])
    elif fixing_date < asof or (fixing_date == asof and today_policy == "require"):
        raise ValueError(f"missing historical index fixing {key[0]} on {fixing_date}")
    else:
        value = _forward(coupon, discount)
    if not isfinite(value):
        raise ValueError("index fixing must be finite")
    return value


def signed_coupon_amount(coupon: IborCoupon, fixing: float) -> float:
    if not isfinite(fixing):
        raise ValueError("index fixing must be finite")
    spec = coupon.spec
    return _signed_coupon_amount(spec.notional, coupon.coupon_accrual,
                                 fixing + spec.spread, spec.payer)


__all__ = ["IborCoupon", "compile_ibor_coupon", "raw_fixing",
           "signed_coupon_amount", "ql_ibor_coupon_projection_period"]
