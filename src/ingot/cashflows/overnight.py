"""Bounded overnight coupon arithmetic on caller-resolved accrual periods."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite, log
from collections.abc import Mapping, Sequence


def _number(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _date(value: date, name: str) -> date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{name} must be a date")
    return value


def log_discount_growth(discount_factors: Sequence[float]) -> float:
    """Return log growth implied by ordered positive discount factors."""
    values = tuple(_number(value, "discount factor") for value in discount_factors)
    if len(values) < 2 or any(value <= 0 for value in values):
        raise ValueError("log discount growth needs at least two positive discount factors")
    return log(values[0] / values[-1])


def simple_rate_from_log_growth(log_growth: float, accrual_fraction: float, *,
                                gearing: float = 1.0, spread: float = 0.0) -> float:
    """Convert supplied log growth to a simple annualized rate with explicit terms."""
    values = tuple(_number(value, name) for value, name in (
        (log_growth, "log growth"), (accrual_fraction, "accrual fraction"),
        (gearing, "gearing"), (spread, "spread")))
    growth, accrual, multiplier, margin = values
    if accrual <= 0:
        raise ValueError("accrual fraction must be positive")
    return multiplier * growth / accrual + margin


@dataclass(frozen=True, slots=True)
class OvernightPeriod:
    """One fixing applies from start through end, exclusive, including closed days."""

    start: date
    end: date
    fixing_date: date

    def __post_init__(self) -> None:
        for name in ("start", "end", "fixing_date"):
            _date(getattr(self, name), name)
        if self.end <= self.start or self.fixing_date > self.start:
            raise ValueError("period needs start < end and fixing_date <= start")


@dataclass(frozen=True, slots=True)
class OvernightCoupon:
    index: str
    periods: tuple[OvernightPeriod, ...]
    payment_date: date
    notional: float
    day_count_basis: int
    method: str = "compounded"
    gearing: float = 1.0
    spread: float = 0.0
    payer_sign: int = 1
    lookback_days: int = 0
    observation_shift: bool = False
    lockout_days: int = 0
    rate_cutoff_days: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.index, str) or not self.index.strip():
            raise ValueError("index must be named explicitly")
        periods = tuple(self.periods)
        if not periods or any(not isinstance(p, OvernightPeriod) for p in periods):
            raise ValueError("periods must contain OvernightPeriod values")
        if any(left.end != right.start for left, right in zip(periods, periods[1:])):
            raise ValueError("overnight periods must be contiguous and ordered")
        if any(left.fixing_date >= right.fixing_date for left, right in zip(periods, periods[1:])):
            raise ValueError("fixing dates must increase without observation reuse")
        object.__setattr__(self, "periods", periods)
        _date(self.payment_date, "payment_date")
        if self.payment_date < periods[-1].end:
            raise ValueError("payment_date must follow accrual end")
        if self.day_count_basis not in (360, 365):
            raise ValueError("day_count_basis must be explicitly 360 or 365")
        if self.method not in ("compounded", "averaged"):
            raise ValueError("method must be compounded or averaged")
        if self.payer_sign not in (-1, 1):
            raise ValueError("payer_sign must be -1 or 1")
        for name in ("notional", "gearing", "spread"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if self.notional < 0:
            raise ValueError("notional must be nonnegative; use payer_sign for direction")
        if self.lookback_days or self.observation_shift or self.lockout_days or self.rate_cutoff_days:
            raise ValueError("lookback, observation shift, lockout, and cutoff are unsupported")


@dataclass(frozen=True, slots=True)
class OvernightCouponValue:
    amount: float
    accrued_amount: float
    rate: float
    accrual_fraction: float
    observed_fixings: tuple[date, ...]
    projected_fixings: tuple[date, ...]
    payment_date: date


def value_overnight_coupon(
    coupon: OvernightCoupon,
    valuation_date: date,
    historical_fixings: Mapping[date, float],
    projected_rates: Mapping[date, float],
    *,
    today_fixing: str,
) -> OvernightCouponValue:
    """Value a coupon with explicit observed and projected fixing sources.

    ``today_fixing`` declares whether the valuation-date fixing is already
    published. Accrued amount uses completed calendar days through valuation.
    """
    if not isinstance(coupon, OvernightCoupon):
        raise ValueError("coupon must be OvernightCoupon")
    _date(valuation_date, "valuation_date")
    if today_fixing not in ("historical", "projected"):
        raise ValueError("today_fixing must be historical or projected")
    if not isinstance(historical_fixings, Mapping) or not isinstance(projected_rates, Mapping):
        raise ValueError("fixing sources must be mappings")
    observed: list[date] = []
    projected: list[date] = []
    weighted: list[tuple[float, float, date, date]] = []
    for period in coupon.periods:
        historical = period.fixing_date < valuation_date or (
            period.fixing_date == valuation_date and today_fixing == "historical")
        source = historical_fixings if historical else projected_rates
        if period.fixing_date not in source:
            label = "historical fixing" if historical else "projected rate"
            raise ValueError(f"missing {label} for {coupon.index} on {period.fixing_date}")
        rate = _number(source[period.fixing_date], "overnight rate")
        (observed if historical else projected).append(period.fixing_date)
        tau = (period.end - period.start).days / coupon.day_count_basis
        weighted.append((rate, tau, period.start, period.end))

    def accrual(through: date) -> tuple[float, float]:
        fractions = [(rate, max(0, (min(end, through) - start).days) / coupon.day_count_basis)
                     for rate, _, start, end in weighted]
        total = sum(tau for _, tau in fractions)
        if total == 0:
            return 0.0, 0.0
        if coupon.method == "compounded":
            factor = 1.0
            for rate, tau in fractions:
                term = 1.0 + rate * tau
                if term <= 0:
                    raise ValueError("overnight compound factor must be positive")
                factor *= term
            raw = factor - 1.0
        else:
            raw = sum(rate * tau for rate, tau in fractions)
        interest = coupon.gearing * raw + coupon.spread * total
        return _number(interest, "coupon interest"), total

    full_interest, full_fraction = accrual(coupon.periods[-1].end)
    accrued_interest, _ = accrual(min(valuation_date, coupon.periods[-1].end))
    amount = _number(coupon.payer_sign * coupon.notional * full_interest, "coupon amount")
    accrued = _number(coupon.payer_sign * coupon.notional * accrued_interest, "accrued amount")
    return OvernightCouponValue(amount, accrued, full_interest / full_fraction,
                                full_fraction, tuple(observed), tuple(projected), coupon.payment_date)
