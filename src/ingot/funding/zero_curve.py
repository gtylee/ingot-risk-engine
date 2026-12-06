"""Generic direct zero-rate curve construction from resolved conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class ZeroRatePillar:
    """One quoted zero rate at a tenor from the source reference date."""

    tenor: ql.Period
    rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.tenor, ql.Period) or self.tenor.length() <= 0:
            raise ValueError("zero-rate pillars need positive tenors")
        if not isfinite(float(self.rate)):
            raise ValueError("zero-rate pillars need finite rates")


@dataclass(frozen=True, slots=True)
class DirectZeroCurveSpec:
    """Resolved inputs for a direct zero curve, with no raw XML concerns."""

    asof: date
    pillars: tuple[ZeroRatePillar, ...]
    quote_day_counter: ql.DayCounter
    curve_day_counter: ql.DayCounter
    compounding: int
    frequency: int
    tenor_calendar: ql.Calendar
    spot_calendar: ql.Calendar
    spot_days: int
    roll_convention: int
    end_of_month: bool = False
    extrapolate: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("zero curve asof must be a calendar date")
        if not self.pillars or any(not isinstance(p, ZeroRatePillar) for p in self.pillars):
            raise ValueError("direct zero curve needs typed rate pillars")
        if (isinstance(self.spot_days, bool) or not isinstance(self.spot_days, int)
                or self.spot_days < 0):
            raise ValueError("zero curve spot days must be a nonnegative integer")
        if not isinstance(self.end_of_month, bool) or not isinstance(self.extrapolate, bool):
            raise ValueError("zero curve date flags must be boolean")
        for value in (self.quote_day_counter, self.curve_day_counter,
                      self.tenor_calendar, self.spot_calendar):
            if value is None:
                raise ValueError("zero curve conventions must be explicitly resolved")
        if self.compounding not in (ql.Simple, ql.Continuous, ql.Compounded):
            raise ValueError("unsupported zero-rate compounding convention")
        if self.compounding == ql.Compounded and self.frequency == ql.NoFrequency:
            raise ValueError("compounded zero rates need an explicit frequency")
        seen = set()
        for pillar in self.pillars:
            if (not isinstance(pillar.tenor, ql.Period) or pillar.tenor.length() <= 0
                    or not isfinite(float(pillar.rate))):
                raise ValueError("zero-rate pillars need positive tenors and finite rates")
            if pillar.tenor in seen:
                raise ValueError("duplicate zero-rate tenor")
            seen.add(pillar.tenor)


@dataclass(frozen=True, slots=True)
class DirectZeroCurveResult:
    curve: ql.YieldTermStructure
    pillar_dates: tuple[date, ...]
    discount_factors: tuple[float, ...]
    quote_rates: tuple[float, ...]
    implied_rates: tuple[float, ...]
    residuals: tuple[float, ...]


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def build_direct_zero_curve(spec: DirectZeroCurveSpec) -> DirectZeroCurveResult:
    """Build and reprice a direct zero curve from explicit resolved inputs."""
    if not isinstance(spec, DirectZeroCurveSpec):
        raise TypeError("resolved direct zero curve specification is required")
    anchor = _qdate(spec.asof)
    spot = (spec.spot_calendar.advance(anchor, spec.spot_days, ql.Days)
            if spec.spot_days else anchor)
    nodes: dict[ql.Date, tuple[float, float]] = {anchor: (1.0, 0.0)}
    for pillar in spec.pillars:
        maturity = spec.tenor_calendar.advance(
            spot, pillar.tenor, spec.roll_convention, spec.end_of_month)
        if maturity <= anchor or maturity in nodes:
            raise ValueError("zero-rate pillars must resolve to distinct future dates")
        quote_time = spec.quote_day_counter.yearFraction(anchor, maturity)
        if not isfinite(quote_time) or quote_time <= 0:
            raise ValueError("zero-rate pillar accrual must be positive")
        rate = float(pillar.rate)
        discount = ql.InterestRate(
            rate, spec.quote_day_counter, spec.compounding, spec.frequency
        ).discountFactor(quote_time)
        if not isfinite(discount) or discount <= 0:
            raise ValueError("zero-rate quote implies a nonpositive discount factor")
        nodes[maturity] = (float(discount), rate)
    ordered = sorted(nodes.items(), key=lambda item: item[0].serialNumber())
    dates = [item[0] for item in ordered]
    factors = [item[1][0] for item in ordered]
    curve = ql.DiscountCurve(dates, factors, spec.curve_day_counter,
                            spec.tenor_calendar, ql.LogLinear())
    if spec.extrapolate:
        curve.enableExtrapolation()
    pillar_dates = tuple(_pydate(day) for day in dates[1:])
    quote_rates = tuple(nodes[day][1] for day in dates[1:])
    implied_rates = tuple(
        float(curve.zeroRate(day, spec.quote_day_counter, spec.compounding,
                             spec.frequency, True).rate())
        for day in dates[1:]
    )
    residuals = tuple(implied - quote for implied, quote in zip(implied_rates, quote_rates))
    if any(not isfinite(value) for value in (*implied_rates, *residuals)):
        raise ArithmeticError("direct zero curve repricing returned a nonfinite result")
    return DirectZeroCurveResult(curve, pillar_dates, tuple(factors[1:]),
                                 quote_rates, implied_rates, residuals)


__all__ = ["ZeroRatePillar", "DirectZeroCurveSpec", "DirectZeroCurveResult",
           "build_direct_zero_curve"]
