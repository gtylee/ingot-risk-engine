"""Exact native Average OIS schedule and Takada observation coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.cashflows.native_overnight_observations import (
    NativeOvernightObservationGrid, resolve_native_overnight_observations,
)
from ingot.conventions.indices import make_overnight_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _date, _day_counter, _period, _source_calendar
from ingot.market_types import ResolvedAverageOisConventionSpec


@dataclass(frozen=True, slots=True)
class AverageOisFixedCoupon:
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: float


@dataclass(frozen=True, slots=True)
class AverageOisObservationCoupon(NativeOvernightObservationGrid):
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: float


@dataclass(frozen=True, slots=True)
class AverageOisGeometry:
    fixed: tuple[AverageOisFixedCoupon,...]
    overnight: tuple[AverageOisObservationCoupon,...]
    spread: tuple[AverageOisFixedCoupon,...]
    pillar: date
    maturity: date
    latest_relevant: date


def _fixed_coupons(schedule, day_counter, convention, calendar):
    leg = ql.FixedRateLeg(schedule,day_counter,[1.0],[.01],
                          paymentAdjustment=convention,paymentCalendar=calendar)
    return tuple(AverageOisFixedCoupon(
        ql.as_coupon(flow).accrualStartDate().to_date(),
        ql.as_coupon(flow).accrualEndDate().to_date(),
        flow.date().to_date(),float(ql.as_coupon(flow).accrualPeriod()),
    ) for flow in leg)


def resolve_average_ois_geometry(
    asof: date, terms: ResolvedAverageOisConventionSpec, tenor: str,
    currency: str, pillar_choice: str="LastRelevantDate",
) -> AverageOisGeometry:
    """Build native independently scheduled fixed, ON and spread legs."""
    resolved = resolve_index(terms.index_name)
    if not resolved.overnight or resolved.currency != currency:
        raise UnsupportedInputError("Average OIS requires the selected overnight currency")
    if (type(terms.spot_lag) is not int or terms.spot_lag < 0
            or type(terms.rate_cutoff) is not int or terms.rate_cutoff < 0):
        raise UnsupportedInputError("Average OIS spot lag/cutoff must be nonnegative integer days")
    index = make_overnight_index(terms.index_name)
    calendar, bdc, clock = index.fixingCalendar(),index.businessDayConvention(),index.dayCounter()
    q_asof = _date(asof)
    effective = calendar.advance(calendar.adjust(q_asof),terms.spot_lag,ql.Days)
    termination = effective + _period(tenor)
    fixed_calendar = _source_calendar(terms.fixed_calendar)
    fixed_convention = _bday(terms.fixed_convention)
    rule = ql.DateGeneration.Backward
    for period in (tenor,terms.fixed_tenor,terms.on_tenor):
        if _period(period).length() <= 0:
            raise UnsupportedInputError("Average OIS maturities and schedule tenors must be positive")
    fixed_schedule = ql.Schedule(effective,termination,_period(terms.fixed_tenor),
                                 fixed_calendar,fixed_convention,fixed_convention,rule,False)
    on_schedule = ql.Schedule(effective,termination,_period(terms.on_tenor),
                              calendar,bdc,bdc,rule,False)
    fixed = _fixed_coupons(fixed_schedule,_day_counter(terms.fixed_day_counter),
                          _bday(terms.fixed_payment_convention),calendar)
    spread = _fixed_coupons(on_schedule,clock,bdc,calendar)
    overnight = []
    for start,end in zip(on_schedule.dates()[:-1],on_schedule.dates()[1:],strict=True):
        grid=resolve_native_overnight_observations(
            asof=asof,accrual_start=start.to_date(),accrual_end=end.to_date(),
            index=index,rate_cutoff=terms.rate_cutoff,telescopic=True,
        )
        overnight.append(AverageOisObservationCoupon(
            grid.value_dates,grid.fixing_dates,grid.weights,grid.rate_cutoff,
            grid.native_value_dates,grid.native_fixing_dates,grid.native_weights,
            start.to_date(),end.to_date(),calendar.adjust(end,bdc).to_date(),
            clock.yearFraction(start,end),
        ))
    overnight = tuple(overnight)
    maturity = max(row.payment_date for row in (*fixed,*overnight))
    latest = max(max(row.payment_date,row.accrual_end) for row in (*fixed,*overnight))
    if pillar_choice not in {"MaturityDate","LastRelevantDate"}:
        raise UnsupportedInputError(f"unsupported Average OIS pillar choice {pillar_choice!r}")
    pillar = maturity if pillar_choice=="MaturityDate" else latest
    if latest > pillar:
        raise UnsupportedInputError("terminal Average OIS scalar bootstrap requires latest coordinates at or before pillar")
    return AverageOisGeometry(fixed,overnight,spread,pillar,maturity,latest)


__all__ = ["AverageOisGeometry","AverageOisObservationCoupon","resolve_average_ois_geometry"]
