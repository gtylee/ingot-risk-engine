"""Exact native Average OIS schedule and Takada observation coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite, log

import QuantLib as ql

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
class AverageOisObservationCoupon:
    """Full fixing dates/weights plus exact native cutoff approximation tail."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_fraction: float
    value_dates: tuple[date,...]
    fixing_dates: tuple[date,...]
    weights: tuple[float,...]
    rate_cutoff: int
    native_value_dates: tuple[date,...]
    native_fixing_dates: tuple[date,...]
    native_weights: tuple[float,...]

    def __post_init__(self):
        n = len(self.weights)
        if (n == 0 or len(self.value_dates) != n+1 or len(self.fixing_dates) != n
                or not 0 <= self.rate_cutoff < n or self.accrual_fraction <= 0
                or any(not isfinite(w) or w <= 0 for w in self.weights)
                or any(a >= b for a,b in zip(self.value_dates,self.value_dates[1:]))
                or len(self.native_value_dates)!=len(self.native_weights)+1
                or len(self.native_fixing_dates)!=len(self.native_weights)
                or not 0 <= self.rate_cutoff < len(self.native_weights)
                or any(not isfinite(w) or w<=0 for w in self.native_weights)
                or self.native_value_dates[0]!=self.value_dates[0]
                or self.native_value_dates[-1]!=self.value_dates[-1]):
            raise ValueError("Average OIS observation geometry is incomplete")

    @property
    def cutoff_index(self) -> int:
        return len(self.weights) - self.rate_cutoff

    @property
    def fixing_date(self) -> date:
        return self.fixing_dates[self.cutoff_index-1]

    @property
    def effective_fixing_dates(self):
        """Native exact-day rate cutoff map; Takada forecast is separate."""
        return (*self.fixing_dates[:self.cutoff_index], *((self.fixing_date,)*self.rate_cutoff))

    @property
    def native_cutoff_index(self):
        return len(self.native_weights)-self.rate_cutoff

    @property
    def native_report_fixing_date(self):
        """Native helper reports its telescopic grid fixing, not full-day cutoff."""
        return self.native_fixing_dates[self.native_cutoff_index-1]

    def forecast_rate(self, projection: ql.YieldTermStructure) -> float:
        """Pinned QuantExt AverageONIndexedCouponPricer(Takada) forecast.

        The long forecast is a log-discount ratio. The cutoff extrapolates
        the *one-calendar-day* forward at the cutoff boundary over its
        remaining calendar span, which is not QL simple-averaging lockout.
        """
        start, end = map(_date,(self.native_value_dates[0],self.native_value_dates[-1]))
        boundary = _date(self.native_value_dates[self.native_cutoff_index])
        start_df = projection.discount(start)
        boundary_df = projection.discount(boundary)
        accumulated = log(start_df / boundary_df)
        if self.rate_cutoff:
            next_df = projection.discount(boundary+1)
            accumulated -= (end-boundary)*log(next_df/boundary_df)
        result = accumulated / fsum(self.native_weights)
        if not isfinite(result):
            raise ArithmeticError("Average OIS Takada rate is nonfinite")
        return result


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


def _daily_dates(start,end,calendar,bdc):
    dates=list(ql.Schedule(start,end,ql.Period(1,ql.Days),calendar,bdc,bdc,
                           ql.DateGeneration.Backward,False).dates())
    dates[0],dates[-1]=start,end
    return dates


def _native_telescopic_dates(start,end,asof,calendar,bdc,cutoff):
    """QuantExt AverageONIndexedCoupon's seven-business-day prefix and tail."""
    prefix_end=min(end,calendar.advance(max(start,asof),7,ql.Days,ql.Following))
    dates=_daily_dates(start,prefix_end,calendar,bdc)
    tail_end=calendar.adjust(end,bdc)
    tail=calendar.advance(tail_end,-max(cutoff,1),ql.Days,ql.Preceding)
    while tail<=tail_end:
        if tail>dates[-1]:
            dates.append(tail)
        tail=calendar.advance(tail,1,ql.Days,ql.Following)
    dates[0],dates[-1]=start,end
    return dates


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
        days = _daily_dates(start,end,calendar,bdc)
        native_days=_native_telescopic_dates(start,end,q_asof,calendar,bdc,terms.rate_cutoff)
        fixing_dates = tuple(calendar.advance(day,-index.fixingDays(),ql.Days,ql.Preceding)
                             for day in days[:-1])
        native_fixings=tuple(calendar.advance(day,-index.fixingDays(),ql.Days,ql.Preceding)
                             for day in native_days[:-1])
        # This calibration helper only accepts all-forecast coordinates.
        # Same-day realized fixing would require a source fixing snapshot,
        # which is not supplied by the raw curve API.
        if any(fixing <= q_asof for fixing in fixing_dates):
            raise UnsupportedInputError("Average OIS calibration requires strictly future overnight fixings")
        if terms.rate_cutoff >= len(fixing_dates):
            raise UnsupportedInputError("Average OIS cutoff exhausts its coupon fixing periods")
        overnight.append(AverageOisObservationCoupon(
            start.to_date(),end.to_date(),calendar.adjust(end,bdc).to_date(),
            clock.yearFraction(start,end),tuple(day.to_date() for day in days),
            tuple(day.to_date() for day in fixing_dates),
            tuple(clock.yearFraction(a,b) for a,b in zip(days[:-1],days[1:],strict=True)),
            terms.rate_cutoff, tuple(day.to_date() for day in native_days),
            tuple(day.to_date() for day in native_fixings),
            tuple(clock.yearFraction(a,b) for a,b in zip(native_days[:-1],native_days[1:],strict=True)),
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
