"""All-forward QuantExt overnight observation geometry and cutoff forecast.

Native ORE lookback shifts both observation dates and their weights. Its
projected cutoff is a constant one-calendar-day forward, not QL lockout.
Historical observations, daily compounded spread and caps are separate lanes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite, log

import QuantLib as ql

from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class NativeOvernightObservationGrid:
    value_dates: tuple[date,...]
    fixing_dates: tuple[date,...]
    weights: tuple[float,...]
    rate_cutoff: int
    native_value_dates: tuple[date,...]
    native_fixing_dates: tuple[date,...]
    native_weights: tuple[float,...]

    def __post_init__(self):
        for dates,fixings,weights in ((self.value_dates,self.fixing_dates,self.weights),
                (self.native_value_dates,self.native_fixing_dates,self.native_weights)):
            n=len(weights)
            if (n==0 or len(dates)!=n+1 or len(fixings)!=n
                    or type(self.rate_cutoff) is not int or not 0<=self.rate_cutoff<n
                    or any(not isfinite(w) or w<=0 for w in weights)
                    or any(a>=b for a,b in zip(dates,dates[1:]))):
                raise ValueError("native overnight observation geometry is incomplete")
        if (self.native_value_dates[0]!=self.value_dates[0]
                or self.native_value_dates[-1]!=self.value_dates[-1]):
            raise ValueError("native telescopic geometry changed its observation interval")

    @property
    def cutoff_index(self) -> int:
        return len(self.weights)-self.rate_cutoff

    @property
    def fixing_date(self) -> date:
        return self.fixing_dates[self.cutoff_index-1]

    @property
    def effective_fixing_dates(self):
        """Native exact-day index fixing map, separate from cutoff forecast."""
        return (*self.fixing_dates[:self.cutoff_index],*((self.fixing_date,)*self.rate_cutoff))

    @property
    def native_cutoff_index(self):
        return len(self.native_weights)-self.rate_cutoff

    @property
    def native_report_fixing_date(self):
        return self.native_fixing_dates[self.native_cutoff_index-1]

    def forecast_ratio(self,projection: ql.YieldTermStructure) -> float:
        start,end=map(ql.Date.from_date,(self.native_value_dates[0],self.native_value_dates[-1]))
        boundary=ql.Date.from_date(self.native_value_dates[self.native_cutoff_index])
        start_df=projection.discount(start)
        end_df=projection.discount(boundary)
        if self.rate_cutoff:
            end_df*= (projection.discount(boundary+1)/end_df)**(end-boundary)
        ratio=start_df/end_df
        if not isfinite(ratio) or ratio<=0.:
            raise ArithmeticError("native overnight forecast ratio must be positive and finite")
        return ratio

    def forecast_rate(self,projection: ql.YieldTermStructure,*,method="averaged") -> float:
        ratio=self.forecast_ratio(projection)
        tau=fsum(self.native_weights)
        if method=="averaged":
            # AverageONIndexedCouponPricer(Takada), not exact simple average.
            return log(ratio)/tau
        if method=="compounded":
            return (ratio-1.)/tau
        raise ValueError("unsupported native overnight forecast method")


def _daily_dates(start,end,calendar,bdc):
    try:
        dates=list(ql.Schedule(start,end,ql.Period(1,ql.Days),calendar,bdc,bdc,
                               ql.DateGeneration.Backward,False).dates())
    except RuntimeError:
        dates=[start,end]
    dates[0],dates[-1]=start,end
    return dates


def _telescopic_dates(start,end,asof,calendar,bdc,cutoff):
    """Native seven-business-day prefix and cutoff tail."""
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


def resolve_native_overnight_observations(
    *, asof: date, accrual_start: date, accrual_end: date,
    index: ql.OvernightIndex, lookback_days: int=0, rate_cutoff: int=0,
    telescopic: bool=False,
) -> NativeOvernightObservationGrid:
    """Resolve native observation dates for a strictly future, adjusted coupon."""
    if not isinstance(index,ql.OvernightIndex):
        raise ValueError("native overnight observations require an overnight index")
    if any(type(i) is not int or i<0 for i in (lookback_days,rate_cutoff)) or type(telescopic) is not bool:
        raise ValueError("native overnight lookback and cutoff must be nonnegative integer days")
    if any(type(d) is not date for d in (asof,accrual_start,accrual_end)) or accrual_start>=accrual_end:
        raise ValueError("native overnight coupon requires ordered calendar dates")
    calendar,bdc,clock=index.fixingCalendar(),index.businessDayConvention(),index.dayCounter()
    q_asof,start,end=map(ql.Date.from_date,(asof,accrual_start,accrual_end))
    # LastRecentPeriod and odd holiday endpoints use distinct native
    # conventions between average and compounded coupons; no substitution.
    if not calendar.isBusinessDay(start) or not calendar.isBusinessDay(end):
        raise UnsupportedInputError("native overnight forecast requires adjusted business-day accrual endpoints")
    if lookback_days:
        start=calendar.advance(start,-lookback_days,ql.Days,ql.Preceding)
        end=calendar.advance(end,-lookback_days,ql.Days,ql.Preceding)
    daily=_daily_dates(start,end,calendar,bdc)
    native=_telescopic_dates(start,end,q_asof,calendar,bdc,rate_cutoff) if telescopic else daily

    def coordinates(days):
        fixing_dates=tuple(calendar.advance(day,-index.fixingDays(),ql.Days,ql.Preceding)
                           for day in days[:-1])
        if any(fixing<=q_asof for fixing in fixing_dates):
            raise UnsupportedInputError("native overnight forecast requires strictly future fixings")
        return (tuple(day.to_date() for day in days),
                tuple(day.to_date() for day in fixing_dates),
                tuple(clock.yearFraction(a,b) for a,b in zip(days[:-1],days[1:],strict=True)))

    full=coordinates(daily)
    compressed=coordinates(native)
    if rate_cutoff>=min(len(full[-1]),len(compressed[-1])):
        raise UnsupportedInputError("native overnight cutoff exhausts its coupon fixing periods")
    return NativeOvernightObservationGrid(*full,rate_cutoff,*compressed)
