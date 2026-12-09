"""Explicit all-forecast native QuantExt overnight coupon valuation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.cashflows.native_overnight_observations import (
    NativeOvernightObservationGrid, resolve_native_overnight_observations,
)
from ingot.conventions.indices import make_overnight_index


@dataclass(frozen=True, slots=True)
class NativeOvernightForecastSpec:
    """Accrual and observation clocks are deliberately separate.

    Only strictly future observations and additive spread are represented.
    Native ORE lookback shifts the observation weights as well as dates.
    """
    index: str
    accrual_start: date
    accrual_end: date
    asof: date
    notional: float
    method: str="compounded"
    lookback_days: int=0
    rate_cutoff_days: int=0
    payment_lag_business_days: int=0
    gearing: float=1.
    spread: float=0.
    payer_sign: int=1
    telescopic_value_dates: bool=False

    def __post_init__(self):
        if (not isinstance(self.index,str) or not self.index.strip()
                or any(type(d) is not date for d in (self.asof,self.accrual_start,self.accrual_end))
                or not self.asof<self.accrual_start<self.accrual_end):
            raise ValueError("native forecast requires a named index and ordered future coupon dates")
        if (self.method not in {"compounded","averaged"}
                or any(type(i) is not int or i<0 for i in
                       (self.lookback_days,self.rate_cutoff_days,self.payment_lag_business_days))
                or type(self.telescopic_value_dates) is not bool):
            raise ValueError("native overnight forecast method or observation terms are invalid")
        if (type(self.payer_sign) is not int or self.payer_sign not in {-1,1}
                or any(isinstance(x,bool) or not isinstance(x,(float,int)) or not isfinite(x)
                       for x in (self.notional,self.gearing,self.spread)) or self.notional<0):
            raise ValueError("native overnight forecast amount terms are invalid")


@dataclass(frozen=True, slots=True)
class NativeOvernightForecastValue:
    amount: float
    rate: float
    index_rate: float
    accrual_fraction: float
    payment_date: date
    observations: NativeOvernightObservationGrid


def value_native_overnight_forecast(
    spec: NativeOvernightForecastSpec, projection: ql.YieldTermStructure,
    *, payment_day_counter: ql.DayCounter, payment_calendar: ql.Calendar,
    payment_convention: int,
) -> NativeOvernightForecastValue:
    """Value native Takada averaging or compounded projected cutoff exactly.

    QuantLib owns the date, calendar, and curve primitives. No global
    evaluation date or fixing history needs changing in this all-forward lane.
    """
    if (not isinstance(spec,NativeOvernightForecastSpec)
            or not isinstance(projection,ql.YieldTermStructure)
            or projection.referenceDate()!=ql.Date.from_date(spec.asof)
            or not isinstance(payment_day_counter,ql.DayCounter)
            or not isinstance(payment_calendar,ql.Calendar)):
        raise ValueError("native overnight forecast requires explicit same-asof curve and payment conventions")
    index=make_overnight_index(spec.index)
    observations=resolve_native_overnight_observations(
        asof=spec.asof,accrual_start=spec.accrual_start,accrual_end=spec.accrual_end,
        index=index,lookback_days=spec.lookback_days,rate_cutoff=spec.rate_cutoff_days,
        telescopic=spec.telescopic_value_dates,
    )
    index_rate=observations.forecast_rate(projection,method=spec.method)
    rate=spec.gearing*index_rate+spec.spread
    start,end=map(ql.Date.from_date,(spec.accrual_start,spec.accrual_end))
    accrual=payment_day_counter.yearFraction(start,end)
    payment=payment_calendar.advance(end,spec.payment_lag_business_days,ql.Days,payment_convention).to_date()
    amount=spec.payer_sign*spec.notional*rate*accrual
    if accrual<=0 or payment<spec.accrual_end or not all(isfinite(v) for v in (rate,amount)):
        raise ValueError("invalid native overnight payment geometry or amount")
    return NativeOvernightForecastValue(amount,rate,index_rate,accrual,payment,observations)
