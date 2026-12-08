"""Configured normal term-volatility stripping on the index-tenor helper grid.

QuantExt's TermVolatilities + BicubicSpline branch uses the term surface to
price one cap/floor at every index-tenor maturity; its newly introduced
optionlet premium determines the terminal normal volatility. The resulting
surface uses Kruger cubic interpolation in strike and fixing time.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

import QuantLib as ql

from ingot.capfloor.helpers import _native_helper
from ingot.errors import UnsupportedInputError


def cubic_interpolate(xs, ys, x):
    """QuantLib Cubic factory's default Kruger slope interpolation."""
    if len(xs) != len(ys) or len(xs) < 2 or any(b <= a for a,b in zip(xs,xs[1:])):
        raise ValueError("cubic nodes must be increasing and aligned")
    return float(ql.KrugerCubic(tuple(xs), tuple(ys))(x, True))


@dataclass(frozen=True, slots=True)
class CubicOptionletGrid:
    asof: ql.Date
    day_counter: ql.DayCounter
    fixing_dates: tuple[ql.Date, ...]
    fixing_times: tuple[float, ...]
    strikes: tuple[float, ...]
    vols: tuple[tuple[float, ...], ...]
    # Term tenor, strike, original flat helper PV and stripped helper PV.
    quote_residuals: tuple[tuple[str, float, float, float], ...]

    def volatility(self, fixing_date: ql.Date, strike: float, *, extrapolate: bool = False) -> float:
        t = self.day_counter.yearFraction(self.asof, fixing_date)
        return self.volatility_at_time(t, strike, extrapolate=extrapolate)

    def volatility_at_time(self, t: float, strike: float, *, extrapolate: bool = False) -> float:
        """Query the original surface on its explicit source volatility clock."""
        if not isfinite(t) or t < 0 or not isfinite(strike):
            raise ValueError("invalid optionlet fixing date or strike")
        if not extrapolate and (not self.fixing_times[0] <= t <= self.fixing_times[-1]
                                or not self.strikes[0] <= strike <= self.strikes[-1]):
            raise ValueError("optionlet query outside calibrated grid")
        values = tuple(cubic_interpolate(self.strikes, row, strike) for row in self.vols)
        vol = cubic_interpolate(self.fixing_times, values, t)
        if not isfinite(vol) or vol < 0:
            raise ValueError("cubic interpolation produced invalid normal volatility")
        return vol


def _months(period):
    if period.units() == ql.Months:
        return period.length()
    if period.units() == ql.Years:
        return 12 * period.length()
    raise UnsupportedInputError("cubic optionlet strip needs month/year term periods")


def _premium(cp, strike, terms, vols):
    return sum(weight * float(ql.bachelierBlackFormula(cp, strike, forward, vol*sqrt(max(t, 0.0))))
               for (t,forward,weight),vol in zip(terms,vols))


def strip_cubic_normal_optionlets(*, asof: ql.Date, calendar: ql.Calendar,
                                   convention: int, day_counter: ql.DayCounter,
                                   index: ql.IborIndex, discount_curve: ql.YieldTermStructure,
                                   expiries: tuple[str, ...], strikes: tuple[float, ...],
                                   term_vols: tuple[tuple[float, ...], ...],
                                   at_par: bool = True,
                                   minimum_normal_volatility: float = 0.0) -> CubicOptionletGrid:
    """Bootstrap every native index-period caplet, verifying raw term helpers.

    Market selection, term-vol quote IDs and snapshot lineage belong to the
    caller. The numerical kernel needs explicit, dated projection/discount
    curves and a rectangular, increasing source term-vol grid. The explicit
    numerical lower bracket lets an established caller preserve its
    deterministic root convention; it changes no economic market parameter.
    """
    periods = tuple(ql.Period(e) for e in expiries)
    tenor_months = _months(index.tenor())
    maturity_months = tuple(_months(p) for p in periods)
    if (not isfinite(minimum_normal_volatility) or not 0.0 <= minimum_normal_volatility < .5
            or len(periods) < 2 or len(strikes) < 2 or len(periods) != len(term_vols)
            or not tenor_months or any(m < 2*tenor_months or m % tenor_months for m in maturity_months)
            or any(b <= a for a,b in zip(maturity_months,maturity_months[1:]))
            or any(b <= a for a,b in zip(strikes,strikes[1:]))
            or any(len(row)!=len(strikes) or any(not isfinite(v) or v <= 0 for v in row) for row in term_vols)
            or discount_curve.referenceDate() != asof or index.forwardingTermStructure().referenceDate()!=asof):
        raise UnsupportedInputError("invalid cubic normal optionlet inputs or incompatible term pillars")
    settings = ql.Settings.instance()
    old_date, old_mode = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=asof
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()
        matrix=ql.Matrix(len(periods),len(strikes))
        for i,row in enumerate(term_vols):
            for j,value in enumerate(row):
                matrix[i][j]=value
        term_surface=ql.CapFloorTermVolSurface(0,calendar,convention,list(periods),list(strikes),matrix,day_counter)
        term_surface.enableExtrapolation()
        pillars=[]
        prior_dates=()
        solved=[[] for _ in strikes]
        residuals=[]
        quoted={m:i for i,m in enumerate(maturity_months)}
        for months in range(2*tenor_months,maturity_months[-1]+1,tenor_months):
            period=ql.Period(months,ql.Months)
            helper=_native_helper(index,period,strikes[0],asof,calendar)
            coupons=tuple(ql.as_floating_rate_coupon(cf) for cf in helper.floatingLeg())
            dates=tuple(c.fixingDate() for c in coupons)
            if dates[:-1]!=prior_dates or len(dates)!=len(prior_dates)+1 or (prior_dates and dates[-1]<=prior_dates[-1]):
                raise UnsupportedInputError("cap/floor helper grid must add exactly one strictly increasing optionlet")
            prior_dates=dates
            pillars.append(dates[-1])
            terms=tuple((day_counter.yearFraction(asof,c.fixingDate()),float(c.indexFixing()),
                         float(discount_curve.discount(c.date()))*float(c.accrualPeriod())*float(c.nominal()))
                        for c in coupons)
            atm=float(helper.atmRate(discount_curve))
            for j,strike in enumerate(strikes):
                cp=ql.Option.Put if atm > strike else ql.Option.Call
                term_vol=float(term_surface.volatility(period,strike))
                target=_premium(cp,strike,terms,[term_vol]*len(terms))
                known=_premium(cp,strike,terms[:-1],solved[j])
                remaining=target-known
                if remaining<=0:
                    raise UnsupportedInputError(f"nonpositive unstripped premium at {months}M/{strike:g}")
                last=lambda v:_premium(cp,strike,terms[-1:],[v])
                low,high=minimum_normal_volatility,.5
                while last(high)<remaining and high<4.0:
                    high*=2
                if last(low)>remaining or last(high)<remaining:
                    raise UnsupportedInputError(f"no optionlet volatility root at {months}M/{strike:g}")
                for _ in range(64):
                    mid=(low+high)/2
                    if last(mid)<remaining: low=mid
                    else: high=mid
                solved[j].append((low+high)/2)
                if months in quoted:
                    flat_target=_premium(cp,strike,terms,[term_vols[quoted[months]][j]]*len(terms))
                    actual=_premium(cp,strike,terms,solved[j])
                    if abs(actual-flat_target)>1e-8:
                        raise UnsupportedInputError(f"term helper quote failed repricing at {months}M/{strike:g}")
                    residuals.append((expiries[quoted[months]],strike,flat_target,actual))
        rows=tuple(tuple(solved[j][i] for j in range(len(strikes))) for i in range(len(pillars)))
        if len(rows)<2 or any(not isfinite(v) or v<=0 for row in rows for v in row):
            raise UnsupportedInputError("stripped cubic optionlet vols must be finite and positive")
        return CubicOptionletGrid(asof,day_counter,tuple(pillars),tuple(day_counter.yearFraction(asof,d) for d in pillars),
                                  strikes,rows,tuple(residuals))
    finally:
        settings.evaluationDate=old_date
        (ql.IborCoupon.createAtParCoupons if old_mode else ql.IborCoupon.createIndexedCoupons)()
