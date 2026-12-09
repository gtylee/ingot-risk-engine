"""Schedule compilation and independent Bachelier pricing for swaptions."""
from __future__ import annotations

from datetime import date
from dataclasses import replace
from math import isfinite, sqrt
from typing import Protocol

import numpy as np
from ingot.curve_views import curve_fingerprint
from ingot.products.normal_option import bachelier_unit_value
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.calibration.lgm.coupon_projection import projected_coupon_amount, resolve_overnight_coupons
from ingot.scenario_identity import canonical_day_counter

from ingot.calibration.lgm.types import (
    FixedSchedule, FloatingCoupon, OvernightFloatingCoupon, OvernightSwaptionConvention,
    SwaptionConvention, SwaptionInstrument,
    SwaptionQuote, _conventions_for_basket,
)


class DateDiscountCurve(Protocol):
    reference_date: date
    day_counter: str
    interpolation: str
    horizon: float
    provenance: str
    interpolation_knots: tuple[tuple[float,float], ...]
    def time_from_date(self, value: date) -> float: ...
    def discount(self, value: float) -> float: ...
    def discount_date(self, value: date) -> float: ...
    def instantaneous_forward(self, value: float) -> float: ...


def source_curve_digest(curve: DateDiscountCurve) -> str:
    """Fingerprint the canonical full source curve, independent of any quote basket."""
    if not getattr(curve,"interpolation_knots",()):
        raise ValueError("calibration requires a source curve with explicit interpolation nodes")
    return curve_fingerprint(curve,(curve.reference_date,),(0.0,))


def _discount_date(curve: DateDiscountCurve, value: date) -> float:
    return float(curve.discount_date(value))


def _calendar_from_name(name: str):
    """Resolve the ORE calendar aliases used by the supported index profiles."""
    import QuantLib as ql
    normalized = name.strip().upper().replace(" ", "")
    if normalized == "TARGET":
        return ql.TARGET()
    if normalized in {"US", "US-SET"}:
        return ql.UnitedStates(ql.UnitedStates.Settlement)
    if normalized in {"UK", "GB", "GBLO"}:
        return ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
    if normalized in {"US,UK", "UK,US"}:
        return ql.JointCalendar(
            ql.UnitedStates(ql.UnitedStates.Settlement),
            ql.UnitedKingdom(ql.UnitedKingdom.Settlement),
        )
    from ingot.conventions.calendars import resolve_calendar
    calendar = resolve_calendar(name)
    if calendar is not None:
        return calendar
    raise ValueError(f"unsupported configured calendar {name!r}")


def _configured_ibor_index(profile):
    """Build the explicitly named standard Ibor index for a resolved profile."""
    from ingot.conventions.indices import make_index
    parts = profile.floating_index_name.split("-")
    if len(parts) != 3 or parts[0] != profile.currency:
        raise ValueError(f"unsupported configured floating index {profile.floating_index_name!r}")
    try:
        index = make_index(profile.floating_index_name)
    except ValueError as exc:
        raise ValueError(f"unsupported configured floating index {profile.floating_index_name!r}") from exc
    if index.currency().code().upper() != profile.currency:
        raise ValueError("QuantLib Ibor index currency differs from the configured model profile")
    return index


def _day_counter_key(value: str) -> str:
    normalized = canonical_day_counter(value).upper().replace(" ", "")
    if normalized in {"ACT/360", "ACTUAL/360"}:
        return "ACT/360"
    if normalized in {"ACT/365F", "ACT/365", "ACTUAL/365", "ACTUAL/365(FIXED)"}:
        return "ACT/365F"
    raise ValueError(f"unsupported configured floating day count {value!r}")


def bachelier_price(forward: float, strike: float, volatility: float, expiry: float, annuity: float, payer: bool = True) -> float:
    """Unit-notional normal-model option price, discounted by the annuity."""
    if volatility < 0 or expiry < 0 or annuity <= 0 or not all(map(isfinite, (forward, strike, volatility, expiry, annuity))):
        raise ValueError("invalid Bachelier inputs")
    return annuity * bachelier_unit_value(forward, strike, volatility * sqrt(expiry), payer)


def compile_instrument(quote: SwaptionQuote, asof: date, curve: DateDiscountCurve, convention: SwaptionConvention, *, projection_curve: DateDiscountCurve | None = None) -> SwaptionInstrument:
    """Compile the contractual schedule and derive forward/annuity from dates."""
    import QuantLib as ql
    profile = convention.profile
    if quote.expiry < asof: raise ValueError("expired swaption quote")
    if asof!=curve.reference_date: raise ValueError("instrument asof must equal the source curve reference date")
    if projection_curve is not None and projection_curve.reference_date!=asof:
        raise ValueError("projection curve reference date differs from discount curve")
    source_digest=source_curve_digest(curve)
    frequency, day_count = convention.fixed_frequency, convention.fixed_day_count
    overnight = isinstance(convention, OvernightSwaptionConvention)
    if overnight:
        from ingot.conventions.indices import make_overnight_index
        index = make_overnight_index(profile.floating_index_name)
        if index.currency().code() != profile.currency:
            raise ValueError("overnight index currency differs from configured profile")
    else:
        _calendar_from_name(profile.calendar)  # Reject unsupported declared profile calendars.
        index = _configured_ibor_index(profile)
        if isinstance(index, ql.OvernightIndex):
            raise ValueError("overnight index requires explicit overnight helper convention")
    # ORE's QuantLib SwaptionHelper builds both swap legs using the selected
    # Ibor index fixing calendar. The volatility-surface calendar is used to
    # resolve the option expiry in the quote parser.
    schedule_calendar = index.fixingCalendar()
    freq = {"1Y": ql.Period(1, ql.Years), "6M": ql.Period(6, ql.Months), "3M": ql.Period(3, ql.Months), "1M": ql.Period(1, ql.Months)}.get(frequency.upper())
    if freq is None: raise ValueError(f"unsupported fixed frequency {frequency!r}")
    bdc = {"FOLLOWING": ql.Following, "MODIFIEDFOLLOWING": ql.ModifiedFollowing, "UNADJUSTED": ql.Unadjusted}.get(convention.business_day_convention.replace(" ", "").upper())
    if bdc is None: raise ValueError(f"unsupported business day convention {convention.business_day_convention!r}")
    dc = {"ACT/365F": ql.Actual365Fixed(), "ACT/360": ql.Actual360(), "30/360": ql.Thirty360(ql.Thirty360.USA),
          "30/360 BOND BASIS": ql.Thirty360(ql.Thirty360.BondBasis)}.get(day_count.upper())
    if dc is None: raise ValueError(f"unsupported fixed-leg day count {day_count!r}")
    def qdate(d): return ql.Date(d.day, d.month, d.year)
    def pydate(d): return date(d.year(), d.month(), d.dayOfMonth())
    schedule = ql.Schedule(qdate(quote.swap_start), qdate(quote.swap_end), freq, schedule_calendar, bdc, bdc, ql.DateGeneration.Forward, False)
    dates = [date(d.year(), d.month(), d.dayOfMonth()) for d in schedule]
    starts, ends, pays, accruals = [], [], [], []
    for a, b in zip(dates, dates[1:]):
        starts.append(a); ends.append(b); pays.append(date((ad := schedule_calendar.adjust(qdate(b), bdc)).year(), ad.month(), ad.dayOfMonth()))
        accruals.append(float(dc.yearFraction(qdate(a), qdate(b))))
    fs = FixedSchedule(tuple(starts), tuple(ends), tuple(pays), tuple(accruals), day_count)
    payment_dfs=tuple(_discount_date(curve,p) for p in pays)
    annuity = sum(a * p for a,p in zip(accruals,payment_dfs))
    p0=_discount_date(curve,asof)
    if not isfinite(p0) or abs(p0-1.0)>1e-10: raise ValueError("discount curve must be normalized to 1.0 on asof")
    if any(not isfinite(x) or x<=0 for x in (*payment_dfs,annuity)): raise ValueError("discount factors and annuity must be finite and positive")
    floating_periods={"1M":ql.Period(1,ql.Months),"3M":ql.Period(3,ql.Months),"6M":ql.Period(6,ql.Months),"12M":ql.Period(12,ql.Months)}
    if overnight:
        float_period = freq
    else:
        try: float_period=floating_periods[convention.floating_frequency.upper()]
        except KeyError as exc: raise ValueError(f"unsupported floating frequency {convention.floating_frequency!r}") from exc
    float_bdc={"FOLLOWING":ql.Following,"MODIFIEDFOLLOWING":ql.ModifiedFollowing,"UNADJUSTED":ql.Unadjusted}.get(convention.floating_business_day_convention.replace(" ","").upper())
    payment_bdc={"FOLLOWING":ql.Following,"MODIFIEDFOLLOWING":ql.ModifiedFollowing,"UNADJUSTED":ql.Unadjusted}.get(convention.floating_payment_convention.replace(" ","").upper())
    if float_bdc is None or payment_bdc is None: raise ValueError("unsupported floating schedule convention")
    if not overnight and index.tenor()!=float_period: raise ValueError("floating index tenor does not match the declared frequency")
    index_day_count=_day_counter_key(index.dayCounter().name())
    declared_day_count=_day_counter_key(convention.floating_day_count)
    if (index.fixingDays()!=convention.floating_fixing_days
            or index_day_count != declared_day_count):
        raise ValueError("floating index metadata differs from the configured model profile")
    if index.businessDayConvention()!=float_bdc or bdc!=index.businessDayConvention():
        raise ValueError("swap schedule business-day convention does not match the configured index")
    float_schedule=ql.Schedule(qdate(quote.swap_start),qdate(quote.swap_end),float_period,schedule_calendar,float_bdc,float_bdc,ql.DateGeneration.Forward,False)
    if overnight:
        floating = resolve_overnight_coupons(float_schedule, index, convention.averaging_method)
    else:
        float_leg=ql.IborLeg([1.0],float_schedule,index,paymentConvention=payment_bdc)
        floating=[]
        for cashflow in float_leg:
            coupon=ql.as_floating_rate_coupon(cashflow)
            fixing=pydate(coupon.fixingDate())
            value, projected_end, projection_accrual = ql_ibor_coupon_projection_period(
                index, coupon.fixingDate(), coupon.accrualEndDate(),
                fixing_days=coupon.fixingDays(),
                at_par=convention.coupon_projection == "at_par",
            )
            value_date=pydate(value)
            index_maturity=pydate(index.maturityDate(value))
            if fixing<quote.expiry: raise ValueError("swaption exercise follows a floating reset and would require fixing history")
            index_accrual=float(index.dayCounter().yearFraction(value,index.maturityDate(value)))
            floating.append(FloatingCoupon(pydate(coupon.accrualStartDate()),pydate(coupon.accrualEndDate()),fixing,value_date,index_maturity,pydate(cashflow.date()),float(coupon.accrualPeriod()),index_accrual,pydate(projected_end),projection_accrual))
    if not floating: raise ValueError("resolved floating schedule is empty")
    # Same-curve and explicit projection use the SAME resolved coupon
    # convention, including indexed or at-par stub forecast dates. The
    # projection/discount clocks may differ: each curve is queried by date.
    projection=curve if projection_curve is None else projection_curve
    projection_p0=_discount_date(projection,asof)
    if not isfinite(projection_p0) or abs(projection_p0-1.0)>1e-10:
        raise ValueError("projection curve must be normalized to 1.0 on asof")
    projected_float_pv=0.0
    for coupon in floating:
        p_payment=_discount_date(curve,coupon.payment_date)
        if isinstance(coupon, OvernightFloatingCoupon):
            if not isfinite(p_payment) or p_payment <= 0:
                raise ValueError("floating payment discount must be finite and positive")
            projected_float_pv += projected_coupon_amount(coupon, projection) * p_payment
        else:
            p_value=_discount_date(projection,coupon.value_date)
            p_maturity=_discount_date(projection,coupon.projection_maturity_date)
            if any(not isfinite(x) or x<=0 for x in (p_value,p_maturity,p_payment)):
                raise ValueError("floating schedule discount factors must be finite and positive")
            index_fwd=(p_value/p_maturity-1.0)/coupon.projection_accrual
            projected_float_pv+=(index_fwd+coupon.spread)*coupon.coupon_accrual*p_payment
    forward=projected_float_pv/annuity
    if quote.strike is not None and convention.smile_policy == "atm_only" and abs(quote.strike-forward)>1e-12:
        raise ValueError("numeric strike against an ATM volatility requires smile_policy='flat_normal'")
    if quote.strike is None: quote=replace(quote,strike=forward)
    if convention.model_day_count not in {"ACT/365F", "ACT/360"}: raise ValueError(f"unsupported model day counter {convention.model_day_count!r}")
    model_basis = 360.0 if convention.model_day_count == "ACT/360" else 365.0
    expiry_time = (quote.expiry-asof).days/model_basis
    volatility_reference_date = quote.volatility_reference_date or asof
    if volatility_reference_date != asof: raise ValueError("volatility reference date must match quote asof")
    quote_basis = 360.0 if quote.volatility_day_counter == "ACT/360" else 365.0
    quote_expiry_time = (quote.expiry-volatility_reference_date).days/quote_basis
    target = bachelier_price(forward, quote.strike, quote.normal_volatility, quote_expiry_time, annuity, quote.payer)
    float_dates={d for c in floating for d in (c.fixing_date,c.value_date,c.projection_maturity_date,c.payment_date,c.accrual_start,c.accrual_end)}
    float_dates.update(c.index_maturity_date for c in floating if isinstance(c, FloatingCoupon))
    curve_dates=tuple(sorted({asof,quote.expiry,quote.swap_start,quote.swap_end,*pays,*float_dates}))
    curve_discounts=tuple(_discount_date(curve,d) for d in curve_dates)
    projection_discounts=tuple(_discount_date(projection_curve,d) for d in curve_dates) if projection_curve is not None else ()
    if any(not isfinite(x) or x<=0 for x in curve_discounts): raise ValueError("curve provenance discounts must be finite and positive")
    return SwaptionInstrument(quote=quote,asof=asof,convention=convention,source_curve_digest=source_digest,
                              curve_dates=curve_dates,curve_discounts=curve_discounts,schedule=fs,
                              floating_schedule=tuple(floating),expiry_time=expiry_time,quote_expiry_time=quote_expiry_time,
                              volatility_reference_date=volatility_reference_date,volatility_day_counter=quote.volatility_day_counter,annuity=annuity,
                              forward=forward,projection_forward=forward,target_price=target,
                              projection_curve_digest=source_curve_digest(projection_curve) if projection_curve is not None else None,
                              projection_discounts=projection_discounts)


def compile_lgm_basket(quotes: tuple[SwaptionQuote, ...] | list[SwaptionQuote], asof: date,
                       discount_curve: DateDiscountCurve, projection_curve: DateDiscountCurve,
                       conventions: SwaptionConvention | tuple[SwaptionConvention, ...] | list[SwaptionConvention]) -> tuple[SwaptionInstrument, ...]:
    """Resolve a dual-curve basket using one explicit profile per quote."""
    if not quotes or len({q.quote_id for q in quotes}) != len(quotes):
        raise ValueError("dual-curve basket requires non-empty unique quotes")
    resolved_conventions = _conventions_for_basket(conventions, len(quotes))
    return tuple(compile_instrument(q,asof,discount_curve,convention,
                                    projection_curve=projection_curve)
                 for q, convention in zip(quotes, resolved_conventions))


def normal_vol_from_price(price: float, forward: float, strike: float, expiry: float, annuity: float, payer: bool) -> float:
    if price < 0: raise ValueError("price must be non-negative")
    lo, hi = 0.0, 1.0
    while bachelier_price(forward, strike, hi, expiry, annuity, payer) < price and hi < 1e6: hi *= 2
    if hi >= 1e6: raise ValueError("implied normal volatility could not be bracketed")
    for _ in range(100):
        mid = (lo + hi) / 2
        if bachelier_price(forward, strike, mid, expiry, annuity, payer) < price: lo = mid
        else: hi = mid
    return (lo + hi) / 2
