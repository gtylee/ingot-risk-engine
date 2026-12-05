"""Schedule compilation and independent Bachelier pricing for swaptions."""
from __future__ import annotations

from datetime import date
from dataclasses import replace
from math import exp, isfinite, pi, sqrt
from typing import Protocol

import numpy as np
from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import canonical_day_counter

from ingot.calibration.lgm.types import FixedSchedule, FloatingCoupon, SwaptionConvention, SwaptionInstrument, SwaptionQuote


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


def bachelier_price(forward: float, strike: float, volatility: float, expiry: float, annuity: float, payer: bool = True) -> float:
    """Unit-notional normal-model option price, discounted by the annuity."""
    if volatility < 0 or expiry < 0 or annuity <= 0 or not all(map(isfinite, (forward, strike, volatility, expiry, annuity))):
        raise ValueError("invalid Bachelier inputs")
    sign = 1.0 if payer else -1.0
    std = volatility * sqrt(expiry)
    d = sign * (forward - strike)
    if std <= 1e-16: return annuity * max(d, 0.0)
    z = d / std
    cdf = 0.5 * (1.0 + __import__("math").erf(z / sqrt(2.0)))
    return annuity * (d * cdf + std * exp(-0.5 * z * z) / sqrt(2.0 * pi))


def compile_instrument(quote: SwaptionQuote, asof: date, curve: DateDiscountCurve, convention: SwaptionConvention, *, projection_curve: DateDiscountCurve | None = None) -> SwaptionInstrument:
    """Compile the contractual schedule and derive forward/annuity from dates."""
    import QuantLib as ql
    if convention.currency != "EUR":
        raise ValueError("GBP requires the explicit MinimalSetup GBP swap-index compiler")
    if quote.expiry < asof: raise ValueError("expired swaption quote")
    if asof!=curve.reference_date: raise ValueError("instrument asof must equal the source curve reference date")
    if projection_curve is not None and (projection_curve.reference_date!=asof or canonical_day_counter(projection_curve.day_counter)!=canonical_day_counter(curve.day_counter)):
        raise ValueError("projection curve reference date or clock differs from discount curve")
    curve_day_counter=canonical_day_counter(curve.day_counter)
    source_digest=source_curve_digest(curve)
    frequency, calendar, business_day_convention, day_count = convention.fixed_frequency, convention.calendar, convention.business_day_convention, convention.fixed_day_count
    cal = {"TARGET": ql.TARGET}.get(calendar.upper())
    if cal is None: raise ValueError(f"unsupported calendar {calendar!r}")
    freq = {"1Y": ql.Period(1, ql.Years), "6M": ql.Period(6, ql.Months), "3M": ql.Period(3, ql.Months)}.get(frequency.upper())
    if freq is None: raise ValueError(f"unsupported fixed frequency {frequency!r}")
    bdc = {"FOLLOWING": ql.Following, "MODIFIEDFOLLOWING": ql.ModifiedFollowing, "UNADJUSTED": ql.Unadjusted}.get(business_day_convention.replace(" ", "").upper())
    if bdc is None: raise ValueError(f"unsupported business day convention {business_day_convention!r}")
    dc = {"ACT/365F": ql.Actual365Fixed(), "ACT/360": ql.Actual360(), "30/360": ql.Thirty360(ql.Thirty360.USA),
          "30/360 BOND BASIS": ql.Thirty360(ql.Thirty360.BondBasis)}.get(day_count.upper())
    if dc is None: raise ValueError(f"unsupported fixed-leg day count {day_count!r}")
    def qdate(d): return ql.Date(d.day, d.month, d.year)
    def pydate(d): return date(d.year(), d.month(), d.dayOfMonth())
    schedule = ql.Schedule(qdate(quote.swap_start), qdate(quote.swap_end), freq, cal(), bdc, bdc, ql.DateGeneration.Forward, False)
    dates = [date(d.year(), d.month(), d.dayOfMonth()) for d in schedule]
    starts, ends, pays, accruals = [], [], [], []
    for a, b in zip(dates, dates[1:]):
        starts.append(a); ends.append(b); pays.append(date((ad := cal().adjust(qdate(b), bdc)).year(), ad.month(), ad.dayOfMonth()))
        accruals.append(float(dc.yearFraction(qdate(a), qdate(b))))
    fs = FixedSchedule(tuple(starts), tuple(ends), tuple(pays), tuple(accruals), day_count)
    payment_dfs=tuple(_discount_date(curve,p) for p in pays)
    annuity = sum(a * p for a,p in zip(accruals,payment_dfs))
    p0=_discount_date(curve,asof)
    if not isfinite(p0) or abs(p0-1.0)>1e-10: raise ValueError("discount curve must be normalized to 1.0 on asof")
    if any(not isfinite(x) or x<=0 for x in (*payment_dfs,annuity)): raise ValueError("discount factors and annuity must be finite and positive")
    floating_periods={"1M":ql.Period(1,ql.Months),"3M":ql.Period(3,ql.Months),"6M":ql.Period(6,ql.Months),"12M":ql.Period(12,ql.Months)}
    try: float_period=floating_periods[convention.floating_frequency.upper()]
    except KeyError as exc: raise ValueError(f"unsupported floating frequency {convention.floating_frequency!r}") from exc
    float_bdc={"FOLLOWING":ql.Following,"MODIFIEDFOLLOWING":ql.ModifiedFollowing,"UNADJUSTED":ql.Unadjusted}.get(convention.floating_business_day_convention.replace(" ","").upper())
    payment_bdc={"FOLLOWING":ql.Following,"MODIFIEDFOLLOWING":ql.ModifiedFollowing,"UNADJUSTED":ql.Unadjusted}.get(convention.floating_payment_convention.replace(" ","").upper())
    if float_bdc is None or payment_bdc is None: raise ValueError("unsupported floating schedule convention")
    index_factories={"1M":ql.Euribor1M,"3M":ql.Euribor3M,"6M":ql.Euribor6M}
    index=(ql.Euribor(ql.Period(12,ql.Months)) if convention.floating_frequency.upper()=="12M"
           else index_factories[convention.floating_frequency.upper()]())
    if index.tenor()!=float_period: raise ValueError("floating index tenor does not match the declared frequency")
    index_day_count=index.dayCounter().name().upper().replace(" ","")
    declared_day_count=convention.floating_day_count.upper().replace(" ","")
    if declared_day_count not in {"ACT/360","ACTUAL/360"}: raise ValueError("only Actual/360 Euribor accrual is supported")
    if index.fixingDays()!=convention.floating_fixing_days or index_day_count!="ACTUAL/360":
        raise ValueError("floating index metadata does not match the declared Euribor conventions")
    if index.businessDayConvention()!=float_bdc: raise ValueError("floating index business-day convention does not match the declared convention")
    float_schedule=ql.Schedule(qdate(quote.swap_start),qdate(quote.swap_end),float_period,cal(),float_bdc,float_bdc,ql.DateGeneration.Forward,False)
    float_leg=ql.IborLeg([1.0],float_schedule,index,paymentConvention=payment_bdc)
    floating=[]
    for cashflow in float_leg:
        coupon=ql.as_floating_rate_coupon(cashflow)
        fixing=pydate(coupon.fixingDate())
        value_date=pydate(index.valueDate(coupon.fixingDate()))
        index_maturity=pydate(index.maturityDate(index.valueDate(coupon.fixingDate())))
        if fixing<quote.expiry: raise ValueError("swaption exercise follows a floating reset and would require fixing history")
        index_accrual=float(index.dayCounter().yearFraction(index.valueDate(coupon.fixingDate()),index.maturityDate(index.valueDate(coupon.fixingDate()))))
        floating.append(FloatingCoupon(pydate(coupon.accrualStartDate()),pydate(coupon.accrualEndDate()),fixing,value_date,index_maturity,pydate(cashflow.date()),float(coupon.accrualPeriod()),index_accrual))
    if not floating: raise ValueError("resolved floating schedule is empty")
    float_pv=0.0
    projected_float_pv=0.0
    for coupon in floating:
        p_value=_discount_date(curve,coupon.value_date)
        # Euribor forecasts from the fixing value date to the index maturity;
        # the resulting fixing is applied over the coupon's contractual
        # accrual, which can differ for adjusted irregular periods.
        p_maturity=_discount_date(curve,coupon.index_maturity_date)
        projection=projection_curve or curve
        p_projected_value=_discount_date(projection,coupon.value_date)
        p_projected_maturity=_discount_date(projection,coupon.index_maturity_date)
        p_coupon_end=_discount_date(curve,coupon.accrual_end)
        p_payment=_discount_date(curve,coupon.payment_date)
        if any(not isfinite(x) or x<=0 for x in (p_value,p_maturity,p_coupon_end,p_payment)):
            raise ValueError("floating schedule discount factors must be finite and positive")
        # The resolved swap index forward uses the coupon accrual end for its
        # par rate. Keep the index's own value/maturity projection separately
        # for conditional LGM coupon cashflows (including adjusted stubs).
        contract_fwd=(p_value/p_coupon_end-1.0)/coupon.coupon_accrual
        index_fwd=(p_projected_value/p_projected_maturity-1.0)/coupon.index_accrual
        if convention.coupon_projection == "at_par":
            index_fwd=(p_projected_value/_discount_date(projection,coupon.accrual_end)-1.0)/coupon.coupon_accrual
        float_pv += (contract_fwd*coupon.coupon_accrual+coupon.spread*coupon.coupon_accrual)*p_payment
        projected_float_pv += (index_fwd*coupon.coupon_accrual+coupon.spread*coupon.coupon_accrual)*p_payment
    forward=(projected_float_pv if projection_curve is not None else float_pv)/annuity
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
    float_dates={d for c in floating for d in (c.fixing_date,c.value_date,c.index_maturity_date,c.payment_date,c.accrual_start,c.accrual_end)}
    curve_dates=tuple(sorted({asof,quote.expiry,quote.swap_start,quote.swap_end,*pays,*float_dates}))
    curve_discounts=tuple(_discount_date(curve,d) for d in curve_dates)
    projection_discounts=tuple(_discount_date(projection_curve,d) for d in curve_dates) if projection_curve is not None else ()
    if any(not isfinite(x) or x<=0 for x in curve_discounts): raise ValueError("curve provenance discounts must be finite and positive")
    return SwaptionInstrument(quote=quote,asof=asof,convention=convention,source_curve_digest=source_digest,
                              curve_dates=curve_dates,curve_discounts=curve_discounts,schedule=fs,
                              floating_schedule=tuple(floating),expiry_time=expiry_time,quote_expiry_time=quote_expiry_time,
                              volatility_reference_date=volatility_reference_date,volatility_day_counter=quote.volatility_day_counter,annuity=annuity,
                              forward=forward,projection_forward=projected_float_pv/annuity,target_price=target,
                              projection_curve_digest=source_curve_digest(projection_curve) if projection_curve is not None else None,
                              projection_discounts=projection_discounts)


def compile_lgm_basket(quotes: tuple[SwaptionQuote, ...] | list[SwaptionQuote], asof: date,
                       discount_curve: DateDiscountCurve, projection_curve: DateDiscountCurve,
                       convention: SwaptionConvention) -> tuple[SwaptionInstrument, ...]:
    """Resolve a named-index dual-curve basket for the calibration bootstrap."""
    if not quotes or len({q.quote_id for q in quotes}) != len(quotes):
        raise ValueError("dual-curve basket requires non-empty unique quotes")
    return tuple(compile_instrument(q,asof,discount_curve,convention,
                                    projection_curve=projection_curve) for q in quotes)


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
