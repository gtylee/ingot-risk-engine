"""Shared synthetic raw curve and independent QuantLib oracle fixtures."""
from dataclasses import replace
from datetime import date

import QuantLib as ql

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, DepositQuote, MarketConfiguration,
    MarketInputs, NativeCurveRecipe, Portfolio, Swap, SwapLeg, SwapRateQuote, ValuationContext,
)
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.market.native_recipes import resolve_native_curves

ASOF = date(2024, 2, 29)
DISCOUNT = "discount"
PROJECTION = "projection"


def raw_request(currency="GBP", *, extra_trade_discount=False, explicit_discount=False):
    index = {"GBP": "GBP-LIBOR-3M", "EUR": "EUR-EURIBOR-3M"}[currency]
    calendar = {"GBP": "UK", "EUR": "TARGET"}[currency]
    lag = make_index(index).fixingDays()
    discount = NativeCurveRecipe(DISCOUNT, currency, tuple(
        DepositQuote(qid, rate, tenor, 0, calendar, "MF", False, "A365F")
        for qid, rate, tenor in (("long", .04, "5Y"), ("short", .03, "3M"),
                                ("3y", .036, "3Y"), ("1y", .032,"1Y"))), "A360")
    dated = DatedCurve(DISCOUNT, currency, ((ASOF,1.),(date(2025,3,1),.96),
                                           (date(2030,2,28),.82)), "A360")
    if explicit_discount:
        discount=dated
    projection=NativeCurveRecipe(PROJECTION,currency, (
        SwapRateQuote("swap-4y", .046, "4Y", lag, calendar, "MF", False, "1Y", "A365F", index, "MF"),
        DepositQuote("short", .04, "3M", 0, calendar, "MF", False, "A365F"),
        SwapRateQuote("swap-2y", .043, "2Y", lag, calendar, "MF", False, "1Y", "A365F", index, "MF"),
    ), "A365F", discount_curve_id=DISCOUNT)
    other=replace(dated,curve_id="unselected")
    pricing_discount=DISCOUNT
    if extra_trade_discount:
        pricing_discount="trade-discount"
        other=replace(dated,curve_id=pricing_discount)
    market=MarketInputs(ASOF,(projection,other,discount),{},"raw direct input quotes")
    start,end=date(2024,4,2),date(2026,4,2)
    trade=Swap("swap-1","cp","net",(
        SwapLeg(True,currency,1e6,"fixed",start,end,"1Y",calendar,"MF","MF","A365F",fixed_rate=.04),
        SwapLeg(False,currency,1e6,"float",start,end,"3M",calendar,"MF","MF","A365F",index=index,
                spread=.001,fixing_days_explicit=False),
    ))
    config=MarketConfiguration("m",{currency:pricing_discount},{index:PROJECTION})
    return AnalyticsRequest(ValuationContext(ASOF,currency),Portfolio((trade,)),market,config,
                            analytics=AnalyticsSelection(pricing=True,cashflows=False))


def second_trade(first):
    start,end=date(2024,6,3),date(2027,6,3)
    legs=tuple(replace(leg,start=start,end=end,notional=1.7e6,
                      fixed_rate=.037 if leg.leg_type=="fixed" else None) for leg in first.legs)
    return replace(first,trade_id="swap-2",legs=legs)


def independent_bump(market,key,amount):
    """Construct raw quote bump independently of the Jacobian's source helper."""
    curves=[]
    count=0
    for spec in market.curves:
        if isinstance(spec,NativeCurveRecipe) and spec.curve_id==key.qualifier:
            quotes=[]
            for quote in spec.quotes:
                if quote.quote_id==key.coordinate_value("quote"):
                    quote=replace(quote,rate=quote.rate+amount)
                    count+=1
                quotes.append(quote)
            spec=replace(spec,quotes=tuple(quotes))
        curves.append(spec)
    assert count==1
    return replace(market,curves=tuple(curves))


def independent_price(request, market):
    """Fresh QL primal calibration + independent QL VanillaSwap instruments."""
    built,_=resolve_native_curves(market)
    handles={}
    for curve in built.values():
        dates,dfs=zip(*curve.knots)
        qcurve=ql.DiscountCurve([ql.Date.from_date(d) for d in dates],list(dfs),day_counter(curve.day_count))
        handles[curve.curve_id]=ql.YieldTermStructureHandle(qcurve)
    cfg=request.market_configuration
    settings=ql.Settings.instance()
    old=settings.evaluationDate
    old_par=ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=ql.Date.from_date(request.context.asof)
        ql.IborCoupon.createIndexedCoupons()
        value=0.
        for trade in request.portfolio.trades:
            fixed,float_leg=trade.legs
            calendar=ql.UnitedKingdom() if fixed.currency=="GBP" else ql.TARGET()
            index=make_index(float_leg.index,forwarding_curve=handles[cfg.projection_curves[float_leg.index]])
            schedules=tuple(ql.Schedule(ql.Date.from_date(leg.start),ql.Date.from_date(leg.end),ql.Period(leg.tenor),
                                        calendar,ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Forward,False)
                            for leg in trade.legs)
            swap=ql.VanillaSwap(ql.VanillaSwap.Payer if fixed.payer else ql.VanillaSwap.Receiver,
                                fixed.notional,schedules[0],fixed.fixed_rate,day_counter(fixed.day_count),
                                schedules[1],index,float_leg.spread,day_counter(float_leg.day_count),
                                ql.ModifiedFollowing,True)
            swap.setPricingEngine(ql.DiscountingSwapEngine(handles[cfg.discount_curves[fixed.currency]]))
            value+=swap.NPV()
        return value
    finally:
        settings.evaluationDate=old
        (ql.IborCoupon.createAtParCoupons if old_par else ql.IborCoupon.createIndexedCoupons)()
