"""Full quote rebootstrap parity: independent native instruments and AAD chaining."""
from dataclasses import replace
from datetime import date
from math import isfinite

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, DepositQuote, MarketConfiguration,
    MarketInputs, NativeCurveRecipe, Portfolio, Swap, SwapLeg, SwapRateQuote, ValuationContext,
    native_quote_factor, run,
)
from ingot.aad import differentiate_swap_npv, prepare_swap_npv
from ingot.aad_quotes import (
    differentiate_swap_market_quotes, prepare_quote_jacobian, project_swap_quote_risk,
)
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.market.native_recipes import resolve_native_curves
from ingot.market.quote_jacobian_contracts import FD_STEPS, METHOD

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


def test_actual_helper_axis_order_receipts_and_coupled_dependency_without_torch():
    req=raw_request()
    snap=prepare_quote_jacobian(req.market,curve_ids=(PROJECTION,))
    assert snap.closure_curve_ids==(DISCOUNT,PROJECTION)
    assert len(snap.quote_axis.keys)==7 and len(snap.bump_receipts)==42
    assert snap.quote_axis.keys[:4]==tuple(native_quote_factor(DISCOUNT,q) for q in ("short","1y","3y","long"))
    assert snap.quote_axis.keys[4:]==tuple(native_quote_factor(PROJECTION,q) for q in ("short","swap-2y","swap-4y"))
    assert all(d.unit=="decimal_rate" for d in snap.quote_axis.definitions)
    assert snap.condition_number<2 and snap.max_bumped_residual<1e-10
    matrix=np.asarray(snap.jacobian)
    # A discount 3Y deposit quote affects its own node and downstream swap
    # calibration nodes. Projection quote never changes discount nodes.
    assert abs(matrix[2,2])>.5 and abs(matrix[5,2])>.001
    assert np.array_equal(matrix[:4,4:],np.zeros((4,3)))
    assert np.max(np.abs(matrix-np.asarray(snap.fine_jacobian)))<1e-7
    assert len(set(snap.quote_axis.keys))==len(snap.quote_axis.keys)
    assert next(c for c in snap.dated_market.curves if c.curve_id=="unselected")==req.market.curves[1]
    reordered=replace(req.market,curves=tuple(reversed(req.market.curves)))
    other=prepare_quote_jacobian(reordered,curve_ids=(PROJECTION,DISCOUNT))
    assert other.identity==snap.identity and other.jacobian==snap.jacobian
    # Bootstrap and preparation require no Torch or native pricing call.
    plan=prepare_swap_npv(replace(req,market=snap.dated_market))
    assert plan.risk_axis==snap.node_axis


@pytest.mark.parametrize("currency",["GBP","EUR"])
def test_reusable_quote_chain_matches_full_rebootstrap_for_every_quote(currency,monkeypatch):
    pytest.importorskip("torch")
    req=raw_request(currency)
    snap=prepare_quote_jacobian(req.market,curve_ids=(DISCOUNT,PROJECTION))
    first=req.portfolio.trades[0]
    second=second_trade(first)
    other=replace(req,portfolio=Portfolio((second,)))
    portfolio=replace(req,portfolio=Portfolio((first,second)))
    import ingot.market.quote_jacobian as builder
    def forbidden(*_args,**_kwargs):
        raise AssertionError("reused Jacobian must not bootstrap again")
    monkeypatch.setattr(builder,"resolve_native_curves",forbidden)
    result=differentiate_swap_market_quotes(portfolio,snap)
    a=differentiate_swap_market_quotes(req,snap)
    b=differentiate_swap_market_quotes(other,snap)
    assert result.method==METHOD and result.objective.derivative_method=="hybrid"
    assert result.objective.market_treatment=="rebuilt_market"
    assert a.snapshot_identity==b.snapshot_identity==result.snapshot_identity==snap.identity
    assert a.plan_identity!=b.plan_identity
    assert result.npv==pytest.approx(a.npv+b.npv,abs=1e-7)
    assert result.delta_per_bp==pytest.approx(np.asarray(a.delta_per_bp)+np.asarray(b.delta_per_bp),abs=1e-8)
    assert result.npv==pytest.approx(independent_price(portfolio,portfolio.market),abs=1e-7,rel=1e-12)
    for key,ad in zip(result.quote_axis.keys,result.delta_per_bp,strict=True):
        values=[]
        for h in FD_STEPS:
            up=independent_price(portfolio,independent_bump(portfolio.market,key,h))
            down=independent_price(portfolio,independent_bump(portfolio.market,key,-h))
            values.append((up-down)/(2*h)*1e-4)
        richardson=(100*values[1]-values[0])/99
        for fd in (*values[1:],richardson):
            assert abs(ad-fd)<=max(1e-5,1e-6*abs(fd))
    # Exercise the actual existing native high-level API in addition to the
    # in-process independent QL instrument path. This quote is coupled.
    base=run(portfolio)
    assert result.npv==pytest.approx(sum(base.pricing.npvs.values()),abs=1e-7)
    key=native_quote_factor(DISCOUNT,"3y")
    h=1e-6
    direct=[]
    for bump in (h,-h):
        shifted=run(replace(portfolio,market=independent_bump(portfolio.market,key,bump)))
        direct.append(sum(shifted.pricing.npvs.values()))
    fd=(direct[0]-direct[1])/(2*h)*1e-4
    assert result.delta_per_bp[result.quote_axis.keys.index(key)]==pytest.approx(fd,abs=1e-5,rel=1e-6)


def test_upstream_quote_with_no_direct_pv_node_is_retained():
    pytest.importorskip("torch")
    req=raw_request(extra_trade_discount=True)
    snap=prepare_quote_jacobian(req.market,curve_ids=(PROJECTION,"trade-discount"))
    plan=prepare_swap_npv(replace(req,market=snap.dated_market))
    assert DISCOUNT not in dict(plan.selection.curve_sources) and DISCOUNT in snap.closure_curve_ids
    result=project_swap_quote_risk(snap,plan,differentiate_swap_npv(plan))
    key=native_quote_factor(DISCOUNT,"3y")
    value=result.delta_per_bp[result.quote_axis.keys.index(key)]
    assert abs(value)>.01
    h=1e-6
    fd=(independent_price(req,independent_bump(req.market,key,h))-
        independent_price(req,independent_bump(req.market,key,-h)))/(2*h)*1e-4
    assert value==pytest.approx(fd,abs=1e-5,rel=1e-6)


def test_explicit_dated_dependency_has_zero_quote_derivative_rows():
    req=raw_request(explicit_discount=True)
    snap=prepare_quote_jacobian(req.market,curve_ids=(PROJECTION,))
    assert len(snap.quote_axis.keys)==3 and len(snap.node_axis.keys)==5
    assert np.array_equal(np.asarray(snap.jacobian)[:2],np.zeros((2,3)))
    assert all(k.qualifier==PROJECTION for k in snap.quote_axis.keys)


def test_rejects_missing_or_cyclic_source_and_changed_native_receipts():
    req=raw_request()
    proj,other,discount=req.market.curves
    missing=replace(req.market,curves=(proj,other))
    with pytest.raises(ValueError,match="dependency"):
        prepare_quote_jacobian(missing,curve_ids=(PROJECTION,))
    cycle=replace(discount,quotes=(*discount.quotes,proj.quotes[0]),discount_curve_id=PROJECTION)
    with pytest.raises(ValueError,match="cyclic"):
        prepare_quote_jacobian(replace(req.market,curves=(proj,cycle)),curve_ids=(PROJECTION,))
    with pytest.raises(ValueError,match="at least one calibrated"):
        prepare_quote_jacobian(req.market,curve_ids=("unselected",))
    snap=prepare_quote_jacobian(req.market,curve_ids=(PROJECTION,))
    with pytest.raises(ValueError,match="ordered native receipt"):
        replace(snap,bump_receipts=tuple(reversed(snap.bump_receipts)))
    r=snap.bump_receipts[0]
    # Source-bound receipt for the wrong bump sign cannot authenticate.
    with pytest.raises(ValueError,match="provenance|source"):
        wrong=replace(r,built_curves=snap.bump_receipts[1].built_curves,
                      calibrations=snap.bump_receipts[1].calibrations)
        replace(snap,bump_receipts=(wrong,*snap.bump_receipts[1:]))
    receipt=r.calibrations[0]
    bad=replace(receipt,pillars=(replace(receipt.pillars[0],residual=1e-7),*receipt.pillars[1:]))
    with pytest.raises(ValueError,match="residual"):
        replace(snap,bump_receipts=(replace(r,calibrations=(bad,*r.calibrations[1:])),*snap.bump_receipts[1:]))


def test_different_market_or_plan_result_cannot_reuse_jacobian():
    pytest.importorskip("torch")
    req=raw_request()
    snap=prepare_quote_jacobian(req.market,curve_ids=(DISCOUNT,PROJECTION))
    key=snap.quote_axis.keys[0]
    changed=replace(req,market=independent_bump(req.market,key,1e-4))
    with pytest.raises(ValueError,match="raw request market"):
        differentiate_swap_market_quotes(changed,snap)
    other=prepare_quote_jacobian(changed.market,curve_ids=(DISCOUNT,PROJECTION))
    plan=prepare_swap_npv(replace(changed,market=other.dated_market))
    with pytest.raises(ValueError,match="curve sources"):
        project_swap_quote_risk(snap,plan,differentiate_swap_npv(plan))
    original=prepare_swap_npv(replace(req,market=snap.dated_market))
    with pytest.raises(ValueError,match="exact completed"):
        project_swap_quote_risk(snap,original,differentiate_swap_npv(plan))
