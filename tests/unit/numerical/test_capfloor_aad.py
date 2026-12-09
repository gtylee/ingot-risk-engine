"""Independent native cap/floor engines and deep-tail smooth sensitivities."""
from dataclasses import replace
from datetime import date
from math import erfc, exp, log, pi, sqrt

import numpy as np
import pytest
import QuantLib as ql

from ingot.aad import (
    FlatOptionletVolQuote, NumericalBackend, differentiate_capfloor_npv,
    evaluate_capfloor_npv, prepare_capfloor_npv,
)
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.domain.context import ValuationContext
from ingot.domain.trades import CapFloorTrade
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.products.normal_option import bachelier_graph_value, bachelier_unit_value
from ingot.products.black_option import black_graph_value, black_scalar_value

ASOF = date(2025, 1, 2)


def qdate(day):
    return ql.Date.from_date(day)


def make_leg(trade, index, at_par):
    calendar = resolve_calendar(trade.calendar)
    schedule = ql.Schedule(qdate(trade.start), qdate(trade.end), ql.Period(trade.index_period),
                           calendar, ql.ModifiedFollowing, ql.ModifiedFollowing,
                           ql.DateGeneration.Forward, False)
    lag = trade.fixing_days if trade.fixing_days_explicit else index.fixingDays()
    return ql.IborLeg([trade.notional], schedule, index, day_counter(trade.coupon_day_count),
                      ql.ModifiedFollowing, [lag], [trade.gearing], [trade.spread],
                      paymentCalendar=calendar, withIndexedCoupons=not at_par)


def source(index_name, model, negative, at_par, historical, alias, option_type, position, gearing=1.2):
    ccy = index_name[:3]
    tenor = index_name.rsplit('-', 1)[1]
    calendars = {"USD":"US", "EUR":"TARGET", "GBP":"UK"}
    index = make_index(index_name)
    index_clock = "A365F" if index.dayCounter().name() == ql.Actual365Fixed().name() else "A360"
    trade = CapFloorTrade("cap", "client", "net", ccy, index_name, option_type, position,
                          2.1e6, -.008 if negative else .025, .001, gearing,
                          date(2024,11,4) if historical else date(2025,4,2), date(2027,10,12),
                          tenor, calendars[ccy], "MF", "MF", "A365F", index_clock,
                          index.fixingDays(), True)
    nodes = ((ASOF, 1.), (date(2025,7,2), 1.005 if negative else .982),
             (date(2028,4,3), 1.023 if negative else .91))
    projection_nodes = ((ASOF,1.), (date(2025,7,2),1.012 if negative else .971),
                        (date(2028,4,3), 1.04 if negative else .87))
    discount = DatedCurve("discount", ccy, nodes, day_count="A365F")
    projection = DatedCurve("projection", ccy, projection_nodes, day_count="A360")
    config = MarketConfiguration("m", {ccy:discount.curve_id},
        {index_name:discount.curve_id if alias else projection.curve_id})
    clock = "A360" if at_par else "A365F"
    quote = FlatOptionletVolQuote("explicit-flat", index_name, ASOF,
        .007 if model == "normal" else .24, model, clock,
        .045 if model == "shifted_lognormal" else 0.)
    fixing_rows = {}
    for flow in make_leg(trade,index,at_par):
        coupon = ql.as_floating_rate_coupon(flow)
        if coupon.date() > qdate(ASOF) and coupon.fixingDate() <= qdate(ASOF):
            fixing_rows[(index_name,coupon.fixingDate().to_date())] = -.011 if negative else .031
    market = MarketInputs(ASOF,(discount,projection),fixing_rows,"explicit")
    return trade, ValuationContext(ASOF,ccy), market, config, quote, at_par


CASES = [
    ("USD-LIBOR-3M", "normal", False, False, False, False, "cap", 1.),
    ("GBP-LIBOR-6M", "normal", True, True, False, False, "floor", -1.),
    ("EUR-EURIBOR-3M", "normal", False, True, True, False, "floor", 1.),
    ("EUR-EURIBOR-3M", "shifted_lognormal", True, False, True, False, "cap", 1.),
    ("USD-LIBOR-6M", "shifted_lognormal", False, True, False, True, "floor", -1.),
]


def _snapshot_index_history(index):
    # QuantLib's timeSeries() inserts an empty history if none existed.
    # Preserve both the actual entries and whether the name existed at all.
    if index.name() not in ql.IndexManager.instance().histories():
        return None
    series = index.timeSeries()
    return tuple(zip(series.dates(), series.values(), strict=True))


def _restore_index_history(index, previous):
    index.clearFixings()
    if previous is not None:
        if previous:
            dates, values = zip(*previous, strict=True)
            index.addFixings(dates, values, True)
        else:
            index.timeSeries()  # restore an originally present empty history



def oracle(plan, values, raw):
    trade, context, market, config, quote, at_par = raw
    rates = dict(zip(plan.risk_axis.keys, values, strict=True))
    handles = {}
    for curve in market.curves:
        if curve.curve_id not in dict(plan.selection.curve_sources):
            continue
        dc = day_counter(curve.day_count)
        dfs = [1.]
        for day, df in curve.knots[1:]:
            key = next(k for k in rates if k.kind == "ZERO_RATE" and k.qualifier == curve.curve_id
                       and k.coordinate_value("date") == day.isoformat())
            t = dc.yearFraction(qdate(ASOF),qdate(day))
            z = -log(df)/t
            dfs.append(df if rates[key] == z else exp(-rates[key]*t))
        handles[curve.curve_id] = ql.YieldTermStructureHandle(ql.DiscountCurve(
            [qdate(day) for day,_ in curve.knots], dfs, dc))
    settings = ql.Settings.instance()
    old, old_today, old_par = settings.evaluationDate, settings.enforcesTodaysHistoricFixings, ql.IborCoupon.usingAtParCoupons()
    index = None
    history_captured = False
    previous = None
    manager = ql.IndexManager.instance()
    histories_before = set(manager.histories())
    try:
        settings.evaluationDate = qdate(ASOF)
        settings.enforcesTodaysHistoricFixings = True
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()
        index = make_index(trade.index,forwarding_curve=handles[config.projection_curves[trade.index]])
        # The independent QuantLib oracle consumes only the provided
        # fixings, not histories left legitimately by other test cases.
        previous = _snapshot_index_history(index)
        history_captured = True
        index.clearFixings()
        for (name,day),value in market.fixings.items():
            if name == trade.index:
                index.addFixing(qdate(day), value)
        leg = make_leg(trade,index,at_par)
        live_coupons = [ql.as_floating_rate_coupon(flow) for flow in leg if flow.date() > qdate(ASOF)]
        assert len(live_coupons) == len(plan.optionlets)
        for coupon,row in zip(live_coupons,plan.optionlets,strict=True):
            assert (coupon.date().to_date(), coupon.fixingDate().to_date(), coupon.accrualPeriod()) == (row.payment,row.fixing,row.coupon_accrual)
        instrument = ql.Cap(leg,[trade.strike]) if trade.option_type == "cap" else ql.Floor(leg,[trade.strike])
        voltype = ql.Normal if quote.model == "normal" else ql.ShiftedLognormal
        surface = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
            qdate(ASOF), ql.NullCalendar(), ql.Unadjusted, values[-1], day_counter(quote.day_count), voltype, quote.displacement))
        d = handles[config.discount_curves[trade.currency]]
        engine = ql.BachelierCapFloorEngine(d,surface) if quote.model == "normal" else ql.BlackCapFloorEngine(d,surface,quote.displacement)
        instrument.setPricingEngine(engine)
        return trade.position * instrument.NPV()
    finally:
        try:
            if history_captured:
                _restore_index_history(index, previous)
                assert _snapshot_index_history(index) == previous
                assert set(manager.histories()) == histories_before
        finally:
            (ql.IborCoupon.createAtParCoupons if old_par else ql.IborCoupon.createIndexedCoupons)()
            settings.evaluationDate,settings.enforcesTodaysHistoricFixings = old,old_today


def prepare(raw):
    t,c,m,cfg,q,at_par = raw
    return prepare_capfloor_npv(t,c,m,cfg, quote=q, at_par=at_par)


@pytest.mark.parametrize("args",CASES)
def test_capfloor_numpy_native_value(args):
    raw = source(*args)
    plan = prepare(raw)
    expected = oracle(plan,plan.factor_values,raw)
    value = evaluate_capfloor_npv(plan,backend=NumericalBackend.numpy())
    assert float(value) == pytest.approx(expected, abs=1e-7, rel=1e-12)
    assert len(plan.factor_values) == (3 if args[5] else 5)
    assert any(r.observed_fixing is not None for r in plan.optionlets) == args[4]


@pytest.mark.parametrize("args",CASES)
def test_capfloor_torch_native_risk(args):
    pytest.importorskip("torch")
    raw=source(*args)
    plan=prepare(raw)
    result=differentiate_capfloor_npv(plan)
    assert result.npv == pytest.approx(oracle(plan,plan.factor_values,raw),abs=1e-7,rel=1e-12)
    assert len(result.rate_delta_per_bp)==len(plan.zero_rates)
    assert result.volatility_delta_per_unit==((plan.quote.definition.key,result.gradient.values[-1]),)
    assert result.gradient.units[-1]==f"currency_amount/{plan.quote.definition.unit}"
    for i,(key,grad) in enumerate(zip(result.gradient.factor_keys,result.gradient.values,strict=True)):
        native_deltas, numpy_deltas = [], []
        for h in (1e-5,1e-6,1e-7):
            up,down=list(plan.factor_values),list(plan.factor_values)
            up[i]+=h;down[i]-=h
            native_deltas.append((oracle(plan,up,raw)-oracle(plan,down,raw))/(2*h))
            num=NumericalBackend.numpy()
            numpy_deltas.append((float(evaluate_capfloor_npv(plan,backend=num,factor_values=num.array(up)))
                -float(evaluate_capfloor_npv(plan,backend=num,factor_values=num.array(down))))/(2*h))
        # Coarse central bumps have O(h^2) truncation at non-negligible
        # option curvature. Check both finer bumps and an independent
        # Richardson extrapolation of the first two, not an enlarged gate.
        scale=1e-4
        for deltas in (native_deltas,numpy_deltas):
            richardson=(100*deltas[1]-deltas[0])/99
            for fd in (*deltas[1:],richardson):
                tol=max(1e-5,abs(fd*scale)*1e-6)
                assert abs((grad-fd)*scale)<=tol


@pytest.mark.parametrize("x",[0.,5.,8.,11.999,12.,12.001,20.,30.])
@pytest.mark.parametrize("call",[True,False])
def test_normal_smooth_tail_graph(x,call):
    torch=pytest.importorskip("torch")
    backend=NumericalBackend.torch()
    strike=-.02
    sigma=.001
    f=strike+(-x if call else x)*sigma
    forward=backend.array([f],requires_grad=True)
    stddev=backend.array([sigma],requires_grad=True)
    value=bachelier_graph_value(forward,backend.array([strike]),stddev,call,ops=backend)
    df,dvol=torch.autograd.grad(value.sum(),(forward,stddev))
    actual_x=abs(f-strike)/sigma
    assert value.item()==pytest.approx(bachelier_unit_value(f,strike,sigma,call),rel=2e-11,abs=0.)
    assert df.item()==pytest.approx((1 if call else -1)*.5*erfc(actual_x/sqrt(2)),rel=2e-10,abs=0.)
    assert dvol.item()==pytest.approx(exp(-.5*actual_x**2)/sqrt(2*pi),rel=2e-10,abs=0.)


@pytest.mark.parametrize("forward,strike,sigma,call",[(.04,.04,.2,True),(.04,.04,.2,False),(.019,.055,.15,True),(.08,.025,.15,False)])
def test_black_smooth_tail_graph(forward,strike,sigma,call):
    torch=pytest.importorskip("torch")
    ops=NumericalBackend.torch()
    f=ops.array([forward],requires_grad=True)
    s=ops.array([sigma],requires_grad=True)
    value=black_graph_value(f,ops.array([strike]),s,call,ops=ops)
    d1=log(forward/strike)/sigma+.5*sigma
    df,dv=torch.autograd.grad(value.sum(),(f,s))
    assert value.item()==pytest.approx(ql.blackFormula(ql.Option.Call if call else ql.Option.Put,strike,forward,sigma),rel=5e-12,abs=1e-20)
    assert df.item()==pytest.approx((.5*erfc(-d1/sqrt(2)) if call else -.5*erfc(d1/sqrt(2))),rel=1e-10,abs=0.)
    assert dv.item()==pytest.approx(forward*exp(-.5*d1*d1)/sqrt(2*pi),rel=1e-10,abs=0.)


def test_capfloor_explicit_scope_and_source_binding():
    trade,c,m,cfg,q,at_par=source(*CASES[3])
    plan=prepare((trade,c,m,cfg,q,at_par))
    with pytest.raises(ValueError,match="positive"):
        replace(q,volatility=0.)
    with pytest.raises(ValueError,match="named index"):
        prepare((trade,c,m,cfg,replace(q,index="EUR-EURIBOR-6M"),at_par))
    with pytest.raises(ValueError,match="same-asof|market asof"):
        prepare((trade,c,m,cfg,replace(q,asof=date(2025,1,1)),at_par))
    with pytest.raises(ValueError,match="missing supplied historical"):
        prepare((trade,c,replace(m,fixings={}),cfg,q,at_par))
    with pytest.raises(ValueError,match="shifted strike"):
        prepare((replace(trade,strike=-.10),c,m,cfg,q,at_par))
    with pytest.raises(ValueError,match="positive"):
        invalid=replace(q,displacement=.008)
        bad=prepare((trade,c,m,cfg,invalid,at_par))
        evaluate_capfloor_npv(bad,backend=NumericalBackend.numpy())
    with pytest.raises(ValueError,match="projection dates"):
        row=next(r for r in plan.optionlets if r.observed_fixing is None)
        replace(plan,optionlets=tuple(replace(r,expiry_time=r.expiry_time+.01) if r==row else r for r in plan.optionlets))
    with pytest.raises(UnsupportedAnalyticsError,match="trade-currency"):
        prepare((trade,replace(c,base_currency="USD"),m,cfg,q,at_par))
    new=replace(plan,quote=replace(q,volatility=q.volatility+.01))
    assert new.risk_axis.identity==plan.risk_axis.identity and new.identity!=plan.identity


def test_known_at_strike_is_constant_and_vol_projection_risk_zero():
    pytest.importorskip("torch")
    trade,c,market,cfg,quote,at_par=source(*CASES[2])
    # Retain just the first unpaid, already fixed optionlet; its strike
    # exactly equals the known coupon rate. There is no live fixing kink.
    trade=replace(trade,end=date(2025,2,4),strike=.031*trade.gearing+trade.spread)
    raw=(trade,c,market,cfg,quote,at_par)
    plan=prepare(raw)
    assert len(plan.optionlets)==1 and plan.optionlets[0].observed_fixing==.031
    value=differentiate_capfloor_npv(plan)
    assert value.npv==pytest.approx(oracle(plan,plan.factor_values,raw),abs=1e-7)
    assert value.gradient.values[-1]==0
    assert all(v==0 for key,v in zip(value.gradient.factor_keys,value.gradient.values)
               if key.qualifier=="projection")


@pytest.mark.parametrize("option_type",["cap","floor"])
def test_negative_gearing_matches_exact_positive_gearing_native_equivalent(option_type):
    pytest.importorskip("torch")
    trade,c,m,cfg,q,at_par=source(*CASES[1],gearing=-1.2)
    trade=replace(trade,option_type=option_type)
    raw=(trade,c,m,cfg,q,at_par)
    plan=prepare(raw)
    # QL's raw Cap/Floor engine rejects negative gearing. Algebraically
    # transform g<0 into the opposite option on |g|F with effective strike.
    equivalent=replace(trade,option_type="floor" if option_type=="cap" else "cap",
                       gearing=abs(trade.gearing),spread=0.,strike=abs(trade.gearing)*plan.effective_strike)
    transformed=(equivalent,c,m,cfg,q,at_par)
    target=prepare(transformed)
    actual=differentiate_capfloor_npv(plan)
    expected=differentiate_capfloor_npv(target)
    assert actual.npv==pytest.approx(oracle(target,target.factor_values,transformed),abs=1e-7)
    assert actual.gradient.values==pytest.approx(expected.gradient.values,rel=1e-12,abs=1e-8)


@pytest.mark.parametrize("a",[5.,12.,20.,30.])
@pytest.mark.parametrize("call",[True,False])
def test_black_deep_tail_positive_integral(a,call):
    torch=pytest.importorskip("torch")
    ops=NumericalBackend.torch()
    strike,sigma=.04,.2
    forward=strike*exp(((-a if call else a)+.5*sigma)*sigma)
    f,s=ops.array([forward],requires_grad=True),ops.array([sigma],requires_grad=True)
    pv=black_graph_value(f,ops.array([strike]),s,call,ops=ops)
    # Independently integrate positive payoff in the lognormal exercise tail.
    # Use t=a*y to reduce the integral range to [0,64], whose remainder is
    # dominated by exp(-t) times a mild positive exponential.
    nodes,weights=np.polynomial.legendre.leggauss(96)
    t=32*(nodes+1)
    payoff=np.expm1(sigma*t/a) if call else -np.expm1(-sigma*t/a)
    expected=strike*exp(-.5*a*a)/(a*sqrt(2*pi))*np.dot(32*weights,payoff*np.exp(-t-t*t/(2*a*a)))
    assert expected>0
    assert pv.item()==pytest.approx(expected,rel=2e-10,abs=0)
    d1=log(forward/strike)/sigma+.5*sigma
    df,dv=torch.autograd.grad(pv.sum(),(f,s))
    assert df.item()==pytest.approx(.5*erfc(-d1/sqrt(2)) if call else -.5*erfc(d1/sqrt(2)),rel=2e-10,abs=0)
    assert dv.item()==pytest.approx(forward*exp(-.5*d1*d1)/sqrt(2*pi),rel=2e-10,abs=0)


@pytest.mark.parametrize("stddev",[.9999e-4,1e-4,1.0001e-4,1e-5,1e-10,1e-14])
@pytest.mark.parametrize("call",[True,False])
def test_tiny_positive_black_atm_keeps_time_value_and_vega(stddev,call):
    torch=pytest.importorskip("torch")
    from math import erf
    ops=NumericalBackend.torch()
    f,s=ops.array([.04],requires_grad=True),ops.array([stddev],requires_grad=True)
    p=black_graph_value(f,ops.array([.04]),s,call,ops=ops)
    expected=.04*erf(stddev/(2*sqrt(2)))
    assert p.item()==pytest.approx(expected,rel=2e-12,abs=0.)
    df,dv=torch.autograd.grad(p.sum(),(f,s))
    assert df.item()==pytest.approx(.5*erfc(-.5*stddev/sqrt(2)) if call else -.5*erfc(.5*stddev/sqrt(2)),rel=1e-12)
    assert dv.item()==pytest.approx(.04*exp(-stddev**2/8)/sqrt(2*pi),rel=1e-12)


def test_numpy_and_scalar_small_stddev_and_deep_tail_values_without_torch():
    from math import erf
    ops = NumericalBackend.numpy()
    for call in (True, False):
        strike = .04
        tiny = 1e-14
        expected = strike * erf(tiny / (2 * sqrt(2)))
        p = black_graph_value(ops.array([strike]), ops.array([strike]), ops.array([tiny]), call, ops=ops)
        assert p[0] == pytest.approx(expected, rel=2e-12, abs=0.)
        assert black_scalar_value(strike, strike, tiny, call) == pytest.approx(expected, rel=2e-12, abs=0.)
        # Deep OTM normal option uses the existing independent stable scalar
        # kernel; NumPy must retain its tiny time value without Torch.
        strike, sigma = -.02, .001
        f = strike + (-30 if call else 30) * sigma
        expected = bachelier_unit_value(f, strike, sigma, call)
        p = bachelier_graph_value(ops.array([f]), ops.array([strike]), ops.array([sigma]), call, ops=ops)
        assert expected > 0
        assert p[0] == pytest.approx(expected, rel=2e-11, abs=0.)
