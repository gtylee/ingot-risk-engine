from datetime import date, timedelta
from dataclasses import replace

import numpy as np
import pytest
import QuantLib as ql
from types import SimpleNamespace

from ingot.domain.cashflows import CashflowSpec
from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
from ingot.scenario_pricing.lgm_convolution import LgmConvolution
from ingot.scenario_pricing.lgm_option_rollback import (BermudanOvernightCouponBinding,
    native_lgm_option_continuation)
from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.exercise_coupon_fraction import coupon_fraction
from ingot.simulation.lgm import LGM1F, LGMParams


def test_shifted_gaussian_rollback_has_native_flat_tail_interpolation():
    model = LGM1F(LGMParams.constant(.01, .03, shift=-4.))
    solver = LgmConvolution(model, 3., 10, 3., 10)
    y, weights = solver.weights()
    assert len(y) == solver.size == 61
    assert all(weights >= 0)
    assert weights.sum() == pytest.approx(1., abs=1e-13)
    assert weights == pytest.approx(weights[::-1], abs=1e-13)
    # Independent quadrature of a piecewise linear payoff on the same grid.
    t0,t1 = 2.,5.
    x0,x1 = solver.state(t0),solver.state(t1)
    std = np.sqrt(model.zeta(t1)-model.zeta(t0))
    payoff = np.maximum(x1-.003,0.)
    value = solver.rollback(payoff,t1,t0)
    # Native rollback linearly samples the payoff on its integration y grid.
    # The numerical grid is intentionally coarse, so compare its actual
    # Gaussian integral at a convergence-scale, not false exact equality.
    quadrature_x, quadrature_w = np.polynomial.legendre.leggauss(200)
    z = 10*quadrature_x
    gaussian_density = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    for row in (20,30,40):
        expected = 10*np.dot(quadrature_w,
            np.interp(x0[row]+std*z,x1,payoff)*gaussian_density)
        assert value[row] == pytest.approx(expected, abs=5e-5)
    np.testing.assert_allclose(solver.rollback(np.ones(solver.size)*3,t1,0),3.,atol=1e-12)


def test_source_broken_coupon_ratio_uses_notice_lag_and_clamping():
    assert coupon_fraction(start=1., end=2., notice=.5, notice_days=30) == 1.
    assert coupon_fraction(start=1., end=2., notice=2., notice_days=0) == 0.
    assert coupon_fraction(start=1., end=2., notice=1.5, notice_days=0) == .5
    assert coupon_fraction(start=1., end=2., notice=1.5, notice_days=30) == pytest.approx(.5-30/365.25)


def test_broken_coupon_and_signed_penalty_numeric_engine_against_cash_payoff():
    # A zero-vol and zero-curve fixture gives a closed-form independently
    # calculated broken coupon PV, even with the native shifted LGM model.
    asof = date(2030,1,2)
    notice1 = asof + timedelta(days=100)
    notice2 = asof + timedelta(days=250)
    start = asof + timedelta(days=50)
    end = asof + timedelta(days=365)
    paths=2
    clock=ql.Actual365Fixed()
    index=ql.Euribor3M()
    fixing=_date(index.fixingDate(ql.Date.from_date(start)))
    name="EUR-EURIBOR-3M"
    fixed=CashflowSpec("option",0,0,end,start,end,1.,1000.,False,"EUR",fixed_rate=.1)
    # Tiny zero-rate floating leg adds no amount and tests the named index path.
    floating=replace(CashflowSpec("option",1,0,end,start,end,1.,1000.,True,"EUR",
        index=name,fixing_date=fixing),gearing=2.,spread=.01)
    curve=SimpleNamespace(term_structure=SimpleNamespace(dayCounter=lambda: clock))
    bind=SimpleNamespace(curve=curve)
    dts=(asof,notice1,notice2,end)
    market=SimpleNamespace(paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=dts),path_ids=(0,1)),
        measure_currency="EUR", projection_curves={name:bind},
        conditional_projection_curves={name:curve}, discount_curves={"EUR":bind},
        conditional_curve_grid=ScenarioCurveGrid(("1Y","2Y"),"LogLinear","FlatFwd","a"*64),
        moving_curve_discount_nodes=lambda *a,**k:np.ones((paths,3)),
        process_time=lambda _:0., forward_rate=lambda *a,**k:np.zeros(paths))
    bindings=SimpleNamespace(market=market,cashflows=(fixed,floating),ibor_indices={name:index},
                            index_backfills={(floating.trade_id,1,0):SimpleNamespace(update_date=notice1,
                                period=SimpleNamespace(value_date=notice1,maturity_date=notice2,accrual=.25))},
                            observed_fixings={})
    model=LGM1F(LGMParams.constant(0.,.03,shift=-2.))
    solver=LgmConvolution(model,3.,10,3.,10)
    args=dict(bindings=bindings,trade_id="option",notices=(notice1,notice2),solver=solver,
              model_clock=clock,mid_coupon=True,notice_calendar=ql.NullCalendar())
    result=native_lgm_option_continuation(**args,rebates=((notice1,-10.),(notice2,-40.)))
    # The native rate is zero, so the geared 2x index contributes zero; the
    # contractual 1% spread remains additive to the geared fixing.
    first=(365-100)/(365-50)*90.-10.
    second=(365-250)/(365-50)*90.-40.
    np.testing.assert_allclose(result[0],max(0.,first,second),rtol=0,atol=1e-12)
    np.testing.assert_allclose(result[1],max(0.,second),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(result[2:],0.)
    # A sufficiently punitive termination fee eliminates exercise value.
    np.testing.assert_array_equal(native_lgm_option_continuation(**args,
        rebates=((notice1,-1000.),(notice2,-1000.))),0.)


def _date(q):
    return date(q.year(),q.month(),q.dayOfMonth())


def test_direct_pricing_curves_zero_vol_payoff():
    from ingot.scenario_pricing.lgm_option_rollback import price_lgm_option_on_curves
    asof = date(2030, 1, 2)
    notice = asof + timedelta(days=100)
    start = notice + timedelta(days=7)
    end = start + timedelta(days=365)
    clock = ql.Actual365Fixed()
    qasof = ql.Date.from_date(asof)
    curve = ql.FlatForward(qasof, 0., clock)
    index = ql.GBPLibor(ql.Period("3M"), ql.YieldTermStructureHandle(curve))
    name = "GBP-LIBOR-3M"
    fixing = _date(index.fixingDate(ql.Date.from_date(start)))
    fixed = CashflowSpec("option",0,0,end,start,end,1.,1000.,False,"GBP",fixed_rate=.1)
    floating = CashflowSpec("option",1,0,end,start,end,1.,1000.,True,"GBP",index=name,fixing_date=fixing)
    model = LGM1F(LGMParams.constant(0.,.03))
    solver = LgmConvolution(model,3.,10,3.,10)
    args = dict(asof=asof,flows=(fixed,floating),index=index,discount_curve=curve,
        projection_curve=curve,observed_fixings={},notices=(notice,),solver=solver,model_clock=clock)
    assert price_lgm_option_on_curves(**args) == pytest.approx(100.,abs=1e-10)
    with pytest.raises(ValueError, match="future notices"):
        price_lgm_option_on_curves(**{**args,"notices":(asof,)})


def test_direct_pricing_curves_broken_coupon_and_delayed_penalty():
    from ingot.scenario_pricing.lgm_option_rollback import price_lgm_option_on_curves
    asof=date(2030,1,2)
    start=asof+timedelta(days=50);notice=asof+timedelta(days=100)
    end=asof+timedelta(days=365);fee_date=notice+timedelta(days=10)
    clock=ql.Actual365Fixed()
    curve=ql.FlatForward(ql.Date.from_date(asof),0.,clock)
    index=ql.GBPLibor(ql.Period("3M"),ql.YieldTermStructureHandle(curve))
    fixed=CashflowSpec("option",0,0,end,start,end,1.,1000.,False,"GBP",fixed_rate=.1)
    floating=CashflowSpec("option",1,0,end,start,end,1.,1000.,True,"GBP",index="GBP-LIBOR-3M",
        fixing_date=_date(index.fixingDate(ql.Date.from_date(start))))
    solver=LgmConvolution(LGM1F(LGMParams.constant(0.,.03)),3.,10,3.,10)
    args=dict(asof=asof,flows=(fixed,floating),index=index,discount_curve=curve,
        projection_curve=curve,observed_fixings={},notices=(notice,),solver=solver,model_clock=clock,
        mid_coupon=True,notice_calendar=ql.NullCalendar(),notice_days=2)
    expected=100*(265/315-2*365/365.25/315)-10
    assert price_lgm_option_on_curves(**args,rebates=((fee_date,-10.),))==pytest.approx(expected,abs=1e-9)
    assert price_lgm_option_on_curves(**args,rebates=((fee_date,-1000.),))==0
    with pytest.raises(ValueError,match="invalid numerical swaption notice or rebate"):
        price_lgm_option_on_curves(**args,rebates=((notice-timedelta(days=1),-10.),))


def test_compounded_overnight_continuation_and_scenario_identity_binding():
    from ingot.cashflows.native_path_book import _ql_compounded_rate_basis
    asof=date(2030,1,2); notice1=asof+timedelta(days=100); notice2=asof+timedelta(days=200)
    index=ql.Eonia()
    calendar=index.fixingCalendar()
    start=calendar.advance(ql.Date.from_date(notice2),10,ql.Days)
    end=calendar.advance(start,90,ql.Days)
    pay=end
    coupon=ql.OvernightIndexedCoupon(pay,1000.,start,end,index,1.,.01,dayCounter=ql.Actual360())
    pydate=lambda d:date(d.year(),d.month(),d.dayOfMonth())
    fixings,values,weights=tuple(coupon.fixingDates()),tuple(coupon.valueDates()),tuple(coupon.dt())
    basis=_ql_compounded_rate_basis(index)
    rate_accrual=(index.dayCounter().yearFraction(values[0],values[-1]) if basis=="index"
                  else coupon.accrualPeriod())
    scenario=ScenarioIdentity("on-bermudan","EUR","EUR","LGM",asof,
                              "Actual/365 (Fixed)",(0,))
    geometry=OvernightPathCoupon("option",1,0,pydate(pay),pydate(start),pydate(end),
        coupon.accrualPeriod(),rate_accrual,basis,1000.,True,"EUR","EUR-EONIA",.01,
        tuple(map(pydate,fixings)),tuple(map(pydate,values)),tuple(weights))
    on=CashflowSpec("option",1,0,pydate(pay),pydate(start),pydate(end),
        coupon.accrualPeriod(),1000.,True,"EUR",index="EUR-EONIA",fixing_date=pydate(fixings[0]))
    fixed=CashflowSpec("option",0,0,pydate(pay),pydate(start),pydate(end),
        coupon.accrualPeriod(),1000.,False,"EUR",fixed_rate=.02)
    identity=scenario
    clock=ql.Actual365Fixed(); qasof=ql.Date.from_date(asof)
    curve=ql.FlatForward(qasof,0.,clock)
    source=SimpleNamespace(term_structure=curve)
    name="EUR-EONIA"
    dates=(asof,notice1,notice2,pydate(pay))
    market=SimpleNamespace(
        paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=dates),path_ids=(0,),identity=identity),
        measure_currency="EUR",conditional_projection_curves={name:curve},
        projection_curves={name:SimpleNamespace(curve=source)},
        discount_curves={"EUR":SimpleNamespace(curve=source)},conditional_discount_curves={},
        conditional_curve_grid=ScenarioCurveGrid(("1Y","2Y"),"LogLinear","FlatFwd","a"*64),
        moving_curve_discount_nodes=lambda *a,**k:np.ones((1,3)))
    bindings=SimpleNamespace(market=market,cashflows=(fixed,on),ibor_indices={name:index},
        index_backfills={},observed_fixings={})
    binding=BermudanOvernightCouponBinding((geometry,),index,name,{},identity)
    result=native_lgm_option_continuation(bindings=bindings,trade_id="option",
        notices=(notice1,notice2),solver=LgmConvolution(LGM1F(LGMParams.constant(0.,.03)),
        3.,10,3.,10),model_clock=clock,overnight_binding=binding)
    assert result[0,0]==pytest.approx(1000.*coupon.accrualPeriod()*.01,abs=1e-10)
    wrong=replace(binding,scenario_identity=replace(identity,run_id="different-run"))
    with pytest.raises(ValueError,match="scenario identity"):
        native_lgm_option_continuation(bindings=bindings,trade_id="option",
            notices=(notice1,notice2),solver=LgmConvolution(LGM1F(LGMParams.constant(0.,.03)),
            3.,10,3.,10),model_clock=clock,overnight_binding=wrong)


def test_overnight_fixing_updates_are_half_open_and_persist_across_observations():
    from ingot.scenario_pricing.lgm_observation_curve import update_overnight_fixing_history
    index=ql.Sonia()
    name="GBP-SONIA"
    previous=date(2030,1,7); valuation=date(2030,1,10)
    clock=ql.Actual365Fixed()
    history={}
    fixings=tuple(previous+timedelta(days=i) for i in range(5))
    def update(previous,valuation,rate):
        def discount(day):
            return np.exp(-np.array(rate)*clock.yearFraction(ql.Date.from_date(valuation),ql.Date.from_date(day)))
        update_overnight_fixing_history(history=history,index_name=name,index=index,
            fixing_dates=fixings,previous=previous,valuation=valuation,date_discount=discount)
    update(previous,valuation,[.01,.03])
    expected=np.expm1(np.array([.01,.03])/365)*365
    assert set(history)=={(name,d) for d in fixings[:3]}
    for day in fixings[:3]:
        np.testing.assert_allclose(history[name,day],expected,atol=1e-12,rtol=0)
    update(valuation,valuation+timedelta(days=1),[.02,.04])
    np.testing.assert_allclose(history[name,valuation],np.expm1(np.array([.02,.04])*3/365)*365/3,atol=1e-12,rtol=0)
    np.testing.assert_allclose(history[name,previous],expected,atol=1e-12,rtol=0)
    assert (name,valuation+timedelta(days=1)) not in history


def test_moved_curve_view_uses_fixed_original_interpolation_knots():
    from ingot.scenario_pricing.lgm_observation_curve import fixed_curve_knots, curve_discount
    asof=date(2030,1,2); observation=date(2030,2,5)
    clock=ql.Actual365Fixed()
    grid=ScenarioCurveGrid(("1M","3M"),"LogLinear","FlatFwd","a"*64)
    knots=fixed_curve_knots(grid,asof,clock)
    moved=tuple(clock.yearFraction(ql.Date.from_date(observation),ql.Date.from_date(d)) for d in grid.node_dates(observation))
    assert knots[1] != moved[1]
    nodes=np.log(np.array([[1.,.99,.98]]))
    np.testing.assert_allclose(curve_discount(knots,nodes,31/365),[.99],rtol=0,atol=1e-15)


def test_overnight_prefix_today_known_only_when_published_and_missing_history_fails():
    from ingot.scenario_pricing.lgm_observation_curve import overnight_prefix
    past=date(2030,1,7); today=date(2030,1,8)
    coupon=SimpleNamespace(index="GBP-SONIA",fixing_dates=(past,today),weights=(1/365,1/365))
    yesterday=np.array([.01,.02])
    history={(coupon.index,past):yesterday}
    factor,count=overnight_prefix(coupon,today,history)
    assert count==1
    np.testing.assert_array_equal(factor,1+yesterday/365)
    history[coupon.index,today]=.03
    factor,count=overnight_prefix(coupon,today,history)
    assert count==2
    np.testing.assert_array_equal(factor,(1+yesterday/365)*(1+.03/365))
    with pytest.raises(ValueError,match="missing source historical Bermudan overnight fixing"):
        overnight_prefix(coupon,today,{})
