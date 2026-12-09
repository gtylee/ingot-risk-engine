"""Independent covariance, curve fit, G2 option and native XVA gates."""
from dataclasses import replace
from datetime import date,timedelta
from math import exp,pi,sqrt

import numpy as np
import pytest
import QuantLib as ql

from ingot import DatedCurve
from ingot.native_gaussian_lgm2 import gaussian_curve_view,run_gaussian_lgm2_xva
from ingot.simulation.gaussian_lgm2 import (GaussianLgm2,GaussianLgm2Parameters,
    GaussianVolatility,simulate_gaussian_lgm2)
from ingot.simulation.grid import SimulationGrid
from ingot.calibration.gaussian_lgm2 import prepare_gaussian_swaption,price_gaussian_swaption
from ingot.calibration.lgm.types import (SwaptionQuote,SwaptionInstrument,SwaptionConvention,
    SwaptionModelProfile,FixedSchedule,FloatingCoupon)
from ingot.calibration.lgm.swaption import source_curve_digest,bachelier_price

ASOF=date(2024,2,1)


def fixture():
    horizon=ASOF+timedelta(days=365*20)
    dc=DatedCurve("disc","EUR",((ASOF,1.),(horizon,exp(-.025*20))),"A365F")
    curve=gaussian_curve_view(dc,ASOF,"ACT/365F")
    p=GaussianLgm2Parameters(ASOF,"ACT/365F",.015,.20,-.6,
        GaussianVolatility((.75,2.1),(.012,.008,.014)),GaussianVolatility((1.2,3.),(.018,.011,.009)))
    return curve,p


def test_piecewise_exact_covariance_crossing_separate_knots_and_zero_reversion():
    _,p=fixture()
    p=replace(p,mean_reversion_a=0.)
    model=GaussianLgm2(p)
    x,w=np.polynomial.legendre.leggauss(32)
    left,right=.2,3.4
    edges=sorted({left,right,*p.volatility_a.knots,*p.volatility_b.knots})
    expected=np.zeros((2,2))
    for a,b in zip(edges,edges[1:]):
        t=(a+b)/2+(b-a)/2*x
        va=np.array([p.volatility_a.at(ti) for ti in t])
        vb=np.array([p.volatility_b.at(ti) for ti in t])*np.exp(.2*t)
        expected[0,0]+=(b-a)/2*(w@(va*va))
        expected[1,1]+=(b-a)/2*(w@(vb*vb))
        expected[0,1]+=(b-a)/2*(w@(p.correlation*va*vb))
    expected[1,0]=expected[0,1]
    np.testing.assert_allclose(model.covariance(left,right),expected,rtol=2e-13,atol=1e-17)
    np.testing.assert_allclose(model.covariance(0,right),model.covariance(0,1.5)+model.covariance(1.5,right),rtol=1e-14)
    assert model.loading(3.4)[0]==3.4
    assert np.linalg.eigvalsh(model.covariance(left,right))[0]>0


def test_constant_vol_bond_curve_and_option_matches_native_quantlib_g2():
    curve,p=fixture()
    p=replace(p,volatility_a=GaussianVolatility((),(.012,)),
              volatility_b=GaussianVolatility((),(.018,)))
    model=GaussianLgm2(p)
    qasof=ql.Date.from_date(ASOF)
    qcurve=ql.FlatForward(qasof,.025,ql.Actual365Fixed())
    g2=ql.G2(ql.YieldTermStructureHandle(qcurve),p.mean_reversion_a,.012,
             p.mean_reversion_b,.018,p.correlation)
    # Independent OU-coordinate transform: y=exp(-a*t)(X+int dZ H).
    a=np.array((p.mean_reversion_a,p.mean_reversion_b))
    corr=np.array(((1.,p.correlation),(p.correlation,1.)))
    sigma=np.array((.012,.018))
    step,w=np.polynomial.legendre.leggauss(48)
    for t,T in ((.25,3.),(2.1,7.2),(5.,19.)):
        drift=np.zeros(2)
        for u,weight in zip((step+1)*t/2,w*t/2):
            alpha=sigma*np.exp(a*u)
            h=-np.expm1(-a*u)/a
            drift+=weight*((np.outer(alpha,alpha)*corr)@h)
        for X in ((.01,-.03),(0.,0.),(-.015,.005)):
            y=np.exp(-a*t)*(np.array(X)+drift)
            expected=g2.discountBond(t,T,ql.Array(list(y)))
            assert model.bond(t,T,X,curve)==pytest.approx(expected,abs=2e-13,rel=2e-13)
        # Bond option: discounted lognormal conditional bond under t-forward.
        strike=.91;forward=curve.discount(T)/curve.discount(t)
        dh=model.loading(T)-model.loading(t)
        std=sqrt(dh@model.covariance(0,t)@dh)
        actual=ql.blackFormula(ql.Option.Call,strike,forward,std,curve.discount(t))
        expected=g2.discountBondOption(ql.Option.Call,strike,t,T)
        assert actual==pytest.approx(expected,abs=1e-13,rel=1e-11)


def test_constant_vol_physical_swaption_matches_native_g2_zero_lag_telescope():
    curve,p=fixture()
    p=replace(p,volatility_a=GaussianVolatility((),(.012,)),
              volatility_b=GaussianVolatility((),(.018,)))
    qasof=ql.Date.from_date(ASOF)
    calendar=ql.NullCalendar();dc=ql.Actual365Fixed()
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate=qasof
        qcurve=ql.FlatForward(qasof,.025,dc)
        handle=ql.YieldTermStructureHandle(qcurve)
        g2=ql.G2(handle,p.mean_reversion_a,.012,p.mean_reversion_b,.018,p.correlation)
        index=ql.IborIndex("independent-zero-lag",ql.Period("1Y"),0,
                          ql.EURCurrency(),calendar,ql.Unadjusted,False,dc,handle)
        for expiry_years,term_years in ((1,2),(2,5),(3,7)):
            expiry=calendar.advance(qasof,expiry_years,ql.Years)
            end=calendar.advance(expiry,term_years,ql.Years)
            schedule=ql.Schedule(expiry,end,ql.Period("1Y"),calendar,ql.Unadjusted,
                        ql.Unadjusted,ql.DateGeneration.Forward,False)
            ds=tuple(d.to_date() for d in schedule)
            accruals=tuple(dc.yearFraction(s,e) for s,e in zip(list(schedule),list(schedule)[1:]))
            annuity=sum(a*curve.discount_date(d) for a,d in zip(accruals,ds[1:]))
            forward=(curve.discount_date(ds[0])-curve.discount_date(ds[-1]))/annuity
            swap=ql.VanillaSwap(ql.VanillaSwap.Payer,1.,schedule,forward,dc,
                                schedule,index,0.,dc)
            option=ql.Swaption(swap,ql.EuropeanExercise(expiry))
            option.setPricingEngine(ql.G2SwaptionEngine(g2,8.,256))
            expected=option.NPV()
            q=SwaptionQuote(f"test-{expiry_years}-{term_years}",ds[0],ds[0],ds[-1],forward,.008)
            profile=SwaptionModelProfile("EUR","TARGET","EUR-CMS-30Y","EUR-EURIBOR-12M")
            conv=SwaptionConvention(profile,floating_frequency="12M",floating_fixing_days=0)
            fixed=FixedSchedule(ds[:-1],ds[1:],ds[1:],accruals,"ACT/365F")
            floating=tuple(FloatingCoupon(s,e,s,s,e,e,a,a,e,a) for s,e,a in zip(ds[:-1],ds[1:],accruals))
            t=curve.time_from_date(ds[0]); market=bachelier_price(forward,forward,.008,t,annuity)
            inst=SwaptionInstrument(q,ASOF,conv,source_curve_digest(curve),ds,
                  tuple(curve.discount_date(d) for d in ds),fixed,floating,t,t,ASOF,"ACT/365F",
                  annuity,forward,forward,market)
            plan=prepare_gaussian_swaption(inst,curve,p)
            actual=price_gaussian_swaption(plan,p,order=72)
            assert actual==pytest.approx(expected,abs=2e-7,rel=2e-5)


def test_sobol_piecewise_numeraire_and_bond_martingale():
    curve,p=fixture()
    model=GaussianLgm2(p)
    dates=tuple(ASOF+timedelta(days=i) for i in (0,181,444,888,1277))
    times=tuple(curve.time_from_date(d) for d in dates)
    grid=SimulationGrid(dates,times)
    paths=simulate_gaussian_lgm2(model,curve,grid,currency="EUR",path_count=8192,seed=83)
    small=simulate_gaussian_lgm2(model,curve,grid,currency="EUR",path_count=2048,seed=83)
    np.testing.assert_array_equal(small.factor_states,paths.factor_states[:,:2048])
    for i,t in enumerate(times[1:],1):
        x=paths.factor_states[i]
        z=model.covariance(0,t)
        np.testing.assert_allclose(np.cov(x.T,bias=True),z,rtol=.012,atol=2e-7)
        inv=1./paths.scenario.numeraires["EUR"][i]
        assert inv.mean()==pytest.approx(curve.discount(t),abs=4e-4)
        disc=model.bond(t,t+5,x,curve)*inv
        assert disc.mean()==pytest.approx(curve.discount(t+5),abs=7e-4)
    assert np.all(paths.scenario.numeraires["EUR"][0]==1)


def test_actual_source_calibration_rank_holdout_and_native_same_book_xva(tmp_path):
    pytest.importorskip("scipy")
    from tests.fixtures.gaussian_lgm2_source import source_calibrated_requests
    reqs,fits,holdout,_=source_calibrated_requests(tmp_path)
    assert fits[0].success and fits[1].success
    assert (fits[0].data_rank,fits[1].data_rank)==(3,6)
    assert max(abs(np.asarray(fits[1].implied_vol_errors_bp)))<1.5
    assert max(abs(np.asarray(holdout[1])))<1.5
    assert max(abs(np.asarray(holdout[1])))<max(abs(np.asarray(holdout[0])))/5
    a,b=[run_gaussian_lgm2_xva(r) for r in reqs]
    assert a[0].factor_states.shape==b[0].factor_states.shape
    assert a[0].factor_states.shape[1]==2048
    np.testing.assert_array_equal(a[0].factor_states[:,:,1],0.)
    assert np.std(b[0].factor_states[-1,:,1])>0.
    # Model-consistent tiny payment-convexity differences are allowed. The
    # ordinary ORE-style market-curve route is still identical at inception.
    ma,mb=[run_gaussian_lgm2_xva(replace(r,coupon_pricing="market_curve")) for r in reqs]
    np.testing.assert_array_equal(ma[1].raw_cube.marks.array[:,:,0],mb[1].raw_cube.marks.array[:,:,0])
    assert np.max(np.abs(a[1].raw_cube.marks.array[:,:,0]-b[1].raw_cube.marks.array[:,:,0]))<500.
    for p,ex,xva in (a,b):
        np.testing.assert_array_equal(ex.deflated_cube.values.array,
            ex.raw_cube.marks.array/p.scenario.numeraires["EUR"].T[None,:,:])
        assert xva.cva>=0 and xva.dva>=0
        assert np.isfinite(ex.raw_cube.marks.array).all()
    assert a[2].cva!=b[2].cva
    # Recalibration receipts fail closed if a curve node changes.
    request=reqs[1]
    d=request.market.curves[0]
    altered=replace(d,knots=(*d.knots[:-1],(d.knots[-1][0],d.knots[-1][1]*.99)))
    with pytest.raises(ValueError,match="receipt"):
        run_gaussian_lgm2_xva(replace(request,market=replace(request.market,curves=(altered,request.market.curves[1]))))


def test_constant_vol_zero_second_factor_matches_native_hull_white():
    curve,p=fixture()
    p=replace(p,volatility_a=GaussianVolatility((),(.012,)),
              volatility_b=GaussianVolatility((),(0.,)))
    model=GaussianLgm2(p)
    qcurve=ql.FlatForward(ql.Date.from_date(ASOF),.025,ql.Actual365Fixed())
    hw=ql.HullWhite(ql.YieldTermStructureHandle(qcurve),p.mean_reversion_a,.012)
    for t,T in ((.25,3.),(2.1,7.2),(5.,19.)):
        strike=.91
        dh=model.loading(T)-model.loading(t)
        std=sqrt(dh@model.covariance(0,t)@dh)
        actual=ql.blackFormula(ql.Option.Call,strike,curve.discount(T)/curve.discount(t),std,curve.discount(t))
        assert actual==pytest.approx(hw.discountBondOption(ql.Option.Call,strike,t,T),abs=1e-13)
        np.testing.assert_array_equal(model.covariance(0,t)[1],0.)


def test_source_model_consistent_paid_and_unpaid_swap_value_is_martingale(tmp_path):
    pytest.importorskip("scipy")
    from tests.fixtures.gaussian_lgm2_source import source_calibrated_requests
    from ingot.native_gaussian_lgm2 import prepare_gaussian_lgm2_market
    from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
    requests,*_=source_calibrated_requests(tmp_path,paths=32768)
    for req in requests:
        assert req.coupon_pricing=="model_consistent_term"
        paths,market,bindings=prepare_gaussian_lgm2_market(req)
        marks=price_lgm_swap_path_marks(bindings).marks
        dates=paths.scenario.grid.calendar_dates;row={day:i for i,day in enumerate(dates)}
        nums=paths.scenario.numeraires[req.context.base_currency]
        paid={key:np.zeros_like(m) for key,m in marks.items()}
        off_index=0
        # Independently accumulate actual signed paid amounts, frozen from
        # the contractual fixing event, not from the projected coupon hook.
        for f in bindings.cashflows:
            if f.pay_date<=dates[0]: continue
            if f.index is None:
                rate=f.fixed_rate
            elif f.fixing_date<=dates[0]:
                rate=bindings.observed_fixings[(f.index,f.fixing_date)]
            else:
                off_index+=f.index_maturity_date!=f.pay_date
                rate=market.forward_rate(f.index,f.fixing_date,f.index_value_date,
                                         f.index_maturity_date,f.index_accrual)
            amount=(-1. if f.payer else 1.)*f.notional*f.accrual*(rate+f.spread)
            paid[f.trade_id][row[f.pay_date]]+=amount/nums[row[f.pay_date]]
        assert off_index==5
        for key in marks:
            cumulative=(marks[key]/nums+np.cumsum(paid[key],axis=0)).mean(axis=1)
            # 32,768 unscrumbled QMC paths; observed max <20 EUR on EUR1.2m NPV.
            np.testing.assert_allclose(cumulative,cumulative[0],rtol=0,atol=30.)


def test_gaussian_model_and_factor_state_receipts_are_byte_immutable():
    from dataclasses import FrozenInstanceError
    curve,p=fixture()
    model=GaussianLgm2(p)
    t=.75
    dates=(ASOF,ASOF+timedelta(days=365))
    grid=SimulationGrid(dates,(0.,1.))
    paths=simulate_gaussian_lgm2(model,curve,grid,currency="EUR",path_count=8,seed=83)
    originals=(model.a.copy(),model.loading(t).copy(),
               model.covariance(0.,t).copy(),paths.factor_states.copy())
    for array in (model.a,model.loading(t),model.covariance(0.,t),paths.factor_states):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        # A NumPy array header can still be reshaped; fresh public headers
        # must never alter the model's cached shape or factor path coordinates.
        array.shape=(array.size,)
    for actual,original in zip((model.a,model.loading(t),model.covariance(0.,t),
                               paths.factor_states),originals,strict=True):
        np.testing.assert_array_equal(actual,original)
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        model.parameters=replace(p,mean_reversion_a=.01)
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        model.a=np.array((.01,.02))
    for count in (0,-1,True,1.5):
        with pytest.raises(ValueError,match="path count"):
            simulate_gaussian_lgm2(model,curve,grid,currency="EUR",path_count=count,seed=83)
    for seed in (-1,True,1.5):
        with pytest.raises(ValueError,match="seed"):
            simulate_gaussian_lgm2(model,curve,grid,currency="EUR",path_count=8,seed=seed)
    for state in ((np.inf,0.),(1e300,1e300),(-1e300,-1e300)):
        with pytest.raises(ValueError,match="numeraire"):
            model.numeraire(1.,state,curve)


def test_exact_one_factor_generated_surface_selects_nested_null_and_same_xva(tmp_path):
    """A perfect one-factor calibration can retain the null, not identify a free 2F model."""
    pytest.importorskip("scipy")
    from tests.fixtures.gaussian_lgm2_source import source_case,source_calibrated_requests
    from ingot.calibration import compile_instrument
    from ingot.calibration.gaussian_lgm2 import calibrate_gaussian_lgm2
    raw,_,_,_,curve,projection,train,holdout,initial,_=source_case(tmp_path/"source")
    truth=replace(initial,volatility_a=GaussianVolatility(initial.volatility_a.knots,(.006,.009,.0075)),
                  volatility_b=GaussianVolatility(initial.volatility_b.knots,(0.,0.,0.)),
                  provenance="synthetic-exact-one-factor")

    def premium(instrument,p):
        plan=prepare_gaussian_swaption(instrument,curve,p,projection_curve=projection)
        return price_gaussian_swaption(plan,p,order=64)

    def synthetic(instrument):
        vega=instrument.annuity*sqrt(instrument.quote_expiry_time/(2*pi))
        quote=replace(instrument.quote,normal_volatility=premium(instrument,truth)/vega,
                      provenance="synthetic-one-factor-premium")
        return compile_instrument(quote,raw.context.asof,curve,instrument.convention,
                                   projection_curve=projection)

    samples=tuple(synthetic(i) for i in train)
    unseen=tuple(synthetic(i) for i in holdout)
    candidates=(initial,replace(initial,mean_reversion_b=.45,correlation=.2))
    fits=tuple(calibrate_gaussian_lgm2(samples,curve,p,projection_curve=projection,
                                      one_factor=True,regularization=0.) for p in candidates)
    for fit in fits:
        assert fit.success and fit.data_rank==3
        np.testing.assert_allclose(fit.parameters.volatility_a.values,truth.volatility_a.values,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(fit.parameters.volatility_b.values,0.)
        assert max(abs(np.asarray(fit.implied_vol_errors_bp)))<1e-7
        assert max(abs(premium(i,fit.parameters)-i.target_price) for i in unseen)<1e-11
    requests,*_=source_calibrated_requests(tmp_path/"book",paths=2048)
    (p1,e1,x1),(p2,e2,x2)=(run_gaussian_lgm2_xva(replace(requests[0],model=fit)) for fit in fits)
    np.testing.assert_array_equal(p1.factor_states,p2.factor_states)
    np.testing.assert_array_equal(e1.raw_cube.marks.array,e2.raw_cube.marks.array)
    np.testing.assert_array_equal(e1.deflated_cube.values.array,e2.deflated_cube.values.array)
    for net,profile in e1.profiles.items():
        for field in ("epe","ene","pfe"):
            np.testing.assert_array_equal(getattr(profile,field),getattr(e2.profiles[net],field))
    assert x1.cva==x2.cva and x1.dva==x2.dva
