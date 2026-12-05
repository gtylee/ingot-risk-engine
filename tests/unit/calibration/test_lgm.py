from datetime import date, timedelta
import json
from hashlib import sha256
from math import exp, log
from pathlib import Path
import pytest

from ingot.calibration import (LGMCalibrationSpec, SwaptionQuote, bachelier_price,
                              calibrate_lgm, compile_instrument, normal_vol_from_price,
                              price_swaption, price_swaption_diagnostics, SwaptionQuoteSpec,
                              parse_ore_swaption_quotes, SwaptionConvention, source_curve_digest)
from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.simulation import (LGMParams, MultiCcyLgmParams, SimulationConfig,
                              SimulationGrid, simulate)
CLOCK="ACT/365F"
CONV=SwaptionConvention(model_day_count=CLOCK,smile_policy="flat_normal")


def compile_q(q,asof,curve,convention=CONV):
    return compile_instrument(q,asof,curve,convention)


def spec(asof,kappa=.03,curve=None,model_day_counter=None,**kwargs):
    curve=curve or FlatCurve(asof)
    clock=model_day_counter or curve.day_counter
    return LGMCalibrationSpec(asof=asof,kappa=kappa,model_day_counter=clock,
                              source_curve_digest=source_curve_digest(curve),**kwargs)


class FlatCurve:
    def __init__(self, asof, rate=0.02, day_counter="ACT/365F", curvature=0.0):
        self.reference_date=asof
        self.day_counter=day_counter
        self.interpolation="LogLinearDiscount"
        basis=360.0 if day_counter=="ACT/360" else 365.0
        self.time_from_date=lambda d:(d-asof).days/basis
        self.horizon=12.0
        times=(0.0,1.0,3.0,7.0,12.0)
        discounts=tuple(exp(-rate*t-curvature*t*t) for t in times)
        self.interpolation_knots=tuple(zip(times,discounts))
        self.provenance=f"test-source-sha256:{sha256(repr((asof,day_counter,rate,curvature,times,discounts)).encode()).hexdigest()}"
        self._times=times
        self._logs=tuple(log(x) for x in discounts)
    def discount(self,t):
        if not 0<=t<=self.horizon: raise ValueError("time outside test curve")
        i=next((j for j in range(1,len(self._times)) if t<=self._times[j]),len(self._times)-1)
        left,right=self._times[i-1],self._times[i]
        w=(t-left)/(right-left)
        return exp(self._logs[i-1]+w*(self._logs[i]-self._logs[i-1]))
    def discount_date(self,d): return self.discount(self.time_from_date(d))
    def instantaneous_forward(self,t):
        if not 0<=t<=self.horizon: raise ValueError("time outside test curve")
        i=next((j for j in range(1,len(self._times)) if t<self._times[j]),len(self._times)-1)
        return -(self._logs[i]-self._logs[i-1])/(self._times[i]-self._times[i-1])


class NonFlatCurve:
    def __new__(cls,asof,day_counter="ACT/365F"):
        return FlatCurve(asof,.012,day_counter=day_counter,curvature=.0006)


def bound_grid(asof,curve,model_day_counter=None):
    dates=(asof,asof+timedelta(days=365))
    return SimulationGrid(calendar_dates=dates,model_times=tuple(curve.time_from_date(d) for d in dates),
                          model_clock=model_day_counter or curve.day_counter)


def manual_params(alpha,kappa,asof,model_day_counter):
    return LGMParams.constant(alpha=alpha,kappa=kappa,model_reference_date=asof,
                              model_day_counter=model_day_counter,provenance="manual-calibration-test")


def quote(qid, expiry, payer=True):
    import QuantLib as ql
    qexp=ql.Date(expiry.day,expiry.month,expiry.year)
    cal=ql.TARGET(); qstart=cal.advance(qexp,2,ql.Days)
    start=date(qstart.year(),qstart.month(),qstart.dayOfMonth())
    qend=cal.adjust(ql.Date(start.day,start.month,start.year+5),ql.ModifiedFollowing)
    end=date(qend.year(),qend.month(),qend.dayOfMonth())
    return SwaptionQuote(qid, expiry, start, end, .02, .008, payer)


def test_schedule_compiles_actual_dates_and_bachelier_roundtrip():
    asof=date(2026,3,11); curve=FlatCurve(asof)
    inst=compile_q(quote("q", date(2027,3,11)), asof, curve)
    assert len(inst.schedule.payment_dates) == 5
    assert inst.schedule.accrual_starts[0] == inst.quote.swap_start
    p=bachelier_price(inst.forward, .02, .008, inst.expiry_time, inst.annuity)
    assert abs(normal_vol_from_price(p, inst.forward, .02, inst.expiry_time, inst.annuity, True)-.008) < 1e-10
    call=bachelier_price(inst.forward,.02,.008,inst.expiry_time,inst.annuity,True)
    put=bachelier_price(inst.forward,.02,.008,inst.expiry_time,inst.annuity,False)
    assert abs((call-put)-inst.annuity*(inst.forward-.02)) < 1e-12


def test_dual_curve_euribor_forward_zero_vol_and_source_binding():
    asof=date(2026,3,11)
    discount=FlatCurve(asof,.0274850215)
    projection=FlatCurve(asof,.0290806375)
    q=quote("dual",date(2027,3,11))
    dual=compile_instrument(q,asof,discount,CONV,projection_curve=projection)
    single=compile_instrument(q,asof,discount,CONV)
    assert dual.forward==pytest.approx(dual.projection_forward,abs=1e-15)
    assert dual.forward-single.projection_forward>0.0015
    assert dual.projection_curve_digest==source_curve_digest(projection)
    zero=manual_params(0.,.03,asof,CLOCK)
    for payer in (True,False):
        option=compile_instrument(SwaptionQuote("dual-zero",q.expiry,q.swap_start,q.swap_end,
                                                dual.forward+.0008,.008,payer),
                                  asof,discount,CONV,projection_curve=projection)
        actual=price_swaption(option,asof,discount,zero,projection_curve=projection)
        expected=bachelier_price(option.forward,option.quote.strike,0.,
                                 option.quote_expiry_time,option.annuity,payer)
        assert abs(actual-expected)<1e-12
        with pytest.raises(ValueError,match="projection curve presence"):
            price_swaption(option,asof,discount,zero)
        with pytest.raises(ValueError,match="projection curve source"):
            price_swaption(option,asof,discount,zero,projection_curve=FlatCurve(asof,.03))


def test_dual_curve_three_bucket_synthetic_bootstrap():
    asof=date(2026,3,11); discount=FlatCurve(asof,.0275); projection=FlatCurve(asof,.0291)
    expiries=(date(2027,3,11),date(2028,3,13),date(2029,3,12))
    raw=[quote(f"dual-{year}",expiry) for year,expiry in enumerate(expiries,1)]
    knots=tuple((expiry-asof).days/365. for expiry in expiries[:-1])
    truth=LGMParams(knots,(.009,.013,.011),(),(.03,),model_reference_date=asof,
                    model_day_counter=CLOCK,provenance="manual-dual-truth")
    market=[]
    for q in raw:
        resolved=compile_instrument(q,asof,discount,CONV,projection_curve=projection)
        target=price_swaption(resolved,asof,discount,truth,projection_curve=projection)
        vol=normal_vol_from_price(target,resolved.forward,q.strike,resolved.quote_expiry_time,
                                  resolved.annuity,q.payer)
        market.append(compile_instrument(SwaptionQuote(q.quote_id,q.expiry,q.swap_start,q.swap_end,
                                                       q.strike,vol,q.payer),asof,discount,CONV,
                                         projection_curve=projection))
    calibration_spec=spec(asof,curve=discount,projection_curve_digest=source_curve_digest(projection))
    result=calibrate_lgm(market,calibration_spec,discount,projection_curve=projection)
    assert result.success and result.projection_curve_digest==source_curve_digest(projection)
    assert max(abs(x) for x in result.price_residuals)<1e-8
    assert max(abs(x) for x in result.quadrature_errors)<1e-9
    assert max(abs(x) for x in result.alpha_values)==pytest.approx(.013,rel=1e-4)
    assert all(abs(a-b)<1e-7 for a,b in zip(result.alpha_values,truth.alpha_values))
    with pytest.raises(ValueError,match="projection curve digest"):
        calibrate_lgm(market,calibration_spec,discount,projection_curve=FlatCurve(asof,.03))


def test_volatility_quote_clock_is_independent_of_model_clock():
    asof=date(2026,3,11); curve=FlatCurve(asof)
    q=quote("clock-separated",date(2027,3,11))
    annual=compile_q(q,asof,curve,SwaptionConvention(model_day_count="ACT/365F",smile_policy="flat_normal"))
    short=compile_q(q,asof,curve,SwaptionConvention(model_day_count="ACT/360",smile_policy="flat_normal"))
    assert annual.schedule==short.schedule and annual.floating_schedule==short.floating_schedule
    assert annual.curve_discounts==short.curve_discounts
    assert annual.quote_expiry_time==short.quote_expiry_time==1.0
    assert short.expiry_time==365/360
    assert abs(annual.target_price-short.target_price)<=1e-12
    with pytest.raises(ValueError,match="volatility reference date"):
        compile_q(SwaptionQuote("bad-clock",q.expiry,q.swap_start,q.swap_end,q.strike,q.normal_volatility,
                                volatility_reference_date=asof+timedelta(days=1)),asof,curve)


def test_synthetic_alpha_bootstrap_recovers_parameter_and_price():
    asof=date(2026,3,11); curve=FlatCurve(asof)
    q=quote("q",date(2027,3,11))
    inst=compile_q(q,asof,curve)
    target=price_swaption(inst,asof,curve,manual_params(.012,.03,asof,CLOCK))
    vol=normal_vol_from_price(target,inst.forward,q.strike,inst.expiry_time,inst.annuity,q.payer)
    market=SwaptionQuote(q.quote_id,q.expiry,q.swap_start,q.swap_end,q.strike,vol,q.payer)
    resolved=compile_q(market,asof,curve)
    result=calibrate_lgm([resolved],spec(asof,curve=curve),curve)
    assert abs(result.alpha_values[0]-.012) < 1e-7
    assert abs(result.price_residuals[0]) < 1e-8
    sim_grid=bound_grid(asof,curve)
    params=to_lgm_params(result,simulation_curve=curve,simulation_grid=sim_grid)
    assert params.alpha_values == result.alpha_values
    sim_params=MultiCcyLgmParams(ir_params={"EUR":params},fx_vols={},correlation=((1.0,),))
    paths=simulate(sim_params,{"EUR":curve},{},sim_grid,
                   SimulationConfig(paths=8,seed=19,base_currency="EUR",measure_currency="EUR",measure="LGM"))
    assert paths.rate_states["EUR"].shape==(2,8)
    fine=price_swaption(inst,asof,curve,params,quadrature_order=320)
    assert abs(fine-result.model_prices[0]) < 1e-9


def test_rejects_duplicate_expiries_and_unphysical_quote():
    asof=date(2026,3,11); curve=FlatCurve(asof)
    q=quote("q",date(2027,3,11))
    with pytest.raises(ValueError,match="unique"):
        calibrate_lgm([compile_q(q,asof,curve),compile_q(SwaptionQuote("q2",q.expiry,q.swap_start,q.swap_end,q.strike,q.normal_volatility),asof,curve)],spec(asof,curve=curve),curve)
    with pytest.raises(ValueError,match="physical"):
        SwaptionQuote("x",q.expiry,q.swap_start,q.swap_end,q.strike,.01,settlement="cash")


def test_three_bucket_synthetic_calibration_recovers_piecewise_alpha():
    asof=date(2026,3,11); curve=FlatCurve(asof)
    import QuantLib as ql
    cal=ql.TARGET()
    expiries=tuple(date((qd:=cal.adjust(ql.Date(11,3,year),ql.ModifiedFollowing)).year(),qd.month(),qd.dayOfMonth()) for year in range(2027,2033))
    quotes=[]; insts=[]
    for n,expiry in enumerate(expiries,1):
        qe=ql.Date(expiry.day,expiry.month,expiry.year); qs=ql.TARGET().advance(qe,2,ql.Days)
        start=date(qs.year(),qs.month(),qs.dayOfMonth())
        qend=cal.adjust(ql.Date(start.day,start.month,start.year+5),ql.ModifiedFollowing)
        end=date(qend.year(),qend.month(),qend.dayOfMonth())
        q=SwaptionQuote(f"q{n}",expiry,start,end,.02,.01)
        quotes.append(q); insts.append(compile_q(q,asof,curve))
    times=tuple(i.expiry_time for i in insts)
    truth=LGMParams(alpha_times=times[:-1],alpha_values=(.009,.010,.011,.012,.013,.014),kappa_times=(),kappa_values=(.03,),
                    model_reference_date=asof,model_day_counter=CLOCK,provenance="manual-synthetic-truth")
    market=[]
    for q,i in zip(quotes,insts):
        value=price_swaption(i,asof,curve,truth)
        vol=normal_vol_from_price(value,i.forward,q.strike,i.expiry_time,i.annuity,q.payer)
        market.append(SwaptionQuote(q.quote_id,q.expiry,q.swap_start,q.swap_end,q.strike,vol,q.payer))
    result=calibrate_lgm([compile_q(q,asof,curve) for q in market],spec(asof,curve=curve),curve)
    assert all(abs(got-want)<1e-7 for got,want in zip(result.alpha_values,truth.alpha_values))
    assert max(abs(x) for x in result.price_residuals)<1e-8
    assert result.success and max(result.quadrature_errors)<1e-9 and max(result.tail_bounds)<1e-12
    assert all(v is not None and abs(v)<1e-6 for v in result.implied_vol_residuals)
    diag=price_swaption_diagnostics(insts[0],asof,curve,to_lgm_params(result,simulation_curve=curve,simulation_grid=bound_grid(asof,curve)))
    assert diag.quadrature_error<=1e-9 and diag.discounted_tail_bound<=1e-12


def test_ore_quote_parser_reads_explicit_raw_atm_matrix():
    from pathlib import Path
    asof=date(2026,3,11); curve=FlatCurve(asof)
    fixture=Path(__file__).parents[2]/"fixtures"/"calibration"/"eur_normal_swaption_quotes.txt"
    specs=[SwaptionQuoteSpec(f"{n}Y","5Y") for n in (1,2,3)]
    quotes=parse_ore_swaption_quotes(fixture,asof,specs,curve,CONV)
    assert [q.normal_volatility for q in quotes]==[.008,.0085,.009]
    assert all(q.volatility_reference_date==asof and q.volatility_day_counter=="ACT/365F" for q in quotes)
    assert all(q.swap_start>q.expiry and abs(q.strike-compile_q(q,asof,curve).forward)<1e-14 for q in quotes)
    with pytest.raises(ValueError,match="missing"):
        parse_ore_swaption_quotes(fixture,asof,[SwaptionQuoteSpec("4Y","5Y")],curve,CONV)


def test_explicit_schedule_daycount_frequency_lag_and_negative_rate():
    asof=date(2026,3,11); expiry=date(2027,3,11); start=date(2027,3,15); end=date(2030,3,15)
    q=SwaptionQuote("lagged",expiry,start,end,None,.009)
    annual_curve=FlatCurve(asof,day_counter=CLOCK)
    semi_curve=FlatCurve(asof,day_counter="ACT/360")
    annual=compile_q(q,asof,annual_curve,SwaptionConvention(fixed_frequency="1Y",fixed_day_count="ACT/365F",model_day_count=CLOCK))
    semi=compile_q(q,asof,semi_curve,SwaptionConvention(fixed_frequency="6M",fixed_day_count="30/360",model_day_count="ACT/360"))
    assert annual.schedule.accrual_starts[0]==start and annual.quote.strike==annual.forward
    assert len(annual.schedule.payment_dates)==3 and len(semi.schedule.payment_dates)==6
    assert annual.expiry_time==1.0 and semi.expiry_time==365/360
    neg=compile_q(SwaptionQuote("negative",expiry,start,end,None,.009),asof,FlatCurve(asof,-.005,day_counter=CLOCK),SwaptionConvention(model_day_count=CLOCK))
    assert neg.forward<0 and neg.quote.strike<0 and neg.target_price>0


def test_unsupported_smile_and_model_parameters_fail_closed():
    asof=date(2026,3,11); q=quote("offset",date(2027,3,11))
    with pytest.raises(ValueError,match="flat_normal"):
        compile_q(q,asof,FlatCurve(asof,day_counter=CLOCK),SwaptionConvention(model_day_count=CLOCK))
    for kwargs in ({"kappa_times":(1.0,)},{"shift":0.1},{"scaling":2.0}):
        with pytest.raises(ValueError): spec(asof,**kwargs)
    with pytest.raises(ValueError,match="flat_normal"):
        parse_ore_swaption_quotes("20260311 SWAPTION/RATE_NVOL/EUR/1Y/5Y/ATM 0.008",asof,
                                  [SwaptionQuoteSpec("1Y","5Y","0.03")],FlatCurve(asof,day_counter=CLOCK),SwaptionConvention(model_day_count=CLOCK))


def test_failed_solver_is_not_adapted_and_unbracketed_fit_raises():
    asof=date(2026,3,11); curve=FlatCurve(asof); q=quote("q",date(2027,3,11))
    inst=compile_q(q,asof,curve)
    target=price_swaption(inst,asof,curve,manual_params(.012,.03,asof,CLOCK))
    vol=normal_vol_from_price(target,inst.forward,q.strike,inst.expiry_time,inst.annuity,True)
    mkt=compile_q(SwaptionQuote("q",q.expiry,q.swap_start,q.swap_end,q.strike,vol),asof,curve)
    coarse=calibrate_lgm([mkt],spec(asof,curve=curve,bracket_steps=8),curve)
    assert not coarse.success
    with pytest.raises(ValueError,match="failed LGM"):
        to_lgm_params(coarse,simulation_curve=curve,simulation_grid=bound_grid(asof,curve))
    with pytest.raises(ValueError,match="unbracketed"):
        calibrate_lgm([mkt],spec(asof,curve=curve,max_alpha=.001),curve)


def test_clock_curve_provenance_and_public_price_gates_are_enforced():
    asof=date(2026,3,11); curve=FlatCurve(asof); q=quote("q",date(2027,3,11))
    resolved=compile_q(q,asof,curve)
    target=price_swaption(resolved,asof,curve,manual_params(.012,.03,asof,CLOCK))
    vol=normal_vol_from_price(target,resolved.forward,q.strike,resolved.expiry_time,resolved.annuity,True)
    instrument=compile_q(SwaptionQuote("q",q.expiry,q.swap_start,q.swap_end,q.strike,vol),asof,curve)
    result=calibrate_lgm([instrument],spec(asof,curve=curve),curve)
    wrong_clock_curve=FlatCurve(asof,day_counter="ACT/360")
    wrong_clock_inst=compile_q(q,asof,wrong_clock_curve,SwaptionConvention(model_day_count="ACT/360",smile_policy="flat_normal"))
    with pytest.raises(ValueError,match="single declared model day counter"):
        calibrate_lgm([wrong_clock_inst],spec(asof,curve=wrong_clock_curve,model_day_counter=CLOCK),wrong_clock_curve)
    other_curve=FlatCurve(asof,.025)
    with pytest.raises(ValueError,match="source curve digest"):
        calibrate_lgm([compile_q(q,asof,other_curve)],spec(asof,curve=curve),other_curve)
    with pytest.raises(ValueError,match="source curve digest"):
        calibrate_lgm([instrument],spec(asof),FlatCurve(asof,.025))
    with pytest.raises(ValueError,match="model day counter"):
        to_lgm_params(result,simulation_curve=curve,simulation_grid=bound_grid(asof,curve,"ACT/360"))
    with pytest.raises(ValueError,match="source curve digest"):
        to_lgm_params(result,simulation_curve=other_curve,simulation_grid=bound_grid(asof,curve))
    params=to_lgm_params(result,simulation_curve=curve,simulation_grid=bound_grid(asof,curve))
    with pytest.raises(ValueError,match="model day counter"):
        price_swaption(resolved,asof,curve,LGMParams.constant(alpha=.01,kappa=.03,model_reference_date=asof,model_day_counter="ACT/360",provenance="manual-wrong-clock"))
    with pytest.raises(ValueError,match="source curve digest"):
        price_swaption(resolved,asof,other_curve,manual_params(.01,.03,asof,CLOCK))
    with pytest.raises(ArithmeticError,match="quadrature"):
        price_swaption_diagnostics(resolved,asof,curve,params,quadrature_order=32,quadrature_tolerance=0.0)
    sim_params=MultiCcyLgmParams(ir_params={"EUR":params},fx_vols={},correlation=((1.0,),))
    config=SimulationConfig(paths=8,seed=19,base_currency="EUR",measure_currency="EUR",measure="LGM")
    with pytest.raises(ValueError,match="reference date"):
        simulate(sim_params,{"EUR":curve},{},SimulationGrid(
            calendar_dates=(asof+timedelta(days=1),asof+timedelta(days=366)),
            model_times=(0.0,1.0),model_clock=CLOCK),config)
    with pytest.raises(ValueError,match="day counter"):
        simulate(sim_params,{"EUR":curve},{},bound_grid(asof,curve,"ACT/360"),config)
    with pytest.raises(ValueError,match="source curve digest"):
        simulate(sim_params,{"EUR":other_curve},{},bound_grid(asof,other_curve),config)


def test_pinned_pythonore_receiver_basket_contract_price_without_refitting_alpha():
    fixture_path=Path(__file__).parents[2]/"fixtures"/"calibration"/"eur_1y5y_gsr_receiver.json"
    fixture=json.loads(fixture_path.read_text())
    assert fixture["reference"]["commit"]=="e2dff507ce68d30a8f23aa067f4a7112270bf635"
    assert fixture["reference"]["source_blob"]=="7e7cfc9271911027726947de6f7211b012b65fe3"
    mkt=fixture["market"]
    asof=date.fromisoformat(mkt["asof"]); curve=FlatCurve(asof,mkt["flat_continuous_rate"])
    payer=mkt["direction"]=="payer"
    quote=SwaptionQuote("EUR-1Yx5Y-ATM",date.fromisoformat(mkt["expiry"]),date.fromisoformat(mkt["swap_start"]),date.fromisoformat(mkt["swap_end"]),mkt["strike"],mkt["normal_volatility"],payer=payer)
    convention=SwaptionConvention(**fixture["convention"])
    inst=compile_q(quote,asof,curve,convention)
    assert not quote.payer and mkt["direction"]=="receiver"
    assert inst.schedule.payment_dates==tuple(date.fromisoformat(x) for x in fixture["basket"]["fixed_payment_dates"])
    assert inst.forward==pytest.approx(fixture["basket"]["forward"],abs=1e-13)
    assert inst.annuity==pytest.approx(fixture["basket"]["annuity"],abs=1e-13)
    assert inst.target_price==pytest.approx(mkt["market_price"],abs=1e-12)
    assert len(inst.floating_schedule)==len(fixture["basket"]["floating_coupons"])
    for actual,expected in zip(inst.floating_schedule,fixture["basket"]["floating_coupons"]):
        for field in ("accrual_start","accrual_end","fixing_date","value_date","index_maturity_date","payment_date"):
            assert getattr(actual,field).isoformat()==expected[field]
        for field in ("coupon_accrual","index_accrual"):
            assert getattr(actual,field)==pytest.approx(expected[field],abs=1e-15)
    params=LGMParams.constant(alpha=fixture["model"]["reported_constant_alpha"],kappa=fixture["model"]["kappa"],
                              model_reference_date=asof,model_day_counter=CLOCK,provenance="manual-pinned-gsr-diagnostic")
    alpha_before=params.alpha_values
    diag=price_swaption_diagnostics(inst,asof,curve,params,quadrature_order=320)
    assert params.alpha_values==alpha_before== (fixture["model"]["reported_constant_alpha"],)
    assert diag.price==pytest.approx(fixture["reference"]["contract_convention_price_at_fixed_alpha"],abs=1e-12)
    assert fixture["reference"]["high_order_price_role"].startswith("fixed-alpha GSR engine-convention")
    # This gate holds alpha fixed at PythonORE's reported value. No parameter
    # is refit to the Gaussian1dSwaptionEngine output.
    assert abs(inst.target_price-fixture["market"]["market_price"])<=1e-8
    assert abs(diag.price-fixture["reference"]["contract_convention_price_at_fixed_alpha"])<=1e-8
    assert abs(diag.price-fixture["reference"]["high_order_price"])<=1e-8
    assert diag.quadrature_error<=1e-9
    assert diag.discounted_tail_bound<=1e-12


@pytest.mark.parametrize("model_clock,fixed_day_count",[("ACT/360","30/360 BOND BASIS"),("ACT/365F","ACT/365F")])
@pytest.mark.parametrize("irregular",[False,True])
def test_zero_vol_payer_receiver_parity_on_regular_and_adjusted_euribor_periods(model_clock,fixed_day_count,irregular):
    asof=date(2026,3,11); expiry=date(2027,3,11); start=date(2027,3,15)
    end=date(2032,3,15) if irregular else date(2029,3,15)
    curve=NonFlatCurve(asof,day_counter=model_clock)
    convention=SwaptionConvention(fixed_frequency="1Y",fixed_day_count=fixed_day_count,model_day_count=model_clock,smile_policy="flat_normal")
    atm=compile_q(SwaptionQuote("parity-atm",expiry,start,end,None,0.0),asof,curve,convention)
    strike=atm.forward+.0008
    params=LGMParams.constant(alpha=0.0,kappa=.03,model_reference_date=asof,
                              model_day_counter=model_clock,provenance="manual-zero-vol-parity")
    prices={}
    for payer in (True,False):
        q=SwaptionQuote(f"parity-{payer}",expiry,start,end,strike,0.0,payer=payer)
        inst=compile_q(q,asof,curve,convention)
        actual=price_swaption(inst,asof,curve,params)
        analytic=bachelier_price(inst.projection_forward,strike,0.0,inst.expiry_time,inst.annuity,payer)
        assert abs(actual-analytic)<=1e-12
        prices[payer]=actual
    assert abs((prices[True]-prices[False])-atm.annuity*(atm.projection_forward-strike))<=1e-12
