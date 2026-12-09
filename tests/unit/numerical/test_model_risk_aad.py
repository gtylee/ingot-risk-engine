"""Exact native model-dynamics AAD, ordered CRNs and source FX quote residuals."""
from dataclasses import replace
from datetime import date
from math import sqrt

import numpy as np
import pytest

from ingot.numerical.cross_asset_model_graph import CrossAssetModelGraph
from ingot.numerical.cross_asset_path_aad import PreparedCrossAssetModelPaths, differentiate_cross_asset_state_risk
from ingot.numerical.fx_calibration_aad import FxSigmaCalibrationAdjoint, ResolvedFxCalibrationQuote
from ingot.simulation.cross_asset_lgm import cross_asset_transition, cross_asset_fx_variance
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.sobol_bridge import SobolBridgeStream
from tests.unit.simulation.test_cross_asset_lgm import _spec, ASOF


def setup(currencies=("USD","CAD")):
    spec=_spec(currencies)
    grid=SimulationGrid((ASOF,date(2026,5,2),date(2026,9,2),date(2027,4,2)),
        (0.,.36,.77,1.25),spec.process_clock)
    stream=SobolBridgeStream(19,grid.model_times,spec.factor_order,tuple(range(17)),"domestic_cross_asset")
    return spec,grid,stream


def plan(spec,grid,stream):
    return PreparedCrossAssetModelPaths(CrossAssetModelGraph(spec),grid,stream,17,
        tuple((ccy,.003*i) for i,ccy in enumerate(spec.currencies)),
        tuple((factor.pair,1.17) for factor in spec.fx_factors))


def bump(spec,key,shift):
    if key.kind in ("LGM_ALPHA","LGM_KAPPA"):
        name="alpha_values" if key.kind=="LGM_ALPHA" else "kappa_values"
        params=[]
        for ccy,model in spec.rate_params:
            if ccy==key.qualifier:
                values=list(getattr(model,name)); values[key.bucket]+=shift
                model=replace(model,**{name:tuple(values)})
            params.append((ccy,model))
        return replace(spec,rate_params=tuple(params))
    if key.kind=="FX_SIGMA":
        factors=[]
        for factor in spec.fx_factors:
            if factor.pair==key.qualifier:
                values=list(factor.sigma_values); values[key.bucket]+=shift
                factor=replace(factor,sigma_values=tuple(values))
            factors.append(factor)
        return replace(spec,fx_factors=tuple(factors))
    left,right=key.qualifier.split("|")
    i,j=spec.factor_order.index(left),spec.factor_order.index(right)
    corr=np.array(spec.correlation); corr[i,j]+=shift; corr[j,i]+=shift
    return replace(spec,correlation=tuple(map(tuple,corr)))


@pytest.mark.parametrize("currencies",[("USD","CAD"),("CHF","AUD")])
def test_native_ordered_path_derivatives_all_model_risk_axes(currencies):
    torch=pytest.importorskip("torch")
    spec,grid,stream=setup(currencies)
    prepared=plan(spec,grid,stream)
    graph=prepared.graph
    leaf=graph.torch_vector()
    for left,right in zip(grid.model_times,grid.model_times[1:]):
        expected=cross_asset_transition(spec,left,right)
        mean,cov=graph.transition(left,right,leaf)
        np.testing.assert_allclose(mean.detach().numpy(),expected.mean,atol=1e-14,rtol=1e-11)
        np.testing.assert_allclose(cov.detach().numpy(),expected.covariance,atol=1e-14,rtol=1e-11)
    actual=prepared.evaluate(leaf)
    native=prepared.native_values()
    np.testing.assert_allclose(actual.detach().numpy(),native,rtol=1e-10,atol=1e-12)
    # Non-symmetric path weights avoid antithetic cancellations. Every
    # parameter is compared against the actual native simulation entry point.
    weights=np.arange(native.size,dtype=np.float64).reshape(native.shape)/native.size
    result=differentiate_cross_asset_state_risk(prepared,weights)
    assert result.crn_identity==prepared.crn_identity and result.path_plan_identity==prepared.identity
    assert len(result.objective_identity)==64
    assert len(prepared.identity)==64
    with pytest.raises(ValueError):
        prepared.draws.setflags(write=True)
    altered=prepared.draws
    altered.shape=(altered.size,)
    assert prepared.draws.ndim==3
    assert result.factor_order==spec.factor_order and result.path_ids==stream.path_ids
    assert result.objective==pytest.approx(np.sum(weights*native),abs=1e-12)
    for key,ad in zip(result.parameter_keys,result.gradient,strict=True):
        h=1e-6
        up=plan(bump(spec,key,h),grid,stream).native_values()
        dn=plan(bump(spec,key,-h),grid,stream).native_values()
        finite=np.sum(weights*(up-dn))/(2*h)
        assert ad==pytest.approx(finite,abs=1e-8,rel=2e-6),key


def test_rank_deficient_correlation_rejected():
    spec,_,_=setup()
    with pytest.raises(ValueError,match="positive definite"):
        CrossAssetModelGraph(replace(spec,correlation=((1.,1.,1.),)*3))


def _recalibrate_native(spec,quotes):
    from ingot.calibration.minimal_setup.joint.fx import _black_price
    factors=list(spec.fx_factors)
    solved=[]
    for i,q in enumerate(quotes):
        target=_black_price(q.call,q.strike,q.helper_forward,q.volatility*q.volatility*q.quote_expiry,q.helper_discount)
        lo,hi=0.,1.
        for _ in range(64):
            mid=(lo+hi)*.5
            factors[0]=replace(factors[0],sigma_values=tuple(solved+[mid]+list(factors[0].sigma_values[i+1:])))
            value=_black_price(q.call,q.strike,q.model_forward,
                cross_asset_fx_variance(replace(spec,fx_factors=tuple(factors)),q.model_expiry),q.model_discount)
            if value>target: hi=mid
            else: lo=mid
        solved.append((lo+hi)*.5)
    factors[0]=replace(factors[0],sigma_values=tuple(solved))
    return replace(spec,fx_factors=tuple(factors))


def test_actual_fx_sigma_quote_adjoint_matches_independent_price_recalibration():
    pytest.importorskip("torch")
    spec,grid,stream=setup()
    # The base source quotes reproduce a known calibrated sigma schedule.
    # Actual target and model helper clocks differ; the strike is ATM.
    factor=spec.fx_factors[0]
    expiries=(factor.sigma_times[0],1.3)
    quotes=tuple(ResolvedFxCalibrationQuote(f"q{i}",factor.pair,t,t*1.01,
        sqrt(cross_asset_fx_variance(spec,t)/(t*1.01)),1.1,True,1.1,.97,1.1,.97)
        for i,t in enumerate(expiries))
    prepared=plan(spec,grid,stream)
    weights=np.arange(prepared.native_values().size,dtype=np.float64).reshape(prepared.native_values().shape)/100
    state=differentiate_cross_asset_state_risk(prepared,weights)
    adjoint=FxSigmaCalibrationAdjoint(prepared.graph,quotes)
    assert max(map(abs,adjoint.residuals))<1e-11
    projected=adjoint.project(state.gradient)
    assert projected.derivative_method=="implicit"
    for i,q in enumerate(quotes):
        h=1e-6
        up=list(quotes); up[i]=replace(q,volatility=q.volatility+h)
        dn=list(quotes); dn[i]=replace(q,volatility=q.volatility-h)
        up=plan(_recalibrate_native(spec,tuple(up)),grid,stream).native_values()
        dn=plan(_recalibrate_native(spec,tuple(dn)),grid,stream).native_values()
        expected=np.sum(weights*(up-dn))/(2*h)
        assert projected.quote_gradient[i]==pytest.approx(expected,abs=1e-7,rel=2e-6)


def test_actual_lgm_normal_vol_quote_adjoint_matches_native_swaption_recalibration():
    pytest.importorskip("torch")
    from ingot.calibration import calibrate_lgm,compile_instrument
    from ingot.numerical.lgm_calibration_aad import LgmNormalVolCalibrationAdjoint
    from tests.unit.calibration.test_lgm import FlatCurve,CONV,quote,spec as fit_spec
    asof=date(2026,3,11)
    curve=FlatCurve(asof,.0275)
    projection=FlatCurve(asof,.0291)
    raw=(quote("one",date(2027,3,11)),quote("two",date(2028,3,13)))
    from ingot.calibration.lgm.swaption import source_curve_digest
    configuration=fit_spec(asof,curve=curve,projection_curve_digest=source_curve_digest(projection))
    def fit(quotes):
        instruments=tuple(compile_instrument(q,asof,curve,CONV,projection_curve=projection) for q in quotes)
        value=calibrate_lgm(instruments,configuration,curve,projection_curve=projection)
        assert value.success
        return value
    base=fit(raw)
    adjoint=LgmNormalVolCalibrationAdjoint(base,curve,projection_curve=projection)
    assert max(map(abs,adjoint.residuals))<1e-9
    gradient=np.array([1.7,-.3])
    actual=adjoint.project(gradient)
    for i,q in enumerate(raw):
        h=1e-6
        up=list(raw); up[i]=replace(q,normal_volatility=q.normal_volatility+h)
        down=list(raw); down[i]=replace(q,normal_volatility=q.normal_volatility-h)
        expected=np.dot(gradient,np.array(fit(up).alpha_values)-np.array(fit(down).alpha_values))/(2*h)
        assert actual.quote_gradient[i]==pytest.approx(expected,rel=2e-6,abs=1e-7)


def test_three_currency_scaled_shifted_and_zero_kappa_native_coordinates():
    pytest.importorskip("torch")
    from tests.unit.simulation.test_cross_asset_lgm import _constant_spec
    currencies=("USD","CAD","JPY")
    spec=_constant_spec(currencies,{"USD":.01,"CAD":.02,"JPY":.03},
        (("IR:CAD","FX:JPYUSD",.4),("IR:USD","FX:CADUSD",-.2)))
    rate_params=tuple((ccy,replace(params,scaling=1.3,shift=.014)) if i==2 else (ccy,params)
        for i,(ccy,params) in enumerate(spec.rate_params))
    spec=replace(spec,rate_params=rate_params)
    grid=SimulationGrid((ASOF,date(2026,7,2),date(2027,1,2)),(0,.5,1.),spec.process_clock)
    # Preserve a retained source prefix, not a narrower generated Sobol dimension.
    stream=SobolBridgeStream(37,grid.model_times,spec.factor_order,tuple(range(17)),"domestic_cross_asset",
                            full_factor_order=spec.factor_order+("OTHER:source-coordinate",))
    prepared=plan(spec,grid,stream)
    native=prepared.native_values()
    np.testing.assert_allclose(prepared.evaluate().detach().numpy(),native,atol=1e-12,rtol=1e-10)
    weights=np.arange(native.size,dtype=np.float64).reshape(native.shape)/100
    result=differentiate_cross_asset_state_risk(prepared,weights)
    for key,ad in zip(result.parameter_keys,result.gradient,strict=True):
        h=1e-6
        up=plan(bump(spec,key,h),grid,stream).native_values()
        dn=plan(bump(spec,key,-h),grid,stream).native_values()
        expected=np.sum(weights*(up-dn))/(2*h)
        assert ad==pytest.approx(expected,abs=1e-8,rel=2e-6),key


def test_single_rate_model_path_finite_zero_kappa_derivative():
    pytest.importorskip("torch")
    from tests.unit.simulation.test_cross_asset_lgm import _constant_spec
    spec=_constant_spec(("CHF",),{"CHF":.01})
    grid=SimulationGrid((ASOF,date(2026,7,2),date(2027,1,2)),(0,.5,1.),spec.process_clock)
    stream=SobolBridgeStream(41,grid.model_times,spec.factor_order,tuple(range(17)),"lgm")
    prepared=plan(spec,grid,stream)
    native=prepared.native_values()
    np.testing.assert_allclose(prepared.evaluate().detach().numpy(),native,atol=1e-12,rtol=1e-10)
    result=differentiate_cross_asset_state_risk(prepared,np.arange(native.size).reshape(native.shape))
    assert len(result.parameter_keys)==2 and result.gradient[1]==0


def test_native_request_fx_forward_model_graph_matches_actual_pricing_entry_point():
    torch=pytest.importorskip("torch")
    from ingot.native_cross_currency import resolve_cross_currency_source,run_cross_currency_lgm
    from ingot.simulation.lgm import lgm_conditional_bond_value
    from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
    req=cross_request("GBP",paths=8)
    market,_,_,forwards=resolve_cross_currency_source(req)
    trade=forwards[0]
    spec=market.spec
    grid=market.paths.grid
    stream=SobolBridgeStream(req.scenario.seed,grid.model_times,spec.factor_order,market.paths.path_ids,"lgm")
    prepared=PreparedCrossAssetModelPaths(CrossAssetModelGraph(spec),grid,stream,8,
        tuple((code,0.) for code in spec.currencies),
        tuple((factor.pair,spot.rate) for factor,spot in zip(spec.fx_factors,req.spots,strict=True)))
    leaf=prepared.graph.torch_vector()
    graph_paths=prepared.evaluate(leaf)
    dates=grid.calendar_dates
    maturity=grid.model_times[dates.index(trade.maturity)]
    def cashflow(currency,amount,row):
        index=spec.currencies.index(currency)
        t=grid.model_times[row]
        curve=market.discount_curves[currency].curve
        bond=lgm_conditional_bond_value(curve.discount_at_date(dates[row]),curve.discount_at_date(trade.maturity),
            prepared.graph.loading(index,t,leaf),prepared.graph.loading(index,maturity,leaf),
            prepared.graph.zeta(index,t,leaf),graph_paths[row,index],exp_fn=torch.exp)
        if index:
            pair_index=next(i for i,factor in enumerate(spec.fx_factors) if factor.base_currency==currency)
            bond=bond*torch.exp(graph_paths[row,len(spec.currencies)+pair_index])
        return amount*bond
    marks=torch.stack([cashflow(trade.bought_currency,trade.bought_amount,row)-cashflow(trade.sold_currency,trade.sold_amount,row)
        if day<trade.maturity else leaf.sum().mul(0).expand(8) for row,day in enumerate(dates)])
    trade_index=tuple(t.trade_id for t in req.portfolio.trades).index(trade.trade_id)
    def native(r):
        _,ex,_=run_cross_currency_lgm(r)
        return ex.raw_cube.marks.array[trade_index].T
    expected=native(req)
    np.testing.assert_allclose(marks.detach().numpy(),expected,atol=1e-7,rtol=1e-11)
    weights=np.linspace(.5,1.,expected.size).reshape(expected.shape)/expected.size
    objective=torch.sum(marks*torch.tensor(weights,dtype=torch.float64))
    gradient,=torch.autograd.grad(objective,leaf)
    for key,value in zip(prepared.graph.keys,gradient.detach().numpy(),strict=True):
        h=1e-6
        def changed(shift):
            updated=bump(spec,key,shift)
            model=replace(req.model,rate_parameters=dict(updated.rate_params),fx_factors=updated.fx_factors,
                          correlation=updated.correlation)
            return replace(req,model=model)
        finite=np.sum(weights*(native(changed(h))-native(changed(-h))))/(2*h)
        assert value==pytest.approx(finite,rel=2e-6,abs=3e-5),key


def test_mutable_curve_closure_and_nonfinite_quote_projection_fail_closed():
    pytest.importorskip("torch")
    from math import exp
    from ingot.numerical.model_risk_aad import project_calibration_quote_adjoint
    from ingot.curve_views import ContinuousCurveView
    spec,grid,stream=setup()
    rate=[.02]
    source=spec.rate_curves[0][1]
    curve=ContinuousCurveView(source.reference_date,source.day_counter,"FlatForward",3.,"mutable-test",
                             source.time_from_date,lambda t:exp(-rate[0]*t))
    changed=replace(spec,rate_curves=((spec.currencies[0],curve),spec.rate_curves[1]))
    prepared=plan(changed,grid,stream)
    assert prepared.evaluate(start=3,stop=6).shape==(len(grid.model_times),3,3)
    rate[0]=.021
    with pytest.raises(ValueError,match="source curve receipt changed"):
        prepared.evaluate()
    with pytest.raises(ValueError,match="source curve receipt changed"):
        prepared.native_values()
    with pytest.raises(ValueError,match="nonfinite.*quote gradient"):
        project_calibration_quote_adjoint([1e200],[[1.]],[[1e200]])
