"""Actual native XVA cotangents through caller-resolved raw model quote baskets."""
from dataclasses import replace
from datetime import date
from math import sqrt,exp,log

import numpy as np
import pytest

from ingot.aad_model_quote_projection import project_fx_model_xva_quotes,project_lgm_model_xva_quotes
from ingot.aad_model_xva import PreparedCrossAssetModelXva,differentiate_cross_asset_model_xva
from ingot.numerical.fx_calibration_aad import FxSigmaCalibrationAdjoint,ResolvedFxCalibrationQuote
from ingot.numerical.lgm_calibration_aad import LgmNormalVolCalibrationAdjoint
from ingot.simulation.cross_asset_lgm import cross_asset_fx_variance
from tests.unit.numerical.test_model_risk_aad import _recalibrate_native
from tests.unit.numerical.test_dynamic_model_xva_aad import _request,_native


def test_actual_xva_fx_black_quote_projection_against_native_recalibration():
    pytest.importorskip("torch")
    req=_request(paths=9)
    plan=PreparedCrossAssetModelXva(req)
    graph=plan.model_paths.graph
    spec=graph.spec
    from ingot.conventions.daycounts import year_fraction
    expiry_date=date(2025,6,3)
    expiry=year_fraction(spec.process_clock,req.context.asof,expiry_date)
    quote_expiry=expiry+.01
    factor=spec.fx_factors[0]
    curves=dict(spec.rate_curves)
    discount=curves[spec.domestic_currency].discount_at_date(expiry_date)
    forward=req.spots[0].rate*curves[factor.base_currency].discount_at_date(expiry_date)/discount
    vol=sqrt(cross_asset_fx_variance(spec,expiry)/quote_expiry)
    quote=ResolvedFxCalibrationQuote("caller-fx-1",factor.pair,expiry,quote_expiry,vol,
        forward,True,forward,discount,forward,discount,"explicit-synthetic-native-test",expiry_date,spec.process_clock)
    adjoint=FxSigmaCalibrationAdjoint(graph,(quote,))
    result=differentiate_cross_asset_model_xva(plan,path_batch_size=4)
    h=1e-6
    def reprice(shift):
        fitted=_recalibrate_native(spec,(replace(quote,volatility=vol+shift),))
        return _native(replace(req,model=replace(req.model,fx_factors=fitted.fx_factors)))[3]
    reference=(reprice(h)-reprice(-h))/(2*h)
    for i,name in enumerate(("npv","cva","dva")):
        projection=project_fx_model_xva_quotes(plan,result,adjoint,objective=name)
        assert projection.quote_ids==(quote.quote_id,)
        assert projection.quote_values==(quote.volatility,)
        assert projection.source_scope=="caller_resolved_local_calibration_basket"
        assert projection.objective.market_treatment=="recalibrated_market"
        assert projection.objective.derivative_method=="implicit"
        assert projection.values[0]==pytest.approx(reference[i],abs=3e-5,rel=2e-6)
    # Same calibrated variance, but different dated helper market geometry,
    # must not be relabelled as this actual native plan's quote risk.
    shifted=replace(quote,helper_forward=forward*1.1,model_forward=forward*1.1,strike=forward*1.1)
    shifted_adjoint=FxSigmaCalibrationAdjoint(graph,(shifted,))
    with pytest.raises(ValueError,match="helper geometry differs"):
        project_fx_model_xva_quotes(plan,result,shifted_adjoint)
    another=PreparedCrossAssetModelXva(replace(req,scenario=replace(req.scenario,seed=req.scenario.seed+1)))
    with pytest.raises(ValueError,match="exact native XVA plan"):
        project_fx_model_xva_quotes(another,result,adjoint)


def _dated_calibration_view(raw):
    from ingot.curve_views import ContinuousCurveView
    from ingot.conventions.daycounts import year_fraction
    from ingot.scenario_identity import canonical_day_counter
    asof=raw.knots[0][0]
    clock=canonical_day_counter(raw.day_count)
    nodes=tuple((0. if day==asof else year_fraction(clock,asof,day),df) for day,df in raw.knots)
    times=tuple(t for t,_ in nodes)
    logs=tuple(log(df) for _,df in nodes)
    return ContinuousCurveView(asof,clock,raw.interpolation,times[-1],"caller-resolved-native-dated-source",
        lambda day:0. if day==asof else year_fraction(clock,asof,day),lambda t:exp(np.interp(t,times,logs)),nodes)


def test_actual_xva_lgm_normal_quote_projection_against_native_recalibration():
    pytest.importorskip("torch")
    from ingot.calibration import (LGMCalibrationSpec,SwaptionQuote,SwaptionConvention,SwaptionModelProfile,
        calibrate_lgm,compile_instrument,price_swaption,normal_vol_from_price,source_curve_digest)
    from ingot.simulation.lgm import LGMParams
    req=_request(paths=9)
    ccy=req.context.base_currency
    asof=req.context.asof
    raw=next(curve for curve in req.market.curves if curve.curve_id==req.market_configuration.discount_curves[ccy])
    view=_dated_calibration_view(raw)
    convention=SwaptionConvention(profile=SwaptionModelProfile(ccy,"UK",f"{ccy}-CMS-30Y",f"{ccy}-LIBOR-3M"),
        model_day_count=view.day_counter,floating_frequency="3M",floating_fixing_days=0,
        floating_day_count="ACT/365F",smile_policy="flat_normal")
    q=SwaptionQuote("caller-normal-1",date(2025,3,3),date(2025,3,5),date(2027,3,5),None,.01)
    resolved=compile_instrument(q,asof,view,convention)
    truth=req.model.rate_parameters[ccy]
    true_price=price_swaption(resolved,asof,view,truth)
    normal_vol=normal_vol_from_price(true_price,resolved.forward,resolved.quote.strike,
                                     resolved.quote_expiry_time,resolved.annuity,True)
    q=replace(q,strike=resolved.quote.strike,normal_volatility=normal_vol)
    calibration_spec=LGMCalibrationSpec(asof,truth.kappa_values[0],view.day_counter,source_curve_digest(view))
    def fit(quote):
        result=calibrate_lgm((compile_instrument(quote,asof,view,convention),),calibration_spec,view)
        assert result.success
        return result
    base=fit(q)
    def bind(result):
        params=dict(req.model.rate_parameters)
        params[ccy]=LGMParams(result.alpha_times,result.alpha_values,(),(result.kappa,),
            model_reference_date=result.model_reference_date,model_day_counter=result.model_day_counter,
            provenance="manual-caller-resolved-calibrated-alpha")
        return replace(req,model=replace(req.model,rate_parameters=params))
    plan=PreparedCrossAssetModelXva(bind(base))
    result=differentiate_cross_asset_model_xva(plan,path_batch_size=4)
    adjoint=LgmNormalVolCalibrationAdjoint(base,view)
    h=1e-6
    up=_native(bind(fit(replace(q,normal_volatility=normal_vol+h))))[3]
    down=_native(bind(fit(replace(q,normal_volatility=normal_vol-h))))[3]
    reference=(up-down)/(2*h)
    for i,name in enumerate(("npv","cva","dva")):
        projection=project_lgm_model_xva_quotes(plan,result,adjoint,objective=name)
        assert projection.quote_kind=="normal_volatility"
        assert projection.quote_ids==(q.quote_id,)
        assert projection.held_fixed=="other_model_parameters_pricing_curves_credit_crn"
        assert projection.values[0]==pytest.approx(reference[i],abs=3e-5,rel=2e-6)
    wrong_plan=PreparedCrossAssetModelXva(req)
    wrong_result=differentiate_cross_asset_model_xva(wrong_plan,path_batch_size=9)
    with pytest.raises(ValueError,match="fitted alpha schedule differs"):
        project_lgm_model_xva_quotes(wrong_plan,wrong_result,adjoint)
