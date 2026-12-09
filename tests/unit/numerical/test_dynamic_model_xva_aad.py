"""Native mixed local IRS/FX model-risk XVA, exact CRN and global profiles."""
from dataclasses import replace

import numpy as np
import pytest

from ingot.aad_model_xva import (
    PreparedCrossAssetModelXva,differentiate_cross_asset_model_xva,evaluate_model_xva_slab,
)
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.domain.analytics_request import Portfolio
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
from tests.unit.numerical.test_model_risk_aad import bump


def _request(reporting="GBP",paths=17):
    req=cross_request(reporting,paths=paths)
    trades=tuple(replace(t,netting_set="second") if i%2 else t for i,t in enumerate(req.portfolio.trades))
    return replace(req,portfolio=Portfolio(trades),credit=NativeCreditConfiguration((
        req.credit.netting_sets[0],replace(req.credit.netting_sets[0],netting_set="second"))))


def _native(req):
    paths,ex,xva=run_cross_currency_lgm(req)
    marks=ex.raw_cube.marks.array
    npv=marks[:,:,0].sum()/marks.shape[1]
    return paths,ex,xva,np.array([npv,xva.cva,xva.dva])


def _bumped(req,spec,key,shift):
    changed=bump(spec,key,shift)
    return replace(req,model=replace(req.model,rate_parameters=dict(changed.rate_params),
                    fx_factors=changed.fx_factors,correlation=changed.correlation))


@pytest.mark.parametrize("reporting",["GBP","USD"])
def test_dynamic_model_xva_native_raw_deflated_profiles_and_every_physical_gradient(reporting):
    pytest.importorskip("torch")
    req=_request(reporting)
    plan=PreparedCrossAssetModelXva(req)
    paths,ex,xva,objectives=_native(req)
    # Graph shares exact native trade and date/path ordering.
    leaf=plan.model_paths.graph.torch_vector()
    values=evaluate_model_xva_slab(plan,leaf,start=3,stop=12)
    np.testing.assert_allclose(values.raw_marks.detach().numpy(),ex.raw_cube.marks.array[:,3:12,:],
                               atol=1e-7,rtol=1e-11)
    np.testing.assert_allclose(values.deflated_marks.detach().numpy(),ex.deflated_cube.values.array[:,3:12,:],
                               atol=1e-7,rtol=1e-11)
    np.testing.assert_allclose(values.numeraires.detach().numpy(),paths.numeraires[reporting][...,3:12].T,
                               atol=1e-12,rtol=1e-12)
    del leaf,values
    result=differentiate_cross_asset_model_xva(plan,path_batch_size=5)
    wide=differentiate_cross_asset_model_xva(plan,path_batch_size=17)
    assert result.path_ranges==((0,5),(5,10),(10,15),(15,17)) and wide.path_ranges==((0,17),)
    assert result.crn_identity==plan.model_paths.crn_identity
    assert result.scenario_identity==paths.identity
    assert result.estimated_peak_bytes<=result.graph_workspace_bytes
    np.testing.assert_allclose([result.npv,result.cva,result.dva],objectives,atol=1e-7,rtol=1e-11)
    np.testing.assert_allclose(result.cva_by_netting,[xva.by_netting_set[net].cva for net in result.netting_sets],atol=1e-8)
    np.testing.assert_allclose(result.dva_by_netting,[xva.by_netting_set[net].dva for net in result.netting_sets],atol=1e-8)
    for i,net in enumerate(result.netting_sets):
        for key,native in (("raw_epe",ex.profiles[net].epe),("raw_ene",ex.profiles[net].ene),
                      ("deflated_epe",ex.deflated_profiles[net].epe),("deflated_ene",ex.deflated_profiles[net].ene)):
            np.testing.assert_allclose(getattr(result,key)[i],native,atol=1e-7,rtol=1e-11)
            np.testing.assert_allclose(getattr(result,key),getattr(wide,key),atol=1e-7,rtol=1e-12)
    grads=np.array([result.npv_gradient.values,result.cva_gradient.values,result.dva_gradient.values])
    np.testing.assert_allclose(grads,[wide.npv_gradient.values,wide.cva_gradient.values,wide.dva_gradient.values],atol=1e-7,rtol=1e-10)
    assert np.array_equal(grads[0],np.zeros(grads.shape[1]))
    assert np.any(grads[1:]!=0.)
    for i,key in enumerate(plan.parameter_keys):
        h=1e-6
        up=_native(_bumped(req,plan.model_paths.graph.spec,key,h))[3]
        dn=_native(_bumped(req,plan.model_paths.graph.spec,key,-h))[3]
        expected=(up-dn)/(2*h)
        np.testing.assert_allclose(grads[:,i],expected,atol=3e-5,rtol=2e-6,err_msg=str(key))


def test_model_xva_workspace_and_live_zero_kink_fail_closed():
    pytest.importorskip("torch")
    from ingot.errors import UnsupportedAnalyticsError
    req=_request(paths=8)
    plan=PreparedCrossAssetModelXva(req)
    with pytest.raises(ValueError,match="estimated workspace"):
        differentiate_cross_asset_model_xva(plan,graph_workspace_bytes=1024**2)
    # An exact opposite FX trade in the same legal net creates a live zero.
    fx=req.portfolio.trades[-1]
    opposite=replace(fx,trade_id="offset",bought_currency=fx.sold_currency,sold_currency=fx.bought_currency,
                     bought_amount=fx.sold_amount,sold_amount=fx.bought_amount)
    credit=NativeCreditConfiguration((req.credit.netting_sets[1],))
    offset=replace(req,portfolio=Portfolio((fx,opposite)),credit=credit)
    with pytest.raises(UnsupportedAnalyticsError,match="non-smooth sign kink"):
        differentiate_cross_asset_model_xva(PreparedCrossAssetModelXva(offset),path_batch_size=3)


def test_model_xva_pricing_curve_receipt_and_workspace_auto_cap():
    pytest.importorskip("torch")
    plan=PreparedCrossAssetModelXva(_request(paths=8))
    budget=plan.static_graph_bytes+3*plan.graph_bytes_per_path
    result=differentiate_cross_asset_model_xva(plan,path_batch_size=8,graph_workspace_bytes=budget)
    assert result.path_ranges==((0,3),(3,6),(6,8))
    assert result.estimated_peak_bytes==budget
    assert result.parameter_values==plan.model_paths.graph.values
    # Projection roles are separate from the process FX-carry curves.
    projection=next(iter(plan.source.projection_curves.values())).curve
    projection.provenance="mutated-projection-provenance"
    with pytest.raises(ValueError,match="pricing curve role/metadata changed"):
        evaluate_model_xva_slab(plan,plan.model_paths.graph.torch_vector(),start=0,stop=3)
