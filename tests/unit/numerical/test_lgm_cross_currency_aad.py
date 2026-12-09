"""Native two-currency local swaps/FX source and frozen-model sparse risk."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import Portfolio, ModelConfiguration, MarketConfiguration, FXForward
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams
from tests.unit.numerical.test_lgm_xva_aad import request, ASOF


def cross_request(reporting="GBP", *, paths=64):
    foreign="USD" if reporting=="GBP" else "GBP"
    dom=request(reporting)
    src=request(foreign,pair=True)
    local=dom.portfolio.trades[0]
    other=replace(src.portfolio.trades[1],trade_id="foreign-swap")
    curves=tuple(replace(c,curve_id=f"{reporting}-{c.curve_id}") for c in dom.market.curves)
    # Foreign model clock differs from reporting clock and process clock.
    foreign_curves=tuple(replace(c,curve_id=f"{foreign}-{c.curve_id}",
                        day_count="A365F" if c.curve_id=="discount" else "A360",
                        knots=tuple((d,df if i%2==0 else df*.995)
                                    for i,(d,df) in enumerate(c.knots)))
                         for c in src.market.curves)
    dom_index=local.legs[1].index
    foreign_index=other.legs[1].index
    discount_ids={reporting:f"{reporting}-discount",foreign:f"{foreign}-discount"}
    projections={dom_index:f"{reporting}-projection",foreign_index:f"{foreign}-projection"}
    model=ModelConfiguration({
        reporting:dom.model.rate_parameters[reporting],
        foreign:LGMParams.constant(.014,.025,model_reference_date=ASOF,model_day_counter="ACT/365F")},
        discount_ids,(reporting,foreign),(FxLgmFactor(foreign,reporting,(),(.13,)),),
        ((1.,.25,-.15),(.25,1.,.35),(-.15,.35,1.)),reporting,"ACT/ACT")
    spot=FxSpotQuote(foreign,reporting,.79 if reporting=="GBP" else 1.26,"explicit oriented source spot",ASOF)
    fx1=FXForward("fx-buy-foreign","cp","net",date(2025,4,3),foreign,700000.,reporting,700000.*spot.rate*.995)
    fx2=FXForward("fx-sell-foreign","cp","net",date(2025,10,7),reporting,330000.*spot.rate*1.015,foreign,330000.)
    market=replace(dom.market,curves=curves+foreign_curves)
    return CrossCurrencyLgmRequest(dom.context,Portfolio((local,other,fx1,fx2)),market,
                MarketConfiguration("two-currency",discount_ids,projections),model,
                replace(dom.scenario,path_count=paths),dom.credit,(spot,))


from ingot.aad_lgm_cross_currency import (
    PreparedCrossCurrencyLgm, SparseLgmForwardCpu, evaluate_cross_currency_path_slice,
    evaluate_sparse_lgm_graph_block, differentiate_sparse_lgm_xva,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.numerical.backend import NumericalBackend


def _native_values(ex,xva):
    return np.array([ex.raw_cube.marks.array[:,:,0].sum()/ex.raw_cube.marks.array.shape[1],
        sum(v.cva for v in xva.by_netting_set.values()),
        sum(v.dva for v in xva.by_netting_set.values())])


def _compare_all(plan,bound,paths,ex,xva,*,factors=None):
    values=bound.evaluate(factor_values=factors)
    np.testing.assert_allclose(values.raw_marks,ex.raw_cube.marks.array,atol=1e-7,rtol=1e-12)
    np.testing.assert_allclose(values.deflated_marks,ex.deflated_cube.values.array,atol=1e-7,rtol=1e-12)
    np.testing.assert_allclose(values.numeraires,paths.numeraires[plan.currencies[0]].T,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose([values.npv,values.cva.sum(),values.dva.sum()],_native_values(ex,xva),
                               atol=1e-7,rtol=1e-12)
    for i,net in enumerate(values.netting_sets):
        for key,native in (("raw_epe",ex.profiles[net].epe),("raw_ene",ex.profiles[net].ene),
                          ("deflated_epe",ex.deflated_profiles[net].epe),
                          ("deflated_ene",ex.deflated_profiles[net].ene)):
            np.testing.assert_allclose(getattr(values,key)[i],native,atol=1e-7,rtol=1e-12)
    for factor in plan.request.model.fx_factors:
        pair=factor.pair
        for d0 in range(0,len(plan.dates),plan.date_block_size):
            d1=min(d0+plan.date_block_size,len(plan.dates))
            slab=bound.path_batch_size or len(plan.path_ids)
            for lo in range(0,len(plan.path_ids),slab):
                hi=min(lo+slab,len(plan.path_ids))
                slice_=evaluate_cross_currency_path_slice(bound,pair=pair,factor_values=factors,date_start=d0,
                                                   path_start=lo,path_stop=hi)
                assert slice_.crn_source_identity==plan.scenario_identity
                assert slice_.dates==plan.dates[d0:d1] and slice_.pair==pair
                np.testing.assert_allclose(slice_.spot,paths.fx_spots[pair][d0:d1,lo:hi].T,atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(slice_.log_spot,np.log(paths.fx_spots[pair][d0:d1,lo:hi]).T,atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(slice_.domestic_numeraire,paths.numeraires[plan.currencies[0]][d0:d1,lo:hi].T,
                                           atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(slice_.foreign_numeraire,paths.numeraires[factor.base_currency][d0:d1,lo:hi].T,
                                           atol=1e-12,rtol=1e-12)
    return values


@pytest.mark.parametrize("reporting",["GBP","USD"])
@pytest.mark.parametrize("name",["numpy","torch"])
def test_native_two_currency_all_paths_and_spot_forward_parity(reporting,name):
    if name=="torch":
        pytest.importorskip("torch")
        ops=NumericalBackend.torch()
    else:
        ops=NumericalBackend.numpy()
    req=cross_request(reporting)
    plan=PreparedCrossCurrencyLgm(req,date_block_size=3)
    paths,ex,xva=run_cross_currency_lgm(req)
    assert plan.scenario_identity==paths.identity
    for ccy in plan.currencies:
        np.testing.assert_array_equal(plan.rate_state(ccy),paths.rate_states[ccy])
    bound=SparseLgmForwardCpu(plan,backend=ops,workspace_bytes=2*1024**2)
    _compare_all(plan,bound,paths,ex,xva)
    # Narrow actual date/path blocks preserve complete portfolio marking.
    odd=SparseLgmForwardCpu(plan,backend=ops,path_batch_size=17,workspace_bytes=1024**2)
    result=odd.evaluate(start=5,stop=58)
    np.testing.assert_allclose(result.raw_marks,ex.raw_cube.marks.array[:,5:58],atol=1e-7,rtol=1e-12)
    assert result.path_ids==plan.path_ids[5:58] and not hasattr(result,"pfe")


def bumped_cross_request(req,plan,i,shift):
    from math import exp
    key=plan.risk_axis.keys[i]
    if key.kind=="FX_SPOT":
        return replace(req,spots=tuple(replace(spot,rate=spot.rate+shift)
               if spot.definition.key==key else spot for spot in req.spots))
    day=date.fromisoformat(key.coordinate_value("date"))
    curves=tuple(replace(c,knots=tuple((d,exp(-(plan.zero_rates[i]+shift)*plan.node_times[i]) if d==day else df)
                       for d,df in c.knots)) if c.curve_id==key.qualifier else c for c in req.market.curves)
    return replace(req,market=replace(req.market,curves=curves))


def _signs(req,ex):
    marks=ex.deflated_cube.values.array
    nets=tuple(dict.fromkeys(t.netting_set for t in req.portfolio.trades))
    out=[]
    for net in nets:
        ids=[i for i,t in enumerate(req.portfolio.trades) if t.netting_set==net]
        ordered=marks[ids[0]]
        for i in ids[1:]:
            ordered=ordered+marks[i]
        native=np.asarray([[sum(path) for path in zip(*marks[ids,:,d].tolist(),strict=True)]
                            for d in range(marks.shape[2])]).T
        np.testing.assert_array_equal(np.sign(ordered),np.sign(native))
        out.append(np.sign(native))
    return tuple(out)


@pytest.mark.parametrize("reporting",["GBP","USD"])
def test_actual_native_shifted_curve_and_spot_paths_and_aad(reporting):
    torch=pytest.importorskip("torch")
    req=cross_request(reporting)
    # Two legal nets. Both contain domestic/foreign exposure; no gross clipping.
    from ingot.domain.native_analytics import NativeCreditConfiguration
    trades=tuple(replace(t,netting_set="second") if i%2 else t for i,t in enumerate(req.portfolio.trades))
    req=replace(req,portfolio=Portfolio(trades),credit=NativeCreditConfiguration((
        req.credit.netting_sets[0],replace(req.credit.netting_sets[0],netting_set="second"))))
    plan=PreparedCrossCurrencyLgm(req,date_block_size=3)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(plan,backend=ops)
    base_paths,base_ex,base_xva=run_cross_currency_lgm(req)
    base_sign=_signs(req,base_ex)
    results=differentiate_sparse_lgm_xva(plan,path_batch_size=17,graph_workspace_bytes=1024**2)
    wide=differentiate_sparse_lgm_xva(plan,path_batch_size=64)
    grads=np.array([g.values for g in (results.npv_gradient,results.cva_gradient,results.dva_gradient)])
    for a,b in zip((results.npv_gradient,results.cva_gradient,results.dva_gradient),
                    (wide.npv_gradient,wide.cva_gradient,wide.dva_gradient),strict=True):
        np.testing.assert_allclose(a.values,b.values,atol=1e-7,rtol=1e-10)
    assert len(results.npv_delta_per_bp)==len(plan.zero_rates)
    assert results.npv_spot_delta_per_unit[0][0]==req.spots[0].definition.key
    assert results.npv_spot_delta_per_unit[0][1]==grads[0,-1]
    assert results.npv_gradient.axis.definitions[-1].unit==f"{reporting}_per_{plan.currencies[1]}"
    # Expose direct graph spot and both numeraires at a future path/date.
    d0=3
    z=ops.array(plan.factor_values,requires_grad=True)
    diag=evaluate_cross_currency_path_slice(bound,pair=req.model.fx_factors[0].pair,factor_values=z,date_start=d0,path_start=0,path_stop=64)
    diags=(diag.spot[3,0],diag.domestic_numeraire[3,0],diag.foreign_numeraire[3,0])
    diag_grads=np.stack([torch.autograd.grad(v,z,retain_graph=j<2)[0].detach().numpy()
                          for j,v in enumerate(diags)])
    assert diag_grads[0,-1]>0 and diag_grads[1,-1]==diag_grads[2,-1]==0
    pair=req.model.fx_factors[0].pair
    for i,key in enumerate(plan.risk_axis.keys):
        scale=1. if key.kind=="FX_SPOT" else 1e-4
        accepted=False
        for h in (1e-6,1e-7,1e-8):
            shifted=[]
            for sign in (1,-1):
                changed=bumped_cross_request(req,plan,i,sign*h)
                p,ex,xva=run_cross_currency_lgm(changed)
                assert p.path_ids==plan.path_ids and p.grid.calendar_dates==plan.dates
                for ccy in plan.currencies:
                    np.testing.assert_array_equal(p.rate_states[ccy],plan.rate_state(ccy))
                factors=np.array(plan.factor_values);factors[i]+=sign*h
                # All shifted raw/deflated marks, FX spots and diagnostic
                # numeraires agree with a fresh native stochastic re-run.
                _compare_all(plan,bound,p,ex,xva,factors=ops.array(factors))
                shifted.append((changed,p,ex,xva))
            up,down=shifted
            central=(_native_values(up[2],up[3])-_native_values(down[2],down[3]))/(2*h)
            if h==1e-6:
                np.testing.assert_allclose(central[0]*scale,grads[0,i]*scale,atol=1e-5,rtol=1e-6)
                native_diagnostic=lambda p:np.array([p.fx_spots[pair][d0,3],
                    p.numeraires[plan.currencies[0]][d0,3],p.numeraires[plan.currencies[1]][d0,3]])
                fd=(native_diagnostic(up[1])-native_diagnostic(down[1]))/(2*h)
                np.testing.assert_allclose(fd,diag_grads[:,i],atol=1e-7,rtol=1e-6)
                if key.kind=="FX_SPOT":
                    assert not np.array_equal(up[1].fx_spots[pair],base_paths.fx_spots[pair])
                elif key.qualifier.endswith("-projection"):
                    np.testing.assert_array_equal(up[1].fx_spots[pair],base_paths.fx_spots[pair])
                elif key.qualifier.endswith("-discount"):
                    assert not np.array_equal(up[1].fx_spots[pair],base_paths.fx_spots[pair])
            if all(np.array_equal(a,b) for changed,_,ex,_ in shifted
                   for a,b in zip(_signs(changed,ex),base_sign,strict=True)):
                np.testing.assert_allclose(central[1:]*scale,grads[1:,i]*scale,atol=1e-5,rtol=1e-6)
                accepted=True
                break
        assert accepted


def test_scope_rejects_wrong_spot_orientation_and_cross_currency_swap():
    req=cross_request()
    with pytest.raises(ValueError,match="orientation"):
        replace(req,spots=(FxSpotQuote("GBP","USD",1./req.spots[0].rate,"wrong orientation",ASOF),))
    local=req.portfolio.trades[0]
    mixed=replace(local,legs=(replace(local.legs[0],currency="USD"),local.legs[1]))
    with pytest.raises(UnsupportedAnalyticsError,match="local-currency"):
        replace(req,portfolio=Portfolio((mixed,)+req.portfolio.trades[1:]))


def test_multi_currency_alias_and_fx_only_scope():
    ops=NumericalBackend.numpy()
    req=cross_request()
    # One physical discount curve is also the named foreign projection role.
    alias=replace(req,market_configuration=replace(req.market_configuration,
        projection_curves={"GBP-LIBOR-3M":"GBP-projection","USD-LIBOR-3M":"USD-discount"}))
    plan=PreparedCrossCurrencyLgm(alias,date_block_size=3)
    assert len(plan.zero_rates)==6  # one shared physical curve, not duplicate leaves
    bound=SparseLgmForwardCpu(plan,backend=ops)
    i=next(i for i,k in enumerate(plan.risk_axis.keys) if k.qualifier=="USD-discount")
    changed=bumped_cross_request(alias,plan,i,1e-5)
    factors=np.asarray(plan.factor_values).copy();factors[i]+=1e-5
    _compare_all(plan,bound,*run_cross_currency_lgm(changed),factors=ops.array(factors))
    pure_fx=replace(req,portfolio=Portfolio(tuple(t for t in req.portfolio.trades if isinstance(t,FXForward))))
    p=PreparedCrossCurrencyLgm(pure_fx,date_block_size=3)
    assert len(p.zero_rates)==4
    _compare_all(p,SparseLgmForwardCpu(p,backend=ops),*run_cross_currency_lgm(pure_fx))
