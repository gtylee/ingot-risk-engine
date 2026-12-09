"""Existing native fixed-CRN LGM paths vs graph-bearing initial curve risk."""
from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, MarketConfiguration, MarketInputs,
    ModelConfiguration, NativeCreditConfiguration, NativeNettingCredit, NativeScenarioConfiguration,
    Portfolio, Swap, SwapLeg, ValuationContext, ValuationSettings, run,
)
from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva, differentiate_lgm_xva
from ingot.credit import HazardRateNodes
from ingot.errors import UnsupportedAnalyticsError
from ingot.numerical.backend import NumericalBackend
from ingot.simulation.lgm import LGMParams

ASOF=date(2024,2,29)
HORIZON=date(2028,6,1)


def request(currency="GBP", *, pair=False, observed_today=False):
    calendar,index = ("UK","GBP-LIBOR-3M") if currency=="GBP" else ("US","USD-LIBOR-3M")
    start=ASOF if observed_today else date(2024,4,2)
    end=date(2026,4,2)
    first=Swap("swap-1","cp","net",(
        SwapLeg(True,currency,1e6,"fixed",start,end,"1Y",calendar,"MF","MF","A365F",fixed_rate=.04),
        SwapLeg(False,currency,1e6,"float",start,end,"3M",calendar,"MF","MF","A365F",index=index,spread=.001,fixing_days_explicit=False),
    ))
    second=replace(first,trade_id="swap-2",legs=tuple(replace(leg,payer=not leg.payer,notional=6e5,
             fixed_rate=.038 if leg.leg_type=="fixed" else None) for leg in first.legs))
    curves=(DatedCurve("discount",currency,((ASOF,1.),(date(2025,6,1),.96),(HORIZON,.86)),"A360"),
            DatedCurve("projection",currency,((ASOF,1.),(date(2025,6,1),.94),(HORIZON,.83)),"A365F"))
    market=MarketInputs(ASOF,curves,{(index,ASOF):.03} if observed_today else {},"constructed native inputs")
    model=ModelConfiguration({currency:LGMParams.constant(.01,.03,model_reference_date=ASOF,model_day_counter="ACT/360")},
        {currency:"discount"},(currency,),(),((1.,),),currency,"ACT/ACT")
    scenario=NativeScenarioConfiguration((ASOF,date(2025,3,1),date(2026,5,1)),64,42)
    cp=HazardRateNodes("cp",ASOF,"ACT/365F",(ASOF,HORIZON),(.03,.03),"error","static cp")
    own=HazardRateNodes("own",ASOF,"ACT/360",(ASOF,HORIZON),(.02,.02),"error","static own")
    credit=NativeCreditConfiguration((NativeNettingCredit("net","cp",cp,own,.4,.3),))
    return AnalyticsRequest(ValuationContext(ASOF,currency),Portfolio((first,second) if pair else (first,)),market,
        MarketConfiguration("m",{currency:"discount"},{index:"projection"}),
        settings=ValuationSettings(today_fixing="historical" if observed_today else "projected"),
        model=model,scenario=scenario,credit=credit,
        analytics=AnalyticsSelection(pricing=False,cashflows=False,simulation=True,exposure=True,xva=True))


def native_values(result):
    e=result.exposure
    n=len(result.simulation.path_ids)
    return (float(np.sum(e.raw_cube.marks.array[:,:,0])/n),
            sum(x.cva for x in result.xva.by_netting_set.values()),
            sum(x.dva for x in result.xva.by_netting_set.values()))


def compare_all_paths(plan, graph, native):
    paths=native.simulation
    exposure=native.exposure
    ccy=plan.selection.valuation_currency
    assert plan.path_ids==paths.path_ids and plan.dates==paths.grid.calendar_dates
    assert plan.scenario_identity==paths.identity
    assert np.array_equal(plan.state.array,paths.rate_states[ccy])
    assert np.allclose(graph.raw_marks,exposure.raw_cube.marks.array,atol=1e-7,rtol=1e-12)
    assert np.allclose(graph.numeraires,paths.numeraires[ccy].T,atol=1e-12,rtol=1e-12)
    assert np.allclose(graph.deflated_marks,exposure.deflated_cube.values.array,atol=1e-7,rtol=1e-12)
    for i,net in enumerate(graph.netting_sets):
        raw,df=exposure.profiles[net],exposure.deflated_profiles[net]
        for actual,expected in ((graph.raw_epe[i],raw.epe),(graph.raw_ene[i],raw.ene),
                                (graph.deflated_epe[i],df.epe),(graph.deflated_ene[i],df.ene)):
            assert np.allclose(actual,expected,atol=1e-7,rtol=1e-12)
        assert graph.cva[i]==pytest.approx(native.xva.by_netting_set[net].cva,abs=1e-7,rel=1e-12)
        assert graph.dva[i]==pytest.approx(native.xva.by_netting_set[net].dva,abs=1e-7,rel=1e-12)
    assert graph.npv==pytest.approx(native_values(native)[0],abs=1e-7)


@pytest.mark.parametrize("currency,pair",[("GBP",False),("USD",True)])
def test_native_numpy_path_cube_profiles_and_xva_match_without_torch(currency,pair):
    req=request(currency,pair=pair)
    plan=prepare_lgm_xva(req)
    graph=evaluate_lgm_xva(plan,backend=NumericalBackend.numpy())
    native=run(req)
    compare_all_paths(plan,graph,native)
    assert not hasattr(graph,"pfe")
    if pair:
        # Opposing trades are netted before their positive/negative parts.
        gross=np.maximum(graph.raw_marks,0.).sum(axis=0).mean(axis=0)
        assert np.any(gross-graph.raw_epe[0]>1.)


def bumped_request(req,plan,key,amount):
    i=plan.risk_axis.keys.index(key)
    pillar=date.fromisoformat(key.coordinate_value("date"))
    curves=[]
    for curve in req.market.curves:
        if curve.curve_id==key.qualifier:
            curve=replace(curve,knots=tuple((day,exp(-(plan.zero_rates[i]+amount)*plan.node_times[i]) if day==pillar else df)
                                            for day,df in curve.knots))
        curves.append(curve)
    return replace(req,market=replace(req.market,curves=tuple(curves)))


@pytest.mark.parametrize("currency,pair",[("GBP",False),("USD",True)])
def test_full_native_crn_bumps_and_contiguous_slab_adjoint(currency,pair):
    torch=pytest.importorskip("torch")
    req=request(currency,pair=pair)
    plan=prepare_lgm_xva(req)
    native=run(req)
    full=differentiate_lgm_xva(plan,path_batch_size=64)
    slab=differentiate_lgm_xva(plan,path_batch_size=17)
    assert slab.slab_count==4 and full.slab_count==1
    expected=native_values(native)
    assert (slab.npv,slab.cva,slab.dva)==pytest.approx(expected,abs=1e-7)
    assert (full.npv,full.cva,full.dva)==pytest.approx(expected,abs=1e-7)
    for p1,p2 in ((slab.raw_epe,full.raw_epe),(slab.raw_ene,full.raw_ene),
                   (slab.deflated_epe,full.deflated_epe),(slab.deflated_ene,full.deflated_ene)):
        np.testing.assert_allclose(p1,p2,atol=1e-9,rtol=1e-12)
    for g1,g2 in ((slab.npv_delta_per_bp,full.npv_delta_per_bp),(slab.cva_delta_per_bp,full.cva_delta_per_bp),
                   (slab.dva_delta_per_bp,full.dva_delta_per_bp)):
        np.testing.assert_allclose(g1,g2,atol=1e-9,rtol=1e-12)
    ops=NumericalBackend.torch()
    z=ops.array(plan.zero_rates,requires_grad=True)
    graph=evaluate_lgm_xva(plan,backend=ops,zero_rates=z)
    for actual,expected in ((graph.raw_marks,native.exposure.raw_cube.marks.array),
                            (graph.deflated_marks,native.exposure.deflated_cube.values.array),
                            (graph.numeraires,native.simulation.numeraires[currency].T),
                            (graph.raw_epe[0],native.exposure.profiles["net"].epe),
                            (graph.raw_ene[0],native.exposure.profiles["net"].ene),
                            (graph.deflated_epe[0],native.exposure.deflated_profiles["net"].epe),
                            (graph.deflated_ene[0],native.exposure.deflated_profiles["net"].ene)):
        np.testing.assert_allclose(actual.detach().cpu().numpy(),expected,atol=1e-7,rtol=1e-12)
    # All raw/deflated path outputs remain graph-bearing. Validate selected
    # path mark and nontrivial profile derivative, not only total CVA/DVA.
    date_i=next(i for i,(pe,ne) in enumerate(zip(native.exposure.profiles["net"].epe,native.exposure.profiles["net"].ene)) if i>0 and min(pe,ne)>0.)
    selected=(graph.raw_marks[0,3,date_i],graph.raw_epe[0,date_i],graph.deflated_ene[0,date_i])
    selected_grad=[torch.autograd.grad(v,z,retain_graph=i<2)[0].detach().cpu().numpy()*1e-4 for i,v in enumerate(selected)]
    actuals=(full.npv_delta_per_bp,full.cva_delta_per_bp,full.dva_delta_per_bp,*selected_grad)
    def objective(result):
        return (*native_values(result),result.exposure.raw_cube.marks.array[0,3,date_i],
                result.exposure.profiles["net"].epe[date_i],result.exposure.deflated_profiles["net"].ene[date_i])
    for i,key in enumerate(plan.risk_axis.keys):
        derivatives=[]
        stable_signs=[]
        base_sign=np.sign(np.sum(native.exposure.deflated_cube.values.array,axis=0))
        for h in (1e-5,1e-6,1e-7):
            up=run(bumped_request(req,plan,key,h));down=run(bumped_request(req,plan,key,-h))
            # The original simulator is actually rerun; frozen rate state
            # coordinates are exactly identical in both shifted markets.
            for shifted in (up,down):
                assert shifted.simulation.path_ids==plan.path_ids
                assert shifted.simulation.grid.calendar_dates==plan.dates
                assert np.array_equal(shifted.simulation.rate_states[currency],plan.state.array)
            derivatives.append((np.asarray(objective(up))-np.asarray(objective(down)))/(2*h)*1e-4)
            stable_signs.append(all(np.array_equal(np.sign(np.sum(s.exposure.deflated_cube.values.array,axis=0)),base_sign)
                                    for s in (up,down)))
        # The local derivative has a kink at net=0. Verify the two finer
        # native bumps preserve the base signs; only apply Richardson when
        # the coarse bump stays on the same branch as well.
        assert stable_signs[1] and stable_signs[2]
        selected_fd=tuple(derivatives[1:])+(((100*derivatives[1]-derivatives[0])/99,) if stable_signs[0] else ())
        if currency=="GBP" and key.qualifier=="projection" and key.coordinate_value("date")==HORIZON.isoformat():
            assert not stable_signs[0]  # one actual coarse CRN crossing, not an AAD error
        for fd in selected_fd:
            for ad,value in zip(actuals,fd,strict=True):
                assert abs(ad[i]-value)<=max(1e-5,abs(value)*1e-6)


def test_observed_today_fixing_is_fixed_and_projected_today_fails_closed():
    req=request(observed_today=True)
    plan=prepare_lgm_xva(req)
    compare_all_paths(plan,evaluate_lgm_xva(plan,backend=NumericalBackend.numpy()),run(req))
    assert ("GBP-LIBOR-3M",ASOF) in dict(plan.observed_fixings)
    with pytest.raises(UnsupportedAnalyticsError,match="observed today fixing"):
        prepare_lgm_xva(replace(req,settings=ValuationSettings(today_fixing="projected")))


def test_live_exact_net_zero_has_no_unique_sign_derivative():
    pytest.importorskip("torch")
    req=request()
    first=req.portfolio.trades[0]
    other=replace(first,trade_id="offset",legs=tuple(replace(leg,payer=not leg.payer) for leg in first.legs))
    plan=prepare_lgm_xva(replace(req,portfolio=Portfolio((first,other))))
    graph=evaluate_lgm_xva(plan,backend=NumericalBackend.numpy())
    assert np.all(graph.deflated_epe==0.) and np.all(graph.deflated_ene==0.)
    with pytest.raises(UnsupportedAnalyticsError,match="sign kink"):
        differentiate_lgm_xva(plan)
