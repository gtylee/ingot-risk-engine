"""Frozen-model native daily compounded ON prefix adjoints and exact forward marks."""
from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest

from ingot import Portfolio, run
from ingot.aad import NumericalBackend
from ingot.aad_lgm_sparse import (
    PreparedSparseLgmForward, SparseLgmForwardCpu, differentiate_sparse_lgm_xva,
    evaluate_sparse_lgm_graph_block,
)
from ingot.aad_lgm_cross_currency import PreparedCrossCurrencyLgm
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.numerical.lgm_sparse_graph import sparse_graph_bytes_per_path
from ingot.numerical.overnight_compound_graph import compound_workspace_rows
from tests.unit.simulation.test_native_overnight_paths import (
    _single_request, _cross_overnight_request,
)
from tests.unit.numerical.test_lgm_xva_aad import compare_all_paths,native_values
from tests.unit.numerical.test_lgm_cross_currency_aad import (
    _compare_all,_native_values,_signs,bumped_cross_request,
)


def _bump_single(req,plan,i,shift):
    key=plan.risk_axis.keys[i]
    pillar=date.fromisoformat(key.coordinate_value("date"))
    curves=tuple(replace(c,knots=tuple((day,exp(-(plan.zero_rates[i]+shift)*plan.node_times[i])
                    if day==pillar else df) for day,df in c.knots))
                 if c.curve_id==key.qualifier else c for c in req.market.curves)
    return replace(req,market=replace(req.market,curves=curves))


def _dual_net_single():
    req,_=_single_request()
    source=req.portfolio.trades[0]
    opposite=replace(source,trade_id="opposite",netting_set="net2",
                     legs=tuple(replace(l,payer=not l.payer,notional=l.notional*.85)
                                for l in reversed(source.legs)))
    req=replace(req,portfolio=Portfolio((source,opposite)),
                credit=replace(req.credit,netting_sets=(*req.credit.netting_sets,
                                      replace(req.credit.netting_sets[0],netting_set="net2"))),
                scenario=replace(req.scenario,observation_dates=tuple(sorted(
                    (*req.scenario.observation_dates,date(2024,4,29))))))
    return req


def _gradients(result):
    return np.array([g.values for g in (result.npv_gradient,result.cva_gradient,result.dva_gradient)])


@pytest.mark.parametrize("block_size",[3,11])
def test_single_overnight_sparse_numpy_forward_all_marks(block_size):
    req=_dual_net_single()
    native=run(req)
    plan=PreparedSparseLgmForward(req,date_block_size=block_size)
    assert any(b.compounded_rates for b in plan.blocks)
    # Shared signed notional/clock terms must reuse exactly one ON rate node
    # across both separately netted opposite-payer trades.
    first=plan.blocks[0]
    total_compounded=len(first.compounded_rates)
    referenced=sum(
        f.forward>=len(first.forwards) for ordinal in first.ordinals for f in ordinal.floating)
    assert referenced>total_compounded
    bound=SparseLgmForwardCpu(plan,backend=NumericalBackend.numpy(),
                             workspace_bytes=1024**2,path_batch_size=3)
    graph=bound.evaluate()
    compare_all_paths(plan,graph,native)
    sliced=bound.evaluate(start=2,stop=6)
    np.testing.assert_allclose(sliced.raw_marks,native.exposure.raw_cube.marks.array[:,2:6],
                               atol=1e-7,rtol=1e-12)


def test_single_overnight_torch_all_legs_and_crn_adjoint_with_realized_prefix_gradient():
    torch=pytest.importorskip("torch")
    req=_dual_net_single()
    native=run(req)
    plan=PreparedSparseLgmForward(req,date_block_size=5)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(plan,backend=ops,workspace_bytes=1024**2,path_batch_size=3)
    compare_all_paths(plan,bound.evaluate(),native)
    result=differentiate_sparse_lgm_xva(plan,path_batch_size=3,
        workspace_bytes=1024**2,graph_workspace_bytes=1024**2)
    assert result.cva>0 and result.dva>0
    assert max(b.estimated_peak_bytes for b in result.date_blocks)<=1024**2
    assert result.slab_count==3 # odd tail on 7 paths
    np.testing.assert_allclose([result.npv,result.cva,result.dva],native_values(native),
                               atol=1e-7,rtol=1e-12)
    actual=_gradients(result)
    base_signs=_signs(req,native.exposure)
    for i,key in enumerate(plan.risk_axis.keys):
        accepted=False
        for h in (1e-6,1e-7):
            up=run(_bump_single(req,plan,i,h));down=run(_bump_single(req,plan,i,-h))
            if not all(np.array_equal(a,b) for got in (up,down)
                       for a,b in zip(_signs(req,got.exposure),base_signs,strict=True)):
                continue
            for got in (up,down):
                np.testing.assert_array_equal(got.simulation.rate_states["CAD"],
                                              native.simulation.rate_states["CAD"])
            fd=(np.array(native_values(up))-np.array(native_values(down)))/(2*h)
            np.testing.assert_allclose(actual[:,i]*1e-4,fd*1e-4,atol=1e-5,rtol=1e-6)
            accepted=True
            break
        assert accepted,key
    # Apr 29 comes after every final daily fixing, before the final payment.
    # A graph must retain projection risk in the released path prefix, even
    # when there is no remaining forecast ratio at this later observation.
    row=plan.dates.index(date(2024,4,29))
    block_start=row//plan.date_block_size*plan.date_block_size
    block=next(b for b in bound._blocks if b.start==block_start)
    assert compound_workspace_rows(block,autograd=True)>0
    assert sparse_graph_bytes_per_path(bound,block,block.stop-block.start)>8*compound_workspace_rows(block,autograd=True)
    rates=torch.tensor(plan.zero_rates,dtype=torch.float64,requires_grad=True)
    values=evaluate_sparse_lgm_graph_block(bound,zero_rates=rates,date_start=block_start,
                                           path_start=0,path_stop=3,graph_workspace_bytes=1024**2)
    grad=torch.autograd.grad(values.raw_marks[0,0,row-block_start],rates)[0].detach().numpy()
    index=next(i for i,k in enumerate(plan.risk_axis.keys) if k.qualifier=="projection")
    assert abs(grad[index])>1.
    h=1e-6
    up=run(_bump_single(req,plan,index,h)).exposure.raw_cube.marks.array[0,0,row]
    down=run(_bump_single(req,plan,index,-h)).exposure.raw_cube.marks.array[0,0,row]
    assert grad[index]*1e-4==pytest.approx((up-down)/(2*h)*1e-4,abs=1e-5,rel=1e-6)
    with pytest.raises(ValueError,match="graph path slab exceeds"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=rates,date_start=block_start,
                                        path_start=0,path_stop=4,graph_workspace_bytes=1024**2)


def test_two_currency_overnight_term_fx_torch_forward_and_all_curve_spot_gradients():
    pytest.importorskip("torch")
    req,_,_=_cross_overnight_request(paths=7)
    paths,ex,xva=run_cross_currency_lgm(req)
    plan=PreparedCrossCurrencyLgm(req,date_block_size=3)
    assert any(b.compounded_rates for b in plan.blocks)
    for ops in (NumericalBackend.numpy(),NumericalBackend.torch()):
        _compare_all(plan,SparseLgmForwardCpu(plan,backend=ops,path_batch_size=3,
                              workspace_bytes=1024**2),paths,ex,xva)
    result=differentiate_sparse_lgm_xva(plan,path_batch_size=3,workspace_bytes=1024**2,
                                        graph_workspace_bytes=1024**2)
    np.testing.assert_allclose([result.npv,result.cva,result.dva],_native_values(ex,xva),
                               atol=1e-7,rtol=1e-12)
    actual=_gradients(result)
    signs=_signs(req,ex)
    for i,key in enumerate(plan.risk_axis.keys):
        scale=1. if key.kind=="FX_SPOT" else 1e-4
        accepted=False
        for h in (1e-6,1e-7):
            up=bumped_cross_request(req,plan,i,h);down=bumped_cross_request(req,plan,i,-h)
            p,e,x=run_cross_currency_lgm(up);q,d,y=run_cross_currency_lgm(down)
            if not all(np.array_equal(a,b) for r,expos in ((up,e),(down,d))
                       for a,b in zip(_signs(r,expos),signs,strict=True)):
                continue
            for code in plan.currencies:
                np.testing.assert_array_equal(p.rate_states[code],paths.rate_states[code])
                np.testing.assert_array_equal(q.rate_states[code],paths.rate_states[code])
            central=(_native_values(e,x)-_native_values(d,y))/(2*h)
            np.testing.assert_allclose(central*scale,actual[:,i]*scale,atol=1e-5,rtol=1e-6)
            accepted=True
            break
        assert accepted,key


def test_overnight_projected_today_and_stochastic_quote_graph_remain_fail_closed():
    req,_=_single_request(historical_today=False)
    with pytest.raises(UnsupportedAnalyticsError,match="observed today fixing"):
        PreparedSparseLgmForward(req)
    valid,_=_single_request()
    plan=PreparedSparseLgmForward(valid)
    from ingot.aad_xva_quotes import _validate_sources
    with pytest.raises(UnsupportedAnalyticsError,match="quote adjoints do not yet support"):
        _validate_sources(plan,())


def test_explicit_cpu_sparse_overnight_ignores_non_cpu_torch_global_default():
    torch=pytest.importorskip("torch")
    req,_,_=_cross_overnight_request(paths=3)
    paths,ex,xva=run_cross_currency_lgm(req)
    plan=PreparedCrossCurrencyLgm(req,date_block_size=6)
    expected=differentiate_sparse_lgm_xva(plan,path_batch_size=2)
    previous=torch.get_default_device()
    try:
        torch.set_default_device("meta")
        bound=SparseLgmForwardCpu(plan,backend=NumericalBackend.torch(device="cpu"),
                                  path_batch_size=2)
        forward=bound.evaluate()
        assert forward.raw_marks.device.type=="cpu"
        np.testing.assert_allclose(forward.raw_marks,ex.raw_cube.marks.array,
                                   atol=1e-7,rtol=1e-12)
        actual=differentiate_sparse_lgm_xva(plan,path_batch_size=2)
        np.testing.assert_array_equal(_gradients(actual),_gradients(expected))
        assert torch.get_default_device().type=="meta"
    finally:
        torch.set_default_device(previous)
