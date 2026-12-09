"""Bounded sparse graph blocks vs native state, marks, and local CRN risk."""
from dataclasses import replace

import numpy as np
import pytest

from ingot import Portfolio, run
from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva, differentiate_lgm_xva
from ingot.aad_lgm_sparse import (
    PreparedSparseLgmForward, SparseLgmForwardCpu,
    evaluate_sparse_lgm_graph_block, differentiate_sparse_lgm_xva,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.numerical.backend import NumericalBackend
from tests.unit.numerical.test_lgm_xva_aad import request, bumped_request, native_values
from tests.unit.numerical.test_lgm_sparse_forward import staggered_multinet_alias_history


def _compare_economics(actual, expected):
    np.testing.assert_allclose((actual.npv,actual.cva,actual.dva),
                              (expected.npv,expected.cva,expected.dva),atol=1e-7,rtol=1e-12)
    for name in ("raw_epe","raw_ene","deflated_epe","deflated_ene","cva_by_netting","dva_by_netting"):
        np.testing.assert_allclose(getattr(actual,name),getattr(expected,name),atol=1e-7,rtol=1e-12)
    for name in ("npv_delta_per_bp","cva_delta_per_bp","dva_delta_per_bp"):
        np.testing.assert_allclose(getattr(actual,name),getattr(expected,name),atol=1e-9,rtol=1e-10)


@pytest.mark.parametrize("factory",[
    lambda: request("USD",pair=True),
    lambda: request("GBP",observed_today=True),
    staggered_multinet_alias_history,
])
def test_graph_blocks_all_native_marks_profiles_and_prior_aad(factory):
    torch=pytest.importorskip("torch")
    req=factory()
    p=PreparedSparseLgmForward(req,date_block_size=3)
    old=prepare_lgm_xva(req)
    native=run(req)
    assert p.scenario_identity==old.scenario_identity==native.simulation.identity
    np.testing.assert_array_equal(p.state.array,old.state.array)
    np.testing.assert_array_equal(p.state.array,native.simulation.rate_states[req.context.base_currency])
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(p,backend=ops,path_batch_size=17,workspace_bytes=2*1024**2)
    for start in range(0,len(p.path_ids),17):
        stop=min(start+17,len(p.path_ids))
        # Independently evaluate the previous graph on the same path slice.
        prior=evaluate_lgm_xva(old,backend=ops,start=start,stop=stop,
                              zero_rates=ops.array(p.zero_rates,requires_grad=True))
        for d0 in range(0,len(p.dates),p.date_block_size):
            d1=min(d0+p.date_block_size,len(p.dates))
            z=ops.array(p.zero_rates,requires_grad=True)
            block=evaluate_sparse_lgm_graph_block(bound,zero_rates=z,date_start=d0,
                         path_start=start,path_stop=stop,graph_workspace_bytes=2*1024**2)
            assert block.dates==p.dates[d0:d1] and block.path_ids==p.path_ids[start:stop]
            assert block.crn_source_identity==p.scenario_identity and block.total_path_count==len(p.path_ids)
            for name in ("raw_marks","deflated_marks","numeraires"):
                actual=getattr(block,name).detach().numpy()
                expected=getattr(prior,name).detach().numpy()[...,d0:d1]
                np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(block.raw_marks.detach().numpy(),
                native.exposure.raw_cube.marks.array[:,start:stop,d0:d1],atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(block.deflated_marks.detach().numpy(),
                native.exposure.deflated_cube.values.array[:,start:stop,d0:d1],atol=1e-7,rtol=1e-12)
            for name in ("raw_epe","raw_ene","deflated_epe","deflated_ene"):
                np.testing.assert_allclose(getattr(block,name).detach().numpy(),
                        getattr(prior,name).detach().numpy()[:,d0:d1],atol=1e-7,rtol=1e-12)
            if d0:
                assert block.npv.item()==0 and not block.npv.requires_grad
            else:
                assert block.npv.requires_grad
                np.testing.assert_allclose(block.npv.detach().numpy(),prior.npv.detach().numpy(),atol=1e-7,rtol=1e-12)
            del block,z
        del prior
    result=differentiate_sparse_lgm_xva(p,path_batch_size=17,graph_workspace_bytes=2*1024**2)
    expected=differentiate_lgm_xva(old,path_batch_size=64)
    _compare_economics(result,expected)
    assert result.date_blocks[0].start==0 and result.date_blocks[-1].stop==len(p.dates)
    assert result.graph_block_count==sum(len(b.path_ranges) for b in result.date_blocks)
    assert result.slab_count==max(len(b.path_ranges) for b in result.date_blocks)
    assert all(b.estimated_peak_bytes<=result.graph_workspace_bytes for b in result.date_blocks)
    assert any(b.path_ranges and b.path_ranges[-1][1]-b.path_ranges[-1][0]<17 for b in result.date_blocks)
    assert np.allclose((result.npv,result.cva,result.dva),native_values(native),atol=1e-7,rtol=1e-12)
    with pytest.raises(ValueError,match="complete date"):
        replace(result,date_blocks=result.date_blocks[:-1])


def _net_signs(req,result):
    nets=tuple(dict.fromkeys(t.netting_set for t in req.portfolio.trades))
    marks=result.exposure.deflated_cube.values.array
    signs=[]
    for net in nets:
        inds=[i for i,t in enumerate(req.portfolio.trades) if t.netting_set==net]
        ordered=marks[inds[0]]
        for i in inds[1:]:
            ordered=ordered+marks[i]
        # Native profiles use ordered Python-float sum (compensated on recent
        # Python); confirm the same branch for both native and graph orders.
        native=np.asarray([[sum(path) for path in zip(*marks[inds,:,d].tolist(),strict=True)]
                           for d in range(marks.shape[2])]).T
        assert np.array_equal(np.sign(native),np.sign(ordered))
        signs.append(np.sign(native))
    return tuple(signs)


def test_sparse_adjoint_native_finite_differences_multinet_alias_history():
    pytest.importorskip("torch")
    req=staggered_multinet_alias_history()
    plan=PreparedSparseLgmForward(req,date_block_size=1)
    old=prepare_lgm_xva(req)
    base=run(req)
    signs=_net_signs(req,base)
    x=differentiate_sparse_lgm_xva(plan,path_batch_size=23,graph_workspace_bytes=1024**2)
    _compare_economics(x,differentiate_lgm_xva(old,path_batch_size=64))
    # First date is t0 only, subsequent blocks start with real credit endpoints.
    assert x.date_blocks[0].stop==1 and x.graph_block_count>len(plan.dates)
    for i,key in enumerate(plan.risk_axis.keys):
        actual=np.array([g[i] for g in (x.npv_delta_per_bp,x.cva_delta_per_bp,x.dva_delta_per_bp)])
        accepted=0
        for h in (1e-6,1e-7,1e-8):
            plus=run(bumped_request(req,old,key,h))
            minus=run(bumped_request(req,old,key,-h))
            for shifted in (plus,minus):
                np.testing.assert_array_equal(shifted.simulation.rate_states["GBP"],plan.state.array)
            central=(np.asarray(native_values(plus))-np.asarray(native_values(minus)))/(2*h)*1e-4
            if h==1e-6:
                # Smooth initial PV unaffected by exposure sign crossings.
                assert abs(central[0]-actual[0])<=max(1e-5,abs(central[0])*1e-6)
            if all(np.array_equal(a,b) for shifted in (plus,minus)
                   for a,b in zip(_net_signs(req,shifted),signs,strict=True)):
                np.testing.assert_allclose(central[1:],actual[1:],atol=1e-5,rtol=1e-6)
                accepted+=1
        assert accepted, "native CRN finite difference must have a stable local sign branch"


def test_graph_workspace_forces_smaller_path_ranges_and_keeps_economics():
    pytest.importorskip("torch")
    req=staggered_multinet_alias_history()
    plan=PreparedSparseLgmForward(req,date_block_size=11)
    tight=differentiate_sparse_lgm_xva(plan,path_batch_size=64,graph_workspace_bytes=1024**2)
    wide=differentiate_sparse_lgm_xva(plan,path_batch_size=64,graph_workspace_bytes=128*1024**2)
    assert tight.graph_block_count>wide.graph_block_count
    assert any(b.path_ranges[0][1]<64 for b in tight.date_blocks if b.path_ranges)
    _compare_economics(tight,wide)


def test_sparse_live_exact_sign_kink_and_graph_contract():
    torch=pytest.importorskip("torch")
    req=request()
    first=req.portfolio.trades[0]
    opposite=replace(first,trade_id="exact-offset",
                     legs=tuple(replace(l,payer=not l.payer) for l in first.legs))
    p=PreparedSparseLgmForward(replace(req,portfolio=Portfolio((first,opposite))),date_block_size=2)
    with pytest.raises(UnsupportedAnalyticsError,match="sign kink"):
        differentiate_sparse_lgm_xva(p)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(p,backend=ops,path_batch_size=17)
    leaf=ops.array(p.zero_rates,requires_grad=True)
    with pytest.raises(ValueError,match="block boundary"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=leaf,date_start=1,path_start=0,path_stop=17)
    with pytest.raises(ValueError,match="workspace/path budget"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=leaf,date_start=0,path_start=0,path_stop=18)
    with torch.no_grad(),pytest.raises(ValueError,match="enabled autograd"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=leaf,date_start=0,path_start=0,path_stop=17)


def test_selected_path_and_profile_values_keep_gradients_through_sparse_graph():
    torch=pytest.importorskip("torch")
    req=request("USD",pair=True)
    p=PreparedSparseLgmForward(req,date_block_size=3)
    old=prepare_lgm_xva(req)
    ops=NumericalBackend.torch()
    z_old=ops.array(p.zero_rates,requires_grad=True)
    prior=evaluate_lgm_xva(old,backend=ops,zero_rates=z_old)
    date_i=next(i for i,(a,b) in enumerate(zip(prior.raw_epe[0],prior.raw_ene[0]))
                if i>0 and min(a.item(),b.item())>0.)
    d0=(date_i//p.date_block_size)*p.date_block_size
    local=date_i-d0
    bound=SparseLgmForwardCpu(p,backend=ops,path_batch_size=64)
    z=ops.array(p.zero_rates,requires_grad=True)
    block=evaluate_sparse_lgm_graph_block(bound,zero_rates=z,date_start=d0,path_start=0,path_stop=64)
    pairs=((block.raw_marks[0,3,local],prior.raw_marks[0,3,date_i]),
           (block.raw_epe[0,local],prior.raw_epe[0,date_i]),
           (block.deflated_ene[0,local],prior.deflated_ene[0,date_i]))
    for i,(actual,expected) in enumerate(pairs):
        assert actual.requires_grad
        ga,=torch.autograd.grad(actual,z,retain_graph=i<2)
        gb,=torch.autograd.grad(expected,z_old,retain_graph=i<2)
        np.testing.assert_allclose(ga.detach().numpy()*1e-4,gb.detach().numpy()*1e-4,
                                    atol=1e-9,rtol=1e-10)


def test_inference_mode_is_rejected_and_outer_no_grad_restores_graph():
    torch=pytest.importorskip("torch")
    req=request("USD",pair=True)
    plan=PreparedSparseLgmForward(req,date_block_size=2)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(plan,backend=ops)
    leaf=ops.array(plan.zero_rates,requires_grad=True)
    with torch.inference_mode():
        with pytest.raises(ValueError,match="inference_mode"):
            differentiate_sparse_lgm_xva(plan)
        with torch.enable_grad(),pytest.raises(ValueError,match="inference_mode"):
            evaluate_sparse_lgm_graph_block(bound,zero_rates=leaf,date_start=0,path_start=0,path_stop=64)
        inference_leaf=ops.array(plan.zero_rates,requires_grad=True)
        inference_bound=SparseLgmForwardCpu(plan,backend=ops)
    with pytest.raises(ValueError,match="inference tensors"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=inference_leaf,date_start=0,path_start=0,path_stop=64)
    with pytest.raises(ValueError,match="inference tensors"):
        evaluate_sparse_lgm_graph_block(inference_bound,zero_rates=leaf,date_start=0,path_start=0,path_stop=64)
    normal=differentiate_sparse_lgm_xva(plan)
    with torch.no_grad():
        restored=differentiate_sparse_lgm_xva(plan)
    _compare_economics(restored,normal)
    assert np.max(np.abs(restored.npv_delta_per_bp))>0
    assert np.max(np.abs(restored.cva_delta_per_bp))>0
    assert np.max(np.abs(restored.dva_delta_per_bp))>0


def test_detached_live_objectives_fail_closed(monkeypatch):
    pytest.importorskip("torch")
    from ingot.numerical import lgm_sparse_graph

    plan=PreparedSparseLgmForward(request("USD",pair=True),date_block_size=2)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(plan,backend=ops)
    complete=lgm_sparse_graph.complete_lgm_graph

    def detached_initial(*args,**kwargs):
        result=complete(*args,**kwargs)
        return replace(result,npv=result.npv.detach())

    monkeypatch.setattr(lgm_sparse_graph,"complete_lgm_graph",detached_initial)
    with pytest.raises(RuntimeError,match="initial NPV graph"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=ops.array(plan.zero_rates,requires_grad=True),
                                        date_start=0,path_start=0,path_stop=64)

    def detached_credit(*args,**kwargs):
        result=complete(*args,**kwargs)
        return replace(result,cva=result.cva.detach())

    monkeypatch.setattr(lgm_sparse_graph,"complete_lgm_graph",detached_credit)
    with pytest.raises(RuntimeError,match="credit objective"):
        evaluate_sparse_lgm_graph_block(bound,zero_rates=ops.array(plan.zero_rates,requires_grad=True),
                                        date_start=2,path_start=0,path_stop=64)
