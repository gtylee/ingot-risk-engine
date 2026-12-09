"""One trade-axis unbind preserves the original ordered net aggregation graph."""
import numpy as np
import pytest

from ingot.aad_lgm_cross_currency import PreparedCrossCurrencyLgm
from ingot.exposure.kernels import cva_dva_endpoint_range
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from tests.unit.numerical.test_lgm_multicurrency_aad import multi_request


def _ordered_reference(plan, raw, numeraires, ops):
    """Original exact per-trade SelectBackward reference, not new unbind."""
    torch=pytest.importorskip("torch")
    deflated=raw/numeraires[None,:,:]
    n=len(plan.path_ids)
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    credits=dict(plan.credits)
    result={"raw_epe":[],"raw_ene":[],"deflated_epe":[],"deflated_ene":[],
            "cva":[],"dva":[]}
    net_values=[]
    def parts(values):
        return tuple(torch.where(sign*values>0,sign*values,0.).sum(0)/n for sign in (1.,-1.))
    for net in nets:
        inds=[i for i,value in enumerate(plan.assignments.netting_sets) if value==net]
        r,d=raw[inds[0]],deflated[inds[0]]
        for i in inds[1:]:
            r=r+raw[i]
            d=d+deflated[i]
        pe,ne=parts(r);dpe,dne=parts(d)
        cva,dva=cva_dva_endpoint_range(dpe,dne,credits[net],date_start=0)
        for key,value in zip(result,(pe,ne,dpe,dne,cva,dva),strict=True):
            result[key].append(ops.array(value))
        net_values.append(d)
    return {name:torch.stack(values) for name,values in result.items()},tuple(net_values)


def test_ordered_net_unbind_matches_select_graph_near_offset_noncontiguous_and_odd_slabs():
    torch=pytest.importorskip("torch")
    ops=NumericalBackend.torch()
    plan=PreparedCrossCurrencyLgm(multi_request(),date_block_size=3)
    # Noncontiguous output layout of sparse date-major valuation; odd paths
    # and unequal interleaved legal nets. Near-offset marks intentionally
    # differ by tiny amounts relative to individual traded values.
    nt=len(plan.assignments.trade_ids)
    values=np.zeros((3,nt,7),dtype=np.float64)
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    for j,net in enumerate(nets):
        ids=[i for i,n in enumerate(plan.assignments.netting_sets) if n==net]
        for d in range(3):
            for p in range(7):
                sign=1. if (p+d+j)%2 else -1.
                values[d,ids[0],p]=1e8*(1.+.01*p)
                values[d,ids[-1],p]=-values[d,ids[0],p]+sign*.125
                for i in ids[1:-1]:
                    values[d,i,p]=sign*.01
    nums_array=1.+np.arange(21,dtype=float).reshape(7,3)*.001
    leaf=torch.tensor(values,dtype=torch.float64,requires_grad=True)
    raw=leaf.permute(1,2,0)
    assert not raw.is_contiguous()
    nums=torch.tensor(nums_array,dtype=torch.float64,requires_grad=True)
    actual=complete_lgm_graph(plan,ops,raw,nums,5,12)

    old_leaf=torch.tensor(values,dtype=torch.float64,requires_grad=True)
    old_raw=old_leaf.permute(1,2,0)
    old_nums=torch.tensor(nums_array,dtype=torch.float64,requires_grad=True)
    expected,expected_marks=_ordered_reference(plan,old_raw,old_nums,ops)
    for key,exp in expected.items():
        assert torch.equal(getattr(actual,key),exp), key
    for a,e in zip(actual.deflated_net_marks,expected_marks,strict=True):
        assert torch.equal(a,e)
        assert torch.all(a!=0)  # distinguish from the separately tested kink
    # Both credit objectives and raw/deflated profiles remain differentiable,
    # including all per-trade rows and the shared numeraire graph.
    actual_outputs=[getattr(actual,key).sum() for key in expected]
    expected_outputs=[value.sum() for value in expected.values()]
    for j,(a,e) in enumerate(zip(actual_outputs,expected_outputs,strict=True)):
        ga=torch.autograd.grad(a,(leaf,nums),retain_graph=j<len(expected)-1,allow_unused=True)
        ge=torch.autograd.grad(e,(old_leaf,old_nums),retain_graph=j<len(expected)-1,allow_unused=True)
        for x,y in zip(ga,ge,strict=True):
            if x is None or y is None:
                assert x is None and y is None
            else:
                torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)
