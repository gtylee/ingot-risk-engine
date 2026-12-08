"""Source-bound sparse ordinal blocks: native parity and exact tails."""
from dataclasses import replace, FrozenInstanceError
from datetime import date

import numpy as np
import pytest

from ingot import Portfolio, NativeCreditConfiguration, run
from ingot.aad_lgm_sparse import PreparedSparseLgmForward, SparseLgmForwardCpu
from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva
from ingot.native_scenarios import _compile
from ingot.numerical.backend import NumericalBackend
from tests.unit.numerical.test_lgm_xva_aad import request, compare_all_paths, ASOF


def staggered_multinet_alias_history():
    req=request("GBP",pair=True)
    template=req.portfolio.trades
    trades=[]
    # Two distinct named indices share the same physical projection curve.
    # Discount, projection, model and process clocks remain independently
    # source-defined by the test fixture.
    for i in range(5):
        old=template[i%2]
        start=date(2024,1+i,2+i)
        end=date(2026,2+i%3,2+i)
        legs=[]
        for leg in old.legs:
            changes=dict(start=start,end=end,notional=leg.notional*(1+.07*i))
            if leg.leg_type=="float" and i%2:
                changes.update(index="GBP-LIBOR-6M",tenor="6M",spread=.0015)
            legs.append(replace(leg,**changes))
        trades.append(replace(old,trade_id=f"varied-{i}",netting_set="other" if i%2 else "net",
                              legs=tuple(legs)))
    req=replace(req,portfolio=Portfolio(tuple(trades)),
                market_configuration=replace(req.market_configuration,projection_curves={
                    "GBP-LIBOR-3M":"projection","GBP-LIBOR-6M":"projection"}),
                scenario=replace(req.scenario,path_count=64),
                credit=NativeCreditConfiguration((req.credit.netting_sets[0],
                    replace(req.credit.netting_sets[0],netting_set="other"))))
    fixings={(f.index,f.fixing_date):.031+len(f.index)*1e-5
             for f in _compile(req) if f.index and f.pay_date>ASOF and f.fixing_date<=ASOF}
    assert fixings
    return replace(req,market=replace(req.market,fixings=fixings))


@pytest.mark.parametrize("factory",[lambda: request("USD",pair=True),
                                    lambda: request("GBP",observed_today=True),
                                    staggered_multinet_alias_history])
@pytest.mark.parametrize("name",["numpy","torch"])
def test_sparse_sources_odd_block_tails_match_full_native(factory,name):
    req=factory()
    if name=="torch":
        pytest.importorskip("torch")
        backend=NumericalBackend.torch()
    else:
        backend=NumericalBackend.numpy()
    p=PreparedSparseLgmForward(req,date_block_size=3)
    e=SparseLgmForwardCpu(p,backend=backend,path_batch_size=17,workspace_bytes=2*1024**2)
    result=e.evaluate()
    native=run(req)
    compare_all_paths(p,result,native)
    assert np.array_equal(p.state.array,native.simulation.rate_states[req.context.base_currency])
    assert result.path_ids==p.path_ids and result.crn_source_identity==p.scenario_identity
    if name=="torch":
        assert not result.raw_marks.requires_grad and not result.cva.requires_grad
    for block in p.blocks:
        assert 0<block.stop-block.start<=3
        assert tuple(o.ordinal for o in block.ordinals)==tuple(range(len(block.ordinals)))
        for forward in block.forwards:
            source=forward.source
            start,end=(block.bonds[i] for i in (forward.start_bond,forward.end_bond))
            assert start.valuation==end.valuation==source.valuation_date
            assert start.row==end.row==p.dates.index(source.valuation_date)
            assert start.maturity==source.period.value_date
            assert end.maturity==source.period.maturity_date
            assert start.curve_id==end.curve_id==req.market_configuration.projection_curves[source.index]
            assert forward.accrual==source.period.accrual
        for o in block.ordinals:
            targets=tuple(t.target for t in (*o.constants,*o.floating))
            assert len(set(targets))==len(targets)
    # Exact odd path slice: graph returns globally weighted profiles/XVA.
    sliced=e.evaluate(start=7,stop=58)
    expected=evaluate_lgm_xva(prepare_lgm_xva(req),backend=backend,start=7,stop=58)
    assert sliced.path_ids==p.path_ids[7:58]
    for n in ("raw_marks","deflated_marks","numeraires","raw_epe","raw_ene",
              "deflated_epe","deflated_ene","npv","cva","dva"):
        np.testing.assert_allclose(np.asarray(getattr(sliced,n)),np.asarray(getattr(expected,n)),
                                   atol=1e-7,rtol=1e-12)
    # Bumped graph physical zero leaves, same state; forward plan never freezes
    # discount curves or numeraires at the base snapshot.
    bumped=np.array(p.zero_rates)+1e-5
    z=backend.array(bumped)
    a=e.evaluate(zero_rates=z)
    b=evaluate_lgm_xva(prepare_lgm_xva(req),backend=backend,zero_rates=z)
    np.testing.assert_allclose(np.asarray(a.raw_marks),np.asarray(b.raw_marks),atol=1e-7,rtol=1e-12)
    np.testing.assert_allclose(np.asarray(a.numeraires),np.asarray(b.numeraires),atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(np.asarray(a.cva),np.asarray(b.cva),atol=1e-7,rtol=1e-12)


def test_stage_a_is_explicitly_forward_only_and_immutable():
    pytest.importorskip("torch")
    p=PreparedSparseLgmForward(request(),date_block_size=2)
    backend=NumericalBackend.torch()
    e=SparseLgmForwardCpu(p,backend=backend)
    with pytest.raises(FrozenInstanceError):
        e.plan=PreparedSparseLgmForward(request("USD"))
    with pytest.raises(ValueError,match="forward-only"):
        e.evaluate(zero_rates=backend.array(p.zero_rates,requires_grad=True))
    with pytest.raises(ValueError,match="contiguous"):
        e.evaluate(start=8,stop=7)
    with pytest.raises(ValueError,match="workspace"):
        SparseLgmForwardCpu(p,backend=backend,workspace_bytes=100)
    with pytest.raises(ValueError):
        p.state.array.setflags(write=True)


def test_foreign_live_coupon_cannot_fall_through_to_reporting_discount():
    req=request("GBP")
    old=req.portfolio.trades[0]
    legs=(replace(old.legs[0],currency="USD"),old.legs[1])
    with pytest.raises(ValueError,match="all legs in reporting currency"):
        PreparedSparseLgmForward(replace(req,portfolio=Portfolio((replace(old,legs=legs),))))


def test_sparse_workspace_auto_slabs_preserve_marks():
    req=staggered_multinet_alias_history()
    p=PreparedSparseLgmForward(req,date_block_size=11)
    ops=NumericalBackend.numpy()
    expected=SparseLgmForwardCpu(p,backend=ops,workspace_bytes=64*1024**2).evaluate()
    tight=SparseLgmForwardCpu(p,backend=ops,workspace_bytes=1024**2).evaluate()
    # At least one block necessarily splits the original path range.
    assert any((512*1024)//(8*(5*len(b.bonds)+4*len(b.forwards))) < len(p.path_ids) for b in p.blocks)
    np.testing.assert_array_equal(tight.raw_marks,expected.raw_marks)
    np.testing.assert_array_equal(tight.deflated_marks,expected.deflated_marks)
    np.testing.assert_array_equal(tight.cva,expected.cva)
