"""Incremental native super-trade plan parity, legal moves, immutable receipts."""
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta

import numpy as np
import pytest
import QuantLib as ql

from ingot import Portfolio, Swap, FXForward, run as ingot_run
from ingot.errors import UnsupportedAnalyticsError
from ingot.portfolio_compression import compiler
from ingot.portfolio_compression.incremental import (
    prepare_incremental_compression, update_compressed_portfolio,
)
from ingot.portfolio_compression.incremental_totals import verify_incremental_totals
from ingot.portfolio_compression.contracts import TradeBucketAudit, PricingShapeKey
from tests.unit.portfolio_compression.test_super_swaps import (
    repeated_request, compress, execution,
)


def initial(req,**kwargs):
    return prepare_incremental_compression(
        portfolio=req.portfolio,context=req.context,market_configuration=req.market_configuration,
        fixings=req.market.fixings,settings=req.settings,**kwargs)


def assert_cold(state,req):
    plan=state.portfolio
    cold=compress(req)
    assert plan.identity==cold.identity
    for name in ("buckets","pricing_buckets","bucket_to_pricing","netting_sets",
                 "market_grid_flows","fx_payment_dates","schedule_geometry_count"):
        assert getattr(plan,name)==getattr(cold,name)
    assert plan.audit.trade_ids==cold.audit.trade_ids
    for name in ("offsets","bucket_ids","leg_numbers","cashflow_numbers","constants","rate_slopes"):
        assert getattr(plan.audit,name).tobytes()==getattr(cold.audit,name).tobytes()
    return cold


def compare_prices(req,plan,cold):
    a=ingot_run(execution(req,plan))
    b=ingot_run(execution(req,cold))
    assert a.paths.identity==b.paths.identity
    assert a.precision==b.precision=="float64_economic_netting_before_positive_parts"
    assert not hasattr(a,"trade_cube")
    np.testing.assert_array_equal(a.raw_net_cube.values.array,b.raw_net_cube.values.array)
    np.testing.assert_array_equal(a.deflated_net_cube.values.array,b.deflated_net_cube.values.array)
    for net in a.portfolio.netting_sets:
        assert a.xva.by_netting_set[net]==b.xva.by_netting_set[net]


def test_noop_single_trade_replacement_and_exact_coefficient_work(monkeypatch):
    req=repeated_request()
    state=initial(req)
    assert state.receipt.mode=="cold" and state.receipt.compiled_trades==48
    assert_cold(state,req)
    calls=[]
    original=compiler._Compiler.add
    def recording(self,trade):
        calls.append(trade.trade_id)
        return original(self,trade)
    monkeypatch.setattr(compiler._Compiler,"add",recording)
    noop=update_compressed_portfolio(state,req.portfolio)
    assert noop.portfolio is state.portfolio
    assert noop.receipt.mode=="noop" and noop.receipt.compiled_trades==0 and not calls
    assert noop.receipt.rebuilt_contract_buckets==noop.receipt.rebuilt_pricing_shapes==0
    assert noop.receipt.reused_trades==len(req.portfolio.trades)
    old=req.portfolio.trades[0]
    modified=replace(old,legs=(replace(old.legs[0],fixed_rate=old.legs[0].fixed_rate+.001),
                               *old.legs[1:]))
    new=replace(req,portfolio=Portfolio((modified,*req.portfolio.trades[1:])))
    updated=update_compressed_portfolio(noop,new.portfolio)
    assert calls==[old.trade_id]
    receipt=updated.receipt
    assert receipt.mode=="incremental" and receipt.same_grid
    assert receipt.compiled_trades==receipt.replaced_trades==1 and receipt.reused_trades==47
    assert receipt.rebuilt_contract_buckets>0 and receipt.reused_contract_buckets>0
    assert receipt.rebuilt_pricing_shapes==len(receipt.touched_pricing_shapes)>0
    before={b.key:b for b in state.portfolio.buckets}
    assert sum(b is before[b.key] for b in updated.portfolio.buckets)==receipt.reused_contract_buckets
    prior={b.key:b for b in state.portfolio.pricing_buckets}
    assert sum(b is prior[b.key] for b in updated.portfolio.pricing_buckets)==receipt.reused_pricing_shapes
    cold=assert_cold(updated,new)
    compare_prices(new,updated.portfolio,cold)
    with pytest.raises(FrozenInstanceError):
        updated.runtime_identity="forged"
    with pytest.raises(ValueError):
        updated.portfolio.audit.constants[0]=123.
    assert state.portfolio.identity==compress(req).identity


def test_add_delete_legal_move_first_appearance_reindexes_and_preserves_source_economics():
    req=repeated_request()
    state=initial(req)
    old=req.portfolio.trades
    # A new trade placed first changes cold bucket first-appearance order;
    # move the original swap to another legal net, and delete one FX.
    new_trade=replace(old[3],trade_id="inserted-first",bought_amount=1.3*old[3].bought_amount)
    moved=replace(old[0],netting_set="second")
    trades=(new_trade,moved,old[1],*old[3:])
    new=replace(req,portfolio=Portfolio(trades))
    result=update_compressed_portfolio(state,new.portfolio)
    receipt=result.receipt
    assert receipt.mode=="incremental" and receipt.same_grid
    assert (receipt.added_trades,receipt.replaced_trades,receipt.deleted_trades)==(1,1,1)
    assert receipt.compiled_trades==2 and receipt.reused_trades==46
    cold=assert_cold(result,new)
    assert all(result.portfolio.buckets[row.bucket_id].key.netting_set=="second"
               for row in result.portfolio.audit.contributions_for(moved.trade_id))
    with pytest.raises(KeyError):
        result.portfolio.audit.contributions_for(old[2].trade_id)
    compare_prices(new,result.portfolio,cold)
    # Delete-only update compiles no source trade but rebuilds affected sums.
    next_req=replace(new,portfolio=Portfolio(trades[1:]))
    deleted=update_compressed_portfolio(result,next_req.portfolio)
    assert deleted.receipt.mode=="incremental" and deleted.receipt.compiled_trades==0
    assert deleted.receipt.deleted_trades==1 and deleted.receipt.rebuilt_contract_buckets>0
    assert_cold(deleted,next_req)


def test_near_cancelling_coefficients_recomputed_from_all_actual_source_rows():
    req=repeated_request()
    template=req.portfolio.trades[0]
    def trade(name,scale,opposite=False):
        return replace(template,trade_id=name,legs=tuple(
            replace(leg,notional=leg.notional*scale,payer=leg.payer^opposite)
            for leg in template.legs))
    a=trade("large",1e9)
    b=trade("tiny",1e-5)
    c=trade("cancel",1e9,True)
    d=trade("tail",.02)
    req=replace(req,portfolio=Portfolio((a,b,c,d)),
                credit=replace(req.credit,netting_sets=req.credit.netting_sets[:1]))
    state=initial(req)
    new=replace(req,portfolio=Portfolio((a,trade("tiny",1e-4),c,d)))
    result=update_compressed_portfolio(state,new.portfolio)
    assert result.receipt.mode=="incremental" and result.receipt.compiled_trades==1
    cold=assert_cold(result,new)
    compare_prices(new,result.portfolio,cold)


def test_removed_legal_net_preserves_dates_and_prunes_all_old_shape_keys():
    req=repeated_request()
    state=initial(req)
    retained=tuple(t for t in req.portfolio.trades if t.netting_set=="net")
    new=replace(req,portfolio=Portfolio(retained),
                credit=replace(req.credit,netting_sets=req.credit.netting_sets[:1]))
    result=update_compressed_portfolio(state,new.portfolio)
    assert result.receipt.mode=="incremental" and result.receipt.same_grid
    assert result.receipt.compiled_trades==0
    assert result.receipt.removed_contract_buckets>0 and result.receipt.removed_pricing_shapes>0
    assert result.receipt.rebuilt_contract_buckets==result.receipt.rebuilt_pricing_shapes==0
    assert result.portfolio.netting_sets==("net",)
    assert_cold(result,new)


def test_changed_grid_source_order_config_and_unbound_raw_plan_explicit_cold_fallback():
    req=repeated_request()
    state=initial(req)
    old=req.portfolio.trades
    fx=old[2]
    assert isinstance(fx,FXForward)
    moved=replace(fx,maturity=fx.maturity+timedelta(days=11))
    changed=replace(req,portfolio=Portfolio((old[0],old[1],moved,*old[3:])))
    result=update_compressed_portfolio(state,changed.portfolio)
    assert result.receipt.mode=="cold" and not result.receipt.same_grid
    assert result.receipt.fallback_reason=="source_event_grid_changed"
    assert result.receipt.preflight_compiled_trades==1
    assert result.receipt.compiled_trades==len(old)+1
    assert_cold(result,changed)
    reordered=replace(req,portfolio=Portfolio((old[1],old[0],*old[2:])))
    result=update_compressed_portfolio(state,reordered.portfolio)
    assert result.receipt.fallback_reason=="source_trade_order_changed"
    assert_cold(result,reordered)
    cfg=replace(req.market_configuration,configuration_id="updated-source")
    result=update_compressed_portfolio(state,req.portfolio,market_configuration=cfg)
    assert result.receipt.fallback_reason=="source_conventions_changed"
    assert_cold(result,replace(req,market_configuration=cfg))
    unbound=update_compressed_portfolio(state.portfolio,req.portfolio)
    assert unbound.receipt.fallback_reason=="unbound_previous_runtime"
    assert_cold(unbound,req)


def test_runtime_drift_fails_closed_and_unchanged_restore_is_noop(monkeypatch):
    req=repeated_request()
    state=initial(req)
    cal=ql.UnitedStates(ql.UnitedStates.LiborImpact)
    day=ql.Date(2,ql.April,2025)
    assert cal.isBusinessDay(day)
    try:
        cal.addHoliday(day)
        rebuilt=update_compressed_portfolio(state,req.portfolio)
        assert rebuilt.receipt.fallback_reason=="quantlib_runtime_changed"
        assert not rebuilt.receipt.same_grid
        assert_cold(rebuilt,req)
    finally:
        cal.removeHoliday(day)
    assert update_compressed_portfolio(state,req.portfolio).portfolio is state.portfolio
    old=req.portfolio.trades[0]
    modified=replace(old,legs=(replace(old.legs[0],fixed_rate=old.legs[0].fixed_rate+.01),*old.legs[1:]))
    changed=Portfolio((modified,*req.portfolio.trades[1:]))
    implementation=compiler._Compiler.add
    def drift(self,trade):
        implementation(self,trade)
        cal.addHoliday(day)
    monkeypatch.setattr(compiler._Compiler,"add",drift)
    try:
        with pytest.raises(UnsupportedAnalyticsError,match="runtime changed"):
            update_compressed_portfolio(state,changed)
    finally:
        cal.removeHoliday(day)
    assert update_compressed_portfolio(state,req.portfolio).portfolio is state.portfolio


def test_retained_audit_budget_is_enforced_and_legal_net_reassignment_validated():
    req=repeated_request()
    state=initial(req)
    n=state.portfolio.audit.retained_bytes
    with pytest.raises(ValueError,match="byte cap"):
        initial(req,max_audit_bytes=n-1)
    with pytest.raises(ValueError,match="byte cap"):
        update_compressed_portfolio(state,req.portfolio,max_audit_bytes=n-1)
    added=replace(req.portfolio.trades[0],trade_id="extra")
    new=Portfolio((*req.portfolio.trades,added))
    with pytest.raises(ValueError,match="byte cap"):
        update_compressed_portfolio(state,new,max_audit_bytes=n)
    old=req.portfolio.trades[0]
    invalid=Portfolio((replace(old,counterparty="wrong"),*req.portfolio.trades[1:]))
    with pytest.raises(ValueError,match="cannot mix counterparties"):
        update_compressed_portfolio(state,invalid)
    assert update_compressed_portfolio(state,req.portfolio).portfolio is state.portfolio


def test_incremental_totals_evidence_cannot_certify_different_audit_or_stale_shape():
    req=repeated_request()
    plan=initial(req).portfolio
    keys=tuple(b.key for b in plan.buckets)
    proof=verify_incremental_totals(plan,plan.audit,keys,source=plan.source,shape_for=PricingShapeKey.from_contract)
    assert not proof.rebuilt_contract_keys and not proof.rebuilt_pricing_keys
    args=(plan.source,plan.buckets,plan.pricing_buckets,plan.bucket_to_pricing,plan.audit,
          plan.netting_sets,plan.market_grid_flows,plan.fx_payment_dates,plan.schedule_geometry_count)
    new=type(plan)._from_verified_update(*args,proof)
    assert new.identity==plan.identity
    new_audit=TradeBucketAudit(plan.audit.trade_ids,plan.audit.offsets,plan.audit.bucket_ids,
        plan.audit.leg_numbers,plan.audit.cashflow_numbers,plan.audit.constants+1.,plan.audit.rate_slopes)
    with pytest.raises(ValueError,match="differs from current source audit"):
        type(plan)._from_verified_update(*args[:4],new_audit,*args[5:],proof)
    with pytest.raises(ValueError,match="differs from current source audit"):
        type(plan)._from_verified_update(replace(plan.source),*args[1:],proof)
    wrong=replace(plan.pricing_buckets[0],constant=plan.pricing_buckets[0].constant+1.)
    with pytest.raises(ValueError,match="pricing shape totals"):
        type(plan)._from_verified_update(*args[:2],(wrong,*plan.pricing_buckets[1:]),*args[3:],proof)


def test_only_touched_groups_are_actually_summed_and_cold_validation_not_bypassed(monkeypatch):
    from ingot.portfolio_compression import contracts, incremental_totals

    req=repeated_request()
    state=initial(req)
    old=req.portfolio.trades[0]
    modified=replace(old,legs=(replace(old.legs[0],fixed_rate=old.legs[0].fixed_rate+.002),*old.legs[1:]))
    new=replace(req,portfolio=Portfolio((modified,*req.portfolio.trades[1:])))
    cold=compress(new)
    calls=[]
    arithmetic=incremental_totals.fsum
    def counted(values):
        calls.append(1)
        return arithmetic(values)
    monkeypatch.setattr(incremental_totals,"fsum",counted)
    monkeypatch.setattr(contracts,"_audit_bucket_totals",
        lambda *arg,**kw: pytest.fail("global contractual fsum on the incremental path"))
    result=update_compressed_portfolio(state,new.portfolio)
    receipt=result.receipt
    assert len(calls)==2*(receipt.rebuilt_contract_buckets+receipt.rebuilt_pricing_shapes)
    assert result.portfolio.identity==cold.identity
    calls.clear()
    noop=update_compressed_portfolio(result,new.portfolio)
    assert noop.portfolio is result.portfolio and not calls
