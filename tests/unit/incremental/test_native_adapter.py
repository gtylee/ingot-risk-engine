"""Combined market/trade/credit stages through the transactional public session."""
from dataclasses import replace
from datetime import date

import pytest

from ingot import AnalyticsSelection, Portfolio, run
from ingot.incremental import (
    ChangeSet, CreditChange, DiscountNodeChange, IncrementalSession,
    NativeIncrementalAdapter, RequestReplacement, StageCount, TradeChange,
)
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.api.test_native_api import _request, HORIZON
from tests.unit.api.test_native_analytics import _request as analytics_request, _recipe_market
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
from tests.unit.incremental.test_session import _assert_cross_exact, _change_trade


def _counts(outcome):
    return {item.stage: item for item in outcome.receipt.stages}


def test_native_adapter_actual_market_geometry_and_price_calls(monkeypatch):
    from ingot.incremental import deterministic
    from ingot.market import native_recipes
    original = replace(analytics_request(full=False), market=_recipe_market(),
                       scenario=None, credit=None, model=None, risk=None)
    trade = original.portfolio.trades[0]
    trade2 = replace(trade, trade_id="second")
    original = replace(original, portfolio=Portfolio((trade, trade2)))
    amended_trade = _change_trade(trade)
    amended_source = replace(original, portfolio=Portfolio((amended_trade, trade2)))
    reference, amended_reference = run(original), run(amended_source)
    actual = {"bootstrap": 0, "geometry": 0, "price": 0}

    def spy(key, function):
        def observed(*args, **kwargs):
            actual[key] += 1
            return function(*args, **kwargs)
        return observed

    monkeypatch.setattr(native_recipes, "build_native_curve",
                        spy("bootstrap", native_recipes.build_native_curve))
    monkeypatch.setattr(deterministic, "prepare_native_swap_geometry",
                        spy("geometry", deterministic.prepare_native_swap_geometry))
    monkeypatch.setattr(deterministic, "price_native_swap",
                        spy("price", deterministic.price_native_swap))

    session, cold = IncrementalSession.open(original, adapter=NativeIncrementalAdapter())
    assert cold.result == reference
    assert actual == {"bootstrap": 2, "geometry": 1, "price": 2}
    assert _counts(cold)["curve_bootstraps"].computed == actual["bootstrap"]
    assert _counts(cold)["trade_dependency_geometry"].computed == actual["geometry"]
    assert _counts(cold)["local_trade_pricing"].computed == actual["price"]

    for key in actual:
        actual[key] = 0
    amended = session.update(ChangeSet(0, (TradeChange(trade.trade_id, amended_trade),)))
    assert amended.result == amended_reference
    assert actual == {"bootstrap": 0, "geometry": 0, "price": 1}
    counts = _counts(amended)
    assert counts["curve_bootstraps"] == StageCount("curve_bootstraps", 0, 2, "quote recipe")
    assert counts["trade_dependency_geometry"] == StageCount(
        "trade_dependency_geometry", 0, 2, "trade geometry")
    assert counts["local_trade_pricing"] == StageCount("local_trade_pricing", 1, 1, "trade")

    no_op = session.update(ChangeSet(1))
    assert no_op.receipt.execution == "no_op"
    assert no_op.result is amended.result
    assert actual == {"bootstrap": 0, "geometry": 0, "price": 1}


def test_credit_only_adapter_actual_calls_and_exact_source_refresh(monkeypatch):
    from ingot.incremental import credit
    source = cross_request(paths=13)
    changed_credit = replace(source.credit, netting_sets=tuple(
        replace(row, counterparty_recovery=.58) for row in source.credit.netting_sets))
    credit_reference = run_cross_currency_lgm(replace(source, credit=changed_credit))
    changed_trade = _change_trade(source.portfolio.trades[0], .057)
    next_source = replace(source, credit=changed_credit,
        portfolio=Portfolio((changed_trade, *source.portfolio.trades[1:])))
    next_reference = run_cross_currency_lgm(next_source)
    actual = {"run": 0, "credit": 0}

    run_native = credit.run_cross_currency_lgm
    integrate = credit.compute_cva_dva
    def observed_run(*args, **kwargs):
        actual["run"] += 1
        return run_native(*args, **kwargs)
    def observed_integrate(*args, **kwargs):
        actual["credit"] += 1
        return integrate(*args, **kwargs)
    monkeypatch.setattr(credit, "run_cross_currency_lgm", observed_run)
    monkeypatch.setattr(credit, "compute_cva_dva", observed_integrate)

    session, base = IncrementalSession.open(source, adapter=NativeIncrementalAdapter(same_grid_trade_updates=False))
    assert actual == {"run": 1, "credit": 0}
    updated = session.update(ChangeSet(0, (CreditChange(changed_credit),)))
    _assert_cross_exact(updated.result, credit_reference)
    assert updated.result[0] is base.result[0]
    assert updated.result[1] is base.result[1]
    assert actual == {"run": 1, "credit": 1}
    assert _counts(updated)["credit_integration"].computed == 1
    assert _counts(updated)["path_generation"].computed == 0

    changed = session.update(ChangeSet(1, (TradeChange(changed_trade.trade_id, changed_trade),)))
    _assert_cross_exact(changed.result, next_reference)
    assert actual == {"run": 2, "credit": 1}
    assert changed.receipt.execution == "full_fallback"
    assert "noncredit source" in changed.receipt.fallback_reason
    assert "native_credit_generation" in changed.receipt.retained_artifacts

    later_credit = replace(changed_credit, netting_sets=tuple(
        replace(row, own_recovery=.41) for row in changed_credit.netting_sets))
    later = session.update(ChangeSet(2, (CreditChange(later_credit),)))
    assert later.result[0] is changed.result[0]
    assert later.result[1] is changed.result[1]
    assert actual == {"run": 2, "credit": 2}


def test_advanced_analytics_explicit_full_fallback_and_noop():
    request = replace(analytics_request(full=False),
                      analytics=AnalyticsSelection(xva=True))
    with_adapter, first = IncrementalSession.open(request, adapter=NativeIncrementalAdapter())
    assert first.receipt.execution == "cold"
    assert "outside" in first.receipt.fallback_reason or "do not cover" in first.receipt.fallback_reason
    expected = run(request)
    assert first.result.exposure == expected.exposure
    assert first.result.xva == expected.xva
    changed = replace(request, scenario=replace(request.scenario, seed=817))
    outcome = with_adapter.update(ChangeSet(0, (RequestReplacement(changed),)))
    assert outcome.receipt.execution == "full_fallback"
    expected = run(changed)
    assert outcome.result.exposure == expected.exposure
    assert outcome.result.xva == expected.xva
    assert with_adapter.update(ChangeSet(1)).receipt.execution == "no_op"


def test_small_budget_cold_reference_with_actual_adapters():
    request = _request()
    session, base = IncrementalSession.open(request, adapter=NativeIncrementalAdapter(),
                                            artifact_budget_bytes=0)
    assert session.result is None
    assert base.receipt.retained_artifacts == ()
    assert base.result == run(request)
    updated = session.update(ChangeSet(0, (DiscountNodeChange(
        "discount-selected", HORIZON, .89),)))
    assert updated.result == run(updated.snapshot.request)
    assert _counts(updated)["physical_curves"].computed == 2
    assert _counts(updated)["local_trade_pricing"].computed == 1
    assert updated.receipt.retained_bytes == 0


def test_cashflow_selection_changes_output_rows_without_repricing():
    req = _request()
    session, first = IncrementalSession.open(req, adapter=NativeIncrementalAdapter())
    source = replace(req, analytics=AnalyticsSelection(cashflows=False))
    updated = session.update(ChangeSet(0, (RequestReplacement(source),)))
    assert updated.result == run(source)
    assert updated.result.pricing.cashflows == ()
    assert _counts(updated)["local_trade_pricing"].computed == 0
    assert _counts(updated)["local_trade_pricing"].reused == 1


def test_actual_failed_pricing_transaction_does_not_publish_market_cache():
    request = _request()
    session, first = IncrementalSession.open(request, adapter=NativeIncrementalAdapter())
    trade = request.portfolio.trades[0]
    broken = replace(trade, legs=(trade.legs[0],
                    replace(trade.legs[1], start=request.context.asof)))
    node = DiscountNodeChange("discount-selected", HORIZON, .86)
    with pytest.raises(ValueError, match="fixing"):
        session.update(ChangeSet(0, (node, TradeChange(trade.trade_id, broken))))
    assert session.snapshot is first.snapshot
    assert session.receipt is first.receipt
    assert session.result is first.result
    amended = session.update(ChangeSet(0, (node,)))
    assert amended.result == run(amended.snapshot.request)
    # If the failed transaction leaked its newly built physical curve into
    # the retained cache, this would instead incorrectly report a cache hit.
    assert _counts(amended)["physical_curves"] == StageCount("physical_curves", 1, 1, "curve")


def test_fixed_bond_details_and_unsupported_equity_full_fallback():
    from tests.unit.api.test_native_mixed_portfolio import build_request
    mixed = build_request()
    swap, bond, equity = mixed.portfolio.trades
    source = replace(mixed, portfolio=Portfolio((swap, bond)))
    expected = run(source)
    session, first = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
    assert first.result == expected
    no_flows_source = replace(source, analytics=AnalyticsSelection(cashflows=False))
    no_flows = session.update(ChangeSet(0, (RequestReplacement(no_flows_source),)))
    assert no_flows.result == run(no_flows_source)
    assert not no_flows.result.pricing.bonds[0].cashflows
    assert _counts(no_flows)["local_trade_pricing"].computed == 0
    full = session.update(ChangeSet(1, (RequestReplacement(mixed),)))
    assert full.result == run(mixed)
    assert full.receipt.execution == "full_fallback"
    assert "trade family" in full.receipt.fallback_reason
    assert full.receipt.retained_artifacts == ()


def test_session_rejects_calendar_mutation_before_noop_and_amendment():
    import QuantLib as ql
    request = _request()
    session, first = IncrementalSession.open(request, adapter=NativeIncrementalAdapter())
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    day = ql.Date(2, ql.April, 2025)
    assert calendar.isBusinessDay(day)
    trade = request.portfolio.trades[0]
    changes = ChangeSet(0, (TradeChange(trade.trade_id, _change_trade(trade)),))
    try:
        calendar.addHoliday(day)
        cold = run(request)
        assert cold.pricing.cashflows != first.result.pricing.cashflows
        for update in (ChangeSet(0), changes):
            with pytest.raises(RuntimeError, match="QuantLib runtime changed"):
                session.update(update)
            assert session.snapshot is first.snapshot
            assert session.result is first.result
            assert session.receipt is first.receipt
    finally:
        calendar.removeHoliday(day)
    recovered = session.update(changes)
    assert recovered.result == run(recovered.snapshot.request)
    assert recovered.receipt.runtime_identity == first.receipt.runtime_identity


def test_credit_only_session_rejects_hidden_index_calendar_mutation():
    import QuantLib as ql
    request = cross_request(paths=11)
    session, first = IncrementalSession.open(request, adapter=NativeIncrementalAdapter())
    calendar = ql.UnitedStates(ql.UnitedStates.LiborImpact)
    day = ql.Date(2, ql.April, 2025)
    assert calendar.isBusinessDay(day)
    changed = replace(request.credit, netting_sets=tuple(
        replace(row, counterparty_recovery=.51) for row in request.credit.netting_sets))
    try:
        calendar.addHoliday(day)
        for updates in ((), (CreditChange(changed),)):
            with pytest.raises(RuntimeError, match="QuantLib runtime changed"):
                session.update(ChangeSet(0, updates))
            assert session.snapshot is first.snapshot
            assert session.result is first.result
    finally:
        calendar.removeHoliday(day)
    amended = session.update(ChangeSet(0, (CreditChange(changed),)))
    assert amended.result[0] is first.result[0]
    _assert_cross_exact(amended.result, run_cross_currency_lgm(amended.snapshot.request))


def test_zero_market_cache_budget_rejected_upfront():
    with pytest.raises(ValueError, match="positive"):
        NativeIncrementalAdapter(market_cache_max_bytes=0)
