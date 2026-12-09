"""Transactions through actual native entry points, not alternate pricing maths."""
from dataclasses import replace
from datetime import date, datetime
from threading import Barrier, Thread
from types import MappingProxyType

import numpy as np
import pytest

from ingot.api import run
from ingot.domain.analytics_request import AnalyticsSelection, Portfolio
from ingot.incremental import (
    ChangeSet, CreditChange, CurveChange, DiscountNodeChange, FixingChange,
    IncrementalFallback, IncrementalSession, IncrementalSnapshot, NativeIncrementalAdapter, QuoteChange,
    RequestReplacement, SemanticDiff, SpotChange, StageCount, StageExecution,
    StaleGenerationError, TradeChange,
)
from ingot.incremental.audit import immutable_storage_bytes
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.api.test_native_api import _request as pricing_request, ASOF, HORIZON
from tests.unit.api.test_native_analytics import _request as analytics_request
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def _change_trade(trade, fixed_rate=.055):
    return replace(trade, legs=(replace(trade.legs[0], fixed_rate=fixed_rate), *trade.legs[1:]))


def _assert_cross_exact(actual, expected):
    pa, exa, xa = actual
    pb, exb, xb = expected
    assert pa.identity == pb.identity
    assert pa.array_fingerprint == pb.array_fingerprint
    assert exa.raw_cube.marks.array.tobytes() == exb.raw_cube.marks.array.tobytes()
    assert exa.deflated_cube.values.array.tobytes() == exb.deflated_cube.values.array.tobytes()
    assert exa.profiles == exb.profiles
    assert exa.deflated_profiles == exb.deflated_profiles
    assert xa == xb


def test_native_cold_fallback_and_atomic_multi_change_against_independent_run():
    source = pricing_request()
    session, initial = IncrementalSession.open(source)
    assert initial.result == run(source)
    assert initial.receipt.execution == "cold"
    assert initial.receipt.stages == (StageCount("full_run", 1, 0, "run"),)
    trade = source.portfolio.trades[0]
    added = replace(_change_trade(trade), trade_id="second")
    existing = _change_trade(trade, .032)
    change = ChangeSet(0, (
        TradeChange(trade.trade_id, existing), TradeChange(added.trade_id, added),
        DiscountNodeChange("projection-selected", HORIZON, .93),
        FixingChange("usd-libor-3m", date(2024, 12, 30), .04),
    ))
    outcome = session.update(change)
    expected = replace(source, portfolio=Portfolio((existing, added)),
                       market=replace(source.market,
                           curves=(source.market.curves[0], replace(source.market.curves[1],
                               knots=((ASOF, 1.), (HORIZON, .93)))),
                           fixings={("USD-LIBOR-3M", date(2024, 12, 30)): .04}))
    assert outcome.result == run(expected)
    assert outcome.changes.sections == ("portfolio", "market")
    assert outcome.changes.trades.modified == (trade.trade_id,)
    assert outcome.changes.trades.added == ("second",)
    assert outcome.changes.curves.modified == ("projection-selected",)
    assert outcome.changes.discount_nodes.modified == (("projection-selected", HORIZON),)
    assert outcome.changes.fixings.added == (("USD-LIBOR-3M", date(2024, 12, 30)),)
    assert outcome.receipt.parent_source_digest == initial.snapshot.source_digest
    assert outcome.receipt.generation == 1
    assert outcome.receipt.execution == "full_fallback"
    assert outcome.receipt.fallback_reason
    assert session.snapshot is outcome.snapshot
    assert session.result is outcome.result
    assert not outcome.changes.market_metadata_changed

    removed = session.update(ChangeSet(1, (TradeChange("second", None),)))
    assert removed.changes.trades.removed == ("second",)
    assert tuple(removed.result.pricing.npvs) == (trade.trade_id,)
    assert session.snapshot.generation == 2
    with pytest.raises(StaleGenerationError):
        session.update(ChangeSet(1))
    assert session.snapshot is removed.snapshot


def test_real_cross_currency_source_credit_spot_and_trade_changes_match_fresh_paths():
    source = cross_request(paths=9)
    session, initial = IncrementalSession.open(source)
    _assert_cross_exact(initial.result, run_cross_currency_lgm(source))
    spot = replace(source.spots[0], rate=source.spots[0].rate * 1.05)
    credit = replace(source.credit, netting_sets=tuple(
        replace(row, counterparty_recovery=.51) for row in source.credit.netting_sets))
    trade = _change_trade(source.portfolio.trades[0])
    outcome = session.update(ChangeSet(0, (
        SpotChange(spot), CreditChange(credit), TradeChange(trade.trade_id, trade))))
    expected = replace(source, spots=(spot,), credit=credit,
                       portfolio=Portfolio((trade, *source.portfolio.trades[1:])))
    _assert_cross_exact(outcome.result, run_cross_currency_lgm(expected))
    assert outcome.changes.spots.modified == ((spot.base_currency, spot.quote_currency),)
    assert outcome.changes.credit_nets.modified == ("net",)
    assert outcome.changes.trades.modified == (trade.trade_id,)
    assert outcome.receipt.stages == (StageCount("full_run", 1, 0, "run"),)
    assert outcome.result[0].array_fingerprint != initial.result[0].array_fingerprint


@pytest.mark.parametrize("selection", [
    AnalyticsSelection(simulation=True), AnalyticsSelection(exposure=True),
    AnalyticsSelection(xva=True), AnalyticsSelection(sensitivity=True),
    AnalyticsSelection(simulation=True, exposure=True, xva=True, sensitivity=True),
])
def test_ordinary_native_analytics_receipts_accept_actual_selected_stages(selection):
    source = replace(analytics_request(), analytics=selection)
    _, initial = IncrementalSession.open(source)
    expected = run(source)
    assert initial.result.pricing == expected.pricing
    assert initial.result.market == expected.market
    if initial.result.simulation is not None:
        assert initial.result.simulation.array_fingerprint == expected.simulation.array_fingerprint
    assert initial.result.exposure == expected.exposure
    assert initial.result.xva == expected.xva
    assert initial.result.sensitivity == expected.sensitivity


class _Adapter:
    def __init__(self):
        self.calls = 0
        self.fail = None
        self.seen_artifacts = None

    def prepare(self, snapshot, previous, previous_artifacts, changes):
        self.calls += 1
        self.seen_artifacts = previous_artifacts
        if self.fail == "not_supported":
            raise IncrementalFallback("unsupported source dependency")
        if self.fail == "error":
            raise RuntimeError("stage failed")
        digest = "0" * 64 if self.fail == "wrong_source" else snapshot.source_digest
        result = run(snapshot.request)
        artifact = (np.ones(3) if self.fail == "mutable" else tuple(result.market.curve_identities))
        return StageExecution(digest, result, (StageCount("actual", 1, 0, "run"),),
                              {"curves": artifact, "same_result": result})


def test_semantic_noop_preserves_generation_and_never_invokes_adapter_or_cold():
    source = pricing_request()
    adapter = _Adapter()
    session, first = IncrementalSession.open(source, adapter=adapter)
    assert first.receipt.retained_artifacts == ("curves", "same_result")
    assert adapter.calls == 1
    # Independent equal typed objects, not object identity.
    same = session.update(ChangeSet(0, (RequestReplacement(pricing_request()),)))
    assert same.snapshot is first.snapshot
    assert same.result is first.result
    assert same.changes.is_noop
    assert same.changes.sections == ()
    assert same.receipt.execution == "no_op"
    assert same.receipt.stages == (StageCount("result", 0, 1, "run"),)
    assert same.receipt.parent_generation == same.receipt.generation == 0
    assert same.receipt.elapsed_seconds >= 0
    assert session.receipt is first.receipt
    assert session.update(ChangeSet(0)).result is first.result
    assert adapter.calls == 1


@pytest.mark.parametrize("error", ["error", "mutable", "wrong_source"])
def test_adapter_failure_does_not_publish_source_result_receipt_or_artifacts(error):
    adapter = _Adapter()
    source = pricing_request()
    session, first = IncrementalSession.open(source, adapter=adapter)
    trade = source.portfolio.trades[0]
    changed = ChangeSet(0, (TradeChange(trade.trade_id, _change_trade(trade)),
                            DiscountNodeChange("discount-selected", HORIZON, .90)))
    adapter.fail = error
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        session.update(changed)
    assert session.snapshot is first.snapshot
    assert session.result is first.result
    assert session.receipt is first.receipt
    assert isinstance(adapter.seen_artifacts, MappingProxyType)
    old_artifacts = adapter.seen_artifacts
    adapter.fail = None
    committed = session.update(changed)
    assert adapter.seen_artifacts is old_artifacts
    assert committed.receipt.generation == 1
    assert committed.receipt.execution == "incremental"
    assert committed.result == run(committed.snapshot.request)


def test_adapter_explicit_fallback_is_honest_and_does_not_publish_stale_artifacts():
    adapter = _Adapter()
    session, first = IncrementalSession.open(pricing_request(), adapter=adapter)
    adapter.fail = "not_supported"
    changed = session.update(ChangeSet(0, (DiscountNodeChange(
        "discount-selected", HORIZON, .90),)))
    assert changed.result == run(changed.snapshot.request)
    assert changed.receipt.execution == "full_fallback"
    assert changed.receipt.fallback_reason == "unsupported source dependency"
    assert changed.receipt.retained_artifacts == ()
    assert changed.receipt.stages == (StageCount("full_run", 1, 0, "run"),)


def test_oversized_results_are_not_retained_and_noop_recomputes_same_generation():
    source = pricing_request()
    session, first = IncrementalSession.open(source, artifact_budget_bytes=0)
    assert first.result == run(source)
    assert not first.receipt.result_retained
    assert first.receipt.retained_bytes == 0
    assert session.result is None
    refreshed = session.update(ChangeSet(0))
    assert refreshed.result == first.result
    assert refreshed.receipt.execution == "full_fallback"
    assert refreshed.receipt.generation == refreshed.receipt.parent_generation == 0
    assert refreshed.changes.is_noop
    assert session.result is None
    assert session.receipt.retained_bytes == 0


def test_budget_charges_shared_immutable_bytes_once_and_never_retains_large_artifact():
    blob = bytes(4000)
    assert immutable_storage_bytes((blob, blob)) < 5000
    assert immutable_storage_bytes((bytes(bytearray(blob)), bytes(bytearray(blob)))) > 8000
    src = pricing_request()
    result = run(src)
    budget = immutable_storage_bytes(result) + 2000

    class ArtifactAdapter:
        def prepare(self, snapshot, previous, previous_artifacts, changes):
            output = run(snapshot.request)
            return StageExecution(snapshot.source_digest, output,
                 (StageCount("actual", 1, 0, "run"),),
                 {"huge": blob, "shared_result": output, "small": b"hello"})

    session, got = IncrementalSession.open(src, adapter=ArtifactAdapter(),
                                          artifact_budget_bytes=budget)
    assert got.receipt.result_retained
    assert got.receipt.retained_artifacts == ("shared_result", "small")
    assert got.receipt.retained_bytes <= budget


def test_malformed_or_duplicate_changes_fail_before_publication():
    source = pricing_request()
    session, first = IncrementalSession.open(source)
    trade = source.portfolio.trades[0]
    for updates in (
        (TradeChange("missing", None),),
        (CurveChange("projection-selected", None),),
        (TradeChange(trade.trade_id, None),),
        (DiscountNodeChange("discount-selected", ASOF, .99),),
        (FixingChange("USD-LIBOR-3M", date(2027, 1, 1), .01),),
        (QuoteChange("discount-selected", "missing", .01),),
    ):
        with pytest.raises((ValueError, TypeError)):
            session.update(ChangeSet(0, updates))
        assert session.snapshot is first.snapshot
        assert session.result is first.result
    with pytest.raises(ValueError, match="duplicate"):
        ChangeSet(0, (FixingChange("USD-LIBOR-3M", ASOF, .03),
                      FixingChange("usd-libor-3m", ASOF, .04)))
    with pytest.raises(ValueError, match="duplicate"):
        ChangeSet(0, (TradeChange(trade.trade_id, trade), TradeChange(trade.trade_id, None)))
    with pytest.raises(ValueError, match="conflicts"):
        ChangeSet(0, (CurveChange("discount-selected", source.market.curves[0]),
                      DiscountNodeChange("discount-selected", HORIZON, .87)))
    with pytest.raises(ValueError, match="replacement"):
        ChangeSet(0, (RequestReplacement(source), TradeChange(trade.trade_id, trade)))
    with pytest.raises(ValueError):
        QuoteChange("curve", "quote", True)
    with pytest.raises(ValueError):
        FixingChange("index", datetime(2025, 1, 2), .04)
    with pytest.raises(ValueError):
        DiscountNodeChange("curve", HORIZON, float("nan"))
    with pytest.raises(TypeError):
        ChangeSet(0, ({"trade": trade},))
    with pytest.raises(ValueError):
        StageCount("bad", True, 0, "trade")


def test_actual_cold_pricing_failure_rolls_back_all_changes():
    source = pricing_request()
    session, first = IncrementalSession.open(source)
    trade = source.portfolio.trades[0]
    # Request construction succeeds, but historical fixing is needed to price.
    broken = replace(trade, legs=(trade.legs[0], replace(trade.legs[1], start=ASOF)))
    with pytest.raises(ValueError, match="fixing"):
        session.update(ChangeSet(0, (TradeChange(trade.trade_id, broken),
                                    DiscountNodeChange("discount-selected", HORIZON, .88))))
    assert session.snapshot is first.snapshot
    assert session.result is first.result
    assert session.receipt is first.receipt


def test_semantic_source_mapping_order_is_noop_but_trade_order_is_not():
    source = pricing_request()
    trade = source.portfolio.trades[0]
    second = replace(trade, trade_id="second")
    source = replace(source, portfolio=Portfolio((trade, second)),
                     market=replace(source.market, fixings={
                         ("USD-LIBOR-3M", date(2024, 12, 27)): .04,
                         ("USD-LIBOR-3M", date(2024, 12, 30)): .05}))
    snapshot = IncrementalSnapshot(source)
    reversed_mapping = replace(source, market=replace(source.market,
                                      fixings=dict(reversed(tuple(source.market.fixings.items())))))
    assert IncrementalSnapshot(reversed_mapping).source_digest == snapshot.source_digest
    reordered = replace(source, portfolio=Portfolio((second, trade)))
    diff = SemanticDiff.between(snapshot, IncrementalSnapshot(reordered, 1))
    assert not diff.is_noop
    assert diff.trades.order_changed and not diff.trades.modified
    assert diff.sections == ("portfolio",)


def test_one_generation_competing_writers_only_one_may_commit():
    session = IncrementalSession(pricing_request())
    barrier = Barrier(2)
    answers = []

    def update(discount):
        barrier.wait()
        try:
            outcome = session.update(ChangeSet(0, (DiscountNodeChange(
                "discount-selected", HORIZON, discount),)))
        except StaleGenerationError:
            answers.append("stale")
        else:
            answers.append(outcome.snapshot.generation)

    threads = (Thread(target=update, args=(.87,)), Thread(target=update, args=(.89,)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert set(answers) == {1, "stale"}
    assert session.snapshot.generation == 1


@pytest.mark.parametrize("use_incremental", [False, True])
def test_stateful_seeded_quote_and_fixing_revisions_match_cold_every_generation(use_incremental):
    from tests.unit.api.test_native_analytics import _recipe_market, ASOF as asof, DISCOUNT
    # Ordinary native pricing accepts inline raw quote recipes. Cross-currency
    # stochastic native source accepts frozen dated curves, so exercise each
    # source as it actually exists, not an imaginary combined engine.
    original = replace(analytics_request(full=False), market=_recipe_market(),
                       scenario=None, credit=None, model=None, risk=None,
                       analytics=AnalyticsSelection())
    session, open_result = IncrementalSession.open(
        original, adapter=NativeIncrementalAdapter() if use_incremental else None)
    rng = np.random.default_rng(1597)
    trade = original.portfolio.trades[0]
    extra = replace(_change_trade(trade, .04001), trade_id="near-offset")
    extra = replace(extra, legs=tuple(replace(leg, payer=not leg.payer)
                                      for leg in extra.legs))
    expected = original

    def advance(update, reference):
        nonlocal expected
        parent = session.snapshot.generation
        result = session.update(ChangeSet(parent, update))
        assert result.result == run(reference)
        assert result.snapshot.source_digest == IncrementalSnapshot(reference).source_digest
        assert result.receipt.generation == parent + (not result.changes.is_noop)
        expected = reference
        return result

    advance((TradeChange(extra.trade_id, extra),),
            replace(expected, portfolio=Portfolio((trade, extra))))
    updated_rate = float(.036 + rng.normal(scale=.0005))
    updated_curves = tuple(replace(curve, quotes=tuple(
        replace(quote, rate=updated_rate) if quote.quote_id == "deposit-3Y" else quote
        for quote in curve.quotes)) if curve.curve_id == DISCOUNT else curve
        for curve in expected.market.curves)
    quote_result = advance((QuoteChange(DISCOUNT, "deposit-3Y", updated_rate),),
                           replace(expected, market=replace(expected.market, curves=updated_curves)))
    assert quote_result.changes.quotes.modified == ((DISCOUNT, "deposit-3Y"),)
    assert quote_result.changes.curves.modified == (DISCOUNT,)
    if use_incremental:
        counts = {row.stage: row for row in quote_result.receipt.stages}
        assert counts["curve_bootstraps"].computed == 2
        assert counts["local_trade_pricing"].computed == 2
        assert counts["trade_dependency_geometry"].reused == 2
    # Distinct projection recipe itself remains unchanged, but a cold
    # reference confirms its calibrated dependency and fitted nodes update.
    previous = expected
    # Historical fixing not required by these forward starts; it is still a
    # source change, not an implied assumption that it affects every trade.
    fixing = ("GBP-LIBOR-3M", date(2024, 2, 28))
    fixed_value = float(.04 + rng.normal(scale=.001))
    advance((FixingChange(*fixing, fixed_value),),
            replace(expected, market=replace(expected.market, fixings={fixing: fixed_value})))
    amended = _change_trade(trade, float(.04 + rng.normal(scale=.0005)))
    advance((TradeChange(trade.trade_id, amended),),
            replace(expected, portfolio=Portfolio((amended, extra))))
    advance((TradeChange(extra.trade_id, None),),
            replace(expected, portfolio=Portfolio((amended,))))
    before = session.snapshot
    result_before = session.result
    with pytest.raises(ValueError, match="existing named quote"):
        session.update(ChangeSet(before.generation, (
            TradeChange(trade.trade_id, trade),
            QuoteChange(DISCOUNT, "no-such-quote", .039))))
    assert session.snapshot is before
    assert session.result is result_before
    no_op = advance((QuoteChange(DISCOUNT, "deposit-3Y", updated_rate),), expected)
    assert no_op.receipt.execution == "no_op"
    restored = advance((RequestReplacement(original),), original)
    assert restored.result == open_result.result
    assert restored.snapshot.source_digest == open_result.snapshot.source_digest


@pytest.mark.parametrize("use_incremental", [False, True])
def test_stateful_seeded_move_net_credit_and_near_offset_path_aggregation(use_incremental):
    source = cross_request(paths=11)
    rng = np.random.default_rng(917)
    session, first = IncrementalSession.open(
        source, adapter=NativeIncrementalAdapter() if use_incremental else None)
    expected = source
    original = source.portfolio.trades[0]
    # Exact economic near-offset preserves original leg order but has
    # opposite direction. Full independent cold net-based profiles, not
    # subtraction/addition of a previous rounded float cube.
    offset = replace(original, trade_id="near-offset", legs=tuple(
        replace(leg, payer=not leg.payer, notional=leg.notional * .9999999)
        for leg in original.legs))

    def advance(updates, reference):
        nonlocal expected
        outcome = session.update(ChangeSet(session.snapshot.generation, updates))
        _assert_cross_exact(outcome.result, run_cross_currency_lgm(reference))
        assert outcome.snapshot.source_digest == IncrementalSnapshot(reference).source_digest
        expected = reference
        return outcome

    added = advance((TradeChange(offset.trade_id, offset),),
                    replace(expected, portfolio=Portfolio((*source.portfolio.trades, offset))))
    assert added.changes.trades.added == (offset.trade_id,)
    moved = replace(offset, netting_set="separate")
    second_credit = replace(source.credit.netting_sets[0], netting_set="separate",
                            own_recovery=float(rng.uniform(.2, .4)))
    credit = replace(source.credit, netting_sets=(*source.credit.netting_sets, second_credit))
    moved_result = advance((TradeChange(moved.trade_id, moved), CreditChange(credit)),
                            replace(expected,
                                portfolio=Portfolio((*source.portfolio.trades, moved)),
                                credit=credit))
    assert moved_result.changes.credit_nets.added == ("separate",)
    assert moved_result.result[1].assignments.netting_sets[-1] == "separate"
    assert set(moved_result.result[2].by_netting_set) == {"net", "separate"}
    # A credit-only edit leaves all raw/stored paths unchanged. The adapter
    # reuses them, while the independent cold reference recomputes them.
    adjusted_credit = replace(credit, netting_sets=(
        replace(credit.netting_sets[0], counterparty_recovery=float(rng.uniform(.3, .6))),
        second_credit))
    credit_result = advance((CreditChange(adjusted_credit),), replace(expected, credit=adjusted_credit))
    assert credit_result.changes.sections == ("credit",)
    assert credit_result.result[0].array_fingerprint == moved_result.result[0].array_fingerprint
    assert (credit_result.result[1].raw_cube.marks.array.tobytes() ==
            moved_result.result[1].raw_cube.marks.array.tobytes())
    if use_incremental:
        assert moved_result.receipt.execution == "incremental"
        assert moved_result.result[0] is added.result[0]
        assert credit_result.receipt.execution == "incremental"
        assert credit_result.result[0] is moved_result.result[0]
        assert credit_result.result[1] is moved_result.result[1]
        counts = {row.stage: row for row in credit_result.receipt.stages}
        assert counts["path_generation"].computed == 0
        assert counts["credit_integration"] == StageCount("credit_integration", 1, 1, "netting set")

    before, retained = session.snapshot, session.result
    # Invalid credit coverage failure occurs in real XVA after path pricing.
    with pytest.raises(ValueError):
        session.update(ChangeSet(before.generation, (CreditChange(source.credit),)))
    assert session.snapshot is before
    assert session.result is retained
    no_op = advance((CreditChange(adjusted_credit),), expected)
    assert no_op.receipt.execution == "no_op"
    removed = advance((TradeChange(moved.trade_id, None), CreditChange(source.credit)),
                      replace(expected, portfolio=source.portfolio, credit=source.credit))
    assert removed.changes.credit_nets.removed == ("separate",)
    restored = advance((RequestReplacement(source),), source)
    _assert_cross_exact(restored.result, first.result)
    assert restored.snapshot.source_digest == first.snapshot.source_digest


def test_stage_cannot_return_stale_built_market_under_new_source_digest():
    source = pricing_request()
    frozen_result = run(source)

    class StaleMarketAdapter:
        def prepare(self, snapshot, previous, previous_artifacts, changes):
            return StageExecution(snapshot.source_digest, frozen_result,
                                  (StageCount("claimed", 0, 1, "result"),))

    session, initial = IncrementalSession.open(source, adapter=StaleMarketAdapter())
    with pytest.raises(ValueError, match="explicit dated nodes"):
        session.update(ChangeSet(0, (DiscountNodeChange("discount-selected", HORIZON, .95),)))
    assert session.snapshot is initial.snapshot
    assert session.result is initial.result


def test_fallback_records_any_completed_discarded_work():
    source = pricing_request()

    class LateFallbackAdapter:
        def prepare(self, snapshot, previous, previous_artifacts, changes):
            raise IncrementalFallback("unsupported new geometry",
                discarded_stages=(StageCount("geometry", 1, 0, "trade"),))

    session, result = IncrementalSession.open(source, adapter=LateFallbackAdapter())
    assert result.result == run(source)
    assert result.receipt.discarded_stages == (StageCount("geometry", 1, 0, "trade"),)
    assert result.receipt.stages == (StageCount("full_run", 1, 0, "run"),)
    assert session.update(ChangeSet(0)).receipt.discarded_stages == ()
