"""Actual transactional same-grid updates against a new full native run."""
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from ingot import Portfolio
from ingot.incremental import (
    ChangeSet, CreditChange, DiscountNodeChange, FixingChange, IncrementalSession,
    IncrementalSnapshot, NativeIncrementalAdapter, RequestReplacement,
    SpotChange, StageCount, StaleGenerationError, TradeChange,
)
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
from tests.unit.incremental.test_session import _assert_cross_exact, _change_trade


def _counts(outcome):
    return {row.stage: (row.computed, row.reused) for row in outcome.receipt.stages}


def _portfolio_change(request, trade):
    trades = tuple(t for t in request.portfolio.trades if t.trade_id != trade.trade_id)
    old_ids = tuple(t.trade_id for t in request.portfolio.trades)
    if trade.trade_id in old_ids:
        values = {t.trade_id: t for t in request.portfolio.trades}
        values[trade.trade_id] = trade
        trades = tuple(values[key] for key in old_ids)
    else:
        trades += (trade,)
    return replace(request, portfolio=Portfolio(trades))


def _without_trade(request, trade_id):
    return replace(request, portfolio=Portfolio(tuple(
        t for t in request.portfolio.trades if t.trade_id != trade_id)))


def _near_offset(trade, *, trade_id="near-offset"):
    return replace(trade, trade_id=trade_id, legs=tuple(
        replace(leg, payer=not leg.payer, notional=leg.notional * .99999999)
        for leg in trade.legs))


def _source_with_historical_fixings(*, paths):
    from ingot.native_scenarios import compile_native_swap_cashflows

    request = cross_request(paths=paths)
    original = request.portfolio.trades[0]
    historic = replace(original, legs=tuple(
        replace(leg, start=request.context.asof - timedelta(days=30))
        for leg in original.legs))
    flows = compile_native_swap_cashflows(
        (historic,), request.settings, request.market.index_conventions)
    keys = {(flow.index, flow.fixing_date) for flow in flows
            if flow.index is not None and flow.fixing_date <= request.context.asof < flow.pay_date}
    assert len(keys) == 1
    key = next(iter(keys))
    request = replace(_portfolio_change(request, historic),
                      market=replace(request.market, fixings={key: .037}))
    return request, key


def test_seeded_mixed_source_edits_exact_and_safe_path_generation():
    original, fixing_key = _source_with_historical_fixings(paths=17)
    session, initial = IncrementalSession.open(original, adapter=NativeIncrementalAdapter())
    _assert_cross_exact(initial.result, run_cross_currency_lgm(original))
    assert "native_same_grid_xva_generation" in initial.receipt.retained_artifacts
    expected = original
    results = []
    rng = np.random.default_rng(1597)

    def step(updates, target, *, reused_paths, label, no_op=False):
        nonlocal expected
        before = session.snapshot
        old_result = session.result
        outcome = session.update(ChangeSet(before.generation, updates))
        reference = run_cross_currency_lgm(target)
        _assert_cross_exact(outcome.result, reference)
        assert outcome.snapshot.source_digest == IncrementalSnapshot(target).source_digest
        assert (outcome.result[0] is old_result[0]) == reused_paths
        assert outcome.snapshot.generation == before.generation + (not no_op)
        if no_op:
            assert outcome.receipt.execution == "no_op"
            assert outcome.result is old_result
        elif reused_paths:
            assert outcome.receipt.execution == "incremental", label
            assert _counts(outcome)["path_generation"] == (0, 1), label
        else:
            assert outcome.receipt.execution == "full_fallback", label
            assert outcome.receipt.fallback_reason
            assert _counts(outcome)["path_generation"] == (1, 0), label
        expected = target
        results.append(label)
        return outcome

    first_trade = original.portfolio.trades[0]
    offset = _near_offset(first_trade)
    added = step((TradeChange(offset.trade_id, offset),),
                 _portfolio_change(expected, offset), reused_paths=True, label="1 add near offset")
    assert _counts(added)["path_marks"] == (1, 4)

    offset = _change_trade(offset, float(.039 + rng.normal(scale=.0001)))
    amended = step((TradeChange(offset.trade_id, offset),),
                   _portfolio_change(expected, offset), reused_paths=True, label="2 amend rate")
    assert _counts(amended)["path_marks"] == (1, 4)

    # Both the original and its near-offset share a consumed historical
    # fixing; no coupon schedule or path is recompiled for this correction.
    corrected = replace(expected, market=replace(expected.market,
        fixings={**expected.market.fixings, fixing_key: .044}))
    fixed = step((FixingChange(*fixing_key, .044),), corrected,
                 reused_paths=True, label="2a consumed fixing correction")
    assert _counts(fixed)["path_marks"] == (2, 3)
    assert _counts(fixed)["path_trade_geometry"] == (0, 0)
    assert _counts(fixed)["exposure_profiles"] == (1, 0)

    fx = replace(original.portfolio.trades[-1], trade_id="fx-twin")
    step((TradeChange(fx.trade_id, fx),), _portfolio_change(expected, fx),
         reused_paths=True, label="3 add FX with existing events")

    moved = replace(offset, netting_set="second")
    credit2 = replace(original.credit.netting_sets[0], netting_set="second",
                      own_recovery=.31)
    double_credit = replace(original.credit, netting_sets=(
        original.credit.netting_sets[0], credit2))
    moved_result = step((TradeChange(moved.trade_id, moved), CreditChange(double_credit)),
        replace(_portfolio_change(expected, moved), credit=double_credit),
        reused_paths=True, label="4 legal net move")
    assert _counts(moved_result)["path_marks"] == (0, 6)
    assert _counts(moved_result)["exposure_profiles"] == (2, 0)

    revised_credit = replace(double_credit, netting_sets=(
        double_credit.netting_sets[0], replace(credit2, counterparty_recovery=.57)))
    credit_result = step((CreditChange(revised_credit),), replace(expected, credit=revised_credit),
                         reused_paths=True, label="5 credit only")
    assert credit_result.result[1] is moved_result.result[1]
    assert _counts(credit_result)["exposure_profiles"] == (0, 2)
    assert _counts(credit_result)["credit_integration"] == (1, 1)

    fx = replace(fx, sold_amount=fx.sold_amount * 1.02)
    combined_credit = replace(revised_credit, netting_sets=(
        revised_credit.netting_sets[0], replace(revised_credit.netting_sets[1], own_recovery=.2)))
    combined = step((TradeChange(fx.trade_id, fx), CreditChange(combined_credit)),
        replace(_portfolio_change(expected, fx), credit=combined_credit),
        reused_paths=True, label="6 mixed valuation/credit edit")
    assert _counts(combined)["path_marks"] == (1, 5)
    assert _counts(combined)["exposure_profiles"] == (1, 1)
    assert _counts(combined)["credit_integration"] == (2, 0)

    unused_key = (fixing_key[0], fixing_key[1] - timedelta(days=365))
    idle_history = replace(expected, market=replace(expected.market,
        fixings={**expected.market.fixings, unused_key: .07}))
    old_exposure = session.result[1]
    unused = step((FixingChange(*unused_key, .07),), idle_history,
                  reused_paths=True, label="6a unused historical fixing")
    assert unused.result[1] is old_exposure
    assert _counts(unused)["path_marks"] == (0, 6)
    assert _counts(unused)["path_trade_geometry"] == (0, 0)
    assert _counts(unused)["exposure_profiles"] == (0, 2)

    reordered = replace(expected, portfolio=Portfolio(tuple(reversed(expected.portfolio.trades))))
    step((RequestReplacement(reordered),), reordered, reused_paths=True, label="7 ordered reaggregation")

    step((TradeChange(fx.trade_id, None),), _without_trade(expected, fx.trade_id),
         reused_paths=True, label="8 delete shared-grid FX")

    quantile = replace(expected, scenario=replace(expected.scenario, pfe_quantile=.77))
    quantile_out = step((RequestReplacement(quantile),), quantile, reused_paths=True,
                        label="9 quantile-only profile update")
    assert _counts(quantile_out)["path_marks"] == (0, 5)
    assert _counts(quantile_out)["credit_integration"] == (0, 2)

    step((), expected, reused_paths=True, label="10 no-op", no_op=True)

    removed_history = dict(expected.market.fixings)
    del removed_history[unused_key]
    unused_removed = step((FixingChange(*unused_key, None),), replace(
        expected, market=replace(expected.market, fixings=removed_history)),
        reused_paths=True, label="10a remove unused historical fixing")
    assert _counts(unused_removed)["path_marks"] == (0, 5)
    assert _counts(unused_removed)["path_trade_geometry"] == (0, 0)

    # A future observation is invalid as explicit historical market data.
    # An unused today observation under historical fixing settings is
    # valid and does not change any path or trade mark.
    committed, result, receipt = session.snapshot, session.result, session.receipt
    future_key = (fixing_key[0], expected.context.asof + timedelta(days=3))
    with pytest.raises(ValueError, match="after market asof"):
        session.update(ChangeSet(committed.generation, (FixingChange(*future_key, .064),)))
    assert session.snapshot is committed and session.result is result and session.receipt is receipt
    today_key = (fixing_key[0], expected.context.asof)
    today_source = replace(expected, market=replace(expected.market,
        fixings={**expected.market.fixings, today_key: .064}))
    today = step((FixingChange(*today_key, .064),), today_source,
                 reused_paths=True, label="10b historical today observation")
    assert _counts(today)["path_marks"] == (0, 5)

    # Native observations bound all contractual payments. Insert a new
    # last contractual event just before the existing observation horizon.
    last_date = expected.scenario.observation_dates[-1] - timedelta(days=8)
    assert session.result[0].grid.calendar_dates[-2] < last_date
    assert last_date not in session.result[0].grid.calendar_dates
    last = replace(original.portfolio.trades[-1], trade_id="last-date", maturity=last_date)
    last_result = step((TradeChange(last.trade_id, last),), _portfolio_change(expected, last),
                       reused_paths=False, label="11 add a new final date")
    assert last_result.result[0].grid.calendar_dates[-2] == last_date
    reduced = step((TradeChange(last.trade_id, None),), _without_trade(expected, last.trade_id),
                   reused_paths=False, label="12 remove last date")
    assert last_date not in reduced.result[0].grid.calendar_dates

    spot = replace(expected.spots[0], rate=expected.spots[0].rate * 1.03)
    step((SpotChange(spot),), replace(expected, spots=(spot,)), reused_paths=False, label="13 spot")

    rerouted = replace(expected, scenario=replace(expected.scenario, seed=917))
    step((RequestReplacement(rerouted),), rerouted, reused_paths=False, label="14 RNG seed")

    curve = expected.market.curves[0]
    day, value = curve.knots[-1]
    changed_curve = replace(curve, knots=(*curve.knots[:-1], (day, value * .99)))
    changed_market = replace(expected.market, curves=(changed_curve, *expected.market.curves[1:]))
    step((DiscountNodeChange(curve.curve_id, day, value * .99),),
         replace(expected, market=changed_market), reused_paths=False, label="15 market node")

    # Missing legal credit coverage fails preflight. A second malformed
    # static curve has correct legal coverage but fails while sampling
    # survival after an otherwise-valid same-grid mark calculation.
    # The prior result, source, artifact and receipt survive both.
    committed, result, receipt = session.snapshot, session.result, session.receipt
    bad = _change_trade(moved, .061)
    with pytest.raises(ValueError, match="missing historical swap fixing"):
        session.update(ChangeSet(committed.generation, (FixingChange(*fixing_key, None),)))
    assert session.snapshot is committed and session.result is result and session.receipt is receipt
    with pytest.raises(ValueError):
        session.update(ChangeSet(committed.generation, (
            TradeChange(bad.trade_id, bad), CreditChange(original.credit))))
    assert session.snapshot is committed and session.result is result and session.receipt is receipt
    row = expected.credit.netting_sets[1]
    curve = row.counterparty_curve
    short = replace(curve, dates=(curve.reference_date, curve.reference_date + timedelta(days=2)),
                    rates=(curve.rates[0], curve.rates[-1]))
    short_credit = replace(expected.credit, netting_sets=(
        expected.credit.netting_sets[0], replace(row, counterparty_curve=short)))
    with pytest.raises(ValueError, match="horizon"):
        session.update(ChangeSet(committed.generation, (
            TradeChange(bad.trade_id, bad), CreditChange(short_credit))))
    assert session.snapshot is committed and session.result is result and session.receipt is receipt
    with pytest.raises(StaleGenerationError):
        session.update(ChangeSet(committed.generation - 1))

    restored = step((RequestReplacement(original),), original,
                    reused_paths=False, label="16 restore source and random stream")
    _assert_cross_exact(restored.result, initial.result)

    offset = _near_offset(first_trade)
    step((TradeChange(offset.trade_id, offset),), _portfolio_change(expected, offset),
         reused_paths=True, label="17 add again")

    twin = replace(offset, trade_id="second-offset", legs=tuple(
        replace(leg, notional=leg.notional * .99) for leg in offset.legs))
    step((TradeChange(twin.trade_id, twin),), _portfolio_change(expected, twin),
         reused_paths=True, label="18 add another offset")

    step((TradeChange(offset.trade_id, None),), _without_trade(expected, offset.trade_id),
         reused_paths=True, label="19 remove offset")
    final = step((RequestReplacement(original),), original, reused_paths=True,
                 label="20 restore original portfolio")
    _assert_cross_exact(final.result, initial.result)
    assert final.snapshot.source_digest == initial.snapshot.source_digest
    assert len(results) == 24


def test_tiny_same_grid_workspace_explicit_full_fallback_and_credit_shortcut():
    source = cross_request(paths=11)
    session, initial = IncrementalSession.open(source, adapter=NativeIncrementalAdapter(
        same_grid_max_cube_bytes=1))
    _assert_cross_exact(initial.result, run_cross_currency_lgm(source))
    assert initial.receipt.execution == "cold"
    assert initial.receipt.fallback_reason
    assert "native_credit_generation" in initial.receipt.retained_artifacts
    trade = _change_trade(source.portfolio.trades[0])
    changed = session.update(ChangeSet(0, (TradeChange(trade.trade_id, trade),)))
    _assert_cross_exact(changed.result, run_cross_currency_lgm(changed.snapshot.request))
    assert changed.receipt.execution == "full_fallback"
    assert changed.receipt.fallback_reason
    credit = replace(source.credit, netting_sets=tuple(
        replace(row, own_recovery=.28) for row in source.credit.netting_sets))
    credit_result = session.update(ChangeSet(1, (CreditChange(credit),)))
    _assert_cross_exact(credit_result.result, run_cross_currency_lgm(credit_result.snapshot.request))
    assert credit_result.result[0] is changed.result[0]
    assert credit_result.result[1] is changed.result[1]
    assert credit_result.receipt.execution == "incremental"


def test_artifact_budget_cannot_retain_same_grid_rows_over_limit():
    source = cross_request(paths=9)
    session, base = IncrementalSession.open(source, adapter=NativeIncrementalAdapter(),
                                            artifact_budget_bytes=0)
    _assert_cross_exact(base.result, run_cross_currency_lgm(source))
    assert session.result is None
    assert base.receipt.retained_bytes == 0
    assert base.receipt.retained_artifacts == ()
    trade = _change_trade(source.portfolio.trades[0])
    updated = session.update(ChangeSet(0, (TradeChange(trade.trade_id, trade),)))
    _assert_cross_exact(updated.result, run_cross_currency_lgm(updated.snapshot.request))
    assert updated.receipt.execution == "full_fallback"
    assert updated.receipt.retained_bytes == 0


def test_numpy_float64_correlation_is_a_supported_immutable_typed_source():
    source = cross_request(paths=5)
    correlation = tuple(tuple(np.float64(value) for value in row)
                        for row in source.model.correlation)
    source = replace(source, model=replace(source.model, correlation=correlation))
    session, base = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
    _assert_cross_exact(base.result, run_cross_currency_lgm(source))
    trade = _change_trade(source.portfolio.trades[0])
    updated = session.update(ChangeSet(0, (TradeChange(trade.trade_id, trade),)))
    assert updated.result[0] is base.result[0]
    _assert_cross_exact(updated.result, run_cross_currency_lgm(updated.snapshot.request))


def test_session_actual_native_calls_only_changed_trade_and_one_net(monkeypatch):
    from ingot.incremental import native_lgm_book, net_exposure
    from ingot import native_lgm_generation
    from tests.unit.numerical.test_lgm_multicurrency_aad import multi_request

    source = multi_request(("USD", "GBP", "EUR"), paths=13)
    old_trade = source.portfolio.trades[0]
    changed = _change_trade(old_trade, .057)
    reference = run_cross_currency_lgm(_portfolio_change(source, changed))
    observed = {"simulate": 0, "swaps": [], "fx": [], "raw_nets": [], "deflated_nets": [], "xva": 0}

    native_simulate = native_lgm_generation.simulate_cross_asset_paths
    native_swap_marks = native_lgm_book.price_lgm_swap_path_marks
    native_fx = native_lgm_book.price_lgm_fx_forward
    native_raw = net_exposure.aggregate_raw_exposures
    native_defl = net_exposure.aggregate_exposures
    native_xva = net_exposure.compute_cva_dva

    def simulate(*args, **kwargs):
        observed["simulate"] += 1
        return native_simulate(*args, **kwargs)

    def swap_marks(bindings):
        observed["swaps"].append(tuple(dict.fromkeys(f.trade_id for f in bindings.cashflows)))
        return native_swap_marks(bindings)

    def fx_marks(trade, *args, **kwargs):
        observed["fx"].append(trade.trade_id)
        return native_fx(trade, *args, **kwargs)

    def raw(*args, **kwargs):
        observed["raw_nets"].append(kwargs.get("netting_sets"))
        return native_raw(*args, **kwargs)

    def deflated(*args, **kwargs):
        observed["deflated_nets"].append(kwargs.get("netting_sets"))
        return native_defl(*args, **kwargs)

    def xva(*args, **kwargs):
        observed["xva"] += 1
        return native_xva(*args, **kwargs)

    monkeypatch.setattr(native_lgm_generation, "simulate_cross_asset_paths", simulate)
    monkeypatch.setattr(native_lgm_book, "price_lgm_swap_path_marks", swap_marks)
    monkeypatch.setattr(native_lgm_book, "price_lgm_fx_forward", fx_marks)
    monkeypatch.setattr(net_exposure, "aggregate_raw_exposures", raw)
    monkeypatch.setattr(net_exposure, "aggregate_exposures", deflated)
    monkeypatch.setattr(net_exposure, "compute_cva_dva", xva)
    session, opened = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
    assert observed["simulate"] == 1
    for key in ("swaps", "fx", "raw_nets", "deflated_nets"):
        observed[key].clear()
    observed["simulate"] = observed["xva"] = 0

    warm = session.update(ChangeSet(0, (TradeChange(changed.trade_id, changed),)))
    _assert_cross_exact(warm.result, reference)
    assert warm.result[0] is opened.result[0]
    assert observed == {
        "simulate": 0, "swaps": [(changed.trade_id,)], "fx": [],
        "raw_nets": [(changed.netting_set,)], "deflated_nets": [(changed.netting_set,)],
        "xva": 1,
    }
    assert _counts(warm)["path_marks"] == (1, len(source.portfolio.trades)-1)
    assert _counts(warm)["exposure_profiles"] == (1, 1)


def test_own_obligor_change_falls_back_and_seeds_new_compatible_generation():
    source = cross_request(paths=11)
    session, base = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
    credit = replace(source.credit, netting_sets=tuple(
        replace(row, own_curve=replace(row.own_curve, obligor="new-own"))
        for row in source.credit.netting_sets))
    updated = session.update(ChangeSet(0, (CreditChange(credit),)))
    _assert_cross_exact(updated.result, run_cross_currency_lgm(updated.snapshot.request))
    assert updated.receipt.execution == "full_fallback"
    assert "own obligor" in updated.receipt.fallback_reason
    assert "native_same_grid_xva_generation" in updated.receipt.retained_artifacts
    assert updated.result[0] is not base.result[0]
    assert any(row.stage == "path_marks" for row in updated.receipt.discarded_stages)

    trade = _change_trade(source.portfolio.trades[0])
    changed = session.update(ChangeSet(1, (TradeChange(trade.trade_id, trade),)))
    assert changed.receipt.execution == "incremental"
    assert changed.result[0] is updated.result[0]
    _assert_cross_exact(changed.result, run_cross_currency_lgm(changed.snapshot.request))


def test_session_block_storage_never_materializes_during_update_validation_or_retention(monkeypatch):
    from ingot.exposure.array_storage import BlockFloat64Array
    from ingot.incremental.audit import immutable_storage_bytes, source_identity

    source, fixing_key = _source_with_historical_fixings(paths=13)
    revised = replace(source, market=replace(source.market, fixings={fixing_key: .049}))
    cold_base = run_cross_currency_lgm(source)
    cold_revised = run_cross_currency_lgm(revised)
    changed_id = source.portfolio.trades[0].trade_id

    def disabled(_self):
        raise AssertionError("the incremental transaction must not materialize a dense block cube")

    with monkeypatch.context() as patch:
        patch.setattr(BlockFloat64Array, "array", property(disabled))
        session, opened = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
        previous_storage = opened.result[1].raw_cube.marks
        previous_deflated = opened.result[1].deflated_cube.values
        assert type(previous_storage) is type(previous_deflated) is BlockFloat64Array

        # All source/stage/receipt validation and retention operate on the
        # immutable row owners; even equality/digest/hash can stay bounded.
        assert opened.result[1] == cold_base[1]
        assert source_identity(opened.result[1]) == source_identity(cold_base[1])
        assert hash(previous_storage) == hash(cold_base[1].raw_cube.marks)
        updated = session.update(ChangeSet(0, (FixingChange(*fixing_key, .049),)))
        assert updated.result[1] == cold_revised[1]
        assert source_identity(updated.result[1]) == source_identity(cold_revised[1])
        assert updated.result[0] is opened.result[0]
        assert _counts(updated)["path_trade_geometry"] == (0, 0)
        assert _counts(updated)["path_marks"] == (1, 3)
        generation = session._committed.artifacts["native_same_grid_xva_generation"]
        raw = updated.result[1].raw_cube.marks
        deflated = updated.result[1].deflated_cube.values
        assert not generation.receipt.dense_materialized
        for i, trade in enumerate(source.portfolio.trades):
            owner = generation.book.marks[trade.trade_id]
            assert raw.rows[i] is owner
            assert immutable_storage_bytes(raw.rows[i], owner) == immutable_storage_bytes(owner)
            unchanged = trade.trade_id != changed_id
            assert (raw.rows[i] is previous_storage.rows[i]) == unchanged
            assert (deflated.rows[i] is previous_deflated.rows[i]) == unchanged
        assert updated.receipt.retained_bytes == immutable_storage_bytes(
            session.result, session._committed.artifacts)
        assert session.update(ChangeSet(1)).result is updated.result

    # Consumers deliberately materialize only after the update. A new
    # immutable ndarray cannot mutate the block or its earlier generation.
    view = updated.result[1].raw_cube.marks.array
    assert view.dtype == np.float64 and not view.flags.writeable
    with pytest.raises(ValueError):
        view.setflags(write=True)
    assert view.tobytes() == cold_revised[1].raw_cube.marks.array.tobytes()
    _assert_cross_exact(updated.result, cold_revised)
    _assert_cross_exact(opened.result, cold_base)


def test_projected_today_fixing_change_is_cold_and_reseeds_historical_capability():
    source, fixing_key = _source_with_historical_fixings(paths=7)
    source = replace(source, settings=replace(source.settings, today_fixing="projected"))
    session, base = IncrementalSession.open(source, adapter=NativeIncrementalAdapter())
    today = (fixing_key[0], source.context.asof)
    updated = session.update(ChangeSet(0, (FixingChange(*today, .04),)))
    assert updated.receipt.execution == "full_fallback"
    assert updated.result[0] is not base.result[0]
    assert "native_same_grid_xva_generation" in updated.receipt.retained_artifacts
    _assert_cross_exact(updated.result, run_cross_currency_lgm(updated.snapshot.request))
    # Historical dates still use actually observed inputs under this policy.
    corrected = session.update(ChangeSet(1, (FixingChange(*fixing_key, .042),)))
    assert corrected.receipt.execution == "incremental"
    assert corrected.result[0] is updated.result[0]
    assert _counts(corrected)["path_trade_geometry"] == (0, 0)
    _assert_cross_exact(corrected.result, run_cross_currency_lgm(corrected.snapshot.request))


def test_legacy_cube_serializers_explicitly_materialize_exact_block_values():
    from ingot.exposure.array_storage import BlockFloat64Array, Float64Array
    from ingot.reports.ore_cube import render_ore_cube_reports, render_ore_serialized_cube

    source = cross_request(paths=7)
    _, exposure, _ = run_cross_currency_lgm(source)
    # The ORE depth-one serializers require values that have already been
    # rounded to native binary32, unlike the ordinary float64 native result.
    native_report_values = exposure.deflated_cube.values.array.astype(np.float32).astype(np.float64)
    dense = replace(exposure.deflated_cube, values=Float64Array.from_values(
        native_report_values, native_report_values.shape, name="native report reference"))
    rows = tuple(Float64Array.from_values(row.T, row.T.shape, name="native report row")
                 for row in native_report_values)
    block = replace(dense, values=BlockFloat64Array.from_rows(rows, transpose_rows=True))
    assert block.values.array.tobytes() == dense.values.array.tobytes()
    assert render_ore_cube_reports(block, exposure.assignments) == render_ore_cube_reports(
        dense, exposure.assignments)
    xml = "<Simulation />"
    assert render_ore_serialized_cube(block, scenario_generator_xml=xml) == (
        render_ore_serialized_cube(dense, scenario_generator_xml=xml))
