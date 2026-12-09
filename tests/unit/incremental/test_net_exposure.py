"""Exact changed-net reductions of genuine native same-grid marks."""
from dataclasses import replace

import pytest

from ingot.domain.analytics_request import Portfolio
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.domain.trades import FXForward
from ingot.exposure.kernels import aggregate_raw_exposures, aggregate_exposures
from ingot.incremental import net_exposure as incremental
from ingot.incremental.native_lgm_book import (
    prepare_same_grid_trade_marks, update_same_grid_trade_marks,
)
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.incremental.test_credit_xva import _request


def _prepare(request):
    book = prepare_same_grid_trade_marks(request)
    return incremental.prepare_netting_xva(book)


def _update(previous, request, **kwargs):
    book = update_same_grid_trade_marks(previous.book, request)
    return incremental.update_netting_xva(previous, book, **kwargs)


def _assert_cold(generation):
    paths, exposure, xva = run_cross_currency_lgm(generation.request)
    actual = generation.exposure
    assert paths.identity == generation.paths.identity
    assert paths.array_fingerprint == generation.paths.array_fingerprint
    assert actual.raw_cube.marks.array.tobytes() == exposure.raw_cube.marks.array.tobytes()
    assert actual.deflated_cube.values.array.tobytes() == exposure.deflated_cube.values.array.tobytes()
    assert actual == exposure
    assert tuple(actual.profiles) == tuple(exposure.profiles)
    assert tuple(actual.deflated_profiles) == tuple(exposure.deflated_profiles)
    assert xva == generation.xva
    assert tuple(xva.by_netting_set) == tuple(generation.xva.by_netting_set)


def _counts(monkeypatch):
    called = {"raw": [], "deflated": [], "credit": []}
    for name, attribute in (("raw", "aggregate_raw_exposures"),
                            ("deflated", "aggregate_exposures")):
        original = getattr(incremental, attribute)
        def wrapped(*args, _name=name, _original=original, **kwargs):
            result = _original(*args, **kwargs)
            called[_name].append(tuple(result))
            return result
        monkeypatch.setattr(incremental, attribute, wrapped)
    original = incremental.compute_cva_dva
    def wrapped_credit(*args, **kwargs):
        result = original(*args, **kwargs)
        called["credit"].append(args[1].provenance)
        return result
    monkeypatch.setattr(incremental, "compute_cva_dva", wrapped_credit)
    return called


def _replace_trade(request, trade_id, new_trade):
    return replace(request, portfolio=Portfolio(trades=tuple(
        new_trade if t.trade_id == trade_id else t for t in request.portfolio.trades
    )))


def _credit_changes(request, **changes):
    return replace(request, credit=NativeCreditConfiguration(netting_sets=tuple(
        replace(row, **changes.get(row.netting_set, {})) for row in request.credit.netting_sets
    )))


def test_one_trade_change_rebuilds_only_affected_net_and_one_deflated_row(monkeypatch):
    request = _request(paths=64)
    before = _prepare(request)
    _assert_cold(before)
    called = _counts(monkeypatch)
    trade = next(t for t in request.portfolio.trades if isinstance(t, FXForward)
                 and t.netting_set == "net")
    changed = replace(trade, bought_amount=trade.bought_amount * 1.2)
    result = _update(before, _replace_trade(request, trade.trade_id, changed))
    assert result.paths is before.paths
    receipt = result.receipt
    assert receipt.path_source_digest == before.receipt.path_source_digest == result.book.path_source_digest
    assert receipt.deflated_trade_ids == (trade.trade_id,)
    assert len(receipt.reused_deflated_trade_ids) == len(request.portfolio.trades) - 1
    assert receipt.reaggregated_netting_sets == receipt.reintegrated_netting_sets == ("net",)
    assert receipt.reused_netting_sets == receipt.reused_credit_netting_sets == ("second",)
    assert receipt.cube_rebuilt and receipt.cube_payload_bytes == result.book.marks[trade.trade_id].nbytes
    assert receipt.cube_workspace_bytes >= receipt.cube_payload_bytes
    assert not receipt.dense_materialized
    assert receipt.cube_retained_bytes == 2 * sum(row.nbytes for row in result.book.marks.values())
    old_raw, old_deflated = before.exposure.raw_cube.marks, before.exposure.deflated_cube.values
    raw, deflated = result.exposure.raw_cube.marks, result.exposure.deflated_cube.values
    for i, key in enumerate(result.book.marks):
        assert raw.row_owner(i) is result.book.marks[key]
        if key == trade.trade_id:
            assert raw.row_owner(i) is not old_raw.row_owner(i)
            assert deflated.row_owner(i) is not old_deflated.row_owner(i)
        else:
            assert raw.row_owner(i) is old_raw.row_owner(i)
            assert deflated.row_owner(i) is old_deflated.row_owner(i)
    assert called["raw"] == called["deflated"] == [("net",)]
    assert len(called["credit"]) == 1 and called["credit"][0].startswith("native:net;")
    assert result.exposure.profiles["second"] is before.exposure.profiles["second"]
    assert result.exposure.deflated_profiles["second"] is before.exposure.deflated_profiles["second"]
    assert result.xva.by_netting_set["second"] is before.xva.by_netting_set["second"]
    _assert_cold(result)


def test_credit_only_reuses_entire_exposure_and_quantile_only_skips_credit(monkeypatch):
    before = _prepare(_request(paths=64))
    called = _counts(monkeypatch)
    request = _credit_changes(before.request, net={"counterparty_recovery": .2})
    changed = _update(before, request)
    assert changed.exposure is before.exposure
    assert changed.paths is before.paths
    assert not changed.receipt.cube_rebuilt
    assert changed.receipt.deflated_trade_ids == changed.receipt.reaggregated_netting_sets == ()
    assert changed.receipt.reintegrated_netting_sets == ("net",)
    assert changed.xva.by_netting_set["second"] is before.xva.by_netting_set["second"]
    assert called["raw"] == called["deflated"] == []
    assert len(called["credit"]) == 1
    _assert_cold(changed)

    quantile_request = replace(changed.request,
        scenario=replace(changed.request.scenario, pfe_quantile=.5))
    quantile = _update(changed, quantile_request)
    assert quantile.receipt.reaggregated_netting_sets == ("net", "second")
    assert quantile.receipt.reintegrated_netting_sets == ()
    assert quantile.xva is changed.xva
    assert quantile.exposure.raw_cube is changed.exposure.raw_cube
    assert quantile.exposure.deflated_cube is changed.exposure.deflated_cube
    assert quantile.exposure.profiles["net"].pfe != changed.exposure.profiles["net"].pfe
    assert called["raw"] == called["deflated"] == [("net", "second")]
    assert len(called["credit"]) == 1
    _assert_cold(quantile)


def test_net_move_combined_credit_change_add_delete_and_restore():
    request = _request(paths=64)
    base = _prepare(request)
    first, second = request.credit.netting_sets
    # Move an existing position between legal nets without changing economics.
    trade = next(t for t in request.portfolio.trades if isinstance(t, FXForward)
                 and t.netting_set == "net")
    moved_trade = replace(trade, netting_set="second", counterparty=second.counterparty)
    moved_request = _replace_trade(request, trade.trade_id, moved_trade)
    moved_request = _credit_changes(moved_request, second={"own_recovery": .2})
    moved = _update(base, moved_request)
    assert moved.receipt.reaggregated_netting_sets == ("net", "second")
    assert moved.receipt.reintegrated_netting_sets == ("net", "second")
    assert moved.receipt.deflated_trade_ids == ()
    assert moved.exposure.raw_cube is base.exposure.raw_cube
    assert moved.exposure.deflated_cube is base.exposure.deflated_cube
    _assert_cold(moved)

    # An added trade at an already-existing contractual maturity; new
    # counterparty/net needs its own explicit static credit configuration.
    new_counterparty = "third-counterparty"
    third = replace(first, netting_set="third", counterparty=new_counterparty,
                    counterparty_curve=replace(first.counterparty_curve, obligor=new_counterparty))
    added_trade = replace(trade, trade_id="new-third-net-fx",
                          counterparty=new_counterparty, netting_set="third")
    added_request = replace(moved.request,
        portfolio=Portfolio(trades=moved.request.portfolio.trades + (added_trade,)),
        credit=NativeCreditConfiguration(netting_sets=(moved.request.credit.netting_sets + (third,))))
    added = _update(moved, added_request)
    assert added.receipt.reaggregated_netting_sets == ("third",)
    assert added.receipt.reintegrated_netting_sets == ("third",)
    assert added.receipt.deflated_trade_ids == ("new-third-net-fx",)
    assert added.exposure.profiles["net"] is moved.exposure.profiles["net"]
    assert added.xva.by_netting_set["second"] is moved.xva.by_netting_set["second"]
    _assert_cold(added)

    deleted = _update(added, moved.request)
    assert deleted.receipt.removed_netting_sets == ("third",)
    assert deleted.receipt.reaggregated_netting_sets == deleted.receipt.reintegrated_netting_sets == ()
    assert deleted.receipt.deflated_trade_ids == ()
    assert deleted.exposure == moved.exposure and deleted.xva == moved.xva
    _assert_cold(deleted)
    restored = _update(deleted, request)
    assert restored.exposure == base.exposure and restored.xva == base.xva
    _assert_cold(restored)


def test_near_offset_membership_order_and_repeated_restoration_exact():
    request = _request(paths=128)
    original = next(t for t in request.portfolio.trades if isinstance(t, FXForward)
                    and t.netting_set == "net")
    # Two almost perfectly offsetting gross positions several orders of
    # magnitude larger than the ordinary book. Keep native trade row order.
    huge = replace(original, trade_id="huge-long",
                   bought_amount=original.bought_amount * 1e6,
                   sold_amount=original.sold_amount * 1e6)
    offset = replace(huge, trade_id="huge-short", bought_currency=huge.sold_currency,
                     sold_currency=huge.bought_currency, bought_amount=huge.sold_amount,
                     sold_amount=huge.bought_amount)
    request = replace(request, portfolio=Portfolio(
        trades=(huge, *request.portfolio.trades, offset)))
    base = _prepare(request)
    _assert_cold(base)
    current = base
    directions = []
    for factor in (1.00001, .99999, 1., 1.000000001, 1.):
        bumped = replace(huge, bought_amount=huge.bought_amount * factor)
        proposed = _replace_trade(request, huge.trade_id, bumped)
        current = _update(current, proposed)
        _assert_cold(current)
        assert current.receipt.reaggregated_netting_sets == ("net",)
        assert current.exposure.profiles["second"] is base.exposure.profiles["second"]
        ids = [i for i, key in enumerate(current.exposure.assignments.netting_sets)
               if key == "net"]
        directions.append(sum(float(current.exposure.raw_cube.marks.array[i, 0, 0])
                              for i in ids))
    assert directions[0] > 0 > directions[1]
    assert current.exposure.raw_cube.marks.array.tobytes() == base.exposure.raw_cube.marks.array.tobytes()
    assert current.exposure.deflated_cube.values.array.tobytes() == base.exposure.deflated_cube.values.array.tobytes()
    assert current.exposure == base.exposure and current.xva == base.xva

    # Reordering within a net potentially changes floating-point sum order;
    # do not reuse its profiles just because the membership set is equal.
    reordered_request = replace(request, portfolio=Portfolio(trades=(offset, *request.portfolio.trades[1:-1], huge)))
    reordered = _update(current, reordered_request)
    assert reordered.receipt.reaggregated_netting_sets == ("net",)
    assert reordered.receipt.deflated_trade_ids == ()
    assert reordered.receipt.cube_rebuilt and reordered.receipt.cube_payload_bytes == 0
    assert not reordered.receipt.dense_materialized
    old_positions = {key: i for i, key in enumerate(current.book.marks)}
    for i, key in enumerate(reordered.book.marks):
        assert reordered.exposure.raw_cube.marks.row_owner(i) is current.book.marks[key]
        assert reordered.exposure.deflated_cube.values.row_owner(i) is (
            current.exposure.deflated_cube.values.row_owner(old_positions[key]))
    assert reordered.exposure.profiles["second"] is base.exposure.profiles["second"]
    _assert_cold(reordered)


def test_incompatible_path_and_memory_cap_fail_without_mutating_old_generation():
    request = _request(paths=64)
    base = _prepare(request)
    another = prepare_same_grid_trade_marks(replace(request,
        scenario=replace(request.scenario, seed=request.scenario.seed+1)))
    with pytest.raises(incremental.NettingReaggregationIncompatible, match="exact original path owner"):
        incremental.update_netting_xva(base, another)
    with pytest.raises(TypeError, match="trusted native same-grid mark generation"):
        incremental.prepare_netting_xva((base.paths, base.exposure))
    with pytest.raises(TypeError, match="must be prepared"):
        replace(base, exposure=base.exposure)

    trade = next(t for t in request.portfolio.trades if isinstance(t, FXForward))
    proposed = _replace_trade(request, trade.trade_id, replace(trade, bought_amount=trade.bought_amount * 2.))
    book = update_same_grid_trade_marks(base.book, proposed)
    raw_bytes = base.exposure.raw_cube.marks.array.tobytes()
    with pytest.raises(incremental.NettingReaggregationIncompatible, match="workspace budget"):
        incremental.update_netting_xva(base, book, max_cube_bytes=1)
    assert base.exposure.raw_cube.marks.array.tobytes() == raw_bytes
    assert incremental.update_netting_xva(base, base.book, max_cube_bytes=0) is base
    with pytest.raises(ValueError, match="nonnegative integer"):
        incremental.update_netting_xva(base, base.book, max_cube_bytes=-1)
    updated = incremental.update_netting_xva(base, book)
    _assert_cold(updated)
    with pytest.raises(ValueError):
        updated.exposure.raw_cube.marks.array[0, 0, 0] = 0.


def test_failed_second_net_credit_integration_rolls_back(monkeypatch):
    request = _request(paths=64)
    base = _prepare(request)
    proposed_request = _credit_changes(request, net={"counterparty_recovery": .2},
                                      second={"own_recovery": .2})
    book = update_same_grid_trade_marks(base.book, proposed_request)
    before = base.xva, base.receipt, base.exposure
    original = incremental.compute_cva_dva
    count = 0
    def fail(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("second-net failure")
        return original(*args, **kwargs)
    with monkeypatch.context() as context:
        context.setattr(incremental, "compute_cva_dva", fail)
        with pytest.raises(RuntimeError, match="second-net failure"):
            incremental.update_netting_xva(base, book)
    assert count == 2
    assert base.xva is before[0] and base.receipt is before[1] and base.exposure is before[2]
    result = incremental.update_netting_xva(base, book)
    _assert_cold(result)


def test_selected_native_aggregation_uses_same_kernel_and_rejects_unknown_nets():
    base = _prepare(_request(paths=32))
    exposure = base.exposure
    for kernel, cube, all_profiles in (
        (aggregate_raw_exposures, exposure.raw_cube, exposure.profiles),
        (aggregate_exposures, exposure.deflated_cube, exposure.deflated_profiles),
    ):
        selected = kernel(cube, exposure.assignments,
                          quantile=base.request.scenario.pfe_quantile, netting_sets=("second",))
        assert selected == {"second": all_profiles["second"]}
        for invalid in (("absent",), ("net", "net")):
            with pytest.raises(ValueError, match="selected nets"):
                kernel(cube, exposure.assignments, netting_sets=invalid)


def test_bad_credit_coverage_own_obligor_change_and_calendar_drift():
    import QuantLib as ql
    from ingot.conventions.calendars import resolve_calendar

    request = _request(paths=64)
    base = _prepare(request)
    first, second = request.credit.netting_sets
    missing = replace(request, credit=NativeCreditConfiguration(netting_sets=(first,)))
    with pytest.raises(ValueError, match="cover each portfolio netting set exactly"):
        # Mark generation has no XVA role and may carry otherwise invalid
        # credit until the complete proposed net is validated.
        book = update_same_grid_trade_marks(base.book, missing)
        incremental.update_netting_xva(base, book)
    wrong_own = replace(first, own_curve=replace(first.own_curve, obligor="other-own"))
    another_credit = replace(request,
        credit=NativeCreditConfiguration(netting_sets=(wrong_own, second)))
    book = update_same_grid_trade_marks(base.book, another_credit)
    with pytest.raises(incremental.NettingReaggregationIncompatible, match="own obligor"):
        incremental.update_netting_xva(base, book)

    changed = _credit_changes(request, net={"counterparty_recovery": .3})
    proposed = update_same_grid_trade_marks(base.book, changed)
    calendar = resolve_calendar(request.portfolio.trades[0].legs[0].calendar)
    holiday = ql.Date(2, 4, 2025)
    assert calendar.isBusinessDay(holiday) and holiday not in calendar.removedHolidays()
    calendar.addHoliday(holiday)
    try:
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            incremental.update_netting_xva(base, proposed)
    finally:
        calendar.removeHoliday(holiday)
    _assert_cold(incremental.update_netting_xva(base, proposed))


def test_all_mark_changes_use_full_native_reaggregation_on_same_grid():
    from ingot.domain.trades import Swap

    request = _request(paths=32)
    base = _prepare(request)
    all_changed = []
    for trade in request.portfolio.trades:
        if isinstance(trade, Swap):
            all_changed.append(replace(trade, legs=tuple(
                replace(leg, notional=leg.notional * 1.5) for leg in trade.legs)))
        else:
            all_changed.append(replace(trade, bought_amount=trade.bought_amount * 1.5))
    proposed = replace(request, portfolio=Portfolio(trades=tuple(all_changed)))
    result = _update(base, proposed)
    assert result.paths is base.paths
    assert result.receipt.deflated_trade_ids == tuple(t.trade_id for t in all_changed)
    assert result.receipt.reused_deflated_trade_ids == ()
    assert result.receipt.reaggregated_netting_sets == ("net", "second")
    assert result.receipt.reused_netting_sets == ()
    _assert_cold(result)
