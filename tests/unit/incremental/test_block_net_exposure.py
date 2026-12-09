"""Prove row-backed updates never materialize, with independent scalar netting."""
from dataclasses import replace
from datetime import timedelta
from math import floor
from struct import calcsize
from sys import getsizeof

import numpy as np
import pytest

from ingot.domain.analytics_request import Portfolio
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.domain.trades import FXForward
from ingot.exposure.array_storage import BlockFloat64Array
from ingot.exposure.aggregation import float64_net_workspace_bytes
from ingot.incremental import net_exposure as incremental
from ingot.incremental.audit import immutable_storage_bytes
from ingot.incremental.native_lgm_book import update_same_grid_trade_marks
from ingot.native_cross_currency import run_cross_currency_lgm
from tests.unit.incremental.test_net_exposure import (
    _assert_cold, _credit_changes, _prepare, _replace_trade, _update,
)
from tests.unit.incremental.test_credit_xva import _request


def _independent_net_profiles(cube, assignments, quantile):
    """Original scalar economics, independent from shared exposure kernels."""
    values = cube.marks.array if hasattr(cube, "marks") else cube.values.array
    paths, dates = values.shape[1:]
    rank = floor(quantile * (paths - 1) + .5)
    result = {}
    for net in dict.fromkeys(assignments.netting_sets):
        indices = [i for i, key in enumerate(assignments.netting_sets) if key == net]
        epe, ene, pfe = [], [], []
        for d in range(dates):
            marks = [sum(float(values[i,p,d]) for i in indices) for p in range(paths)]
            epe.append(sum(max(x, 0.) for x in marks) / paths)
            ene.append(sum(max(-x, 0.) for x in marks) / paths)
            pfe.append(max(sorted(marks)[rank], 0.))
        result[net] = tuple(epe), tuple(ene), tuple(pfe)
    return result


def test_block_publication_validation_and_exact_late_update_never_assemble_dense(monkeypatch):
    # Give one unaffected net enough gross positions that the changed net's
    # actual workspace fits well below the total logical cube payload.
    request = _request(paths=64)
    trade = next(t for t in request.portfolio.trades if isinstance(t, FXForward)
                 and t.netting_set == "net")
    unaffected = next(t for t in request.portfolio.trades if isinstance(t, FXForward)
                      and t.netting_set == "second")
    extra = tuple(replace(unaffected, trade_id=f"unchanged-{i}",
                          bought_amount=unaffected.bought_amount * (1. + i/100.))
                  for i in range(36))
    request = replace(request, portfolio=Portfolio(trades=request.portfolio.trades + extra))

    def prohibited(_):
        raise AssertionError("incremental code requested a full dense block materialization")

    with monkeypatch.context() as guard:
        guard.setattr(BlockFloat64Array, "array", property(prohibited))
        before = _prepare(request)
        assert all(before.exposure.raw_cube.marks.row_owner(i) is row
                   for i, row in enumerate(before.book.marks.values()))
        assert immutable_storage_bytes(before) > before.receipt.cube_retained_bytes
        original_bytes = before.exposure.deflated_cube.values.row_owner(0).array.tobytes()
        changed = replace(trade, bought_amount=trade.bought_amount * 1.001)
        proposed = _replace_trade(request, trade.trade_id, changed)
        book = update_same_grid_trade_marks(before.book, proposed)
        result = incremental.update_netting_xva(before, book)
        budget = result.receipt.cube_workspace_bytes
        assert budget < before.receipt.cube_retained_bytes
        with pytest.raises(incremental.NettingReaggregationIncompatible, match="workspace budget"):
            incremental.update_netting_xva(before, book, max_cube_bytes=budget - 1)
        bounded = incremental.update_netting_xva(before, book, max_cube_bytes=budget)
        assert immutable_storage_bytes(before, bounded) < (
            immutable_storage_bytes(before) + immutable_storage_bytes(bounded))
        assert before.exposure.deflated_cube.values.row_owner(0).array.tobytes() == original_bytes
        assert result.exposure == bounded.exposure and result.xva == bounded.xva
        # Explicitly exercise prior validation and a later credit-only
        # generation with a strict zero new cube workspace budget.
        later = _update(bounded, _credit_changes(proposed, net={"counterparty_recovery": .3}),
                        max_cube_bytes=0)
        assert later.exposure is bounded.exposure
        assert later.receipt.cube_workspace_bytes == later.receipt.cube_payload_bytes == 0
        assert hash(later.exposure.raw_cube.marks) == hash(result.exposure.raw_cube.marks)
        # Compare directly to independent ordinary repricing without
        # allowing equality/hash/validation to materialize the block owner.
        paths, cold, cold_xva = run_cross_currency_lgm(later.request)
        assert paths.identity == later.paths.identity
        assert later.exposure == cold and later.xva == cold_xva
        for cube, profiles in ((cold.raw_cube, later.exposure.profiles),
                               (cold.deflated_cube, later.exposure.deflated_profiles)):
            manual = _independent_net_profiles(cube, cold.assignments, later.request.scenario.pfe_quantile)
            assert {key: (p.epe, p.ene, p.pfe) for key, p in profiles.items()} == manual
    _assert_cold(later)
    assert later.exposure.raw_cube.marks.array.flags.c_contiguous
    assert later.exposure.deflated_cube.values.array.flags.writeable is False


def test_many_small_affected_nets_reserve_all_numeric_profiles(monkeypatch):
    # A quantile-only change keeps marks/deflation intact but reaggregates
    # every legal net. At one path, retained date profiles (not path/cube
    # scratch) dominate the 100-net, 243-date incremental workspace.
    request = _request(paths=1)
    seed_grid = _prepare(request).paths.grid.calendar_dates
    observations = set(seed_grid)
    day = seed_grid[0]
    while len(observations) < 243:
        day += timedelta(days=1)
        observations.add(day)
    assert day <= seed_grid[-1]
    request = replace(request, scenario=replace(request.scenario, observation_dates=tuple(sorted(observations))))
    template = request.credit.netting_sets[0]
    forward = next(t for t in request.portfolio.trades if isinstance(t, FXForward))
    extra_nets = tuple(replace(template, netting_set=f"small-net-{i}") for i in range(98))
    extra_trades = tuple(replace(forward, trade_id=f"small-fx-{i}", netting_set=net.netting_set)
                         for i, net in enumerate(extra_nets))
    request = replace(request, portfolio=Portfolio(trades=request.portfolio.trades + extra_trades),
                      credit=NativeCreditConfiguration(netting_sets=request.credit.netting_sets + extra_nets))
    before = _prepare(request)
    proposed = replace(request, scenario=replace(request.scenario, pfe_quantile=.5))
    book = update_same_grid_trade_marks(before.book, proposed)
    ndates = len(book.paths.grid.calendar_dates)
    npaths = len(book.paths.path_ids)
    group_sizes = {key: len([t for t in request.portfolio.trades if t.netting_set == key])
                   for key in before.exposure.profiles}
    count = len(group_sizes)
    assert (count, npaths, ndates) == (100, 1, 243)
    # Independent reproduction of the former budget: it allowed both
    # tuple outputs and one net's scratch, while omitting all other arrays.
    former_budget = (2 * count * 3 * (getsizeof(()) + ndates * (getsizeof(0.) + calcsize("P")))
                     + max(float64_net_workspace_bytes(n, npaths, ndates) for n in group_sizes.values()))
    retained_numeric_bytes = count * 3 * getsizeof(np.empty(ndates, dtype=np.float64))

    def prohibited(_):
        raise AssertionError("profile aggregation requested dense block materialization")

    with monkeypatch.context() as guard:
        guard.setattr(BlockFloat64Array, "array", property(prohibited))
        with pytest.raises(incremental.NettingReaggregationIncompatible, match="workspace budget"):
            incremental.update_netting_xva(before, book, max_cube_bytes=former_budget)
        result = incremental.update_netting_xva(before, book)
        budget = result.receipt.cube_workspace_bytes
        assert budget >= former_budget + retained_numeric_bytes
        assert len(result.receipt.reaggregated_netting_sets) == count
        assert result.receipt.cube_payload_bytes == 0
        assert result.exposure.raw_cube is before.exposure.raw_cube
        assert result.exposure.deflated_cube is before.exposure.deflated_cube
        with pytest.raises(incremental.NettingReaggregationIncompatible, match="workspace budget"):
            incremental.update_netting_xva(before, book, max_cube_bytes=budget - 1)
        accepted = incremental.update_netting_xva(before, book, max_cube_bytes=budget)
        assert accepted.exposure == result.exposure
        assert accepted.xva == result.xva
    _assert_cold(accepted)
