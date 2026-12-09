"""Exact same-grid source decisions and independently cold-valued trade marks."""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql

from ingot.domain.trades import Swap, FXForward
from ingot.incremental import native_lgm_book as book
from ingot.incremental.audit import immutable_storage_bytes, source_identity
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.native_scenarios import compile_native_swap_cashflows
from ingot import Portfolio
from tests.unit.numerical.test_lgm_multicurrency_aad import multi_request


def _request(paths=8):
    request = multi_request(paths=paths)
    # Session input is a canonical typed immutable Python value, not a numpy
    # scalar model configuration. Preserve all actual correlation values.
    model = replace(request.model, correlation=tuple(tuple(float(v) for v in row)
                                                    for row in request.model.correlation))
    return replace(request, model=model)


def _trade(request, tid):
    return next(t for t in request.portfolio.trades if t.trade_id == tid)


def _replace_trade(request, trade):
    return replace(request, portfolio=Portfolio(tuple(trade if t.trade_id == trade.trade_id else t
                                                     for t in request.portfolio.trades)))


def _assert_cold(request, state):
    paths, exposure, _xva = run_cross_currency_lgm(request)
    assert state.request == request and state.source_digest == source_identity(request)
    assert paths.identity == state.paths.identity
    assert paths.grid == state.paths.grid
    assert paths.array_fingerprint == state.paths.array_fingerprint
    assert paths.model_spec_fingerprint == state.paths.model_spec_fingerprint
    assert paths.curve_fingerprints == state.paths.curve_fingerprints
    assert tuple(state.marks) == exposure.raw_cube.trade_ids
    for i, tid in enumerate(state.marks):
        np.testing.assert_array_equal(state.marks[tid].array.T, exposure.raw_cube.marks[i])
    assert immutable_storage_bytes(state) >= state.raw_mark_bytes


def _spy(monkeypatch):
    from ingot import native_lgm_generation as generation
    counts = {"simulation":0, "swap":[], "fx":[], "compile":0}
    original = generation.simulate_cross_asset_paths
    original_swap = book.price_lgm_swap_path_marks
    original_fx = book.price_lgm_fx_forward
    original_compile = book.prepare_cross_currency_source

    def simulate(*args, **kwargs):
        counts["simulation"] += 1
        return original(*args, **kwargs)

    def swap(bindings):
        counts["swap"].extend(dict.fromkeys(row.trade_id for row in bindings.cashflows))
        return original_swap(bindings)

    def fx(trade, *args, **kwargs):
        counts["fx"].append(trade.trade_id)
        return original_fx(trade, *args, **kwargs)

    def compile(*args, **kwargs):
        counts["compile"] += 1
        return original_compile(*args, **kwargs)

    monkeypatch.setattr(generation, "simulate_cross_asset_paths", simulate)
    monkeypatch.setattr(book, "price_lgm_swap_path_marks", swap)
    monkeypatch.setattr(book, "price_lgm_fx_forward", fx)
    monkeypatch.setattr(book, "prepare_cross_currency_source", compile)
    return counts


def test_seeded_trade_edits_reuse_only_exactly_unchanged_rows_and_no_new_paths(monkeypatch):
    counts = _spy(monkeypatch)
    rng = np.random.default_rng(1209)
    original = _request()
    request = original
    base = book.prepare_same_grid_trade_marks(request)
    assert counts["simulation"] == counts["compile"] == 1
    assert base.repriced_trade_ids == tuple(t.trade_id for t in request.portfolio.trades)
    assert base.geometry_compiled_trade_ids == ("swap-USD", "swap-GBP", "swap-EUR")
    _assert_cold(request, base)

    def step(req, previous, changed, *, compiled=True):
        counts.update(simulation=0, swap=[], fx=[], compile=0)
        result = book.update_same_grid_trade_marks(previous, req)
        assert result.paths is base.paths and result.paths_reused
        assert counts["simulation"] == 0 and counts["compile"] == int(compiled)
        assert tuple(result.repriced_trade_ids) == changed
        assert set(counts["swap"] + counts["fx"]) == set(changed)
        assert len(counts["swap"] + counts["fx"]) == len(changed)
        assert result.geometry_compiled_trade_ids == (tuple(t.trade_id for t in req.portfolio.trades
                                                          if isinstance(t, Swap)) if compiled else ())
        assert all(result.marks[tid] is previous.marks[tid] for tid in result.reused_trade_ids)
        _assert_cold(req, result)
        return result

    state = step(request, base, (), compiled=False)
    amended = _trade(request, "swap-GBP")
    request = _replace_trade(request, replace(amended, legs=tuple(
        replace(leg, notional=leg.notional * (1. + float(rng.uniform(.01, .02)))) for leg in amended.legs)))
    state = step(request, state, ("swap-GBP",))
    forward = _trade(request, "cross-foreign")
    request = _replace_trade(request, replace(forward, bought_amount=forward.bought_amount*1.01))
    state = step(request, state, ("cross-foreign",))
    duplicate = replace(_trade(request, "swap-USD"), trade_id="offset", legs=tuple(
        replace(leg, payer=not leg.payer, notional=leg.notional*.999999999) for leg in _trade(request,"swap-USD").legs))
    request = replace(request, portfolio=Portfolio((*request.portfolio.trades, duplicate)))
    state = step(request, state, ("offset",))
    request = _replace_trade(request, replace(duplicate, netting_set="other"))
    state = step(request, state, (), compiled=False)
    # Credit/PFE and canonical reorder never touch any mark kernel or compiler.
    credit = replace(request.credit, netting_sets=(replace(request.credit.netting_sets[0], own_recovery=.27),
                                                   *request.credit.netting_sets[1:]))
    request = replace(request, credit=credit, scenario=replace(request.scenario, pfe_quantile=.80),
                      portfolio=Portfolio(tuple(reversed(request.portfolio.trades))))
    state = step(request, state, (), compiled=False)
    request = replace(request, portfolio=Portfolio(tuple(t for t in request.portfolio.trades if t.trade_id!="offset")))
    state = step(request, state, ())
    assert state.deleted_trade_ids == ("offset",) and "offset" not in state.marks
    # Restored economic source has exact original marks, independent of the
    # edit order (there is no portfolio arithmetic increment drift).
    state = step(original, state, ("swap-GBP", "cross-foreign"))
    for tid in base.marks:
        assert state.marks[tid] == base.marks[tid]
    with pytest.raises(TypeError):
        state.marks["other"] = state.marks["swap-USD"]
    with pytest.raises(ValueError):
        state.marks["swap-USD"].array.setflags(write=True)
    malformed_view = state.marks["swap-USD"].array
    malformed_view.shape = (malformed_view.size,)
    assert state.marks["swap-USD"].shape == (len(base.paths.grid.calendar_dates), original.scenario.path_count)
    with pytest.raises(TypeError):
        book.SameGridMarkGeneration(request=original)


def test_exact_event_owner_add_remove_and_role_change_require_new_paths(monkeypatch):
    counts = _spy(monkeypatch)
    req = _request()
    base = book.prepare_same_grid_trade_marks(req)
    forward = _trade(req, "fx-GBP")
    # Shared owner at an already existing payment date, then remove one owner.
    clone = replace(forward, trade_id="same-date-fx", bought_amount=forward.bought_amount*.9)
    with_clone = replace(req, portfolio=Portfolio((*req.portfolio.trades, clone)))
    added = book.update_same_grid_trade_marks(base, with_clone)
    assert added.paths is base.paths and added.repriced_trade_ids == (clone.trade_id,)
    retained = replace(with_clone, portfolio=Portfolio(tuple(t for t in with_clone.portfolio.trades if t!=forward)))
    selected = book.update_same_grid_trade_marks(added, retained)
    assert selected.paths is base.paths and selected.deleted_trade_ids == (forward.trade_id,)
    assert not selected.repriced_trade_ids
    _assert_cold(retained, selected)
    # Delete the LAST owner of that non-observation payment date.
    assert forward.maturity not in req.scenario.observation_dates
    removed = replace(retained, portfolio=Portfolio(tuple(t for t in retained.portfolio.trades if t!=clone)))
    counts.update(simulation=0, swap=[], fx=[], compile=0)
    with pytest.raises(book.SameGridIncompatible, match="compiled fixing/payment grid") as exc:
        book.update_same_grid_trade_marks(selected, removed)
    assert exc.value.geometry_compiled_trade_ids == ("swap-USD", "swap-GBP", "swap-EUR")
    assert not counts["simulation"] and not counts["swap"] and not counts["fx"]
    cold = book.prepare_same_grid_trade_marks(removed)
    assert cold.paths.identity != base.paths.identity
    assert forward.maturity not in cold.paths.grid.calendar_dates
    _assert_cold(removed, cold)
    # Add a truly new event with the same seed, count, model and curves.
    new_date = next(forward.maturity+timedelta(days=i) for i in range(1,10)
                    if forward.maturity+timedelta(days=i) not in base.paths.grid.calendar_dates)
    shifted = _replace_trade(req, replace(forward, maturity=new_date))
    with pytest.raises(book.SameGridIncompatible, match="compiled fixing/payment grid"):
        book.update_same_grid_trade_marks(base, shifted)
    shifted_fresh = book.prepare_same_grid_trade_marks(shifted)
    assert shifted_fresh.paths.identity != base.paths.identity
    assert shifted_fresh.paths.array_fingerprint != base.paths.array_fingerprint
    _assert_cold(shifted, shifted_fresh)
    # Preserve every former payment/fixing date as an explicit observation.
    # Removing the sole USD floating role STILL cannot keep old path identity.
    explicit = replace(req, scenario=replace(req.scenario, observation_dates=base.paths.grid.calendar_dates))
    explicit_state = book.prepare_same_grid_trade_marks(explicit)
    without_role = replace(explicit, portfolio=Portfolio(tuple(t for t in explicit.portfolio.trades
                                                               if t.trade_id!="swap-USD")))
    with pytest.raises(book.SameGridIncompatible, match="projection roles"):
        book.update_same_grid_trade_marks(explicit_state, without_role)
    role_fresh = book.prepare_same_grid_trade_marks(without_role)
    assert explicit_state.paths.grid == role_fresh.paths.grid
    assert explicit_state.paths.identity != role_fresh.paths.identity
    _assert_cold(without_role, role_fresh)


def test_historical_fixing_values_are_actual_trade_mark_dependencies_not_path_inputs(monkeypatch):
    counts = _spy(monkeypatch)
    req = _request()
    original = _trade(req, "swap-GBP")
    historic = replace(original, legs=tuple(replace(leg, start=date(2024,1,4)) for leg in original.legs))
    same = replace(historic, trade_id="same-fixing", netting_set="net")
    req = _replace_trade(req, historic)
    req = replace(req, portfolio=Portfolio((*req.portfolio.trades, same)))
    flows = compile_native_swap_cashflows((historic,),req.settings,req.market.index_conventions)
    fixing_keys = {(flow.index, flow.fixing_date) for flow in flows if flow.index is not None
                   and flow.fixing_date <= req.context.asof < flow.pay_date}
    assert fixing_keys
    history = {key:.037 for key in fixing_keys}
    req = replace(req, market=replace(req.market, fixings=history))
    state = book.prepare_same_grid_trade_marks(req)
    _assert_cold(req,state)
    key = sorted(fixing_keys)[0]
    changed = replace(req, market=replace(req.market, fixings={**history,key:.043}))
    counts.update(simulation=0,swap=[],fx=[],compile=0)
    updated = book.update_same_grid_trade_marks(state,changed)
    assert updated.paths is state.paths and counts["simulation"] == 0
    assert updated.repriced_trade_ids == ("swap-GBP", "same-fixing")
    assert counts["swap"] == ["swap-GBP", "same-fixing"] and not counts["fx"]
    assert updated.marks["swap-GBP"] != state.marks["swap-GBP"]
    _assert_cold(changed,updated)
    # A valid but unused older market observation affects no trade's mark.
    unused = replace(changed, market=replace(changed.market, fixings={**changed.market.fixings,
                              (key[0],date(2023,12,1)):.061}))
    noop = book.update_same_grid_trade_marks(updated,unused)
    assert not noop.repriced_trade_ids and all(noop.marks[tid] is updated.marks[tid] for tid in noop.marks)
    _assert_cold(unused,noop)
    missing = replace(req, market=replace(req.market, fixings={}))
    with pytest.raises(ValueError, match="missing historical swap fixing"):
        book.update_same_grid_trade_marks(state,missing)
    _assert_cold(req,state)


def test_runtime_scope_source_and_budget_fail_before_simulation_or_mark_work(monkeypatch):
    counts = _spy(monkeypatch)
    req = _request()
    state = book.prepare_same_grid_trade_marks(req)
    counts.update(simulation=0,swap=[],fx=[],compile=0)
    for changed in (
        replace(req,scenario=replace(req.scenario,seed=req.scenario.seed+1)),
        replace(req,scenario=replace(req.scenario,path_count=16)),
        replace(req,spots=(replace(req.spots[0],rate=req.spots[0].rate*1.01),*req.spots[1:])),
        replace(req,market=replace(req.market,curves=(replace(req.market.curves[0],provenance="different"),*req.market.curves[1:]))),
        replace(req,settings=replace(req.settings,use_at_par_coupons_curves=True)),
        replace(req,model=replace(req.model,fx_factors=(replace(req.model.fx_factors[0],
            sigma_values=tuple(v*1.01 for v in req.model.fx_factors[0].sigma_values)),*req.model.fx_factors[1:]))),
        _request(paths=16),
    ):
        with pytest.raises(book.SameGridIncompatible,match="path source"):
            book.update_same_grid_trade_marks(state,changed)
    assert counts == {"simulation":0,"swap":[],"fx":[],"compile":0}
    # Explicit new ordered model factors, not merely a different seed.
    wide = multi_request(("USD","GBP","EUR","CHF","JPY"),paths=8)
    wide = replace(wide, model=replace(wide.model,correlation=tuple(tuple(float(v) for v in row) for row in wide.model.correlation)))
    with pytest.raises(book.SameGridIncompatible,match="path source"):
        book.update_same_grid_trade_marks(state,wide)
    with pytest.raises(book.SameGridIncompatible,match="raw mark byte budget"):
        book.prepare_same_grid_trade_marks(req,max_raw_cube_bytes=state.raw_mark_bytes-1)
    with pytest.raises(book.SameGridIncompatible,match="raw mark byte budget"):
        book.update_same_grid_trade_marks(state,req,max_raw_cube_bytes=state.raw_mark_bytes-1)
    assert counts["simulation"] == 0 and not counts["swap"] and not counts["fx"]
    assert book.update_same_grid_trade_marks(state,req,max_raw_cube_bytes=state.raw_mark_bytes).paths is state.paths
    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError,match="positive integer"):
            book.update_same_grid_trade_marks(state,req,max_raw_cube_bytes=bad)
    # Runtime rejection is not a legal routine fallback; same original source
    # is reusable if the actual global calendar environment is restored.
    calendar=ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    day=ql.Date(2,4,2025)
    assert calendar.isBusinessDay(day)
    try:
        calendar.addHoliday(day)
        with pytest.raises(ValueError,match="QuantLib runtime changed"):
            book.update_same_grid_trade_marks(state,req)
    finally:
        calendar.removeHoliday(day)
    assert book.update_same_grid_trade_marks(state,req).paths is state.paths


def test_overnight_request_requires_explicit_full_native_fallback():
    req = _request()
    state = book.prepare_same_grid_trade_marks(req)
    term = _trade(req,"swap-GBP")
    overnight = replace(term,legs=tuple(replace(leg, index="GBP-SONIA", fixing_days_explicit=False,
                                               end=date(2024,10,4))
                      if leg.leg_type=="float" else replace(leg,end=date(2024,10,4)) for leg in term.legs))
    config = replace(req.market_configuration,projection_curves={**req.market_configuration.projection_curves,
                                                               "GBP-SONIA":"GBP-projection"})
    changed = replace(req, portfolio=Portfolio(tuple(overnight if t.trade_id==overnight.trade_id else t
                                                       for t in req.portfolio.trades)), market_configuration=config)
    for call in (lambda: book.prepare_same_grid_trade_marks(changed),
                 lambda: book.update_same_grid_trade_marks(state,changed)):
        with pytest.raises(book.SameGridIncompatible,match="overnight"):
            call()
    # The established native ON endpoint remains available; no scope widening.
    paths,exposure,xva = run_cross_currency_lgm(changed)
    assert paths.grid.calendar_dates != state.paths.grid.calendar_dates
    assert np.isfinite(np.asarray(exposure.raw_cube.marks)).all()
    assert xva.cva >= 0.


def test_wide_and_fx_only_book_marks_exact_and_mid_work_runtime_failure(monkeypatch):
    wide = multi_request(("USD","GBP","EUR","CHF","JPY"),paths=8)
    wide = replace(wide, model=replace(wide.model,correlation=tuple(tuple(float(v) for v in row)
                                                               for row in wide.model.correlation)))
    state=book.prepare_same_grid_trade_marks(wide)
    _assert_cold(wide,state)
    trade=_trade(wide,"swap-JPY")
    changed=_replace_trade(wide,replace(trade,legs=tuple(replace(leg,notional=leg.notional*.99)
                                                       for leg in trade.legs)))
    next_state=book.update_same_grid_trade_marks(state,changed)
    assert next_state.paths is state.paths and next_state.repriced_trade_ids==("swap-JPY",)
    _assert_cold(changed,next_state)
    fx_only=replace(wide,portfolio=Portfolio(tuple(t for t in wide.portfolio.trades if isinstance(t,FXForward))))
    fx_state=book.prepare_same_grid_trade_marks(fx_only)
    assert not fx_state.geometry_compiled_trade_ids
    _assert_cold(fx_only,fx_state)
    fx=_trade(fx_only,"fx-GBP")
    amended=_replace_trade(fx_only,replace(fx,sold_amount=fx.sold_amount*1.02))
    updated=book.update_same_grid_trade_marks(fx_state,amended)
    assert updated.paths is fx_state.paths and updated.repriced_trade_ids==("fx-GBP",)
    _assert_cold(amended,updated)

    calendar=ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    day=ql.Date(2,4,2025)
    original=book.price_lgm_fx_forward

    def drift(*args,**kwargs):
        result=original(*args,**kwargs)
        calendar.addHoliday(day)
        return result

    monkeypatch.setattr(book,"price_lgm_fx_forward",drift)
    try:
        with pytest.raises(ValueError,match="QuantLib runtime changed"):
            book.update_same_grid_trade_marks(fx_state,amended)
    finally:
        calendar.removeHoliday(day)
    assert book.update_same_grid_trade_marks(fx_state,fx_only).paths is fx_state.paths
    with pytest.raises(TypeError,match="native source API"):
        book.SameGridMarkGeneration()


def test_observation_lower_bound_rejects_oversized_path_axis_before_source_plan(monkeypatch):
    request=_request()
    state=book.prepare_same_grid_trade_marks(request)
    huge=replace(request,scenario=replace(request.scenario,path_count=2**32-1))

    def must_not_allocate(*args,**kwargs):
        pytest.fail("a certainly over-budget request must not allocate the ordered path IDs")

    monkeypatch.setattr(book,"prepare_cross_currency_source",must_not_allocate)
    for call in (lambda: book.prepare_same_grid_trade_marks(huge,max_raw_cube_bytes=2**20),
                 lambda: book.update_same_grid_trade_marks(state,huge,max_raw_cube_bytes=2**20)):
        with pytest.raises(book.SameGridIncompatible,match="raw mark byte budget") as exc:
            call()
        assert not exc.value.geometry_compiled_trade_ids
