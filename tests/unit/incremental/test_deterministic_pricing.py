"""Sequential edit replay against the actual independent cold native entrypoints."""
from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest

from ingot import AnalyticsRequest, AnalyticsSelection, DatedCurve, MarketConfiguration, MarketInputs, Portfolio, ValuationContext, run
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.indices import IndexOverrideSpec
from ingot.conventions.registry import IndexConventionRegistry
from ingot.errors import UnsupportedAnalyticsError
from ingot.incremental.deterministic import update_deterministic_pricing
from ingot.market.native_recipes import resolve_native_curves
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.products.bond_terms import BondContract
from tests.unit.api.test_native_analytics import (
    ASOF, CURRENCY, DISCOUNT, PROJECTION, INDEX, HORIZON, _request, _recipe_market, _bump,
)

INDEX6 = "GBP-LIBOR-6M"
ON = "GBP-SONIA"
PROJECTION6 = "six-month-forward"
ON_CURVE = "overnight-forward"
INCOME = "income-for-bond"
UNUSED = "unused-curve"


def _built(request):
    return resolve_native_curves(request.market)[0]


def _dated(name, rate):
    return DatedCurve(name,CURRENCY,((ASOF,1.),(HORIZON,exp(-rate*(HORIZON-ASOF).days/365))))


def _request_book():
    source = _request(full=False)
    raw = _recipe_market()
    template = source.portfolio.trades[0]
    historical = replace(template,trade_id="historical",legs=tuple(
        replace(leg,start=date(2024,1,2)) for leg in template.legs))
    # Same schedule/geometry but different economics and near cancellation.
    offset = replace(historical,trade_id="offset",legs=tuple(
        replace(leg,payer=not leg.payer,notional=leg.notional*.999999999)
        for leg in historical.legs))
    second = replace(template,trade_id="six-month",legs=tuple(
        replace(leg,start=date(2024,1,5),index=INDEX6,tenor="6M")
        if leg.leg_type=="float" else replace(leg,start=date(2024,1,5))
        for leg in template.legs))
    overnight = replace(template,trade_id="ois",legs=tuple(
        replace(leg,start=date(2024,2,27),end=date(2025,2,27),index=ON,tenor="1M")
        if leg.leg_type=="float" else replace(leg,start=date(2024,2,27),end=date(2025,2,27))
        for leg in template.legs))
    bond = BondContract(
        trade_id="bond", security_id="fixed-cash", currency=CURRENCY, issue_date=date(2024,1,2),
        maturity_date=date(2026,1,2), settlement_days=2, settlement_calendar="UK",
        face_amount=137_500., holdings=1.7, reference_curve_id=DISCOUNT, income_curve_id=INCOME,
        coupon_terms=ScheduleTerms(start=date(2024,1,2),end=date(2026,1,2),tenor="6M",calendar="UK",
            convention="MF",term_convention="MF",rule="Forward",end_of_month=False,payment_lag=0,
            payment_calendar="UK",payment_convention="MF",coupon_day_count="ACT/365F",
            notional=137_500.,payer=False,fixed_rate=.032))
    history = {
        (INDEX,date(2024,1,2)):.035, (INDEX,date(2023,12,1)):.028,
        (INDEX6,date(2024,1,5)):.041,
        (ON,date(2024,2,27)):.028,(ON,date(2024,2,28)):.029,(ON,ASOF):.030,
    }
    raw = replace(raw,curves=(*raw.curves,_dated(PROJECTION6,.046),_dated(ON_CURVE,.033),
                              _dated(INCOME,.022),_dated(UNUSED,.03)),fixings=history)
    return replace(source,portfolio=Portfolio((historical,offset,second,overnight,bond)),
        market=raw,market_configuration=MarketConfiguration("scoped",
            {CURRENCY:DISCOUNT},{INDEX:PROJECTION,INDEX6:PROJECTION6,ON:ON_CURVE}),
        model=None,scenario=None,credit=None,risk=None,analytics=AnalyticsSelection())


def _replace_trade(request, trade):
    return replace(request,portfolio=Portfolio(tuple(
        trade if row.trade_id==trade.trade_id else row for row in request.portfolio.trades)))


def _replace_curve(request, curve):
    return replace(request,market=replace(request.market,curves=tuple(
        curve if row.curve_id==curve.curve_id else row for row in request.market.curves)))


def _assert_cold(request,state):
    cold = run(request).pricing
    assert tuple(state.npvs)==tuple(cold.npvs)
    assert dict(state.npvs)==dict(cold.npvs)
    assert state.cashflows==cold.cashflows
    assert state.bond_values==cold.bonds
    assert state.total_npv==sum(cold.npvs.values())


def test_seeded_sequential_edit_restoration_and_failed_update(monkeypatch):
    from ingot.incremental import deterministic as d
    original_prepare, original_price, original_bond = (
        d.prepare_native_swap_geometry,d.price_native_swap,d.price_native_bond)
    calls = {"geometry":[],"swap":[],"bond":[]}

    def prepare(trade,*args,**kwargs):
        calls["geometry"].append(trade.trade_id)
        return original_prepare(trade,*args,**kwargs)

    def price(trade,*args,**kwargs):
        calls["swap"].append(trade.trade_id)
        return original_price(trade,*args,**kwargs)

    def price_bond(request,trade,*args,**kwargs):
        calls["bond"].append(trade.trade_id)
        return original_bond(request,trade,*args,**kwargs)

    monkeypatch.setattr(d,"prepare_native_swap_geometry",prepare)
    monkeypatch.setattr(d,"price_native_swap",price)
    monkeypatch.setattr(d,"price_native_bond",price_bond)
    rng = np.random.default_rng(2317)
    original = _request_book()
    req = original

    def step(current, previous, *, priced=None, compiled=None):
        for values in calls.values():
            values.clear()
        state = update_deterministic_pricing(current,_built(current),previous=previous)
        # Spy on actual native evaluator and actual geometry compiler, rather
        # than infer work from a changed-ID summary.
        assert set(state.repriced_trade_ids)==set(calls["swap"]+calls["bond"])
        assert len(state.repriced_trade_ids)==len(calls["swap"]+calls["bond"])
        if priced is not None:
            assert state.repriced_trade_ids==priced
        if compiled is not None:
            assert state.geometry_compiled_trade_ids==compiled
            assert tuple(calls["geometry"])==tuple(t for t in compiled if t!="bond")
        _assert_cold(current,state)
        return state

    state = step(req,None,priced=tuple(t.trade_id for t in req.portfolio.trades))
    base = state
    # Geometry can be shared across genuinely identical schedule terms; the
    # opposite payer direction is intentionally a distinct geometry.
    assert state.geometry_compiled_trade_ids==tuple(t.trade_id for t in req.portfolio.trades)
    state = step(req,state,priced=(),compiled=())
    assert all(state.entries[k] is base.entries[k] for k in state.entries)
    moved = replace(req.portfolio.trades[0],netting_set="different",counterparty="other-cp")
    req = _replace_trade(req,moved)
    state = step(req,state,priced=(),compiled=())
    # A valid same-index unused historical fixing is not a dependency.
    req = replace(req,market=replace(req.market,fixings={**req.market.fixings,
        (INDEX,date(2023,12,1)):.025+float(rng.uniform(0,.01))}))
    state = step(req,state,priced=(),compiled=())
    # Two near-offset swaps genuinely consume the same fixing.
    req = replace(req,market=replace(req.market,fixings={**req.market.fixings,
        (INDEX,date(2024,1,2)):.035+float(rng.uniform(.001,.002))}))
    state = step(req,state,priced=("historical","offset"),compiled=())
    assert state.entries["six-month"] is base.entries["six-month"]
    req = replace(req,market=replace(req.market,fixings={**req.market.fixings,
        (ON,date(2024,2,28)):.034}))
    state = step(req,state,priced=("ois",),compiled=())
    # A raw market quote change actually reboots the changed projection,
    # not just a fabricated changed-ID hint.
    projection = next(c for c in req.market.curves if c.curve_id==PROJECTION)
    bumped = replace(projection,quotes=(*projection.quotes[:-1],
        replace(projection.quotes[-1],rate=projection.quotes[-1].rate+float(rng.uniform(.001,.002)))))
    req = _replace_curve(req,bumped)
    state = step(req,state,priced=("historical","offset"),compiled=())
    unused = next(c for c in req.market.curves if c.curve_id==UNUSED)
    req = _replace_curve(req,_bump(unused,.01))
    state = step(req,state,priced=(),compiled=())
    # An economic amendment keeps the same actual schedule geometry.
    amended = req.portfolio.trades[0]
    req = _replace_trade(req,replace(amended,legs=tuple(
        replace(leg,notional=leg.notional*1.02) for leg in amended.legs)))
    state = step(req,state,priced=("historical",),compiled=())
    # A genuine date amendment recompiles only its geometry.
    amended = req.portfolio.trades[0]
    req = _replace_trade(req,replace(amended,legs=tuple(
        replace(leg,end=date(2026,7,2)) for leg in amended.legs)))
    state = step(req,state,priced=("historical",),compiled=("historical",))
    added = replace(req.portfolio.trades[0],trade_id="added")
    req = replace(req,portfolio=Portfolio((*req.portfolio.trades,added)))
    state = step(req,state,priced=("added",),compiled=())
    assert state.entries["added"].geometry is state.entries["historical"].geometry
    req = replace(req,portfolio=Portfolio(tuple(t for t in req.portfolio.trades if t.trade_id!="bond")))
    state = step(req,state,priced=(),compiled=())
    assert state.deleted_trade_ids==("bond",) and "bond" not in state.entries
    req = replace(req,portfolio=Portfolio(tuple(reversed(req.portfolio.trades))))
    state = step(req,state,priced=(),compiled=())
    assert state.total_npv==sum(state.npvs.values())
    # A completely restored source always returns the original ordered net
    # PV exactly; no subtract/add update drift accumulates.
    state = step(original,state)
    assert state.npvs==base.npvs and state.total_npv==base.total_npv
    assert state.cashflows==base.cashflows
    old = state
    missing = replace(original,market=replace(original.market,fixings={
        key:value for key,value in original.market.fixings.items() if key!=(INDEX,date(2024,1,2))}))
    with pytest.raises(ValueError,match="fixing"):
        update_deterministic_pricing(missing,_built(missing),previous=state)
    invalid_date = replace(original,market=replace(original.market,fixings={
        **original.market.fixings,(INDEX,date(2023,12,2)):.03}))
    with pytest.raises(ValueError,match="invalid historical fixing"):
        update_deterministic_pricing(invalid_date,_built(invalid_date),previous=state)
    state = step(original,state,priced=(),compiled=())
    assert all(state.entries[key] is old.entries[key] for key in state.entries)


def test_configured_index_geometry_and_today_fixing_policy_matches_cold():
    source = _request(full=False)
    req = replace(source,model=None,scenario=None,credit=None,risk=None,analytics=AnalyticsSelection())
    initial = update_deterministic_pricing(req,_built(req))
    _assert_cold(req,initial)
    override = IndexOverrideSpec(INDEX,"UK","A365F",1,"MF",False)
    changed = replace(req,market=replace(req.market,
        index_conventions=IndexConventionRegistry({INDEX:override})))
    state = update_deterministic_pricing(changed,_built(changed),previous=initial)
    assert state.repriced_trade_ids==("swap",) and state.geometry_compiled_trade_ids==("swap",)
    _assert_cold(changed,state)
    # Projected today's quote is excluded exactly as in the public API.
    historical = _request_book()
    projected = replace(historical,settings=replace(historical.settings,today_fixing="projected"))
    state = update_deterministic_pricing(projected,_built(projected))
    _assert_cold(projected,state)
    changed_today = replace(projected,market=replace(projected.market,fixings={
        **projected.market.fixings,(ON,ASOF):.099}))
    noop = update_deterministic_pricing(changed_today,_built(changed_today),previous=state)
    assert not noop.repriced_trade_ids
    _assert_cold(changed_today,noop)


def test_multicurrency_spot_only_reuses_local_prices_and_curve_role_invalidation():
    from tests.unit.numerical.test_lgm_multicurrency_aad import multi_request
    req = multi_request(paths=4)
    state = update_deterministic_pricing(req,_built(req))

    def check(current, result):
        _, exposure, _ = run_cross_currency_lgm(current)
        raw = np.asarray(exposure.raw_cube.marks)
        for row,trade_id in enumerate(exposure.raw_cube.trade_ids):
            np.testing.assert_allclose(raw[row,:,0],result.npvs[trade_id],rtol=0.,atol=2e-7)
        # Actual cold local public deterministic row kernel for each swap.
        for trade in current.portfolio.trades:
            if hasattr(trade,"legs"):
                local = AnalyticsRequest(ValuationContext(current.context.asof,trade.legs[0].currency),
                    Portfolio((trade,)),current.market,current.market_configuration,
                    settings=current.settings)
                assert run(local).pricing.cashflows == result.entries[trade.trade_id].local.cashflows

    check(req,state)
    changed = replace(req,spots=(replace(req.spots[0],rate=req.spots[0].rate*1.03),*req.spots[1:]))
    spot = update_deterministic_pricing(changed,_built(changed),previous=state)
    assert not spot.repriced_trade_ids and not spot.geometry_compiled_trade_ids
    assert set(spot.reporting_recomputed_trade_ids)=={"swap-GBP","fx-GBP","cross-foreign"}
    assert all(spot.entries[k].local is state.entries[k].local for k in state.entries)
    check(changed,spot)
    projection = next(c for c in changed.market.curves if c.curve_id=="GBP-projection")
    bumped = _replace_curve(changed,_bump(projection,.0001))
    result = update_deterministic_pricing(bumped,_built(bumped),previous=spot)
    assert result.repriced_trade_ids==("swap-GBP",)
    assert not result.geometry_compiled_trade_ids
    check(bumped,result)


def test_wrong_dated_materialization_is_rejected_and_state_is_live_only():
    req = _request(full=False)
    built = dict(_built(req))
    previous = update_deterministic_pricing(req,built)
    with pytest.raises(ValueError,match="differs from selected"):
        update_deterministic_pricing(req,{**built,DISCOUNT:_bump(built[DISCOUNT],.001)},previous=previous)
    with pytest.raises(TypeError):
        previous.entries["bad"] = previous.entries["swap"]
    with pytest.raises(TypeError):
        update_deterministic_pricing(object(),built)


def test_old_built_quote_curve_cannot_be_used_after_raw_recipe_change():
    req = _request_book()
    built = _built(req)
    state = update_deterministic_pricing(req,built)
    projection = next(c for c in req.market.curves if c.curve_id==PROJECTION)
    changed = _replace_curve(req,replace(projection,quotes=(
        *projection.quotes[:-1],replace(projection.quotes[-1],rate=projection.quotes[-1].rate+.002))))
    with pytest.raises(ValueError,match="quote curve provenance"):
        update_deterministic_pricing(changed,built,previous=state)
    updated = update_deterministic_pricing(changed,_built(changed),previous=state)
    assert updated.repriced_trade_ids==("historical","offset")
    _assert_cold(changed,updated)


def test_runtime_calendar_drift_rejects_detached_generation_before_any_reuse(monkeypatch):
    import QuantLib as ql
    from ingot.incremental import deterministic as d

    request = _request(full=False)
    built = _built(request)
    initial = update_deterministic_pricing(request, built)
    cold_initial = run(request).pricing
    noop = update_deterministic_pricing(request, built, previous=initial)
    assert noop.entries["swap"] is initial.entries["swap"]
    assert not noop.repriced_trade_ids and not noop.geometry_compiled_trade_ids
    assert noop.runtime_identity == initial.runtime_identity

    # Change the exact UK settlement calendar used by this swap. An annual
    # fixed coupon's contractual payment moves; native cold output does not
    # equal a generation computed before the mutation.
    calendar = ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
    day = ql.Date(2, 4, 2025)
    assert calendar.isBusinessDay(day)
    calls = []
    real_select = d._select_geometry

    def count_selection(*args, **kwargs):
        calls.append(True)
        return real_select(*args, **kwargs)

    monkeypatch.setattr(d, "_select_geometry", count_selection)
    try:
        calendar.addHoliday(day)
        with pytest.raises(ValueError, match="QuantLib runtime changed"):
            update_deterministic_pricing(request, built, previous=noop)
        assert not calls  # no schedule cache, pricing or reporting reuse read
        cold = run(request).pricing
        reopened = update_deterministic_pricing(request, built)
        assert reopened.runtime_identity != initial.runtime_identity
        assert reopened.geometry_compiled_trade_ids == ("swap",)
        assert reopened.npvs == cold.npvs
        assert reopened.cashflows == cold.cashflows
        assert reopened.cashflows != cold_initial.cashflows
        assert reopened.npvs != cold_initial.npvs
    finally:
        calendar.removeHoliday(day)

    restored = update_deterministic_pricing(request, built, previous=noop)
    assert restored.runtime_identity == initial.runtime_identity
    assert restored.entries["swap"] is initial.entries["swap"]
    assert restored.cashflows == cold_initial.cashflows
    assert not restored.repriced_trade_ids and not restored.geometry_compiled_trade_ids


def test_runtime_drift_during_work_cannot_publish_a_new_generation(monkeypatch):
    import QuantLib as ql
    from ingot.incremental import deterministic as d

    request = _request(full=False)
    built = _built(request)
    initial = update_deterministic_pricing(request, built)
    changed = _replace_trade(request, replace(request.portfolio.trades[0], legs=tuple(
        replace(leg, notional=leg.notional * 1.1) for leg in request.portfolio.trades[0].legs)))
    calendar = ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    day = ql.Date(8, 5, 2025)
    assert calendar.isBusinessDay(day)
    real_price = d._price_local

    def drift_after_price(*args, **kwargs):
        result = real_price(*args, **kwargs)
        calendar.addHoliday(day)
        return result

    monkeypatch.setattr(d, "_price_local", drift_after_price)
    try:
        with pytest.raises(ValueError, match="QuantLib runtime changed during deterministic pricing"):
            update_deterministic_pricing(changed, built, previous=initial)
    finally:
        calendar.removeHoliday(day)

    # The input generation is immutable and valid again after restoration.
    restored = update_deterministic_pricing(request, built, previous=initial)
    assert restored.entries["swap"] is initial.entries["swap"]
    assert not restored.repriced_trade_ids


def test_detached_prepared_swap_geometry_rejects_changed_fixing_calendar():
    import QuantLib as ql
    from ingot.cashflows.native_swap_pricing import prepare_native_swap_geometry, price_native_swap

    request = _request(full=False)
    trade = request.portfolio.trades[0]
    market = request.market
    curves = {key: row.resolve(request.context.asof) for key, row in _built(request).items()}
    geometry = prepare_native_swap_geometry(trade, request.context, market.index_conventions)

    def price():
        return price_native_swap(
            trade, context=request.context, settings=request.settings,
            configuration=request.market_configuration, curves=curves,
            index_conventions=market.index_conventions, fixing_history=market.fixings,
            prepared_geometry=geometry)

    base = price()
    # The LIBOR index owns a London exchange fixing calendar, not the UK
    # settlement calendar named by the trade. Both are mutable QL state.
    calendar = market.index_conventions.make(INDEX).fixingCalendar()
    assert calendar.name() == ql.UnitedKingdom(ql.UnitedKingdom.Exchange).name()
    day = ql.Date(2, 4, 2025)
    assert calendar.isBusinessDay(day)
    try:
        calendar.addHoliday(day)
        with pytest.raises(ValueError, match="QuantLib runtime changed; rebuild prepared"):
            price()
    finally:
        calendar.removeHoliday(day)
    assert price() == base
