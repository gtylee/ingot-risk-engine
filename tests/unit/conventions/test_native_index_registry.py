"""Request-scoped configured conventions through native coupons, paths and AAD."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, IndexConventionRegistry,
    IndexOverrideSpec, MarketInputs, MarketConfiguration, Portfolio, Swap, SwapLeg,
    ValuationContext, ValuationSettings, run,
)
from ingot.aad import NumericalBackend, prepare_swap_npv, evaluate_swap_npv, differentiate_swap_npv
from ingot.aad_lgm_cross_currency import PreparedCrossCurrencyLgm, SparseLgmForwardCpu, differentiate_sparse_lgm_xva
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.errors import UnsupportedAnalyticsError
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from tests.unit.numerical.test_lgm_cross_currency_aad import (
    cross_request, _compare_all, _native_values, _signs, bumped_cross_request,
)
from tests.unit.numerical.test_lgm_xva_aad import request as lgm_request, ASOF

END = date(2026, 6, 1)


def _curves(ccy="CAD"):
    knots = (ASOF, date(2025, 3, 1), END)
    return (DatedCurve("discount", ccy, tuple((d, exp(-.03 * (d-ASOF).days/365)) for d in knots)),
            DatedCurve("projection", ccy, tuple((d, exp(-.048 * (d-ASOF).days/365)) for d in knots)))


def _native_request(spec, *, on=False):
    calendar = ql.Canada()
    start = date(2024, 2, 26) if on else date(2024, 1, 15)
    end = date(2024, 5, 26) if on else date(2024, 10, 15)
    tenor = "1M" if on else "3M"
    common = dict(currency="CAD", notional=1e6, start=start, end=end, tenor=tenor,
                  calendar="CA", convention="MF", term_convention="MF", day_count="A365F")
    fixed = SwapLeg(payer=True, leg_type="fixed", fixed_rate=.037, **common)
    floating = SwapLeg(payer=False, leg_type="float", index=spec.identifier,
                      spread=.001, fixing_days_explicit=False, **common)
    history = {}
    if on:
        d = start
        while d < ASOF:
            if calendar.isBusinessDay(ql.Date.from_date(d)):
                history[spec.identifier, d] = .044 + (d-start).days * .0001
            d += timedelta(days=1)
    else:
        fixing = calendar.advance(ql.Date.from_date(start), -spec.settlement_days, ql.Days).to_date()
        history[spec.identifier, fixing] = .042
    registry = IndexConventionRegistry({spec.identifier: spec})
    return AnalyticsRequest(
        ValuationContext(ASOF, "CAD"), Portfolio((Swap("trade", "cp", "net", (fixed, floating)),)),
        MarketInputs(ASOF, _curves(), history, "explicit custom-index source", registry),
        MarketConfiguration("selected", {"CAD": "discount"}, {spec.identifier: "projection"}),
        settings=ValuationSettings(today_fixing="projected"),
    )


def _independent_ql_npvs(req, declaration):
    """Direct QuantLib coupon oracle, not INGOT's schedule or coupon compiler."""
    q_asof = ql.Date.from_date(req.context.asof)
    calendar = ql.Canada()
    nodes = {c.curve_id: ql.DiscountCurve(
        [ql.Date.from_date(d) for d, _ in c.knots], [df for _, df in c.knots],
        ql.Actual365Fixed(), ql.NullCalendar()) for c in req.market.curves}
    dc = ql.Actual365Fixed()
    handle = ql.YieldTermStructureHandle(nodes["projection"])
    if declaration.overnight:
        index = ql.OvernightIndex("independent-CAD-ON", declaration.settlement_days,
                                  ql.CADCurrency(), calendar, ql.Actual365Fixed(), handle)
    else:
        index = ql.IborIndex("independent-CAD-term", ql.Period("3M"),
                             declaration.settlement_days, ql.CADCurrency(), calendar,
                             ql.ModifiedFollowing, False, ql.Actual360(), handle)
    history = {ql.Date.from_date(day): v for (name, day), v in req.market.fixings.items()}
    amounts = []
    with source_curve_ql_state(req.context.asof, at_par_coupons=False), _exact_history(index, history):
        for leg in req.portfolio.trades[0].legs:
            schedule = list(ql.Schedule(ql.Date.from_date(leg.start), ql.Date.from_date(leg.end),
                                       ql.Period(leg.tenor), calendar, ql.ModifiedFollowing,
                                       ql.ModifiedFollowing, ql.DateGeneration.Forward, False))
            for start, end in zip(schedule, schedule[1:]):
                if leg.leg_type == "fixed":
                    coupon = ql.FixedRateCoupon(end, leg.notional, leg.fixed_rate, dc, start, end)
                elif declaration.overnight:
                    coupon = ql.OvernightIndexedCoupon(end, leg.notional, start, end, index,
                                                       1., leg.spread, dayCounter=dc)
                else:
                    coupon = ql.IborCoupon(end, leg.notional, start, end, index.fixingDays(),
                                           index, 1., leg.spread, dayCounter=dc)
                    ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
                sign = -1 if leg.payer else 1
                amounts.append((sign * coupon.amount(), sign * coupon.amount() * nodes["discount"].discount(end)))
    return np.array(amounts)


@pytest.mark.parametrize("on", [False, True])
def test_native_custom_term_and_overnight_coupon_worker_matches_independent_ql(on):
    spec = (IndexOverrideSpec("CAD-CUSTOMON", "CA", "A365F", 0, overnight=True) if on else
            IndexOverrideSpec("CAD-CUSTOM-3M", "CA", "A360", 1, "MF", False))
    req = _native_request(spec, on=on)
    result = run(req)
    assert result.market.index_conventions == req.market.index_conventions
    expected = _independent_ql_npvs(req, spec)
    actual = np.array([(row.signed_amount, row.signed_npv) for row in result.pricing.cashflows])
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-12)
    assert result.pricing.npvs["trade"] == pytest.approx(expected[:, 1].sum(), abs=1e-7)
    if on:
        with pytest.raises(UnsupportedAnalyticsError, match="overnight"):
            prepare_swap_npv(req)
    else:
        plan = prepare_swap_npv(req)
        assert plan.selection.index_convention_identity == req.market.index_conventions.identity
        assert evaluate_swap_npv(plan, backend=NumericalBackend.numpy())[0] == pytest.approx(
            result.pricing.npvs["trade"], abs=1e-7)
        other = _native_request(replace(spec, settlement_days=2))
        other = replace(other, market=replace(other.market, fixings={
            key: .051 for key in other.market.fixings}))
        # A -> B -> A with the exact same canonical source name, distinct
        # historical fixing dates and namespace; no worker cache contamination.
        b = run(other).pricing.npvs["trade"]
        assert b != result.pricing.npvs["trade"]
        assert run(req).pricing.npvs["trade"] == result.pricing.npvs["trade"]
        assert prepare_swap_npv(other).selection.identity != plan.selection.identity


def test_configured_registry_is_immutable_and_calibration_conflicts_reject():
    spec = IndexOverrideSpec("CAD-CUSTOM-3M", "CA", "A360", 1, "MF", False)
    original = {spec.identifier: spec}
    registry = IndexConventionRegistry(original)
    original.clear()
    assert registry.definitions[spec.identifier] == spec
    with pytest.raises(TypeError):
        registry.definitions[spec.identifier] = replace(spec, settlement_days=2)
    with pytest.raises(ValueError, match="conflicting configured"):
        registry.merge(IndexConventionRegistry({spec.identifier: replace(spec, settlement_days=2)}))


def _configured_cross_request():
    req = cross_request("GBP", paths=41)
    declarations = {
        "GBP-LOCAL-3M": IndexOverrideSpec("GBP-LOCAL-3M", "UK", "A360", 1, "P", False),
        "USD-LIBOR-3M": IndexOverrideSpec("USD-LIBOR-3M", "US-SET", "A365F", 0, "MF", False),
    }
    registry = IndexConventionRegistry(declarations)
    first, second, *others = req.portfolio.trades
    first = replace(first, legs=(first.legs[0], replace(first.legs[1], index="GBP-LOCAL-3M")))
    projections = dict(req.market_configuration.projection_curves)
    projections["GBP-LOCAL-3M"] = projections.pop("GBP-LIBOR-3M")
    return replace(req, portfolio=Portfolio((first, second, *others)),
                   market=replace(req.market, index_conventions=registry),
                   market_configuration=replace(req.market_configuration, projection_curves=projections))


def test_custom_term_cross_asset_full_paths_and_frozen_model_aad():
    req = _configured_cross_request()
    plan = PreparedCrossCurrencyLgm(req, date_block_size=3)
    paths, exposure, xva = run_cross_currency_lgm(req)
    assert plan.selection.index_convention_identity == req.market.index_conventions.identity
    bound = SparseLgmForwardCpu(plan, backend=NumericalBackend.numpy(), path_batch_size=13)
    _compare_all(plan, bound, paths, exposure, xva)
    # Independent local QL coupon PVs at t0 converted by the explicit FX spot.
    spot = req.spots[0].rate
    for i, trade in enumerate(req.portfolio.trades[:2]):
        ccy = trade.legs[0].currency
        local_curves = tuple(c for c in req.market.curves if c.currency == ccy)
        index = trade.legs[1].index
        local = AnalyticsRequest(
            ValuationContext(ASOF, ccy), Portfolio((trade,)),
            replace(req.market, curves=local_curves),
            MarketConfiguration("local", {ccy: req.market_configuration.discount_curves[ccy]},
                                {index: req.market_configuration.projection_curves[index]}),
            settings=req.settings)
        value = run(local).pricing.npvs[trade.trade_id] * (1 if ccy == "GBP" else spot)
        np.testing.assert_allclose(exposure.raw_cube.marks.array[i, :, 0], value, atol=1e-7, rtol=1e-12)
    standard = cross_request("GBP", paths=41)
    standard_plan = PreparedCrossCurrencyLgm(standard, date_block_size=3)
    assert standard_plan.selection.identity != plan.selection.identity
    assert standard_plan.scenario_identity != plan.scenario_identity


def test_custom_term_cross_asset_real_torch_gradients_against_fresh_native_bumps():
    pytest.importorskip("torch")
    req = _configured_cross_request()
    plan = PreparedCrossCurrencyLgm(req, date_block_size=3)
    paths, exposure, xva = run_cross_currency_lgm(req)
    base_signs = _signs(req, exposure)
    result = differentiate_sparse_lgm_xva(plan, path_batch_size=13, graph_workspace_bytes=1024**2)
    gradients = np.array([g.values for g in (result.npv_gradient, result.cva_gradient, result.dva_gradient)])
    torch_forward = SparseLgmForwardCpu(plan, backend=NumericalBackend.torch(), path_batch_size=13)
    _compare_all(plan, torch_forward, paths, exposure, xva)
    for i, key in enumerate(plan.risk_axis.keys):
        selected = []
        scale = 1.0 if key.kind == "FX_SPOT" else 1e-4
        for step in (1e-6, 1e-7):
            selected.clear()
            for sign in (+1, -1):
                bumped = bumped_cross_request(req, plan, i, sign*step)
                p, e, x = run_cross_currency_lgm(bumped)
                assert bumped.market.index_conventions == req.market.index_conventions
                # Own-currency state draws are held fixed under curve and spot bumps.
                for ccy in plan.currencies:
                    np.testing.assert_array_equal(p.rate_states[ccy], paths.rate_states[ccy])
                selected.append((bumped, e, x))
            up, down = selected
            central = (_native_values(up[1],up[2])-_native_values(down[1],down[2]))/(2*step)
            if all(np.array_equal(a,b) for r,e,_ in selected
                   for a,b in zip(_signs(r,e),base_signs,strict=True)):
                np.testing.assert_allclose(central*scale, gradients[:,i]*scale, atol=1e-5, rtol=1e-6)
                break
        else:
            pytest.fail(f"no stable sign central bump for {key}")


def test_legacy_scalar_overnight_aad_not_enabled():
    req = lgm_request("GBP")
    spec = IndexOverrideSpec("GBP-LOCALON", "UK", "A365F", 0, overnight=True)
    trade = req.portfolio.trades[0]
    trade = replace(trade, legs=(trade.legs[0], replace(trade.legs[1], index=spec.identifier)))
    req = replace(req, portfolio=Portfolio((trade,)),
                  market=replace(req.market,index_conventions=IndexConventionRegistry({spec.identifier: spec})),
                  market_configuration=replace(req.market_configuration,projection_curves={spec.identifier:"projection"}))
    from ingot.aad_lgm import prepare_lgm_xva
    with pytest.raises(UnsupportedAnalyticsError, match="overnight path coupons"):
        prepare_lgm_xva(req)


def test_request_scoped_registry_calibration_matches_curve_receipt_and_native_transport():
    from ingot import CalibrationRequest, calibrate_market
    from ingot.market.native_calibration_types import (
        YieldCurveRecipe, DepositSegment, RateQuote, ResolvedDepositConventionSpec,
    )
    spec = IndexOverrideSpec("CAD-CUSTOM-3M", "CA", "A360", 1, "MF", False)
    registry = IndexConventionRegistry({spec.identifier: spec})
    segment = DepositSegment(
        ResolvedDepositConventionSpec("registered", True, index_name="CAD-CUSTOM"),
        (RateQuote("arbitrary 3m quote", "3M", .049, forward_start_days=1),))
    projection = YieldCurveRecipe("projection", "CAD", (segment,), extrapolate=True)
    discount = _curves()[0]
    request = CalibrationRequest(ASOF, (discount, projection), index_conventions=registry)
    result = calibrate_market(request=request)
    assert result.curve_calibration("projection").recipe.index_overrides == registry.definitions
    native = _native_request(spec)
    calibrated = replace(native, market=replace(result.to_market_inputs(), fixings=native.market.fixings))
    assert calibrated.market.index_conventions == registry
    npv = run(calibrated).pricing.npvs["trade"]
    assert np.isfinite(npv)
    plan = prepare_swap_npv(calibrated)
    assert evaluate_swap_npv(plan, backend=NumericalBackend.numpy())[0] == pytest.approx(npv, abs=1e-7)
    with pytest.raises(ValueError, match="calibration receipt differs"):
        replace(result, index_conventions=IndexConventionRegistry())
    conflicting = replace(projection, index_overrides={spec.identifier:replace(spec, settlement_days=2)})
    with pytest.raises(ValueError, match="conflicting configured index"):
        CalibrationRequest(ASOF, (discount, conflicting), index_conventions=registry)



def test_source_bound_known_index_registry_cannot_silently_fall_back_after_transport():
    from ingot import CalibrationRequest, calibrate_market
    from ingot.market.native_calibration_types import (
        YieldCurveRecipe, DepositSegment, RateQuote, ResolvedDepositConventionSpec,
    )
    # A known family would otherwise silently use the library's default
    # economics if a source-configured date/day-count override were dropped.
    spec = IndexOverrideSpec("CAD-CDOR-3M", "CA", "A360", 1, "P", False)
    registry = IndexConventionRegistry({spec.identifier: spec})
    segment = DepositSegment(
        ResolvedDepositConventionSpec("registered", True, index_name="CAD-CDOR"),
        (RateQuote("known family with configured economics", "3M", .049,
                   forward_start_days=1),))
    projection = YieldCurveRecipe("projection", "CAD", (segment,), extrapolate=True)
    calibration = calibrate_market(request=CalibrationRequest(
        ASOF, (_curves()[0], projection), index_conventions=registry))
    market = calibration.to_market_inputs()
    assert market.index_convention_identity == registry.binding_identity
    empty = IndexConventionRegistry()
    other = IndexConventionRegistry({spec.identifier:replace(spec, settlement_days=2)})
    for substitute in (empty, other):
        with pytest.raises(ValueError, match="identity differs from registry"):
            replace(market, index_conventions=substitute)
    with pytest.raises(ValueError, match="identity differs from registry"):
        replace(market, index_convention_identity="0" * 64)
    with pytest.raises(ValueError, match="identity is required"):
        replace(market, index_conventions=empty, index_convention_identity=None)
    bumped = replace(market, curves=tuple(replace(curve, knots=tuple(
        (day, df if day == ASOF else df*.9999) for day, df in curve.knots))
        if curve.curve_id == "projection" else curve for curve in market.curves))
    assert bumped.index_convention_identity == market.index_convention_identity
    assert bumped.index_conventions == registry
    req = _native_request(spec)
    trade = req.portfolio.trades[0]
    trade = replace(trade, legs=tuple(replace(leg, start=date(2024, 4, 15),
        end=date(2024,10,15)) for leg in trade.legs))
    req = replace(req, portfolio=Portfolio((trade,)), market=market)
    source_npv = run(req).pricing.npvs[trade.trade_id]
    assert run(replace(req, market=bumped)).pricing.npvs[trade.trade_id] != source_npv
    assert prepare_swap_npv(req).selection.index_convention_identity == registry.identity
    # An explicitly unbound manual market is legitimate, not an incorrectly
    # labelled calibrated source. Its two different conventions really price
    # differently: it is precisely this accidental substitution we prevent.
    manual = MarketInputs(ASOF, market.curves, {}, "manual")
    assert manual.index_convention_identity is None
    assert run(replace(req,market=manual)).pricing.npvs[trade.trade_id] != source_npv
    default_source = calibrate_market(request=CalibrationRequest(
        ASOF,(_curves()[0],))).to_market_inputs()
    assert default_source.index_convention_identity == empty.binding_identity
    with pytest.raises(ValueError, match="identity differs from registry"):
        replace(default_source, index_conventions=registry)


def test_custom_term_deterministic_real_aad_vs_native_rate_bumps():
    pytest.importorskip("torch")
    from ingot.conventions.daycounts import year_fraction
    spec = IndexOverrideSpec("CAD-CUSTOM-3M", "CA", "A360", 1, "MF", False)
    req = _native_request(spec)
    plan = prepare_swap_npv(req)
    result = differentiate_swap_npv(plan)
    for i, key in enumerate(plan.risk_axis.keys):
        step = 1e-6
        day = date.fromisoformat(key.coordinate_value("date"))
        def bumped(shift):
            curves = tuple(replace(curve, knots=tuple(
                (knot, df*exp(-shift*year_fraction(curve.day_count, req.context.asof, knot))
                 if knot == day else df) for knot,df in curve.knots))
                if curve.curve_id == key.qualifier else curve for curve in req.market.curves)
            return replace(req, market=replace(req.market, curves=curves))
        up = run(bumped(step)).pricing.npvs["trade"]
        down = run(bumped(-step)).pricing.npvs["trade"]
        assert result.gradient.values[i]*1e-4 == pytest.approx(
            (up-down)/(2*step)*1e-4, abs=1e-5, rel=1e-6)


def test_single_currency_custom_index_observed_today_matches_lgm_and_aad():
    from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva
    from tests.unit.numerical.test_lgm_xva_aad import compare_all_paths
    req = lgm_request("GBP", observed_today=True)
    original = req.portfolio.trades[0]
    old_name = original.legs[1].index
    spec = IndexOverrideSpec("GBP-LOCAL-3M", "UK", "A360", 0, "MF", False)
    trade = replace(original, legs=(original.legs[0], replace(original.legs[1], index=spec.identifier)))
    req = replace(req, portfolio=Portfolio((trade,)),
                  market=replace(req.market, fixings={(spec.identifier, ASOF): req.market.fixings[old_name, ASOF]},
                                 index_conventions=IndexConventionRegistry({spec.identifier:spec})),
                  market_configuration=replace(req.market_configuration,projection_curves={spec.identifier:"projection"}))
    plan = prepare_lgm_xva(req)
    native = run(req)
    graph = evaluate_lgm_xva(plan, backend=NumericalBackend.numpy())
    compare_all_paths(plan, graph, native)
    assert plan.selection.index_convention_identity == req.market.index_conventions.identity


def test_native_scenario_registry_receipt_rejects_recompiled_known_index_and_binds_slices():
    from ingot.native_cross_currency import resolve_cross_currency_source
    from ingot.native_coupon_bindings import (
        bind_native_coupon_paths, native_swap_fixing_days, select_native_coupon_bindings,
    )
    from ingot.native_scenarios import compile_native_swap_cashflows
    from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
    from ingot.simulation.path_slices import ParentBoundPathSlice
    req=_configured_cross_request()
    registry=req.market.index_conventions
    market,_,bindings,_=resolve_cross_currency_source(req)
    assert market.paths.index_convention_identity==registry.identity
    swaps=tuple(t for t in req.portfolio.trades if isinstance(t,Swap))
    changed=dict(registry.definitions)
    known=changed["USD-LIBOR-3M"]
    changed[known.identifier]=replace(known,day_counter="A360")
    changed_registry=IndexConventionRegistry(changed)
    changed_flows=compile_native_swap_cashflows(swaps,req.settings,changed_registry)
    assert changed_flows!=bindings.cashflows
    with pytest.raises(ValueError,match="index convention registry differs"):
        bind_native_coupon_paths(changed_flows,market,
            fixing_days_by_leg=native_swap_fixing_days(swaps,changed_registry),
            fixings=req.market.fixings,today_fixing=req.settings.today_fixing,
            index_conventions=changed_registry)
    with pytest.raises(ValueError,match="index convention registry differs"):
        bind_native_coupon_paths(bindings.cashflows,market,
            fixing_days_by_leg=native_swap_fixing_days(swaps,registry),
            fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    sliced=ParentBoundPathSlice.from_parent(market.paths,3,8)
    assert sliced.paths.index_convention_identity==registry.identity
    with pytest.raises(ValueError,match="exact parent run"):
        replace(sliced,paths=replace(sliced.paths,index_convention_identity=None))
    with pytest.raises(ValueError,match="SHA256"):
        replace(sliced.paths,index_convention_identity="bad")
    child=replace(market,paths=sliced.paths)
    bound=bind_native_coupon_paths(bindings.cashflows,child,
            fixing_days_by_leg=native_swap_fixing_days(swaps,registry),
            fixings=req.market.fixings,today_fixing=req.settings.today_fixing,
            index_conventions=registry)
    actual=price_lgm_swap_path_marks(select_native_coupon_bindings(bound,
                                                      flows=bindings.cashflows,as_swaps=True))
    expected=price_lgm_swap_path_marks(bindings)
    for trade,values in expected.marks.items():
        np.testing.assert_array_equal(actual.marks[trade],values[:,3:8])
