"""Independent native API scenario, pricing, curve and finite-difference checks."""
from collections import Counter
from dataclasses import replace
from datetime import date
from math import exp, log

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, DepositQuote, MarketConfiguration,
    MarketInputs, ModelConfiguration, NativeCreditConfiguration, NativeCurveRecipe,
    NativeNettingCredit, NativeScenarioConfiguration, NativeSensitivityConfiguration,
    Portfolio, Swap, SwapLeg, SwapRateQuote, ValuationContext, ValuationSettings,
    native_quote_factor, native_zero_node_factor, run, prepare, simulate, value,
)
from ingot.credit import HazardRateNodes
from ingot.market import native_recipes
from ingot.errors import UnsupportedAnalyticsError
from ingot.sensitivity.arithmetic import ShiftSpec
from ingot.simulation.lgm import LGMParams


ASOF = date(2024, 2, 29)
START = date(2024, 4, 2)
END = date(2026, 4, 2)
HORIZON = date(2028, 6, 1)
CURRENCY = "GBP"
INDEX = "GBP-LIBOR-3M"
DISCOUNT = "collateral-discount"
PROJECTION = "three-month-forward"


def _request(*, alpha=.01, full=True):
    swap = Swap("swap", "cp", "netting", (
        SwapLeg(True, CURRENCY, 1e6, "fixed", START, END, "1Y", "UK", "MF", "MF",
                "ACT/365F", fixed_rate=.04),
        SwapLeg(False, CURRENCY, 1e6, "float", START, END, "3M", "UK", "MF", "MF",
                "ACT/365F", index=INDEX, spread=.001, fixing_days_explicit=False),
    ))
    # Three clocks intentionally differ. Nontrivial curve nodes straddle the
    # leap-year boundary, so numeric-time discounting on the wrong clock fails.
    curves = (
        DatedCurve(DISCOUNT, CURRENCY, ((ASOF, 1.), (date(2025, 6, 1), .96), (HORIZON, .86)),
                   "ACT/360"),
        DatedCurve(PROJECTION, CURRENCY, ((ASOF, 1.), (date(2025, 6, 1), .94), (HORIZON, .83)),
                   "ACT/365F"),
    )
    market = MarketInputs(ASOF, curves, {}, "constructed GBP example")
    model = ModelConfiguration(
        {CURRENCY: LGMParams.constant(alpha, .03, model_reference_date=ASOF,
                                      model_day_counter="ACT/360")},
        {CURRENCY: DISCOUNT}, (CURRENCY,), (), ((1.,),), CURRENCY, "ACT/ACT")
    scenario = NativeScenarioConfiguration((ASOF, date(2025, 3, 1), date(2026, 5, 1)), 64, 42)
    cp = HazardRateNodes("cp", ASOF, "ACT/365F", (ASOF, HORIZON), (.03, .03),
                         "error", "constructed independent hazard")
    own = HazardRateNodes("own", ASOF, "ACT/360", (ASOF, HORIZON), (.02, .02),
                          "error", "constructed independent hazard")
    credit = NativeCreditConfiguration((NativeNettingCredit("netting", "cp", cp, own, .4, .3),))
    disc_factor = native_zero_node_factor(DISCOUNT, HORIZON)
    proj_factor = native_zero_node_factor(PROJECTION, HORIZON)
    risk = NativeSensitivityConfiguration(
        (ShiftSpec(disc_factor, .0001), ShiftSpec(proj_factor, .0001)),
        ((disc_factor, proj_factor),))
    return AnalyticsRequest(
        ValuationContext(ASOF, CURRENCY), Portfolio((swap,)), market,
        MarketConfiguration("configured-market", {CURRENCY: DISCOUNT}, {INDEX: PROJECTION}),
        model=model, scenario=scenario, credit=credit, risk=risk,
        analytics=AnalyticsSelection(simulation=full, exposure=full, xva=full, sensitivity=full))


def _qlcurve(curve):
    dates, values = zip(*curve.knots)
    counter = ql.Actual360() if curve.day_count == "A360" else ql.Actual365Fixed()
    return ql.DiscountCurve([ql.Date.from_date(day) for day in dates], list(values), counter)


def _ql_value(curves, fixed_rate=.04, start=START, end=END, *, spread=.001,
              rule=ql.DateGeneration.Forward):
    """Independent QL swap, not INGOT cashflow compiler or price callback."""
    original = ql.Settings.instance().evaluationDate
    previous = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date.from_date(ASOF)
        ql.IborCoupon.createIndexedCoupons()
        discount, projection = map(_qlcurve, curves)
        index = ql.GBPLibor(ql.Period("3M"), ql.YieldTermStructureHandle(projection))
        fixed, floating = tuple(ql.Schedule(
            ql.Date.from_date(start), ql.Date.from_date(end), ql.Period(tenor),
            ql.UnitedKingdom(), ql.ModifiedFollowing, ql.ModifiedFollowing,
            rule, False) for tenor in ("1Y", "3M"))
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1e6, fixed, fixed_rate, ql.Actual365Fixed(),
                             floating, index, spread, ql.Actual365Fixed(),
                             ql.ModifiedFollowing, True)
        swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount)))
        flows = tuple((coupon.date().to_date(), sign * coupon.amount() * discount.discount(coupon.date()))
                      for sign, leg in ((-1., swap.fixedLeg()), (1., swap.floatingLeg()))
                      for coupon in leg if coupon.date() > ql.Date.from_date(ASOF))
        return swap.NPV(), flows
    finally:
        ql.Settings.instance().evaluationDate = original
        (ql.IborCoupon.createAtParCoupons if previous else ql.IborCoupon.createIndexedCoupons)()


def _bump(curve, delta):
    last, df = curve.knots[-1]
    day_count = 360 if curve.day_count == "A360" else 365
    t = (last - ASOF).days / day_count
    return replace(curve, knots=(*curve.knots[:-1], (last, df * exp(-delta*t))))


def test_native_zero_vol_paths_and_static_credit_match_independent_cashflow_discounting():
    req = _request(alpha=0.)
    result = run(replace(req, analytics=AnalyticsSelection(exposure=True, xva=True)))
    expected_npv, ql_flows = _ql_value(req.market.curves)
    assert result.pricing.npvs["swap"] == pytest.approx(expected_npv, abs=1e-7)
    staged_plan = prepare(request=req)
    staged_market = simulate(plan=staged_plan)
    staged_values = value(plan=staged_plan, scenarios=staged_market)
    np.testing.assert_allclose(staged_values.marks["swap"][0], expected_npv,
                               atol=1e-7, rtol=0)
    raw = result.exposure.raw_cube
    dfl = result.exposure.deflated_cube
    discount = _qlcurve(req.market.curves[0])
    expected_numeraires = [1 / discount.discount(ql.Date.from_date(day)) for day in raw.dates]
    np.testing.assert_allclose(result.simulation.numeraires[CURRENCY][:, 0],
                               expected_numeraires, atol=1e-13, rtol=0)
    expected = np.array([sum(pv for payment, pv in ql_flows if payment > day)
                         for day in raw.dates])
    np.testing.assert_allclose(np.asarray(dfl.values[0]),
                               np.tile(expected, (req.scenario.path_count, 1)),
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.asarray(raw.marks[0]),
        np.tile(expected * expected_numeraires, (req.scenario.path_count, 1)), atol=1e-7, rtol=0)
    cp_s = [exp(-.03 * (day - ASOF).days / 365) for day in raw.dates]
    own_s = [exp(-.02 * (day - ASOF).days / 360) for day in raw.dates]
    cva = .6 * sum(max(v, 0) * (a-b) for v, a, b in zip(expected[1:], cp_s, cp_s[1:]))
    dva = .7 * sum(max(-v, 0) * (a-b) for v, a, b in zip(expected[1:], own_s, own_s[1:]))
    assert result.xva.cva == pytest.approx(cva, abs=1e-8)
    assert result.xva.dva == pytest.approx(dva, abs=1e-8)
    assert set(req.scenario.observation_dates) < set(raw.dates)


def test_native_stochastic_dual_curve_has_exact_t0_and_netting_cancellation():
    req = _request()
    selection = AnalyticsSelection(simulation=True, exposure=True, xva=True)
    result = run(replace(req, analytics=selection))
    oracle, _ = _ql_value(req.market.curves)
    raw = np.asarray(result.exposure.raw_cube.marks)
    np.testing.assert_allclose(raw[0, :, 0], oracle, rtol=0, atol=1e-7)
    assert np.max(np.ptp(raw[0], axis=0)) > 1_000
    assert result.xva.cva > 0 and result.xva.dva > 0
    assert np.array_equal(result.simulation.rate_states[CURRENCY],
                          run(replace(req, analytics=selection)).simulation.rate_states[CURRENCY])
    # Opposite swaps are summed on each path before exposure's positive part.
    opposite = replace(req.portfolio.trades[0], trade_id="reverse",
                       legs=tuple(replace(leg, payer=not leg.payer)
                                  for leg in req.portfolio.trades[0].legs))
    netted = run(replace(req, portfolio=Portfolio((*req.portfolio.trades, opposite)),
                         analytics=selection))
    values = np.asarray(netted.exposure.raw_cube.marks)
    np.testing.assert_array_equal(values[0], -values[1])
    profile = netted.exposure.profiles["netting"]
    assert all(v == 0. for v in (*profile.epe, *profile.ene, *profile.pfe))
    assert netted.xva.cva == netted.xva.dva == 0.
    changed = run(replace(req, analytics=selection,
                          scenario=replace(req.scenario, seed=43)))
    # QL's JoeKuoD7 direction table is deterministic on this dimension;
    # the seed is a source identity, not an independent randomized replicate.
    assert changed.simulation.identity != result.simulation.identity


def test_native_zero_node_sensitivity_matches_independent_ql_two_factor_repricing():
    req = _request()
    result = run(replace(req, analytics=AnalyticsSelection(sensitivity=True)))
    base, _ = _ql_value(req.market.curves)
    assert result.sensitivity.base_npv == pytest.approx(base, abs=1e-7)
    d, p = req.market.curves
    up = []
    for index, sensitivity in enumerate(result.sensitivity.factors):
        bumped = list(req.market.curves)
        bumped[index] = _bump(bumped[index], .0001)
        pos, _ = _ql_value(bumped)
        bumped[index] = _bump(req.market.curves[index], -.0001)
        neg, _ = _ql_value(bumped)
        up.append(pos)
        assert sensitivity.delta_pnl == pytest.approx((pos-neg)/2, abs=1e-7)
        assert sensitivity.gamma_pnl == pytest.approx(pos + neg - 2*base, abs=1e-7)
    joint, _ = _ql_value((_bump(d, .0001), _bump(p, .0001)))
    assert result.sensitivity.crosses[0].cross_gamma_pnl == pytest.approx(
        joint - up[0] - up[1] + base, abs=1e-7)


def _recipe_market():
    deposit = NativeCurveRecipe(DISCOUNT, CURRENCY, tuple(
        DepositQuote(f"deposit-{t}", r, t, 0, "UK", "MF", False, "ACT/365F")
        for t, r in (("3M", .03), ("1Y", .032), ("3Y", .036), ("5Y", .04))),
        "ACT/360")
    projection = NativeCurveRecipe(PROJECTION, CURRENCY, (
        DepositQuote("short", .04, "3M", 0, "UK", "MF", False, "ACT/365F"),
        SwapRateQuote("swap-2y", .043, "2Y", 0, "UK", "MF", False,
                      "1Y", "ACT/365F", INDEX, "MF"),
        SwapRateQuote("swap-4y", .046, "4Y", 0, "UK", "MF", False,
                      "1Y", "ACT/365F", INDEX, "MF"),
    ), "ACT/365F", discount_curve_id=DISCOUNT)
    # Reverse the order deliberately: build the dependency first.
    return MarketInputs(ASOF, (projection, deposit), {}, "constructed raw GBP market quotes")


def _demand_scoped_request():
    projection, deposit = _recipe_market().curves
    funding = replace(deposit, curve_id="bootstrap-discount")
    discount = replace(projection, curve_id=DISCOUNT, day_count=deposit.day_count,
                       discount_curve_id=funding.curve_id)
    unused = replace(deposit, curve_id="unused-projection")
    req = _request(full=False)
    dependency_quote = native_quote_factor(funding.curve_id, "deposit-3Y")
    projection_quote = native_quote_factor(PROJECTION, "swap-2y")
    return replace(
        req,
        market=replace(req.market, curves=(projection, unused, discount, funding)),
        market_configuration=replace(req.market_configuration, projection_curves={
            INDEX: PROJECTION, "GBP-LIBOR-6M": unused.curve_id,
        }),
        analytics=AnalyticsSelection(sensitivity=True),
        risk=NativeSensitivityConfiguration(
            (ShiftSpec(dependency_quote, .0001), ShiftSpec(projection_quote, .0001)),
            ((dependency_quote, projection_quote),),
        ),
    )


def test_demand_scoped_market_matches_cold_base_and_every_bump(monkeypatch):
    request = _demand_scoped_request()
    builds = []
    real_build = native_recipes.build_native_curve

    def count_build(asof, recipe, **kwargs):
        builds.append(recipe.curve_id)
        return real_build(asof, recipe, **kwargs)

    monkeypatch.setattr(native_recipes, "build_native_curve", count_build)
    full = run(request)
    assert Counter(builds) == {key: 6 for key in
                               (DISCOUNT, PROJECTION, "bootstrap-discount", "unused-projection")}
    builds.clear()
    scoped = run(request, demand_scoped_market=True)
    assert builds == ["bootstrap-discount", DISCOUNT, PROJECTION] * 6
    assert scoped.pricing == full.pricing
    assert scoped.pricing.cashflows
    assert scoped.sensitivity == full.sensitivity
    assert tuple(s.kind for s in scoped.sensitivity.scenarios) == (
        "base", "up", "down", "up", "down", "joint_up",
    )
    assert scoped.sensitivity.scenarios[1].npv != scoped.sensitivity.base_npv
    assert scoped.market.projection_roles == ((INDEX, PROJECTION),)
    assert dict(full.market.projection_roles)["GBP-LIBOR-6M"] == "unused-projection"
    for name in ("built_curves", "curve_calibrations"):
        assert getattr(scoped.market, name) == tuple(
            entry for entry in getattr(full.market, name) if entry.curve_id != "unused-projection")


def test_demand_scoped_market_only_skips_unused_builder_failure(monkeypatch):
    request = _demand_scoped_request()
    real_build = native_recipes.build_native_curve
    poisoned = "unused-projection"

    def poison(asof, recipe, **kwargs):
        if recipe.curve_id == poisoned:
            raise ValueError(f"fixture builder failure: {poisoned}")
        return real_build(asof, recipe, **kwargs)

    monkeypatch.setattr(native_recipes, "build_native_curve", poison)
    with pytest.raises(ValueError, match="fixture builder failure: unused-projection"):
        run(request)
    assert run(request, demand_scoped_market=True).sensitivity is not None
    poisoned = "bootstrap-discount"
    with pytest.raises(ValueError, match="fixture builder failure: bootstrap-discount"):
        run(request, demand_scoped_market=True)


def test_demand_scoped_market_rejects_scenarios_and_unselected_risk_axis():
    with pytest.raises(UnsupportedAnalyticsError, match="deterministic swap"):
        run(_request(), demand_scoped_market=True)
    request = _demand_scoped_request()
    unused = native_quote_factor("unused-projection", "deposit-3Y")
    request = replace(request, risk=NativeSensitivityConfiguration((ShiftSpec(unused, .0001),)))
    for scoped in (False, True):
        with pytest.raises(ValueError, match="risk factor must identify a selected native curve"):
            run(request, demand_scoped_market=scoped)


def test_quote_curve_recipes_reprice_helpers_and_raw_quote_risk_rebuilds_dependencies():
    req = replace(_request(), market=_recipe_market(),
                  analytics=AnalyticsSelection(sensitivity=True),
                  risk=NativeSensitivityConfiguration((
                      ShiftSpec(native_quote_factor(DISCOUNT, "deposit-3Y"), .0001),
                      ShiftSpec(native_quote_factor(PROJECTION, "swap-2y"), .0001),
                  )))
    result = run(req)
    built = {curve.curve_id: curve for curve in result.market.built_curves}
    calibrations = {item.curve_id: item for item in result.market.curve_calibrations}
    assert tuple(calibrations) == (DISCOUNT, PROJECTION)
    assert calibrations[PROJECTION].dependency_identity == calibrations[DISCOUNT].source_identity
    assert max(abs(p.residual) for item in calibrations.values() for p in item.pillars) < 1e-10
    # Independently check the deposit price equations, and the fitted 2Y
    # par swap against an actual QL VanillaSwap (not a helper impliedQuote).
    d = _qlcurve(built[DISCOUNT])
    for quote in req.market.curves[1].quotes:
        maturity = ql.UnitedKingdom().advance(ql.Date.from_date(ASOF), ql.Period(quote.tenor),
                                              ql.ModifiedFollowing, False)
        accrual = ql.Actual365Fixed().yearFraction(ql.Date.from_date(ASOF), maturity)
        assert (1/d.discount(maturity) - 1) / accrual == pytest.approx(quote.rate, abs=1e-10)
    # The two helper rates should reproduce the exact helper conventions.
    old = ql.Settings.instance().evaluationDate
    today = ql.Date.from_date(ASOF)
    try:
        ql.Settings.instance().evaluationDate = today
        for quote in req.market.curves[0].quotes[1:]:
            maturity = (today + ql.Period(quote.tenor)).to_date()
            # QL's swap with indexed coupons forecasts today's fixing; unlike
            # the native trade context this synthetic helper uses no history.
            val, _ = _ql_value((built[DISCOUNT], built[PROJECTION]), quote.rate,
                              start=ASOF, end=maturity, spread=0., rule=ql.DateGeneration.Backward)
            assert val == pytest.approx(0., abs=1e-6)
    finally:
        ql.Settings.instance().evaluationDate = old

    # Independent direct shifted recipe runs: quote shifts must rebootstrap
    # the forwarding curve using the bumped discount dependency.
    for factor in result.sensitivity.factors:
        valuations, identities = [], []
        for delta in (.0001, -.0001):
            recipes = []
            for spec in req.market.curves:
                recipes.append(replace(spec, quotes=tuple(
                    replace(q, rate=q.rate + delta)
                    if spec.curve_id == factor.key.qualifier
                    and q.quote_id == factor.key.coordinate_value("quote") else q
                    for q in spec.quotes)))
            shifted = run(replace(req, market=replace(req.market, curves=tuple(recipes)),
                                  analytics=AnalyticsSelection()))
            valuations.append(shifted.pricing.npvs["swap"])
            identities.append(dict(shifted.market.curve_identities)[PROJECTION])
        assert identities[0] != identities[1]
        assert factor.delta_pnl == pytest.approx((valuations[0]-valuations[1])/2, abs=1e-8)
    assert run(replace(req, analytics=AnalyticsSelection())).market.curve_identities == result.market.curve_identities


def test_native_unsupported_setup_fails_closed():
    req = _request()
    with pytest.raises(UnsupportedAnalyticsError, match="at-par"):
        run(replace(req, settings=ValuationSettings(use_at_par_coupons_trades=True)))
    with pytest.raises(ValueError, match="horizon"):
        run(replace(req, scenario=replace(req.scenario, observation_dates=(ASOF, date(2025, 3, 1)))))
    with pytest.raises(ValueError, match="credit"):
        wrong = replace(req.credit.netting_sets[0], netting_set="other")
        run(replace(req, credit=NativeCreditConfiguration((wrong,))))
    with pytest.raises(ValueError, match="netting set"):
        other = replace(req.portfolio.trades[0], trade_id="other-cp", counterparty="different")
        run(replace(req, portfolio=Portfolio((*req.portfolio.trades, other))))
    with pytest.raises(ValueError, match="non-asof"):
        run(replace(req, risk=NativeSensitivityConfiguration((ShiftSpec(
            native_zero_node_factor(DISCOUNT, ASOF), .0001),))))
    with pytest.raises(UnsupportedAnalyticsError, match="model discount curve"):
        run(replace(req, model=replace(req.model, model_discount_curves={CURRENCY: PROJECTION},
            rate_parameters={CURRENCY: LGMParams.constant(.01, .03,
                model_reference_date=ASOF, model_day_counter="ACT/365F")})))
    with pytest.raises(ValueError, match="dependencies"):
        recipes = _recipe_market()
        broken = replace(recipes.curves[0], discount_curve_id="missing")
        run(replace(req, market=replace(recipes, curves=(broken, recipes.curves[1])),
                    analytics=AnalyticsSelection()))


def test_native_asof_fixing_policy_is_shared_by_deterministic_and_scenario_pricing():
    req = _request(full=False)
    trade = req.portfolio.trades[0]
    trade = replace(trade, legs=tuple(replace(leg, start=ASOF) for leg in trade.legs))
    req = replace(req, portfolio=Portfolio((trade,)),
                  analytics=AnalyticsSelection(exposure=True, xva=True))
    with pytest.raises(ValueError, match="fixing"):
        run(req)
    history = {(INDEX, ASOF): .08}
    observed = run(replace(req, market=replace(req.market, fixings=history)))
    projected_req = replace(req, settings=ValuationSettings(today_fixing="projected"))
    projected = run(replace(projected_req, market=replace(req.market, fixings=history)))
    assert observed.pricing.npvs["swap"] != projected.pricing.npvs["swap"]
    for result in (observed, projected):
        np.testing.assert_allclose(np.asarray(result.exposure.raw_cube.marks[0])[:, 0],
                                   result.pricing.npvs["swap"], atol=1e-7, rtol=0)
    assert run(projected_req).pricing.npvs == projected.pricing.npvs


def test_bootstrap_does_not_consume_caller_quantlib_fixing_history():
    req = replace(_request(full=False), market=_recipe_market())
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_enforce = settings.enforcesTodaysHistoricFixings
    old_mode = ql.IborCoupon.usingAtParCoupons()
    index = ql.GBPLibor(ql.Period("3M"))
    series = index.timeSeries()
    history = list(zip(series.dates(), series.values()))
    try:
        before = run(req)
        index.addFixing(ql.Date.from_date(ASOF), .99, True)
        settings.enforcesTodaysHistoricFixings = True
        after = run(req)
        assert before.market.curve_identities == after.market.curve_identities
        assert before.pricing.npvs == after.pricing.npvs
        assert index.timeSeries()[ql.Date.from_date(ASOF)] == .99
        assert settings.enforcesTodaysHistoricFixings is True
        assert settings.evaluationDate == old_date
        assert ql.IborCoupon.usingAtParCoupons() == old_mode
    finally:
        index.clearFixings()
        if history:
            index.addFixings(*zip(*history), True)
        settings.enforcesTodaysHistoricFixings = old_enforce
