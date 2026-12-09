"""Actual resolved deterministic pricing, not synthetic polynomial oracle."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DatedCurve, FXForward,
    MarketConfiguration, MarketInputs, Portfolio, Swap, SwapLeg,
    ValuationContext, ValuationSettings,
)
from ingot.aad import (
    FlatOptionletVolQuote, prepare_capfloor_npv, prepare_fx_forward_npv, prepare_swap_npv,
)
from ingot.domain.trades import CapFloorTrade
from ingot.market.fx_spot import FxSpotQuote
from ingot.market_risk.batched_exact import prepare_batched_exact
from ingot.market_risk.batched_bridge import run_batched_market_risk
from ingot.market_risk.shocks import MarketShockBatch, ShockAxis
from ingot.market_risk.surrogate import (
    ResolvedSurrogateBook, fit_gradient_loss_surrogate, refine_surrogate_tail,
)
from ingot.market_risk.exact_reference import weighted_var_es

ASOF = date(2025, 1, 2)


def resolved_source(include_options=True):
    days = (ASOF, date(2025, 7, 2), date(2026, 9, 7), date(2029, 1, 2))
    curves = (
        DatedCurve("usd-discount", "USD", tuple(zip(days, (1., .985, .952, .882))), "A365F"),
        DatedCurve("usd-projection", "USD", tuple(zip(days, (1., .98, .936, .847))), "A360"),
        DatedCurve("eur-discount", "EUR", tuple(zip(days, (1., .99, .97, .91))), "A365F"),
    )
    config = MarketConfiguration("mixed-risk-market", {"USD": "usd-discount", "EUR": "eur-discount"},
                                 {"USD-LIBOR-3M": "usd-projection"})
    market = MarketInputs(ASOF, curves, {}, "independent synthetic explicit-market sample")
    context = ValuationContext(ASOF, "USD")
    start, end = date(2025, 5, 5), date(2027, 5, 5)
    swap = Swap("swap", "CP", "NET", (
        SwapLeg(True, "USD", 6e6, "fixed", start, end, "6M", "US", "MF", "MF", "30/360",
                fixed_rate=.043),
        SwapLeg(False, "USD", 6e6, "float", start, end, "3M", "US", "MF", "MF", "A360",
                index="USD-LIBOR-3M", spread=.0004),
    ))
    fx = FXForward("fx", "CP", "NET", date(2026, 10, 12),
                   "EUR", 1_500_000, "USD", 1_650_000)
    spot = FxSpotQuote("EUR", "USD", 1.1, "explicit EUR/USD", ASOF)
    settings = ValuationSettings(use_at_par_coupons_trades=False)
    swap_plan = prepare_swap_npv(AnalyticsRequest(
        context, Portfolio((swap,)), market, config, settings,
        analytics=AnalyticsSelection(pricing=True, cashflows=False)))
    fx_plan = prepare_fx_forward_npv(fx, context, market, config, settlement_date=fx.maturity, spot=spot)
    plans = (swap_plan, fx_plan)
    if include_options:
        cap = CapFloorTrade(
            "cap", "CP", "NET", "USD", "USD-LIBOR-3M", "cap", 1.,
            18e6, .039, 0., 1., start, end,
            "3M", "US", "MF", "MF", "A360", "A360", 2, True)
        floor = replace(cap, trade_id="floor", option_type="floor", strike=.034, position=-1.)
        vol = FlatOptionletVolQuote("usd-flat", "USD-LIBOR-3M", ASOF,
                                    .009, "normal", "A365F")
        plans += tuple(prepare_capfloor_npv(t, context, market, config, quote=vol, at_par=False)
                       for t in (cap, floor))
    book = ResolvedSurrogateBook(plans)
    linear_source = dict(portfolio=Portfolio((swap, fx)), context=context, market=market,
                         market_configuration=config, spots=(spot,), settings=settings)
    return book, linear_source


def make_batch(book, prefix, count, seed, *, stress=False, zero=False):
    rng = np.random.default_rng(seed)
    definitions = book.risk_axis.definitions
    d = len(definitions)
    shocks = rng.normal(0., 1., (count, d))
    # Correlated rate nodes, light FX/vol shocks; explicitly positive target
    # vol and spot via bounded relative changes, no stochastic Q-path claim.
    rate_columns = [j for j, definition in enumerate(definitions) if definition.key.kind == "ZERO_RATE"]
    common = rng.normal(0., 1., (count, 1))
    shocks[:, rate_columns] = .005 * (.75*common + .66*shocks[:, rate_columns])
    shifts = []
    for j, definition in enumerate(definitions):
        kind = definition.key.kind
        if kind == "ZERO_RATE":
            shifts.append("absolute")
        else:
            width = .08 if kind == "FX_SPOT" else .18
            shocks[:, j] = np.clip(width*shocks[:, j], -.8, .8)
            shifts.append("relative")
    if zero:
        shocks[0] = 0.
    if stress:
        shocks[-1, rate_columns] = -.045
        for j in range(d):
            if j not in rate_columns:
                shocks[-1, j] = .65
    return MarketShockBatch(
        scenario_ids=tuple(f"{prefix}-{j}" for j in range(count)),
        axes=tuple(ShockAxis(definition, shift) for definition, shift in zip(definitions, shifts, strict=True)),
        shocks=shocks, weights=np.ones(count),
        base_values=dict(zip(book.risk_axis.keys, book.base_values, strict=True)),
        base_id="resolved-prior-close", reporting_currency=book.reporting_currency,
        provenance=f"independent simulated research fold {prefix}, seed {seed}", measure="P")


def test_actual_resolved_book_gradient_and_linear_exact_bridge():
    pytest.importorskip("torch")
    full, _ = resolved_source()
    # Independent central FD of the aggregate source book, physical absolute
    # node/spot/vol units, not a regression slope.
    gradient = full.differentiate()
    assert gradient.axis == full.risk_axis
    assert gradient.objective.value_currency == "USD"
    assert gradient.backend.name == "torch"
    base = np.asarray(full.base_values)
    for i, delta in enumerate(gradient.values):
        up, down = base.copy(), base.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        finite_difference = (full._price_row(up).npv-full._price_row(down).npv)/2e-6
        assert delta == pytest.approx(finite_difference, abs=.01, rel=5e-7)

    linear, source = resolved_source(False)
    batch = make_batch(linear, "linear-independent", 10, 5)
    exact = linear.exact_risk(batch)
    batched = run_batched_market_risk(prepare_batched_exact(**source), batch)
    np.testing.assert_allclose(exact.npvs, batched.npvs, rtol=1e-12, atol=1e-7)
    assert exact.base.npv == pytest.approx(batched.base.npv, abs=1e-7)


def test_anchor_quadratic_calibration_and_statistical_refinement():
    pytest.importorskip("torch")
    book, _ = resolved_source()
    train = make_batch(book, "train", 48, 10)
    calibration = make_batch(book, "cal", 25, 11)
    holdback = make_batch(book, "holdback", 12, 12, stress=True, zero=True)
    fit = fit_gradient_loss_surrogate(book, train, calibration, rank=4, residual_coverage=.9)
    prediction = fit.predict(holdback)
    assert prediction.losses[0] == 0.
    assert holdback.scenario_ids[-1] in prediction.out_of_support_ids
    assert prediction.batch_digest == holdback.digest
    assert not prediction.losses.array.flags.writeable
    assert fit.train_digest == train.digest and fit.calibration_digest == calibration.digest
    # Recompute the finite-sample order statistic independently on the held-out
    # calibration fold. Fit coefficients/directions never see this exact price.
    cal_losses = book.exact_losses(calibration, calibration.scenario_ids)
    shifts = calibration.scenario_value_matrix() - np.asarray(book.base_values)
    projected = (shifts/fit._scale.array) @ fit._directions.array.T
    design = np.column_stack([projected[:, i]*projected[:, j]
                              for i in range(fit.rank) for j in range(i, fit.rank)])
    predicted_cal = -(shifts @ np.asarray(fit.gradient.values)) + design @ fit._coefficients
    assert fit.residual_radius == np.sort(np.abs(cal_losses-predicted_cal))[23]
    with pytest.raises(ValueError, match="mandatory"):
        refine_surrogate_tail(fit, holdback, max_reprices=0)
    partial = refine_surrogate_tail(fit, holdback, confidence=.8,
                                   max_reprices=len(prediction.out_of_support_ids))
    assert not partial.is_certified
    assert partial.exact_count == len(prediction.out_of_support_ids)
    assert set(prediction.out_of_support_ids) <= set(dict(partial.refinement.exact_losses))
    exact = book.exact_risk(holdback, (.8,))
    full = refine_surrogate_tail(fit, holdback, confidence=.8)
    assert full.is_certified and full.exact_count == len(holdback.scenario_ids)
    assert full.risk == exact.tail_risk[0]


def test_fold_binding_leakage_and_unsupported_scope():
    pytest.importorskip("torch")
    book, _ = resolved_source()
    train = make_batch(book, "train", 24, 1)
    cal = make_batch(book, "cal", 15, 2)
    for wrong in (
        replace(cal, reporting_currency="EUR"),
        replace(cal, base_id="other-base"),
        replace(cal, weights=tuple([1.]*14+[2.])),
        replace(cal, scenario_ids=("train-0", *cal.scenario_ids[1:])),
    ):
        with pytest.raises(ValueError):
            fit_gradient_loss_surrogate(book, train, wrong, residual_coverage=.9)
    overlapping = replace(cal, shocks=np.vstack((train.shocks[0], cal.shocks[1:])))
    with pytest.raises(ValueError, match="market levels overlap"):
        fit_gradient_loss_surrogate(book, train, overlapping, residual_coverage=.9)
    fit = fit_gradient_loss_surrogate(book, train, cal, residual_coverage=.9)
    with pytest.raises(ValueError, match="scenario identities"):
        fit.predict(cal)
    with pytest.raises(ValueError, match="market levels"):
        fit.predict(replace(cal, scenario_ids=tuple(f"copy-{i}" for i in range(15))))
    with pytest.raises(ValueError, match="insufficient calibration"):
        fit_gradient_loss_surrogate(book, train, cal, residual_coverage=.99)
    with pytest.raises(ValueError, match="trade IDs"):
        ResolvedSurrogateBook((book.plans[0], book.plans[0]))
    with pytest.raises(TypeError, match="fit_gradient"):
        replace(fit, residual_radius=0.)


def test_no_inference_mode_silent_zero_gradient():
    torch = pytest.importorskip("torch")
    book, _ = resolved_source()
    with torch.inference_mode(), pytest.raises(ValueError, match="inference mode"):
        book.differentiate()
    with torch.no_grad():
        assert any(book.differentiate().values)


def test_numpy_book_and_source_conflict_guards_without_optional_torch():
    book, source = resolved_source(False)
    immutable_plans = list(book.plans)
    snapshot = ResolvedSurrogateBook(immutable_plans)
    immutable_plans.clear()
    assert snapshot.identity == book.identity and snapshot.plans == book.plans

    batch = make_batch(book, "independent", 5, 6)
    exact = book.exact_risk(batch)
    batched = run_batched_market_risk(prepare_batched_exact(**source), batch)
    np.testing.assert_allclose(exact.npvs, batched.npvs, atol=1e-7, rtol=1e-12)

    swap = source["portfolio"].trades[0]
    market = source["market"]
    discount = market.curves[0]
    revised_curve = replace(discount, knots=(*discount.knots[:-1], (discount.knots[-1][0], .86)))
    changed = replace(market, curves=(revised_curve, *market.curves[1:]))
    revised = prepare_swap_npv(AnalyticsRequest(
        source["context"], Portfolio((swap,)), changed, source["market_configuration"],
        source["settings"], analytics=AnalyticsSelection(pricing=True, cashflows=False)))
    with pytest.raises(ValueError, match="physical curve snapshot"):
        ResolvedSurrogateBook((*book.plans, revised))

    mixed, _ = resolved_source(True)
    cap, floor = mixed.plans[-2:]
    changed_quote = replace(floor.quote, day_count="A360")
    altered = prepare_capfloor_npv(floor.trade, source["context"], market,
                                   source["market_configuration"], quote=changed_quote, at_par=False)
    with pytest.raises(ValueError, match="physical source quote"):
        ResolvedSurrogateBook((cap, altered))
    shifted = replace(cap.quote, model="shifted_lognormal", displacement=.08, volatility=.2)
    shifted_plan = prepare_capfloor_npv(cap.trade, source["context"], market,
                                        source["market_configuration"], quote=shifted, at_par=False)
    with pytest.raises(ValueError, match="shifted-Black scenario domain"):
        ResolvedSurrogateBook((shifted_plan,))


def test_proxy_cannot_silently_treat_zero_optionlet_vol_as_supported_market():
    pytest.importorskip("torch")
    book, _ = resolved_source()
    train = make_batch(book, "train", 24, 77)
    cal = make_batch(book, "cal", 15, 78)
    holdout = make_batch(book, "holdout", 8, 79)
    vol = next(j for j, d in enumerate(book.risk_axis.definitions)
               if d.key.kind == "OPTIONLET_VOLATILITY")
    invalid = holdout.shocks.copy()
    # MarketShockBatch allows zero as an absolute vol level; the supported
    # resolved optionlet graph requires strictly positive volatility.
    invalid[0, vol] = -1.
    fit = fit_gradient_loss_surrogate(book, train, cal, residual_coverage=.9)
    with pytest.raises(ValueError, match="strictly positive.*volatility"):
        fit.predict(replace(holdout, shocks=invalid))
    with pytest.raises(TypeError, match="fitted research surrogate"):
        replace(fit.predict(holdout), residual_radius=0.)


def test_mixed_nonlinear_source_exact_losses_match_independent_quantlib_optionlets():
    import QuantLib as ql
    from math import exp
    from ingot.conventions.daycounts import day_counter
    from ingot.conventions.calendars import resolve_calendar
    from ingot.conventions.indices import make_index

    book, source = resolved_source()
    linear, linear_source = resolved_source(False)
    batch = make_batch(book, "native-ql-comparison", 3, 823, zero=True)
    levels = batch.scenario_value_matrix()
    source_positions = {key: j for j, key in enumerate(book.risk_axis.keys)}
    positions = tuple(source_positions[key] for key in linear.risk_axis.keys)
    linear_batch = replace(batch, axes=tuple(batch.axes[j] for j in positions),
        shocks=batch.shocks[:, positions], base_values=dict(zip(linear.risk_axis.keys, linear.base_values)))
    linear_exact = run_batched_market_risk(prepare_batched_exact(**linear_source), linear_batch)
    actual = book.exact_risk(batch)

    def native_optionlets(row, plan):
        trade, quote = plan.trade, plan.quote
        selected = dict(plan.selection.curve_sources)
        curves = {}
        for raw in source["market"].curves:
            if raw.curve_id not in selected:
                continue
            dc = day_counter(raw.day_count)
            days = [ql.Date.from_date(day) for day, _ in raw.knots]
            dfs = [1.]
            for day in days[1:]:
                node = next(k for k in book.risk_axis.keys if k.kind == "ZERO_RATE"
                            and k.qualifier == raw.curve_id
                            and k.coordinate_value("date") == day.to_date().isoformat())
                dfs.append(exp(-row[source_positions[node]]*dc.yearFraction(days[0], day)))
            curves[raw.curve_id] = ql.YieldTermStructureHandle(ql.DiscountCurve(days, dfs, dc))
        config = source["market_configuration"]
        settings = ql.Settings.instance()
        previous = settings.evaluationDate, settings.enforcesTodaysHistoricFixings, ql.IborCoupon.usingAtParCoupons()
        try:
            settings.evaluationDate = ql.Date.from_date(ASOF)
            settings.enforcesTodaysHistoricFixings = True
            ql.IborCoupon.createIndexedCoupons()
            index = make_index(trade.index, forwarding_curve=curves[config.projection_curves[trade.index]])
            calendar = resolve_calendar(trade.calendar)
            schedule = ql.Schedule(ql.Date.from_date(trade.start), ql.Date.from_date(trade.end),
                ql.Period(trade.index_period), calendar, ql.ModifiedFollowing, ql.ModifiedFollowing,
                ql.DateGeneration.Forward, False)
            leg = ql.IborLeg([trade.notional], schedule, index, day_counter(trade.coupon_day_count),
                             ql.ModifiedFollowing, [trade.fixing_days], [trade.gearing], [trade.spread],
                             paymentCalendar=calendar, withIndexedCoupons=True)
            instrument = ql.Cap(leg, [trade.strike]) if trade.option_type == "cap" else ql.Floor(leg, [trade.strike])
            vol = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
                ql.Date.from_date(ASOF), ql.NullCalendar(), ql.Unadjusted,
                row[source_positions[quote.definition.key]], day_counter(quote.day_count), ql.Normal))
            instrument.setPricingEngine(ql.BachelierCapFloorEngine(curves[config.discount_curves[trade.currency]], vol))
            return trade.position*instrument.NPV()
        finally:
            settings.evaluationDate, settings.enforcesTodaysHistoricFixings, was_par = previous
            (ql.IborCoupon.createAtParCoupons if was_par else ql.IborCoupon.createIndexedCoupons)()

    expected = linear_exact.npvs + np.asarray([
        sum(native_optionlets(row, p) for p in book.plans[-2:]) for row in levels])
    np.testing.assert_allclose(actual.npvs, expected, rtol=1e-12, atol=2e-7)
