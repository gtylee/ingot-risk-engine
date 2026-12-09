"""Actual native QL oracle vs shared float64 NumPy/Torch NPV and AAD."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import exp, fsum, log

import numpy as np
import pytest

from ingot import (AnalyticsRequest, DatedCurve, MarketConfiguration, MarketInputs,
                   Portfolio, Swap, SwapLeg, ValuationContext, ValuationSettings, run)
from ingot.aad import NumericalBackend, differentiate_swap_npv, evaluate_swap_npv, prepare_swap_npv
from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.daycounts import year_fraction
from ingot.errors import UnsupportedAnalyticsError


ASOF = date(2025, 1, 2)
NODES = (ASOF, date(2025, 7, 2), date(2028, 1, 2))
START, END = date(2024, 10, 2), date(2026, 5, 15)


def _request(currency, *, aliases=False, at_par=True):
    # Distinct curve clocks (both linear-in-calendar-day supported DFs), a
    # historical negative fixing, off-grid first stub and coupon lag.
    calendar, family, dc = {
        "USD": ("US", "USD-LIBOR", "ACT/360"),
        "GBP": ("UK", "GBP-LIBOR", "ACT/365F"),
    }[currency]
    indices = (family + "-3M", family + "-6M", family + "-12M") if aliases else (family + "-3M",)
    trades, history = [], {}
    for i, index in enumerate(indices):
        tenor = index.rsplit("-", 1)[1]
        trade = Swap(f"swap-{i+1}", "CPTY", "NET", (
            SwapLeg(i % 2 == 0, currency, 1_200_000 + i * 100_000, "fixed",
                    START, END, "1Y", calendar, "ModifiedFollowing", "ModifiedFollowing",
                    "30/360", fixed_rate=-0.004 if currency == "GBP" else .031,
                    first_date=date(2025, 5, 15)),
            SwapLeg(i % 2 != 0, currency, 1_200_000 + i * 100_000, "float",
                    START, END, tenor, calendar, "ModifiedFollowing", "ModifiedFollowing",
                    dc, index=index, spread=.0008, fixing_days=2,
                    first_date=date(2025, 2, 3), payment_lag=2),
        ))
        trades.append(trade)
        for coupon in compile_schedule(native_swap_schedule(trade.legs[1])):
            fixing = coupon.index_dates.fixing_date
            if fixing <= ASOF:
                history[index, fixing] = -0.003
    discount_dfs = (1., 1.001, .968) if currency == "GBP" else (1., .985, .942)
    projection_dfs = (1., 1.002, .954) if currency == "GBP" else (1., .98, .921)
    curves = (
        DatedCurve("disc", currency, tuple(zip(NODES, discount_dfs)), day_count="ACT/365F"),
        DatedCurve("proj", currency, tuple(zip(NODES, projection_dfs)), day_count="ACT/360"),
    )
    return AnalyticsRequest(
        ValuationContext(ASOF, currency), Portfolio(tuple(trades)),
        MarketInputs(ASOF, curves, history, "constructed explicit zero-node fixture"),
        MarketConfiguration("native-market", {currency: "disc"},
                            {index: "proj" if i == 0 else "disc" for i, index in enumerate(indices)}),
        ValuationSettings(use_at_par_coupons_trades=at_par),
    )


def _numpy_npvs(plan):
    return evaluate_swap_npv(plan, backend=NumericalBackend.numpy())


def _assert_base(request, plan):
    oracle = run(request).pricing.npvs
    actual = _numpy_npvs(plan)
    expected = np.asarray([oracle[trade] for trade in plan.trade_ids])
    for got, want in zip(actual, expected, strict=True):
        assert abs(got - want) <= max(1e-7, 1e-12 * abs(want))
    return expected


def _bump_request(request, key, bump):
    # Independent native oracle: bump exactly one dated curve knot in its
    # continuous zero-rate representation, then rebuild the ordinary QL
    # market. No AAD compiler/evaluation function is reused.
    day = date.fromisoformat(key.coordinate_value("date"))
    curves = []
    for curve in request.market.curves:
        if curve.curve_id != key.qualifier:
            curves.append(curve)
            continue
        knots = []
        for knot, df in curve.knots:
            if knot == day:
                t = year_fraction(curve.day_count, ASOF, knot)
                df = exp(-(-log(df)/t + bump)*t)
            knots.append((knot, df))
        curves.append(replace(curve, knots=tuple(knots)))
    return replace(request, market=replace(request.market, curves=tuple(curves)))


def _oracle_total(request):
    return fsum(run(request).pricing.npvs.values())


@pytest.mark.parametrize(("currency", "at_par"), [("USD", True), ("GBP", False)])
def test_shared_numpy_npv_matches_native_ql_on_stub_history_and_negative_rates(currency, at_par):
    request = _request(currency, at_par=at_par)
    plan = prepare_swap_npv(request)
    _assert_base(request, plan)
    assert len(plan.risk_axis.keys) == 4
    assert any(f.fixing_source == "historical" for f in plan.cashflows)
    assert any(f.fixing_source == "projected" for f in plan.cashflows)
    assert all(type(f.payment_date) is date for f in plan.cashflows)
    assert any(f.known_signed_amount < 0 for f in plan.cashflows if f.fixing_source == "historical")
    # Preserve actual independently resolved coupon periods for audit, not
    # merely interpolation coordinates or assumed index tenor on stubs.
    for flow in plan.cashflows:
        assert flow.accrual_start < flow.accrual_end
        assert flow.coupon_accrual >= 0
        if flow.fixing_source == "historical":
            assert flow.observed_fixing == -0.003
        if flow.fixing_source == "projected":
            assert flow.fixing_date <= flow.index_value_date < flow.index_maturity_date
            import QuantLib as ql
            from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
            from ingot.conventions.indices import make_index
            v, m, a = ql_ibor_coupon_projection_period(
                make_index(flow.projection_index), ql.Date.from_date(flow.fixing_date),
                ql.Date.from_date(flow.accrual_end), fixing_days=2, at_par=at_par)
            assert (flow.index_value_date, flow.index_maturity_date, flow.index_accrual) == (
                v.to_date(), m.to_date(), a)


@pytest.mark.parametrize(("currency", "at_par"), [("USD", True), ("GBP", False)])
def test_every_zero_node_aad_matches_native_fd_step_sweep(currency, at_par):
    pytest.importorskip("torch")
    request = _request(currency, at_par=at_par)
    plan = prepare_swap_npv(request)
    oracle = _assert_base(request, plan)
    aad = differentiate_swap_npv(plan)
    assert aad.plan_identity == plan.identity
    assert aad.gradient.axis_identity == plan.risk_axis.identity
    assert aad.gradient.factor_keys == plan.risk_axis.keys
    assert aad.gradient.objective.market_treatment == "frozen_market"
    assert aad.gradient.units == ("currency_amount/decimal_rate",) * len(plan.risk_axis.keys)
    np.testing.assert_allclose(aad.npvs, oracle, rtol=1e-12, atol=1e-7)
    backend = NumericalBackend.numpy()
    for i, key in enumerate(plan.risk_axis.keys):
        for h in (1e-5, 1e-6, 1e-7):
            rates = np.asarray(plan.zero_rates, dtype=np.float64)
            up, down = rates.copy(), rates.copy()
            up[i] += h
            down[i] -= h
            numpy_fd = float((evaluate_swap_npv(plan, backend=backend, zero_rates=up).sum()
                              - evaluate_swap_npv(plan, backend=backend, zero_rates=down).sum())
                             / (2*h)*1e-4)
            native_fd = (_oracle_total(_bump_request(request, key, h))
                         - _oracle_total(_bump_request(request, key, -h))) / (2*h)*1e-4
            for fd in (numpy_fd, native_fd):
                assert abs(aad.delta_per_bp[i] - fd) <= max(1e-5, 1e-6 * abs(fd)), (key, h, aad.delta_per_bp[i], fd)


def test_named_indices_and_role_aliases_share_one_physical_axis():
    request = _request("USD", aliases=True)
    plan = prepare_swap_npv(request)
    _assert_base(request, plan)
    assert len(plan.selection.curve_bindings) == 4
    assert len(plan.risk_axis.keys) == 4  # not eight per-role leaves
    by_index = {b.index: b.curve_id for b in plan.selection.curve_bindings if b.index}
    assert by_index == {"USD-LIBOR-3M": "proj", "USD-LIBOR-6M": "disc", "USD-LIBOR-12M": "disc"}
    permuted = replace(request, portfolio=Portfolio(tuple(reversed(request.portfolio.trades))),
                       market=replace(request.market, curves=tuple(reversed(request.market.curves))))
    other = prepare_swap_npv(permuted)
    assert other.risk_axis.identity == plan.risk_axis.identity
    assert other.selection.identity == plan.selection.identity
    assert other.trade_ids == tuple(reversed(plan.trade_ids))
    assert other.identity != plan.identity
    np.testing.assert_allclose(_numpy_npvs(other), _numpy_npvs(plan)[::-1], atol=1e-7, rtol=0)

def test_aliased_physical_aad_matches_native_bump_of_all_consumers():
    pytest.importorskip("torch")
    request = _request("USD", aliases=True)
    plan = prepare_swap_npv(request)
    # Aliased physical factors accumulate risk of every consumer.
    aad = differentiate_swap_npv(plan)
    for i, key in enumerate(plan.risk_axis.keys):
        h = 1e-6
        fd = (_oracle_total(_bump_request(request, key, h))
              - _oracle_total(_bump_request(request, key, -h))) / (2*h)*1e-4
        assert abs(aad.delta_per_bp[i] - fd) <= max(1e-5, 1e-6*abs(fd))


def test_historical_fixing_and_unsupported_treatments_fail_closed():
    request = _request("USD")
    with pytest.raises(ValueError, match="missing required historical fixing"):
        prepare_swap_npv(replace(request, market=replace(request.market, fixings={})))
    with pytest.raises(UnsupportedAnalyticsError, match="deterministic"):
        prepare_swap_npv(replace(request, analytics=replace(request.analytics, sensitivity=True)))
    # Existing term-IBOR formula must not silently handle an overnight leg.
    t = request.portfolio.trades[0]
    overnight = replace(t.legs[1], index="USD-SOFR")
    with pytest.raises(UnsupportedAnalyticsError, match="overnight"):
        prepare_swap_npv(replace(request, portfolio=Portfolio((replace(t, legs=(t.legs[0], overnight)),)),
            market_configuration=MarketConfiguration("native-market", {"USD": "disc"}, {"USD-SOFR": "proj"})))


def test_graph_evaluation_has_no_ql_calls_and_no_implicit_dtype_change(monkeypatch):
    torch = pytest.importorskip("torch")
    plan = prepare_swap_npv(_request("USD"))
    # Any accidental re-entry through convention/QL schedule compilation is fatal.
    def forbidden(*args, **kwargs):
        raise AssertionError("graph evaluation invoked date preparation")
    monkeypatch.setattr("ingot.cashflows.resolved_swap_npv.compile_schedule", forbidden)
    monkeypatch.setattr("ingot.cashflows.resolved_swap_npv.ql_ibor_coupon_projection_period", forbidden)
    backend = NumericalBackend.torch()
    zero = backend.array(plan.zero_rates, requires_grad=True)
    values = evaluate_swap_npv(plan, backend=backend, zero_rates=zero)
    assert values.requires_grad
    gradient = torch.autograd.grad(values.sum(), zero)[0]
    assert torch.isfinite(gradient).all()
    with pytest.raises(ValueError, match="float64"):
        evaluate_swap_npv(plan, backend=backend, zero_rates=zero.float())


def _today_fixing_request():
    request = _request("USD")
    t = request.portfolio.trades[0]
    start, end = date(2025, 1, 6), date(2025, 4, 6)
    fixed = replace(t.legs[0], start=start, end=end, first_date=None, tenor="3M")
    floating = replace(t.legs[1], start=start, end=end, first_date=None, tenor="3M", payment_lag=0)
    coupon = compile_schedule(native_swap_schedule(floating))[0]
    assert coupon.index_dates.fixing_date == ASOF
    request = replace(
        request, portfolio=Portfolio((replace(t, legs=(fixed, floating)),)),
        market=replace(request.market, fixings={(floating.index, ASOF): -0.02}),
    )
    return request


def test_today_fixing_policy_is_resolved_before_graph():
    request = _today_fixing_request()
    historical = prepare_swap_npv(request)
    projected_request = replace(request, settings=replace(request.settings, today_fixing="projected"))
    projected = prepare_swap_npv(projected_request)
    assert any(f.fixing_source == "historical" for f in historical.cashflows)
    assert any(f.fixing_source == "projected" for f in projected.cashflows)
    lhs, rhs = _assert_base(request, historical), _assert_base(projected_request, projected)
    assert abs(lhs[0] - rhs[0]) > 100.0

def test_historical_coupon_has_zero_projection_aad():
    pytest.importorskip("torch")
    # The physical projection knots stay on the axis but are mathematically
    # inactive when all floating payments are fixed. No fabricated delta.
    aad = differentiate_swap_npv(prepare_swap_npv(_today_fixing_request()))
    assert all(delta == 0.0 for key, delta in zip(aad.gradient.factor_keys, aad.delta_per_bp)
               if key.qualifier == "proj")


def test_settlement_date_and_empty_live_cashflow_plan_follow_native_contract():
    request = _request("USD")
    t = request.portfolio.trades[0]
    start, end = date(2024, 10, 2), ASOF
    fixed = replace(t.legs[0], start=start, end=end, first_date=None, tenor="3M")
    floating = replace(t.legs[1], start=start, end=end, first_date=None, tenor="3M", payment_lag=0)
    request = replace(request, portfolio=Portfolio((replace(t, legs=(fixed, floating)),)))
    excluded = prepare_swap_npv(request)
    assert excluded.cashflows == ()
    assert _assert_base(request, excluded)[0] == 0.0
    included_request = replace(request, settings=replace(request.settings, include_settlement_date_flows=True))
    included = prepare_swap_npv(included_request)
    assert len(included.cashflows) == 2
    assert all(f.payment_date == ASOF for f in included.cashflows)
    _assert_base(included_request, included)


def test_resolved_plan_rejects_crossed_physical_curve_dependencies():
    from ingot.numerical.log_discount import LogDiscountPoint
    plan = prepare_swap_npv(_request("USD"))
    coupon = next(f for f in plan.cashflows if f.fixing_source == "projected")
    # Position one is a discount-role node, not an index projection.
    bad = replace(coupon, forward_start=LogDiscountPoint(1, 1, 0.0))
    flows = tuple(bad if f is coupon else f for f in plan.cashflows)
    with pytest.raises(ValueError, match="wrong named curve"):
        replace(plan, cashflows=flows)


def test_quote_recipe_fails_closed_instead_of_implying_quote_aad():
    from ingot import DepositQuote, NativeCurveRecipe
    request = _request("USD")
    recipe = NativeCurveRecipe("disc", "USD", (
        DepositQuote("1Y", 0.03, "1Y", 0, "US", "MF", False, "ACT/360"),
    ), "ACT/360")
    with pytest.raises(UnsupportedAnalyticsError, match="explicit dated nodes"):
        prepare_swap_npv(replace(request, market=replace(request.market,
            curves=(recipe, request.market.curves[1]))))


def test_empty_live_portfolio_aad_is_connected_zero():
    pytest.importorskip("torch")
    request = _request("USD")
    t = request.portfolio.trades[0]
    start, end = date(2024, 10, 2), ASOF
    legs = tuple(replace(leg, start=start, end=end, first_date=None,
                         tenor="3M", payment_lag=0) for leg in t.legs)
    plan = prepare_swap_npv(replace(request, portfolio=Portfolio((replace(t, legs=legs),))))
    result = differentiate_swap_npv(plan)
    assert result.npvs == (0.0,)
    assert result.delta_per_bp == (0.0,) * len(plan.risk_axis.keys)


def test_resolved_plan_rejects_same_curve_wrong_dates_and_source_node_mutations():
    from ingot.numerical.log_discount import LogDiscountPoint
    plan = prepare_swap_npv(_request("USD"))
    discount = plan.physical_curves[0]
    projection = plan.physical_curves[1]
    # Same-curve points are not sufficient: dates and interpolation weights
    # must match the actual payment and index dates.
    coupon = next(f for f in plan.cashflows if f.discount_point != LogDiscountPoint(1, 1, 0.0))
    wrong = replace(coupon, discount_point=LogDiscountPoint(1, 1, 0.0))
    with pytest.raises(ValueError, match="payment date interpolation"):
        replace(plan, cashflows=tuple(wrong if f is coupon else f for f in plan.cashflows))
    projected = next(f for f in plan.cashflows if f.fixing_source == "projected")
    wrong_end = LogDiscountPoint(projection.positions[-1], projection.positions[-1], 0.0)
    assert projected.forward_end != wrong_end
    wrong = replace(projected, forward_end=wrong_end)
    with pytest.raises(ValueError, match="named index period"):
        replace(plan, cashflows=tuple(wrong if f is projected else f for f in plan.cashflows))

    # Source identity protects base rates, curve dates and extrapolation.
    with pytest.raises(ValueError, match="source-bound"):
        replace(plan, zero_rates=(plan.zero_rates[0] + .01, *plan.zero_rates[1:]))
    with pytest.raises(ValueError, match="source identity"):
        replace(plan, physical_curves=(replace(discount, extrapolate=True), projection))
    # Explicit graph inputs may still bump a frozen plan; this returns a
    # graph value, not a falsely source-bound new base valuation.
    bumped = NumericalBackend.numpy().array((plan.zero_rates[0] + .01, *plan.zero_rates[1:]))
    assert not np.array_equal(evaluate_swap_npv(plan, backend=NumericalBackend.numpy(),
                                                 zero_rates=bumped), _numpy_npvs(plan))


def test_native_key_factories_have_one_canonical_owner():
    from ingot import native_quote_factor, native_zero_node_factor
    from ingot.risk_factors.native_keys import (
        native_quote_factor as quote, native_zero_node_factor as zero,
    )
    assert native_zero_node_factor is zero
    assert native_quote_factor is quote


def test_curve_source_fingerprint_is_unchanged_and_snapshot_cannot_mutate():
    plan = prepare_swap_npv(_request("USD"))
    # Exact hashes established before extracting the pure identity helper.
    assert plan.selection.curve_sources == (
        ("disc", "3f724e356401d7108e49eaf95b61e81c35e19f69044687bdfe39151848192391"),
        ("proj", "4d5f3f447269c55641d6dc94d0d7d0a2773b3638fe61dea19610019c953d6f24"),
    )
    physical = plan.physical_curves[0]
    nested = [list(row) for row in physical.knots]
    snapshot = replace(physical, knots=nested)
    nested[1][1] = .5
    assert snapshot.knots == physical.knots
    assert snapshot.source_identity == physical.source_identity


def _preceding_payment_request():
    request = _request("USD")
    trade = request.portfolio.trades[0]
    start, end = date(2025, 4, 4), date(2025, 7, 4)
    fixed = replace(trade.legs[0], start=start, end=end, tenor="3M", first_date=None,
                    calendar="UK", payment_calendar="US", payment_convention="Preceding",
                    payment_lag=0)
    floating = replace(trade.legs[1], start=start, end=end, tenor="3M", first_date=None,
                       calendar="UK", payment_calendar="UK", payment_convention="Following",
                       payment_lag=0)
    return replace(request, portfolio=Portfolio((replace(trade, legs=(fixed, floating)),)),
                   market=replace(request.market, fixings={}))


def test_fixed_preceding_payment_on_distinct_calendar_matches_native():
    request = _preceding_payment_request()
    plan = prepare_swap_npv(request)
    fixed = next(f for f in plan.cashflows if f.fixing_source == "fixed")
    assert fixed.accrual_end == date(2025, 7, 4)
    assert fixed.payment_date == date(2025, 7, 3)
    _assert_base(request, plan)


def test_fixed_preceding_payment_has_source_dated_node_aad():
    pytest.importorskip("torch")
    request = _preceding_payment_request()
    plan = prepare_swap_npv(request)
    aad = differentiate_swap_npv(plan)
    _assert_base(request, plan)
    for i, key in enumerate(plan.risk_axis.keys):
        h = 1e-6
        native_fd = (_oracle_total(_bump_request(request, key, h))
                     - _oracle_total(_bump_request(request, key, -h))) / (2*h)*1e-4
        assert abs(aad.delta_per_bp[i] - native_fd) <= max(1e-5, 1e-6*abs(native_fd))


def _zero_accrual_request():
    request = _request("USD")
    trade = request.portfolio.trades[0]
    fixed = replace(trade.legs[0], start=date(2025, 1, 30), end=date(2025, 1, 31),
                    tenor="1D", calendar="NullCalendar", convention="Unadjusted",
                    term_convention="Unadjusted", payment_calendar="NullCalendar",
                    payment_convention="Unadjusted", first_date=None, payment_lag=0,
                    day_count="30/360")
    return replace(request, portfolio=Portfolio((replace(trade, legs=(fixed,)),)))


def test_zero_30_360_coupon_accrual_is_legitimate_zero_native_npv():
    request = _zero_accrual_request()
    plan = prepare_swap_npv(request)
    assert len(plan.cashflows) == 1
    assert plan.cashflows[0].coupon_accrual == 0
    assert plan.cashflows[0].known_signed_amount == 0
    assert _assert_base(request, plan)[0] == 0.0


def test_zero_30_360_coupon_has_zero_aad():
    pytest.importorskip("torch")
    plan = prepare_swap_npv(_zero_accrual_request())
    result = differentiate_swap_npv(plan)
    assert result.npvs == (0.0,)
    assert result.delta_per_bp == (0.0,) * len(plan.risk_axis.keys)


def test_native_ibor_payment_preceding_its_accrual_remains_outside_scope():
    request = _preceding_payment_request()
    trade = request.portfolio.trades[0]
    floating = replace(trade.legs[1], payment_calendar="US", payment_convention="Preceding")
    request = replace(request, portfolio=Portfolio((replace(trade, legs=(trade.legs[0], floating)),)))
    with pytest.raises(ValueError, match="invalid accrual/payment dates"):
        run(request)
    with pytest.raises(ValueError, match="term IBOR requires payment"):
        prepare_swap_npv(request)


def test_settled_ibor_preceding_payment_still_fails_native_contract():
    request = _preceding_payment_request()
    trade = request.portfolio.trades[0]
    floating = replace(trade.legs[1], payment_calendar="US", payment_convention="Preceding")
    trade = replace(trade, legs=(trade.legs[0], floating))
    asof = date(2025, 7, 7)
    fixing = compile_schedule(native_swap_schedule(floating))[0].index_dates.fixing_date
    curves = tuple(replace(c, knots=((asof, 1.), (date(2026, 7, 7), .95)))
                   for c in request.market.curves)
    request = replace(request, context=ValuationContext(asof, "USD"),
        portfolio=Portfolio((trade,)), market=replace(request.market, asof=asof,
            curves=curves, fixings={(floating.index, fixing): .02}))
    with pytest.raises(ValueError, match="invalid accrual/payment dates"):
        run(request)
    with pytest.raises(ValueError, match="term IBOR requires payment"):
        prepare_swap_npv(request)
