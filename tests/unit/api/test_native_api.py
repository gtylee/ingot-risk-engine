from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from ingot import (AnalyticsRequest, AnalyticsSelection, DatedCurve, MarketConfiguration,
                   MarketInputs, Portfolio, Swap, SwapLeg, ValuationContext,
                   ValuationSettings, ModelConfiguration, run)
from ingot.domain.analytics_results import NativePricingResult
from ingot.errors import UnsupportedAnalyticsError
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price
from ingot.simulation.lgm import LGMParams


ASOF = date(2025, 1, 2)
START = date(2025, 4, 2)
END = date(2026, 4, 2)
HORIZON = date(2028, 1, 2)


def _request(currency: str = "USD", *, bump: float = 0.0,
             analytics: AnalyticsSelection = AnalyticsSelection()) -> AnalyticsRequest:
    calendar, index, float_day_count = {
        "USD": ("US", "USD-LIBOR-3M", "ACT/360"),
        "GBP": ("UK", "GBP-LIBOR-3M", "ACT/365F"),
    }[currency]
    trade = Swap("native-swap", "counterparty", "netting", (
        SwapLeg(True, currency, 2_000_000, "fixed", START, END, "1Y", calendar,
                "ModifiedFollowing", "ModifiedFollowing", "30/360", fixed_rate=0.031),
        SwapLeg(False, currency, 2_000_000, "float", START, END, "3M", calendar,
                "ModifiedFollowing", "ModifiedFollowing", float_day_count,
                index=index, spread=0.001),
    ))
    curves = (
        DatedCurve("discount-selected", currency,
                   ((ASOF, 1.0), (HORIZON, 0.91 - bump)), extrapolate=True),
        DatedCurve("projection-selected", currency,
                   ((ASOF, 1.0), (HORIZON, 0.89 - bump)), extrapolate=True),
    )
    return AnalyticsRequest(
        ValuationContext(ASOF, currency), Portfolio((trade,)),
        MarketInputs(ASOF, curves, {}, "constructed in-memory test market"),
        MarketConfiguration("pricing-market",
                            {currency: "discount-selected"},
                            {index: "projection-selected"}),
        ValuationSettings(use_at_par_coupons_trades=True),
        analytics=analytics,
    )


@pytest.mark.parametrize("currency", ["USD", "GBP"])
def test_native_api_prices_distinct_discount_and_projection_roles(currency: str) -> None:
    result = run(_request(currency))
    assert isinstance(result.pricing, NativePricingResult)
    assert result.pricing.trades[0].currency == currency
    assert result.pricing.cashflows
    assert len(result.pricing.cashflows) == 5
    assert all(row.discount_source_identity for row in result.pricing.cashflows)
    assert result.market.discount_roles == ((currency, "discount-selected"),)
    assert result.market.projection_roles[0][1] == "projection-selected"
    assert result.market.curve_identities[0][1] != result.market.curve_identities[1][1]
    assert sum(row.signed_npv for row in result.pricing.cashflows) == pytest.approx(
        result.pricing.npvs["native-swap"])


def test_native_api_request_is_file_free_and_results_are_typed() -> None:
    request = _request()
    result = run(request)
    assert result.pricing.context == request.context
    assert result.market.provenance == "constructed in-memory test market"
    assert result.pricing.npvs["native-swap"] == result.pricing.trades[0].npv
    assert result.pricing.cashflows[0].payment_date > ASOF


def test_a_b_a_requests_do_not_reuse_incompatible_market_state() -> None:
    a1 = run(_request()).pricing.npvs["native-swap"]
    b = run(_request(bump=0.04)).pricing.npvs["native-swap"]
    a2 = run(_request()).pricing.npvs["native-swap"]
    assert a1 == a2
    assert a1 != b


def test_advanced_analytics_fail_closed() -> None:
    request = _request(analytics=AnalyticsSelection(simulation=True))
    with pytest.raises(UnsupportedAnalyticsError, match="simulation"):
        run(request)


def test_model_configuration_is_explicit_and_bound_to_market() -> None:
    request = _request()
    parameters = LGMParams.constant(
        0.01, 0.03, model_reference_date=ASOF, model_day_counter="ACT/365F")
    model = ModelConfiguration(
        {"USD": parameters}, {"USD": "discount-selected"}, ("USD",), (), ((1.0,),),
        "USD", "ACT/365F")
    typed = replace(request, model=model)
    assert typed.model is model
    assert dict(typed.model.model_discount_curves) == {"USD": "discount-selected"}
    wrong_model = ModelConfiguration(
        {"USD": parameters}, {"USD": "missing-model-curve"}, ("USD",), (), ((1.0,),),
        "USD", "ACT/365F")
    with pytest.raises(ValueError, match="model discount binding"):
        replace(request, model=wrong_model)


def test_missing_projection_curve_fails_at_request_boundary() -> None:
    request = _request()
    with pytest.raises(ValueError, match="projection binding"):
        replace(request, market_configuration=MarketConfiguration(
            "pricing-market", {"USD": "discount-selected"}, {}))


def test_market_and_context_dates_must_match() -> None:
    request = _request()
    wrong_market = replace(request.market, asof=date(2025, 1, 3),
                           curves=tuple(DatedCurve(
                               curve.curve_id, curve.currency,
                               ((date(2025, 1, 3), 1.0), (HORIZON, curve.knots[-1][1])),
                               extrapolate=True) for curve in request.market.curves))
    with pytest.raises(ValueError, match="dates differ"):
        replace(request, market=wrong_market)


def test_missing_past_fixing_is_rejected() -> None:
    request = _request()
    trade = request.portfolio.trades[0]
    floating = replace(trade.legs[1], start=ASOF)
    changed_trade = replace(trade, legs=(trade.legs[0], floating))
    changed = replace(request, portfolio=Portfolio((changed_trade,)))
    with pytest.raises(ValueError, match="fixing"):
        run(changed)


def test_native_pricing_matches_ore_equivalent_typed_request() -> None:
    source = read_request(Path("tests/fixtures/minimal_eur_swap/Input/ore.xml"))
    snapshot = load_market_snapshot(source)
    built = build_source_bound_market(source, snapshot)
    expected_flows = evaluate_cashflows(
        source, compile_cashflow_specs(source, index_overrides=snapshot.index_overrides), built)
    expected = price(source.context, source.portfolio, expected_flows, built)

    curves_by_id = {}
    for currency, curve_id in snapshot.currency_discount_curves.items():
        curves_by_id[curve_id] = (currency, built.discount_curves[currency])
    for index, curve_id in snapshot.index_forward_curves.items():
        curves_by_id[curve_id] = (index[:3], built.forwarding_curves[index])
    curve_inputs = []
    for curve_id, (currency, curve) in curves_by_id.items():
        nodes = curve.nodes()
        knots = tuple((date(node.year(), node.month(), node.dayOfMonth()), float(df))
                      for node, df in nodes)
        curve_inputs.append(DatedCurve(
            curve_id, currency, knots, curve.dayCounter().name(), extrapolate=True))
    fixings = {key: value for key, value in built.fixings.items()
               if key[1] < source.context.asof}
    native_market = MarketInputs(
        source.context.asof, tuple(curve_inputs), fixings, "equivalent ORE selected market")
    native = run(AnalyticsRequest(
        source.context, Portfolio(source.portfolio), native_market,
        MarketConfiguration("equivalent", snapshot.currency_discount_curves,
                            snapshot.index_forward_curves),
        ValuationSettings(
            today_fixing="projected" if source.imply_todays_fixings else "historical",
            use_at_par_coupons_trades=source.use_at_par_coupons_trades),
    ))

    assert native.pricing.npvs["Swap_20y"] == pytest.approx(
        expected.npvs["Swap_20y"], rel=0.0, abs=1e-8)
    expected_rows = {
        (row.flow.trade_id, row.flow.leg_no + 1, row.flow.cashflow_no):
        row.present_value
        for row in expected.cashflows
    }
    native_rows = {
        (row.trade_id, row.leg_number, row.cashflow_number): row.signed_npv
        for row in native.pricing.cashflows
    }
    assert native_rows.keys() == expected_rows.keys()
    for key, value in native_rows.items():
        assert value == pytest.approx(expected_rows[key], rel=0.0, abs=1e-8)


@pytest.mark.parametrize("currency,index", [("USD", "USD-SOFR"), ("GBP", "GBP-SONIA")])
def test_native_overnight_projection_curve_is_used_and_independently_reprices(currency, index):
    """Projected compounded coupons telescope on the selected forward curve."""
    request = _request(currency)
    trade = request.portfolio.trades[0]
    floating = replace(trade.legs[1], index=index)
    request = replace(request, portfolio=Portfolio((replace(trade, legs=(trade.legs[0], floating)),)),
        market_configuration=MarketConfiguration("pricing-market", {currency: "discount-selected"},
                                                  {index: "projection-selected"}))

    def with_projection(end_discount):
        original = request.market.curves
        curves = (original[0], replace(original[1], knots=((ASOF, 1.0), (HORIZON, end_discount))))
        return replace(request, market=replace(request.market, curves=curves))

    def df(end_discount, day):
        # Two explicit log-linear pillars, independent of INGOT/QuantLib
        # worker implementation. The date fractions determine the exact DF.
        return end_discount ** ((day - ASOF).days / (HORIZON - ASOF).days)

    prices = []
    for end_discount in (0.92, 0.70, 0.92):
        result = run(with_projection(end_discount))
        discount_id = dict(result.market.curve_identities)["discount-selected"]
        projection_id = dict(result.market.curve_identities)["projection-selected"]
        assert projection_id != discount_id
        fixed, projected = [row for row in result.pricing.cashflows if row.leg_number == 1], [
            row for row in result.pricing.cashflows if row.leg_number == 2]
        assert len(fixed) == 1 and len(projected) == 4
        for row in projected:
            assert row.forward_source_identity == projection_id
            assert row.discount_source_identity == discount_id
            assert row.fixing_source == "projected"
            principal_ratio = df(end_discount, row.accrual_start) / df(end_discount, row.accrual_end)
            independent_amount = floating.notional * (
                principal_ratio - 1.0 + floating.spread * row.accrual_fraction)
            assert row.signed_amount == pytest.approx(independent_amount, abs=3e-8)
            assert row.signed_npv == pytest.approx(
                independent_amount * df(0.91, row.payment_date), abs=3e-8)
        independent_fixed = -trade.legs[0].notional * trade.legs[0].fixed_rate * fixed[0].accrual_fraction
        assert fixed[0].signed_npv == pytest.approx(
            independent_fixed * df(0.91, fixed[0].payment_date), abs=3e-8)
        prices.append(result.pricing.npvs["native-swap"])
    assert prices[0] != prices[1]
    assert prices[0] == prices[2]
    print(f"{index}: projection .92 NPV {prices[0]:.8f}; projection .70 NPV {prices[1]:.8f}")


@pytest.mark.parametrize("curve_clock,parameter_clock,process_clock", [
    ("ACT/365F", "ACT/365F", "ACT/ACT.ISDA"),
    ("ACT/360", "ACT/360", "ACT/365F"),
])
def test_native_model_clock_binds_to_selected_curve_not_process_clock(curve_clock, parameter_clock,
                                                               process_clock):
    from ingot.conventions.daycounts import year_fraction

    request = _request("GBP")
    selected = DatedCurve("model-discount", "GBP", ((ASOF, 1.0), (HORIZON, 0.88)),
                          day_count=curve_clock, extrapolate=True)
    request = replace(request, market=replace(request.market,
                                                curves=(*request.market.curves, selected)))
    params = LGMParams.constant(.01, .03, model_reference_date=ASOF,
                                model_day_counter=parameter_clock)
    model = ModelConfiguration({"GBP": params}, {"GBP": selected.curve_id},
        ("GBP",), (), ((1.0,),), "GBP", process_clock)
    configured = replace(request, model=model)
    assert configured.model.process_clock != configured.model.rate_parameters["GBP"].model_day_counter
    assert year_fraction(process_clock, ASOF, HORIZON) != year_fraction(parameter_clock, ASOF, HORIZON)
    # Model configuration now accepts its distinct clock, but deterministic
    # pricing continues to use the independently selected pricing curves.
    assert run(configured).pricing.npvs == run(request).pricing.npvs
    with pytest.raises(UnsupportedAnalyticsError, match="simulation"):
        run(replace(configured, analytics=AnalyticsSelection(simulation=True)))
    wrong_params = replace(params, model_day_counter=("ACT/360" if parameter_clock == "ACT/365F"
                                                        else "ACT/365F"))
    with pytest.raises(ValueError, match="model clock differs from selected model discount curve"):
        replace(configured, model=replace(model, rate_parameters={"GBP": wrong_params}))
    with pytest.raises(ValueError, match="model reference date differs"):
        replace(configured, model=replace(model, rate_parameters={
            "GBP": replace(params, model_reference_date=date(2025, 1, 3))}))
    with pytest.raises(ValueError, match="unsupported day count"):
        replace(model, process_clock="unknown-clock")
