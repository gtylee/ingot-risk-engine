from dataclasses import replace
from datetime import date
from math import log
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, OREIndexCurveGrid, OREFxSpotBump, build_ore_sensitivity_market,
    bump_ore_discount_curve, bump_ore_fx_spot,
)
from ingot.conventions.indices import make_index
from ingot.market_types import BuiltMarket
from ingot.risk_factors import QuoteKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding


def _market(asof: date) -> BuiltMarket:
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    dates = (ql_asof, ql_asof + ql.Period("30Y"))
    eur_curve = ql.DiscountCurve(dates, (1.0, 0.4), ql.Actual365Fixed(), ql.TARGET())
    usd_curve = ql.DiscountCurve(dates, (1.0, 0.4), ql.Actual360(), ql.TARGET())
    eur_curve.enableExtrapolation()
    usd_curve.enableExtrapolation()
    return BuiltMarket(
        asof=asof,
        base_currency="EUR",
        discount_curves={"EUR": eur_curve, "USD": usd_curve},
        forwarding_curves={},
        fx_spots_asof={("EUR", "USD"): 1.132337},
        fixings={},
        provenance={},
    )


def _simulation_xml(path: Path) -> Path:
    path.write_text(
        "<Simulation><Market><Indices><Index>USD-LIBOR-3M</Index></Indices><YieldCurves><Configuration>"
        "<Tenors>1M,2Y,5Y,10Y,15Y</Tenors>"
        "<Interpolation>LogLinear</Interpolation><Extrapolation>Y</Extrapolation>"
        "</Configuration></YieldCurves></Market></Simulation>",
        encoding="utf-8",
    )
    return path


def test_simmarket_dates_are_unadjusted_and_curve_clocks_are_currency_specific(tmp_path):
    asof = date(2024, 2, 29)
    state = build_ore_sensitivity_market(
        _simulation_xml(tmp_path / "simulation.xml"), _market(asof), curve_coupon_mode=True)

    eur, usd = state.curve_grids["EUR"], state.curve_grids["USD"]
    month = eur.tenors.index("1M")
    assert eur.dates[month].ISO() == "2024-03-29"  # TARGET holiday; ORE uses asof + tenor.
    assert usd.dates[month] == eur.dates[month]
    assert eur.times[month] == pytest.approx(
        ql.Actual365Fixed().yearFraction(
            ql.Date(asof.day, asof.month, asof.year), eur.dates[month]))
    assert usd.times[month] == pytest.approx(
        ql.Actual360().yearFraction(
            ql.Date(asof.day, asof.month, asof.year), usd.dates[month]))
    assert eur.times[month] != usd.times[month]
    assert state.extrapolation == "FlatFwd"


def test_ore_zero_rate_shift_uses_configured_triangular_profile_and_fx_only_moves_spot(tmp_path):
    asof = date(2024, 2, 29)
    state = build_ore_sensitivity_market(
        _simulation_xml(tmp_path / "simulation.xml"), _market(asof), curve_coupon_mode=True)
    grid = state.curve_grids["USD"]
    bumped = bump_ore_discount_curve(
        state,
        OREDiscountCurveBump("USD", "10Y", ("2Y", "10Y", "15Y"),
                             0.0001, "absolute", "up"),
    )
    bumped_curve = bumped.market.discount_curves["USD"]
    base_curve = state.market.discount_curves["USD"]
    ten_year = grid.tenors.index("10Y")
    before = -log(base_curve.discount(grid.dates[ten_year])) / grid.times[ten_year]
    after = -log(bumped_curve.discount(grid.dates[ten_year])) / grid.times[ten_year]
    assert after - before == pytest.approx(0.0001)
    for tenor in ("2Y", "15Y"):
        index = grid.tenors.index(tenor)
        assert bumped_curve.discount(grid.dates[index]) == pytest.approx(
            base_curve.discount(grid.dates[index]), abs=1e-14)
    five_year = grid.tenors.index("5Y")
    two_year = grid.tenors.index("2Y")
    expected_weight = ((grid.times[five_year] - grid.times[two_year])
                       / (grid.times[ten_year] - grid.times[two_year]))
    before_5y = -log(base_curve.discount(grid.dates[five_year])) / grid.times[five_year]
    after_5y = -log(bumped_curve.discount(grid.dates[five_year])) / grid.times[five_year]
    assert after_5y - before_5y == pytest.approx(0.0001 * expected_weight)

    binding = FxSpotNodeBinding.from_source_quote(
        ("USD", "EUR"), QuoteKey("FX/RATE/EUR/USD"))
    spot_state = bump_ore_fx_spot(state, OREFxSpotBump(binding, 0.01, "relative", "up"))
    node = binding.node_value_from_source(1.132337)
    assert spot_state.market.fx_spots_asof[("EUR", "USD")] == pytest.approx(1.132337 / 1.01)
    assert binding.node_value_from_source(spot_state.market.fx_spots_asof[("EUR", "USD")]) == pytest.approx(
        node * 1.01)
    for currency in ("EUR", "USD"):
        assert spot_state.market.discount_curves[currency] is state.market.discount_curves[currency]


def test_index_curve_grid_uses_asof_clock_and_restores_quantlib_context(tmp_path):
    asof = date(2024, 2, 29)
    original = _market(asof)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    index_source = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.75),
        ql.Actual365Fixed(), ql.TARGET())
    index_source.enableExtrapolation()
    original = replace(original, forwarding_curves={"USD-LIBOR-3M": index_source})
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_coupon_mode = ql.IborCoupon.usingAtParCoupons()
    settings.evaluationDate = ql.Date(8, 12, 2026)
    if not previous_coupon_mode:
        ql.IborCoupon.createIndexedCoupons()
    try:
        state = build_ore_sensitivity_market(
            _simulation_xml(tmp_path / "simulation.xml"), original,
            curve_coupon_mode=True)
        grid = state.index_curve_grids["USD-LIBOR-3M"]
        assert isinstance(grid, OREIndexCurveGrid)
        month = grid.tenors.index("1M")
        assert grid.dates[month].ISO() == "2024-03-29"
        assert grid.times[month] == pytest.approx(
            ql.Actual365Fixed().yearFraction(ql_asof, grid.dates[month]))
        index_calendar = make_index("USD-LIBOR-3M").fixingCalendar()
        assert grid.fixing_calendar.name() == index_calendar.name()
        assert grid.discounts[month] == pytest.approx(index_source.discount(grid.dates[month]))
        assert state.market.forwarding_curves["USD-LIBOR-3M"].discount(
            grid.dates[month]) == pytest.approx(grid.discounts[month])
    finally:
        settings.evaluationDate = previous_date
        if previous_coupon_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
    assert settings.evaluationDate == previous_date
    assert ql.IborCoupon.usingAtParCoupons() == previous_coupon_mode
