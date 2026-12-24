from dataclasses import replace
from datetime import date
from math import log
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, OREFxSpotBump,
    build_ore_sensitivity_market, bump_ore_discount_curve, bump_ore_fx_spot,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import (
    LinearZeroPolicy, read_ore_sensitivity_curve_settings, select_ore_sensitivity_curve,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, OREIndexCurveGrid, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.conventions.indices import make_index
from ingot.market_types import BuiltMarket
from ingot.risk_factors import QuoteKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_market_risk_pricing import _simulation_market_fingerprint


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


def _simulation_xml(path: Path, interpolation="LogLinear") -> Path:
    path.write_text(
        "<Simulation><Market><Indices><Index>USD-LIBOR-3M</Index></Indices><YieldCurves><Configuration>"
        "<Tenors>1M,2Y,5Y,10Y,15Y</Tenors>"
        f"<Interpolation>{interpolation}</Interpolation><Extrapolation>Y</Extrapolation>"
        "</Configuration></YieldCurves></Market></Simulation>",
        encoding="utf-8",
    )
    return path


def test_every_default_curve_configuration_requires_its_own_tenors(tmp_path):
    simulation = tmp_path / "simulation-missing-later-default-tenors.xml"
    simulation.write_text(
        "<Simulation><Market><Indices><Index>EUR-ESTER</Index></Indices><YieldCurves>"
        "<Configuration><Tenors>1M,1Y,10Y</Tenors></Configuration>"
        "<Configuration><Interpolation>LinearZero</Interpolation></Configuration>"
        "</YieldCurves></Market></Simulation>",
        encoding="utf-8",
    )
    with pytest.raises(
        UnsupportedSensitivityError,
        match="each default ORE simulation curve configuration requires Tenors",
    ):
        select_ore_sensitivity_curve(
            simulation, linear_zero_policy=LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED)


def test_valid_repeated_defaults_and_named_inheritance_keep_ore_selection(tmp_path):
    simulation = tmp_path / "simulation-repeated-defaults.xml"
    simulation.write_text(
        "<Simulation><Market><Indices><Index>EUR-ESTER</Index></Indices><YieldCurves>"
        "<Configuration><Tenors>1M,1Y,10Y</Tenors></Configuration>"
        "<Configuration><Tenors>3M,2Y,5Y</Tenors><Interpolation>LinearZero</Interpolation></Configuration>"
        "<Configuration curve='Yield/EUR/ALT'><Extrapolation>FlatZero</Extrapolation></Configuration>"
        "</YieldCurves></Market></Simulation>",
        encoding="utf-8",
    )
    by_curve, defaults, interpolation, extrapolation, indices = read_ore_sensitivity_curve_settings(simulation)
    assert defaults == (("3M", ql.Period("3M")), ("2Y", ql.Period("2Y")), ("5Y", ql.Period("5Y")))
    assert by_curve == {}
    assert interpolation == "LinearZero"
    assert extrapolation == "FlatFwd"
    assert indices == ("EUR-ESTER",)


def test_simmarket_dates_are_unadjusted_and_curve_clocks_are_currency_specific(tmp_path):
    asof = date(2024, 2, 29)
    state = build_ore_sensitivity_market(
        _simulation_xml(tmp_path / "simulation.xml"), _market(asof), curve_coupon_mode=True,
        required_index_names=())

    assert state.interpolation == "LogLinear"
    eur, usd = state.curve_grids["EUR"], state.curve_grids["USD"]
    for grid, curve in ((eur, state.market.discount_curves["EUR"]),
                        (usd, state.market.discount_curves["USD"])):
        for day, discount in zip(grid.dates, grid.discounts):
            assert curve.discount(day) == pytest.approx(discount, abs=1e-14)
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
        _simulation_xml(tmp_path / "simulation.xml"), _market(asof), curve_coupon_mode=True,
        required_index_names=())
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
            curve_coupon_mode=True, required_index_names=("USD-LIBOR-3M",))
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


def test_required_projection_dependency_fails_closed_when_simulation_index_is_missing(tmp_path):
    asof = date(2024, 2, 29)
    source = _market(asof)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    projection = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.75),
        ql.Actual365Fixed(), ql.TARGET())
    projection.enableExtrapolation()
    source = replace(source, forwarding_curves={"USD-LIBOR-3M": projection})
    simulation = _simulation_xml(tmp_path / "simulation.xml")

    with pytest.raises(UnsupportedSensitivityError, match="absent from ORE simulation indices"):
        build_ore_sensitivity_market(
            simulation, source, curve_coupon_mode=True,
            required_index_names=("EUR-EURIBOR-6M",))


def test_required_projection_dependency_fails_closed_when_source_curve_is_missing(tmp_path):
    simulation = _simulation_xml(tmp_path / "simulation.xml")
    with pytest.raises(UnsupportedSensitivityError, match="no resolved source curve"):
        build_ore_sensitivity_market(
            simulation, _market(date(2024, 2, 29)), curve_coupon_mode=True,
            required_index_names=("USD-LIBOR-3M",))


def test_ore_index_curve_bump_is_source_grid_bound_and_leaves_other_roles_unchanged(tmp_path):
    asof = date(2024, 2, 29)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    projection = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.75),
        ql.Actual365Fixed(), ql.TARGET())
    projection.enableExtrapolation()
    source = replace(_market(asof), forwarding_curves={"USD-LIBOR-3M": projection})
    state = build_ore_sensitivity_market(
        _simulation_xml(tmp_path / "simulation.xml"), source,
        curve_coupon_mode=True, required_index_names=("USD-LIBOR-3M",))
    grid = state.index_curve_grids["USD-LIBOR-3M"]
    original_discount_curve = state.market.discount_curves["USD"]
    other_forward_curve = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.70),
        ql.Actual365Fixed(), ql.TARGET())
    other_forward_curve.enableExtrapolation()
    state = replace(state, market=replace(
        state.market, forwarding_curves={
            **state.market.forwarding_curves, "USD-LIBOR-6M": other_forward_curve,
        }))

    before = ore_index_zero_rate(state, "USD-LIBOR-3M", "10Y")
    bumped = bump_ore_index_curve(
        state, OREIndexCurveBump("USD-LIBOR-3M", "10Y", ("2Y", "10Y", "15Y"),
                                 0.0001, "absolute", "up"))
    after = ore_index_zero_rate(bumped, "USD-LIBOR-3M", "10Y")
    assert after - before == pytest.approx(0.0001)
    five_year = grid.tenors.index("5Y")
    two_year_time = grid.times[grid.tenors.index("2Y")]
    ten_year_time = grid.times[grid.tenors.index("10Y")]
    expected_weight = (grid.times[five_year] - two_year_time) / (ten_year_time - two_year_time)
    before_5y = -log(grid.discounts[five_year]) / grid.times[five_year]
    after_5y = ore_index_zero_rate(bumped, "USD-LIBOR-3M", "5Y")
    assert after_5y - before_5y == pytest.approx(0.0001 * expected_weight)
    assert bumped.market.discount_curves["USD"] is original_discount_curve
    assert bumped.market.forwarding_curves["USD-LIBOR-6M"] is other_forward_curve
    assert bumped.market.forwarding_curves["USD-LIBOR-3M"].calendar().name() == grid.fixing_calendar.name()


def test_grid_only_linear_zero_candidate_flows_through_selected_discount_and_index_bumps(tmp_path):
    asof = date(2024, 2, 29)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    projection = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.75),
        ql.Actual365Fixed(), ql.TARGET())
    projection.enableExtrapolation()
    source = replace(_market(asof), forwarding_curves={"USD-LIBOR-3M": projection})
    simulation = _simulation_xml(tmp_path / "simulation-linear-zero.xml", "LinearZero")

    # The ordinary builder still refuses the mode. Only this explicitly named
    # internal, grid-bounded candidate hook can exercise it.
    with pytest.raises(UnsupportedSensitivityError, match="explicitly selected rates-only grid-bounded route"):
        build_ore_sensitivity_market(
            simulation, source, curve_coupon_mode=True,
            required_index_names=("USD-LIBOR-3M",))
    selection = select_ore_sensitivity_curve(
        simulation, linear_zero_policy=LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED)
    state = build_ore_sensitivity_market(
        simulation, source, curve_coupon_mode=True,
        required_index_names=("USD-LIBOR-3M",), curve_selection=selection)
    assert state.interpolation == "LinearZero"
    assert state.extrapolation == "FlatFwd"

    disc_grid = state.curve_grids["EUR"]
    index_grid = state.index_curve_grids["USD-LIBOR-3M"]
    for currency, grid, curve in (
        ("EUR", disc_grid, state.market.discount_curves["EUR"]),
    ):
        for pos, (time, discount) in enumerate(zip(grid.times, grid.discounts)):
            assert curve.discount(time) == pytest.approx(discount, abs=2e-14), (currency, pos)
    for pos, (time, discount) in enumerate(zip(index_grid.times, index_grid.discounts)):
        assert state.market.forwarding_curves["USD-LIBOR-3M"].discount(time) == pytest.approx(
            discount, abs=2e-14), pos

    discount_bumped = bump_ore_discount_curve(
        state, OREDiscountCurveBump("EUR", "10Y", ("2Y", "10Y", "15Y"),
                                    0.0001, "absolute", "up"))
    index_bumped = bump_ore_index_curve(
        state, OREIndexCurveBump("USD-LIBOR-3M", "10Y", ("2Y", "10Y", "15Y"),
                                 0.0001, "absolute", "up"))
    disc_pos = disc_grid.tenors.index("10Y")
    idx_pos = index_grid.tenors.index("10Y")
    before_disc = -log(disc_grid.discounts[disc_pos]) / disc_grid.times[disc_pos]
    after_disc = -log(discount_bumped.market.discount_curves["EUR"].discount(
        disc_grid.times[disc_pos])) / disc_grid.times[disc_pos]
    before_idx = -log(index_grid.discounts[idx_pos]) / index_grid.times[idx_pos]
    after_idx = -log(index_bumped.market.forwarding_curves["USD-LIBOR-3M"].discount(
        index_grid.times[idx_pos])) / index_grid.times[idx_pos]
    assert after_disc - before_disc == pytest.approx(0.0001, abs=1e-12)
    assert after_idx - before_idx == pytest.approx(0.0001, abs=1e-12)


def test_linear_zero_selection_is_typed_and_bound_to_exact_simulation_source(tmp_path):
    simulation = _simulation_xml(tmp_path / "simulation-linear-zero.xml", "LinearZero")
    with pytest.raises(UnsupportedSensitivityError, match="explicitly selected rates-only grid-bounded route"):
        select_ore_sensitivity_curve(simulation)
    selection = select_ore_sensitivity_curve(
        simulation, linear_zero_policy=LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED)
    assert selection.interpolation == "LinearZero"
    assert selection.linear_zero_policy is LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED

    original = simulation.read_bytes()
    simulation.write_bytes(original.replace(b"LinearZero", b"LogLinear"))
    with pytest.raises(UnsupportedSensitivityError, match="selection does not match its source file"):
        build_ore_sensitivity_market(
            simulation, _market(date(2024, 2, 29)), curve_coupon_mode=True,
            required_index_names=(), curve_selection=selection)


def test_ore_sensitivity_market_rejects_unrecognized_curve_interpolation(tmp_path):
    simulation = _simulation_xml(tmp_path / "simulation-unknown.xml", "CubicTerm")
    with pytest.raises(UnsupportedSensitivityError, match="interpolation 'CubicTerm' is unsupported"):
        build_ore_sensitivity_market(
            simulation, _market(date(2024, 2, 29)), curve_coupon_mode=True,
            required_index_names=())


def test_simulation_market_fingerprint_tracks_xml_and_resolved_index_grids(tmp_path):
    asof = date(2024, 2, 29)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    projection = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.75),
        ql.Actual365Fixed(), ql.TARGET())
    projection.enableExtrapolation()
    source = replace(_market(asof), forwarding_curves={"USD-LIBOR-3M": projection})
    simulation = _simulation_xml(tmp_path / "simulation.xml")
    first = build_ore_sensitivity_market(
        simulation, source, curve_coupon_mode=True,
        required_index_names=("USD-LIBOR-3M",))
    original = _simulation_market_fingerprint(simulation, first)

    changed_curve = ql.DiscountCurve(
        [ql_asof, ql_asof + ql.Period("30Y")], (1.0, 0.65),
        ql.Actual365Fixed(), ql.TARGET())
    changed_curve.enableExtrapolation()
    changed_market = replace(source, forwarding_curves={"USD-LIBOR-3M": changed_curve})
    changed_state = build_ore_sensitivity_market(
        simulation, changed_market, curve_coupon_mode=True,
        required_index_names=("USD-LIBOR-3M",))
    assert _simulation_market_fingerprint(simulation, changed_state) != original

    simulation.write_text(simulation.read_text(encoding="utf-8").replace(
        "15Y", "16Y"), encoding="utf-8")
    changed_xml_state = build_ore_sensitivity_market(
        simulation, source, curve_coupon_mode=True,
        required_index_names=("USD-LIBOR-3M",))
    assert _simulation_market_fingerprint(simulation, changed_xml_state) != original
