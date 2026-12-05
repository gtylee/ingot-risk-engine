"""Raw source curves retain dated discounts on a common simulation clock."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.curve_views import ModelClockCurveView, curve_fingerprint
from ingot.market import build_model_clock_discount_views
from ingot.simulation import (LGMParams, MultiCcyLgmParams, SimulationConfig,
                              SimulationGrid, simulate)

ROOT = Path(__file__).resolve().parents[3] / "tests/fixtures"


def _market(case):
    request = read_request(ROOT / case / "Input/ore.xml")
    return build_source_bound_market(request, load_market_snapshot(request))


def _ql_date(value):
    return ql.Date(value.day, value.month, value.year)


@pytest.mark.parametrize("case,currencies", [
    ("scenario_eur_swap", ("EUR",)),
    ("fx_gbp_usd", ("EUR", "GBP", "USD")),
])
def test_raw_source_dated_knots_and_off_knots_survive_model_clock(case, currencies):
    market = _market(case)
    dates = (market.asof, market.asof + timedelta(days=40),
             market.asof + timedelta(days=160))
    views = build_model_clock_discount_views(market, currencies, dates)
    inserted = build_model_clock_discount_views(
        market, currencies, (market.asof, market.asof + timedelta(days=19), *dates[1:]))
    assert set(views) == set(currencies)
    assert {view.day_counter for view in views.values()} == {"ACT/365F"}
    assert {view.source_day_counter for view in views.values()} <= {"ACT/360", "ACT/365F"}
    for currency, view in views.items():
        source = market.discount_curves[currency]
        assert isinstance(view, ModelClockCurveView)
        assert view.source_identity != view.model_identity
        assert view.provenance == inserted[currency].provenance
        assert view.interpolation_knots == inserted[currency].interpolation_knots
        assert view.source_day_counter == view.source.day_counter
        for node_date, source_df in source.nodes():
            value_date = date(node_date.year(), node_date.month(), node_date.dayOfMonth())
            assert view.discount_date(value_date) == pytest.approx(source_df, rel=1e-12, abs=0)
            model_time = view.time_from_date(value_date)
            assert view.discount_time(model_time) == pytest.approx(source_df, rel=1e-12, abs=0)
        for offset in (1, 17, 93, 257):
            value_date = market.asof + timedelta(days=offset)
            expected = source.discount(_ql_date(value_date), False)
            assert view.discount_date(value_date) == pytest.approx(expected, rel=1e-12, abs=0)
            assert inserted[currency].discount_date(value_date) == pytest.approx(expected, rel=1e-12, abs=0)
        assert view.discount_time(0) == 1.0
        with pytest.raises(ValueError, match="horizon"):
            view.discount_time(view.horizon + 1e-5)


def test_raw_gbp_usd_seeded_fx_carry_on_shared_model_grid():
    market = _market("fx_gbp_usd")
    dates = (market.asof, market.asof + timedelta(days=91),
             market.asof + timedelta(days=182), market.asof + timedelta(days=273))
    views = build_model_clock_discount_views(market, ("EUR", "GBP", "USD"), dates)
    grid = SimulationGrid(dates, tuple((d - market.asof).days / 365 for d in dates), "ACT/365F")
    pair = {c: views[c] for c in ("GBP", "USD")}
    params = MultiCcyLgmParams(
        {c: LGMParams.constant(0, 0) for c in pair},
        {"GBP/USD": ((), (0.0,))},
        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
    )
    spot = market.fx_spots_asof[("EUR", "USD")] / market.fx_spots_asof[("EUR", "GBP")]
    config = SimulationConfig(5, 41, "USD", "USD", "QUOTE_CURRENCY", run_id="raw-gbp-usd-clock")
    paths = simulate(params, pair, {"GBP/USD": spot}, grid, config)
    again = simulate(params, pair, {"GBP/USD": spot}, grid, config)
    np.testing.assert_array_equal(paths.fx_spots["GBP/USD"], again.fx_spots["GBP/USD"])
    for i, time in enumerate(grid.model_times):
        expected = spot * views["GBP"].discount_time(time) / views["USD"].discount_time(time)
        np.testing.assert_allclose(paths.fx_spots["GBP/USD"][i], expected, rtol=1e-12, atol=0)
    for currency in pair:
        assert paths.curve_fingerprints[currency] == curve_fingerprint(pair[currency], dates, grid.model_times)
