from dataclasses import replace
from datetime import date
from math import exp
from pathlib import Path

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market, compile_source_cashflows
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market.fx import physical_fx_forward_notional
from ingot.scenario_pricing import path_fx_rate, price_fx_forward_paths
from ingot.simulation import (LGMParams, MultiCcyLgmParams, SimulationConfig,
                              SimulationGrid, simulate)


ASOF = date(2025, 1, 1)
MID = date(2025, 7, 1)
SETTLEMENT = date(2026, 1, 1)
AFTER = date(2026, 7, 1)
SPOT = 1.25  # USD per GBP
USD_TO_REPORTING_BASE = .95


def _time(value_date):
    return (value_date - ASOF).days / 365.0


def _curve(currency):
    if currency == "GBP":
        discount = lambda t: exp(-.01 * t - .002 * t * t - .04 * t**3)
        forward = lambda t: .01 + .004 * t + .12 * t * t
    else:
        discount = lambda t: exp(-.04 * t - .003 * t * t)
        forward = lambda t: .04 + .006 * t
    view = ContinuousCurveView(ASOF, "ACT/365F", "analytic-nonflat", 3.0,
                               f"{currency}-fx-test", _time, discount)
    # The simulator now uses discount ratios; this forward is retained solely
    # as an independently specified old-midpoint regression calculation.
    return view, forward


def _run(dates, vols=((), (0.0,)), *, path_count=8, seed=71):
    gbp, gbp_forward = _curve("GBP")
    usd, usd_forward = _curve("USD")
    curves = {"GBP": gbp, "USD": usd}
    params = MultiCcyLgmParams(
        {"GBP": LGMParams.constant(0, 0), "USD": LGMParams.constant(0, 0)},
        {"GBP/USD": vols}, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
    )
    grid = SimulationGrid(tuple(dates), tuple(_time(d) for d in dates), "ACT/365F")
    paths = simulate(params, curves, {"GBP/USD": SPOT}, grid,
                     SimulationConfig(path_count, seed, "USD", "USD", "QUOTE_CURRENCY",
                                      run_id=f"fx-{seed}-{path_count}"))
    return paths, curves, gbp_forward, usd_forward


def _evaluated(trade, curves):
    t = _time(SETTLEMENT)
    traded = SPOT if trade.bought_currency == "GBP" else 1.0 / SPOT
    notional, notional_currency = physical_fx_forward_notional(
        trade.bought_currency, trade.bought_amount, trade.sold_currency, trade.sold_amount,
        traded * curves[trade.bought_currency].discount(t) / curves[trade.sold_currency].discount(t),
    )
    return EvaluatedFXForward(
        trade.trade_id,
        curves[trade.bought_currency].discount(t),
        curves[trade.sold_currency].discount(t),
        USD_TO_REPORTING_BASE * (SPOT if trade.bought_currency == "GBP" else 1.0),
        USD_TO_REPORTING_BASE * (SPOT if trade.sold_currency == "GBP" else 1.0),
        trade.sold_currency, notional_currency, notional, SETTLEMENT,
    )


def test_nonflat_zero_vol_carry_is_exact_and_observation_invariant():
    coarse, curves, gbp_forward, usd_forward = _run((ASOF, SETTLEMENT))
    fine, _, _, _ = _run((ASOF, MID, SETTLEMENT))
    for paths in (coarse, fine):
        for i, time in enumerate(paths.grid.model_times):
            expected = SPOT * curves["GBP"].discount(time) / curves["USD"].discount(time)
            np.testing.assert_allclose(paths.fx_spots["GBP/USD"][i], expected,
                                       rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(coarse.fx_spots["GBP/USD"][-1],
                               fine.fx_spots["GBP/USD"][-1], rtol=1e-12, atol=0.0)
    old_midpoint = SPOT * exp((usd_forward(.5) - gbp_forward(.5)) * 1.0)
    exact = SPOT * curves["GBP"].discount(1.0) / curves["USD"].discount(1.0)
    assert abs(old_midpoint / exact - 1.0) > .005


def test_fx_variance_integrates_all_knots_and_discounted_spot_is_martingale():
    n = 50_000
    paths, curves, _, _ = _run((ASOF, MID, SETTLEMENT),
                                ((.25, .75), (.15, .30, .10)), path_count=n, seed=80)
    npaths = paths.fx_spots["GBP/USD"].shape[1]
    assert npaths == n
    for i, time in enumerate(paths.grid.model_times):
        discounted = (paths.fx_spots["GBP/USD"][i]
                      * curves["GBP"].discount(1.0) / curves["GBP"].discount(time)
                      / paths.numeraires["USD"][i])
        target = SPOT * curves["GBP"].discount(1.0)
        se = discounted.std(ddof=1) / np.sqrt(n)
        assert abs(discounted.mean() - target) <= 5 * se + 1e-12
    trade = FXForward("M", "C", "N", SETTLEMENT, "GBP", 1_000_000.,
                      "USD", 1_300_000.)
    priced = price_fx_forward_paths(trade, _evaluated(trade, curves), paths, curves)
    domestic_numeraire = paths.numeraires["USD"]
    discounted_gain = (priced.values / domestic_numeraire
                       + np.cumsum(priced.paid_cashflows / domestic_numeraire, axis=0))
    for observation in discounted_gain:
        se = observation.std(ddof=1) / np.sqrt(n)
        assert abs(observation.mean() - priced.values[0, 0]) <= 5 * se + 1e-8
    coarse, curves, _, _ = _run((ASOF, SETTLEMENT),
                                ((.25, .75), (.15, .30, .10)), path_count=17, seed=81)
    variance = .15**2 * .25 + .30**2 * .50 + .10**2 * .25
    draws = np.random.default_rng(81).standard_normal((3, 17))[2]
    expected = (SPOT * curves["GBP"].discount(1.0) / curves["USD"].discount(1.0)
                * np.exp(-.5 * variance + np.sqrt(variance) * draws))
    np.testing.assert_allclose(coarse.fx_spots["GBP/USD"][-1], expected,
                               rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("buy_foreign", [True, False])
def test_signed_fx_settlement_legs_reconcile_t0_and_clear_exposure(buy_foreign):
    paths, curves, _, _ = _run((ASOF, MID, SETTLEMENT, AFTER))
    trade = (FXForward("F", "C", "N", date(2025, 12, 30), "GBP", 1_000_000.,
                       "USD", 1_300_000.) if buy_foreign else
             FXForward("F", "C", "N", date(2025, 12, 30), "USD", 1_300_000.,
                       "GBP", 1_000_000.))
    evaluated = _evaluated(trade, curves)
    # The USD obligation is larger at the fair rate in both directions;
    # lexical-min GBP is not the native economic report notional.
    assert (evaluated.notional, evaluated.notional_currency) == (1_300_000., "USD")
    invalid = replace(evaluated, notional_currency="GBP", notional=1_000_000.)
    with pytest.raises(ValueError, match="metadata"):
        price_fx_forward_paths(trade, invalid, paths, curves)
    result = price_fx_forward_paths(trade, evaluated, paths, curves)
    independent_t0 = ((trade.bought_amount * evaluated.bought_discount_factor
                       * evaluated.bought_fx_to_base
                       - trade.sold_amount * evaluated.sold_discount_factor
                       * evaluated.sold_fx_to_base) / USD_TO_REPORTING_BASE)
    np.testing.assert_allclose(result.values[0], independent_t0, rtol=1e-12, atol=1e-9)
    assert result.settlement_date == SETTLEMENT != trade.maturity
    assert np.all(result.values[2:] == 0.0)
    assert np.all(result.paid_cashflows[3] == 0.0)
    assert np.all(result.bought_leg_cashflows[2] >= 0.0)
    assert np.all(result.sold_leg_cashflows[2] <= 0.0)
    np.testing.assert_array_equal(result.paid_cashflows[2],
                                  result.bought_leg_cashflows[2] + result.sold_leg_cashflows[2])
    forward = path_fx_rate(paths, "GBP", "USD")
    reciprocal = path_fx_rate(paths, "USD", "GBP")
    np.testing.assert_allclose(forward * reciprocal, 1.0, rtol=1e-15, atol=0.0)
    with pytest.raises(ValueError, match="curve provenance"):
        price_fx_forward_paths(trade, evaluated, paths,
                               {"GBP": _curve("USD")[0], "USD": curves["USD"]})


@pytest.mark.parametrize(
    "bought_currency,bought_amount,sold_currency,sold_amount,settlement_currency",
    [("GBP", 1_000_000., "USD", 1_300_000., "USD"),
     ("USD", 1_300_000., "GBP", 1_000_000., "GBP")],
)
def test_cash_settlement_fixes_once_and_pays_in_configured_currency(
        bought_currency, bought_amount, sold_currency, sold_amount, settlement_currency):
    paths, curves, _, _ = _run((ASOF, MID, SETTLEMENT, AFTER),
                                ((), (.08,)), path_count=11, seed=94)
    fixing = MID
    value_date = date(2025, 12, 30)
    trade = FXForward("NDF", "C", "N", value_date,
                      bought_currency, bought_amount, sold_currency, sold_amount,
                      "Cash", settlement_currency, "FX-TEST-GBP-USD", fixing, SETTLEMENT)
    tpay = _time(SETTLEMENT)
    traded = SPOT if bought_currency == "GBP" else 1. / SPOT
    evaluated = EvaluatedFXForward(
        trade.trade_id,
        curves[bought_currency].discount(tpay), curves[sold_currency].discount(tpay),
        SPOT if bought_currency == "GBP" else 1.,
        SPOT if sold_currency == "GBP" else 1.,
        settlement_currency,
        settlement_currency,
        sold_amount if settlement_currency == sold_currency else bought_amount,
        SETTLEMENT,
        bought_fx_to_sold=traded,
    )
    result = price_fx_forward_paths(trade, evaluated, paths, curves)
    fix_i, pay_i = result.dates.index(fixing), result.dates.index(SETTLEMENT)
    fix_rate = paths.fx_spots["GBP/USD"][fix_i]
    trade_fix_rate = (fix_rate if bought_currency == "GBP" else 1. / fix_rate)
    expected_fix_payout = (
        bought_amount - sold_amount / trade_fix_rate
        if settlement_currency == bought_currency else
        bought_amount * trade_fix_rate - sold_amount
    )
    settlement_to_usd = (np.ones_like(fix_rate) if settlement_currency == "USD"
                         else paths.fx_spots["GBP/USD"][fix_i])
    np.testing.assert_allclose(result.values[fix_i],
        expected_fix_payout * curves[settlement_currency].discount(tpay)
        / curves[settlement_currency].discount(_time(fixing)) * settlement_to_usd,
        rtol=1e-12, atol=1e-8)
    assert np.all(result.values[pay_i:] == 0.)
    assert np.count_nonzero(result.paid_cashflows[pay_i]) == len(paths.path_ids)
    np.testing.assert_array_equal(result.paid_cashflows[pay_i],
                                  result.bought_leg_cashflows[pay_i]
                                  + result.sold_leg_cashflows[pay_i])
    assert np.all(result.paid_cashflows[pay_i + 1:] == 0.)
    traded_asof = SPOT if bought_currency == "GBP" else 1. / SPOT
    fair_fix = (traded_asof * curves[bought_currency].discount(_time(fixing))
                / curves[sold_currency].discount(_time(fixing)))
    asof_payout = (bought_amount - sold_amount / fair_fix
                   if settlement_currency == bought_currency
                   else bought_amount * fair_fix - sold_amount)
    asof_to_usd = (1. if settlement_currency == "USD" else SPOT)
    expected_t0 = asof_payout * curves[settlement_currency].discount(tpay) * asof_to_usd
    np.testing.assert_allclose(result.values[0], expected_t0, rtol=1e-12, atol=1e-8)


def test_raw_gbp_usd_lifecycle_uses_one_settlement_date_per_pair():
    source = (Path(__file__).resolve().parents[3]
              / "tests/fixtures/fx_gbp_usd/Input/ore.xml")
    request = read_request(source)
    market = build_source_bound_market(request, load_market_snapshot(request))
    evaluated = {row.trade_id: row for row in compile_source_cashflows(request)}
    assert len(request.portfolio) == len(evaluated) == 6
    expected_dates = {"1Y": date(2017, 2, 8),
                      "2Y": date(2018, 2, 7),
                      "5Y": date(2021, 2, 9)}
    for trade in request.portfolio:
        row = evaluated[trade.trade_id]
        tenor = trade.trade_id.rsplit("_", 1)[-1]
        assert row.maturity == expected_dates[tenor]
        assert row.maturity > trade.maturity
        factors = {trade.bought_currency: row.bought_fx_to_base,
                   trade.sold_currency: row.sold_fx_to_base}
        expected_spot = (market.fx_spots_asof[("EUR", "USD")]
                         / market.fx_spots_asof[("EUR", "GBP")])
        assert factors["GBP"] / factors["USD"] == pytest.approx(expected_spot, rel=1e-12)
