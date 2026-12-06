from dataclasses import replace
from datetime import date
from math import exp
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.curve_views import ContinuousCurveView
from ingot.domain import CashflowSpec
from ingot.market import (NAMED_INDEX_FORWARD,
                          build_model_clock_discount_views,
                          build_model_clock_projection_view,
                          build_raw_named_index_market, compile_cashflow_specs,
                          evaluate_cashflows)
from ingot.conventions.daycounts import year_fraction
from ingot.conventions.indices import IndexOverrideSpec, resolve_index_dates
from ingot.scenario_pricing import to_trade_mark_cube
from ingot.pricing import price
from ingot.scenario_pricing import price_named_index_swap_paths
from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams,
                              SimulationConfig, SimulationGrid, simulate)

INPUT = Path(__file__).resolve().parents[3] / "tests/fixtures/scenario_eur_swap/Input"
QUOTES = (("MM/RATE/EUR/2D/6M", "deposit", "6M"),
          ("FRA/RATE/EUR/6M/12M", "fra", "6x12"),
          ("IR_SWAP/RATE/EUR/2D/6M/2Y", "swap", "2Y"),
          ("IR_SWAP/RATE/EUR/2D/6M/7Y", "swap", "7Y"))


def _setup(alpha=0., paths=8, seed=19):
    request = read_request(INPUT / "ore.xml")
    market = build_source_bound_market(request, load_market_snapshot(request))
    market, bootstrap = build_raw_named_index_market(
        market, "EUR-EURIBOR-6M", INPUT / "ibor_projection_20260105.txt",
        QUOTES, projection_curve_id="EUR6M-PROJECTION")
    specs = tuple(spec for spec in compile_cashflow_specs(request)
                  if spec.pay_date > request.context.asof)
    asof = request.context.asof
    observations = {asof, date(2026, 4, 7), date(2026, 10, 5)}
    for row in specs:
        observations.update(d for d in (row.fixing_date, row.accrual_start,
                                        row.accrual_end, row.pay_date)
                            if d is not None and d >= asof)
    dates = tuple(sorted(observations))
    discount = build_model_clock_discount_views(market, ("EUR",), dates)["EUR"]
    projection = build_model_clock_projection_view(market, "EUR-EURIBOR-6M", dates)
    grid = SimulationGrid(dates, tuple(discount.time_from_date(day) for day in dates), "ACT/365F")
    params = LGMParams.constant(alpha, .03, model_reference_date=asof,
                                model_day_counter="ACT/365F", provenance="named-index-test")
    model = MultiCcyLgmParams({"EUR": params}, {}, ((1.,),))
    scenario = simulate(model, {"EUR": discount}, {}, grid,
                        SimulationConfig(paths, seed, "EUR", "EUR", "LGM",
                                         run_id=f"named-{alpha}-{paths}-{seed}"))
    history = {(row.trade_id, row.leg_no, row.cashflow_no): market.fixings[(row.index, row.fixing_date)]
               for row in specs if row.index and row.fixing_date <= asof}
    values = price_named_index_swap_paths(specs, scenario, discount, projection, params,
                                          observed_fixings=history)
    return request, market, bootstrap, specs, scenario, discount, projection, params, history, values


def test_zero_vol_raw_named_index_dcf_and_signed_paid_ledger():
    request, market, bootstrap, specs, paths, discount, projection, params, history, values = _setup()
    deterministic = evaluate_cashflows(request, specs, market, projection_mode=NAMED_INDEX_FORWARD)
    expected = price(request.context, request.portfolio, deterministic, market).valuations[0].npv_local
    assert expected == pytest.approx(15704.001155057997, abs=1e-7)
    np.testing.assert_allclose(values.values[0], expected, rtol=0, atol=1e-8)
    assert values.rate_projection_convention == NAMED_INDEX_FORWARD
    assert values.projection_curve_identity
    assert max(abs(row["residual"]) for row in bootstrap["diagnostics"]) <= 1e-10
    assert np.all(values.values[-1] == 0)
    assert np.any(values.paid_cashflows[-1] != 0)
    paid = dict(values.paid_coupon_cashflows)
    assert set(paid) == {(row.trade_id, row.leg_no, row.cashflow_no) for row in specs}
    for day in {row.pay_date for row in specs}:
        from_details = np.sum([paid[(row.trade_id, row.leg_no, row.cashflow_no)]
                               for row in specs if row.pay_date == day], axis=0)
        np.testing.assert_array_equal(from_details, values.paid_cashflows[paths.grid.calendar_dates.index(day)])
    assert history[("scenario_eur_swap", 1, 1)] == .018
    assert history[("scenario_eur_swap", 1, 2)] == .019


def test_gaussian_conditional_payment_expectation_matches_independent_quadrature():
    request, market, _, specs, paths, discount, projection, params, history, _ = _setup(.035, 1)
    row = next(s for s in specs if s.index and s.fixing_date > date(2026, 4, 7))
    single = price_named_index_swap_paths((row,), paths, discount, projection, params,
                                          observed_fixings={})
    model = LGM1F(params)
    t_index = paths.grid.calendar_dates.index(date(2026, 4, 7))
    t = paths.grid.model_times[t_index]
    f = discount.time_from_date(row.fixing_date)
    v = discount.time_from_date(row.index_value_date)
    m = discount.time_from_date(row.index_maturity_date)
    p = discount.time_from_date(row.pay_date)
    x_t = paths.rate_states["EUR"][t_index, 0]
    dv = model.zeta(f) - model.zeta(t)
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    states = x_t + np.sqrt(2 * dv) * nodes
    basis = ((projection.discount_date(row.index_value_date) / projection.discount_date(row.index_maturity_date))
             / (discount.discount_date(row.index_value_date) / discount.discount_date(row.index_maturity_date)))
    ratio = model.conditional_bond(f, v, states, discount) / model.conditional_bond(f, m, states, discount)
    fixing = (basis * ratio - 1) / row.index_accrual
    payoff = (-1 if row.payer else 1) * row.notional * row.accrual * (fixing + row.spread)
    integrand = payoff * model.conditional_bond(f, p, states, discount) / model.numeraire(f, states, discount)
    independent = model.numeraire(t, x_t, discount) * np.dot(weights, integrand) / np.sqrt(np.pi)
    assert single.values[t_index, 0] == pytest.approx(independent, rel=1e-11, abs=1e-7)


def test_nonzero_vol_gain_martingale_and_projection_shock_is_independent():
    request, market, _, specs, paths, discount, projection, params, history, values = _setup(.025, 20_000, 71)
    num = paths.numeraires["EUR"]
    gains = values.values / num + np.cumsum(values.paid_cashflows / num, axis=0)
    for row in gains:
        se = row.std(ddof=1) / np.sqrt(len(row))
        assert abs(row.mean() - values.values[0, 0]) <= 5 * se + 1e-8
    source = projection.source
    shifted_knots = tuple((t, df * exp(-.002 * t)) for t, df in source.interpolation_knots)
    shifted_source = ContinuousCurveView(source.reference_date, source.day_counter,
                                         source.interpolation, source.horizon,
                                         source.provenance + ":projection-shock",
                                         source.time_from_date,
                                         lambda t: source.discount_time(t) * exp(-.002 * t),
                                         shifted_knots)
    shifted = replace(projection, source=shifted_source,
                      dated_knots=tuple((day, df * exp(-.002 * shifted_source.time_from_date(day)))
                                        for day, df in projection.dated_knots))
    shocked = price_named_index_swap_paths(specs, paths, discount, shifted, params,
                                           observed_fixings=history)
    assert shocked.projection_curve_identity != values.projection_curve_identity
    np.testing.assert_array_equal(shocked.values[0] != values.values[0], np.ones(len(values.values[0]), dtype=bool))


def test_discount_only_shock_rebinds_paths_but_keeps_projection_identity():
    request, market, _, specs, paths, discount, projection, params, history, values = _setup(.02, 4)
    source = discount.source
    shifted_source = ContinuousCurveView(
        source.reference_date, source.day_counter, source.interpolation,
        source.horizon, source.provenance + ":discount-shock", source.time_from_date,
        lambda t: source.discount_time(t) * exp(-.003 * t),
        tuple((t, df * exp(-.003 * t)) for t, df in source.interpolation_knots),
    )
    shifted = replace(discount, source=shifted_source,
                      dated_knots=tuple((day, df * exp(-.003 * shifted_source.time_from_date(day)))
                                        for day, df in discount.dated_knots))
    model = MultiCcyLgmParams({"EUR": params}, {}, ((1.,),))
    shocked_paths = simulate(model, {"EUR": shifted}, {}, paths.grid,
                             SimulationConfig(4, 19, "EUR", "EUR", "LGM",
                                              run_id="named-discount-only-shock"))
    np.testing.assert_array_equal(shocked_paths.rate_states["EUR"], paths.rate_states["EUR"])
    shocked = price_named_index_swap_paths(specs, shocked_paths, shifted, projection, params,
                                           observed_fixings=history)
    assert shocked.projection_curve_identity == values.projection_curve_identity
    assert shocked.values[0, 0] != pytest.approx(values.values[0, 0], abs=1e-5)
    with pytest.raises(ValueError, match="discount curve differs"):
        price_named_index_swap_paths(specs, paths, shifted, projection, params,
                                     observed_fixings=history)


def test_stub_and_delayed_payment_keep_index_period_and_payment_bond_distinct():
    request, market, _, specs, paths, discount, projection, params, history, _ = _setup(0., 2)
    row = next(s for s in specs if s.index and s.fixing_date == date(2026, 7, 3))
    stub_end = date(2026, 10, 5)
    stub = replace(row, accrual_end=stub_end,
                   accrual=year_fraction(row.coupon_day_count, row.accrual_start, stub_end))
    assert stub.pay_date == row.pay_date > stub.accrual_end
    assert stub.index_maturity_date == row.index_maturity_date != stub.accrual_end
    value = price_named_index_swap_paths((stub,), paths, discount, projection, params,
                                         observed_fixings={})
    projected = (projection.discount_date(stub.index_value_date)
                 / projection.discount_date(stub.index_maturity_date) - 1) / stub.index_accrual
    expected = stub.notional * stub.accrual * (projected + stub.spread) * discount.discount_date(stub.pay_date)
    assert value.values[0, 0] == pytest.approx(expected, abs=1e-8)


def test_zero_basis_same_curve_reduces_to_domestic_bond_difference():
    request, market, _, specs, paths, discount, projection, params, history, _ = _setup(.02, 3)
    row = next(s for s in specs if s.index and s.fixing_date > date(2026, 4, 7)
               and s.pay_date == s.index_maturity_date)
    zero_basis = price_named_index_swap_paths((row,), paths, discount, discount, params,
                                               observed_fixings={})
    model = LGM1F(params)
    di = paths.grid.calendar_dates.index(date(2026, 4, 7))
    t = paths.grid.model_times[di]
    x = paths.rate_states["EUR"][di]
    v = discount.time_from_date(row.index_value_date)
    m = discount.time_from_date(row.index_maturity_date)
    sign = -1 if row.payer else 1
    expected = sign * row.notional * row.accrual * (
        (model.conditional_bond(t, v, x, discount) - model.conditional_bond(t, m, x, discount))
        / row.index_accrual + row.spread * model.conditional_bond(t, m, x, discount))
    np.testing.assert_allclose(zero_basis.values[di], expected, rtol=1e-12, atol=1e-8)


def test_gbp_named_index_uses_scenario_currency_and_registered_ibor_convention():
    asof = date(2025, 1, 6)
    fixing = date(2025, 2, 3)
    override = IndexOverrideSpec("GBP-LIBOR-6M", "UK", "A360", 0,
                                 "ModifiedFollowing", False)
    named = resolve_index_dates("GBP-LIBOR-6M", fixing, override=override)
    maturity = named.maturity_date
    dates = tuple(sorted({asof, fixing, named.value_date, maturity}))
    times = tuple((day - asof).days / 365.0 for day in dates)
    curve = ContinuousCurveView(asof, "ACT/365F", "continuous", 2.0,
        "synthetic:gbp-libor-test", lambda day: (day-asof).days/365.0,
        lambda time: exp(-0.02*time))
    grid = SimulationGrid(dates, times, "ACT/365F")
    params = LGMParams.constant(0.0, 0.03, model_reference_date=asof,
        model_day_counter="ACT/365F", provenance="gbp-named-index-test")
    model = MultiCcyLgmParams({"GBP": params}, {}, ((1.0,),))
    paths = simulate(model, {"GBP": curve}, {}, grid,
        SimulationConfig(4, 19, "GBP", "GBP", "LGM", run_id="gbp-named-index"))
    accrual = year_fraction(named.convention.day_count,
                            named.value_date, named.maturity_date)
    spec = CashflowSpec("GBP-SWAP", 0, 0, maturity, named.value_date, maturity,
        accrual, 1_000_000.0, False, "GBP", index="GBP-LIBOR-6M",
        fixing_date=fixing, index_maturity_date=named.maturity_date,
        index_value_date=named.value_date, index_accrual=named.index_accrual,
        index_day_count=named.convention.day_count,
        coupon_day_count=named.convention.day_count)

    values = price_named_index_swap_paths(
        (spec,), paths, curve, curve, params,
        index_overrides={"GBP-LIBOR-6M": override})

    assert values.identity.base_currency == values.identity.measure_currency == "GBP"
    assert values.rate_projection_convention == NAMED_INDEX_FORWARD
    assert np.isfinite(values.values).all()
    assert to_trade_mark_cube(values, spec.trade_id).currency == "GBP"
    wrong_index = replace(spec, index="EUR-EURIBOR-6M")
    with pytest.raises(ValueError, match="currency must match scenario currency GBP"):
        price_named_index_swap_paths((wrong_index,), paths, curve, curve, params)
