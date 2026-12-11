"""Bounded source-resampled FRA cashflows on supplied EUR domestic paths."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.ore_exposure_simulation_market import build_exposure_fra_path_curves
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_portfolio
from ingot.adapters.scenario_inputs.exposure_fra_paths import (
    price_exposure_fra_supplied_paths as _price_fra_with_context,
)
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    fra_closeout_inputs, closeout_with_selected_csa,
    domestic_bank_account_numeraire,
)
from ingot.adapters.scenario_inputs.exposure_endpoint_xva import (
    build_endpoint_xva_report, read_ore_netting_assignments,
)
from ingot.exposure import CreditInputs
from ingot.collateral import CsaTerms, CloseoutSchedule, MarginEventSchedule
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec


SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input/ore_fra.xml'


def _price_fra(source, paths, curves, models):
    context = ExposureScenarioContext(source, paths, models)
    return _price_fra_with_context(context, curves)


def _case(fx_vol: float, count: int = 1):
    source = price_exposure_fra_overnight_portfolio(SOURCE, simulation_market_t0=True)
    curves = build_exposure_fra_path_curves(source.market)
    dates = {source.market.asof}
    for row in source.cashflows:
        dates.add(row.payment_date)
        if row.projected_rate is not None:
            dates.add(row.fixing_date if row.trade_id == "fra1" else row.accrual_end)
    dates = tuple(sorted(dates))
    grid = SimulationGrid(dates, tuple((d - dates[0]).days / 365 for d in dates), "ACT/365F")
    models = MultiCcyLgmParams(
        {"EUR": LGMParams.constant(0, 0), "USD": LGMParams.constant(0, 0)},
        {"USD/EUR": ((), (fx_vol,))},
        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    stream = RandomStreamSpec(42, len(dates) - 1, DOMESTIC_FACTOR_ORDER, tuple(range(count)))
    spot = source.market.roles["pricing"].local_to_eur("USD")
    paths = simulate_domestic(models, curves, spot, grid, stream,
                              "EUR", "USD", run_id=f"fra-source-{fx_vol}-{count}")
    return source, curves, models, paths


def _first_netting_set(source):
    portfolio = source.market.entrypoint.parent / "portfolio_fra.xml"
    root = ET.parse(portfolio).getroot()
    return root.find("./Trade/Envelope/NettingSetId").text.strip()


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_zero_vol_t0_fixing_payment_and_maturity():
    source, curves, models, paths = _case(0)
    result = _price_fra(source, paths, curves, models)
    assert result.scope.endswith("zero_rate_volatility")
    for trade, value in source.npv_base.items():
        assert result.marks_eur[trade][0, 0] == pytest.approx(value, abs=1e-7)
        assert result.marks_eur[trade][-1, 0] == 0
        assert result.deflated_gain(trade, source, paths)[-1, 0] == pytest.approx(value, abs=1e-6)
    fra = next(row for row in source.cashflows if row.trade_id == "fra1")
    assert ("fra1", 0, fra.payment_date, fra.fixing_date) in result.locked_coupon_events
    pay = result.dates.index(fra.payment_date)
    assert result.marks_eur["fra1"][pay, 0] == 0
    assert result.paid_eur["fra1"][pay, 0] == pytest.approx(fra.amount_local, abs=1e-8)
    assert not np.any(result.paid_eur["fra1"][:pay])
    usd = next(row for row in source.cashflows if row.currency == "USD")
    usd_pay = result.dates.index(usd.payment_date)
    same_date = sum(flow.amount_local for flow in source.cashflows
                    if flow.trade_id == usd.trade_id and flow.payment_date == usd.payment_date)
    assert result.paid_eur[usd.trade_id][usd_pay, 0] == pytest.approx(
        same_date * paths.fx_spot[usd_pay, 0], abs=1e-8)
    with pytest.raises(ValueError, match="source-resampled"):
        ordinary = price_exposure_fra_overnight_portfolio(SOURCE)
        _price_fra(ordinary, paths, curves, models)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_original_fra_path_values_feed_resolved_active_csa_closeout():
    source, curves, models, paths = _case(0)
    values = _price_fra(source, paths, curves, models)
    netting_set = _first_netting_set(source)
    inputs = fra_closeout_inputs(source, values, netting_set=netting_set)
    payment = min(row.payment_date for row in source.cashflows
                  if row.payment_date > values.identity.clock_reference_date)
    close_index = values.dates.index(payment)
    assert close_index > 0
    default = values.dates[close_index - 1]
    numeraire = domestic_bank_account_numeraire(paths)
    rate, opening_vm = 0.02, 100.0
    result = closeout_with_selected_csa(
        inputs, MarginEventSchedule(values.dates, ()),
        CloseoutSchedule((default,), (payment,)), numeraire,
        CsaTerms(currency="EUR", remuneration_rate=rate), initial_vm=opening_vm,
        cashflow_mode="NonePay")

    selected = tuple(i for i, assigned in enumerate(inputs.assignments.netting_sets)
                     if assigned == netting_set)
    frozen = opening_vm * (1 + rate / 365) ** (payment - default).days
    expected = []
    for path in range(len(values.identity.path_ids)):
        marks = sum(inputs.marks.marks[i][path][close_index] for i in selected)
        gap = sum(inputs.payments.amounts[row][path]
                  * numeraire.values[path][close_index]
                  / numeraire.values[path][values.dates.index(payment_date)]
                  for row, payment_date in enumerate(inputs.payments.payment_dates)
                  if default < payment_date <= payment)
        expected.append(marks + gap - frozen)
    assert result.raw_exposure[0] == pytest.approx(tuple(expected))
    assert result.frozen_collateral[0] == pytest.approx((frozen,) * len(expected))
    assert result.currency == "EUR"
    assert result.identity == values.identity


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_original_fra_path_values_feed_endpoint_xva_report():
    source, curves, models, paths = _case(0.1, 16)
    values = _price_fra(source, paths, curves, models)
    portfolio = source.market.entrypoint.parent / "portfolio_fra.xml"
    assignments = read_ore_netting_assignments(
        portfolio, tuple(source.npv_base),
        expected_sha256=source.market.source_sha256["portfolioFile"],
    )
    dates = (values.dates[0], values.dates[len(values.dates)//2])
    credit = CreditInputs(
        dates, (1.0, 0.96), (1.0, 0.98), 0.4, 0.4,
        paths.grid.model_clock, "synthetic:test-only",
    )
    report = build_endpoint_xva_report(
        values, paths, assignments, credit,
        netting_set=assignments.netting_sets[0], fra_source=source,
    )
    assert report.adjustment.cva == pytest.approx(sum(report.cva_by_interval), abs=1e-10)
    assert report.adjustment.dva == pytest.approx(sum(report.dva_by_interval), abs=1e-10)
    assert report.scope == "supplied_paths_uncollateralized_endpoint_no_mpor"


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_fra_closeout_adapter_rejects_marks_from_another_source_valuation():
    source, curves, models, paths = _case(0)
    values = _price_fra(source, paths, curves, models)
    changed = replace(source, cashflows=source.cashflows[:-1])
    with pytest.raises(ValueError, match="do not match the selected source valuation"):
        fra_closeout_inputs(changed, values, netting_set=_first_netting_set(source))


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_stochastic_fx_deflated_gain_family_mean_within_five_standard_errors():
    source, curves, models, paths = _case(.15, 2500)
    result = _price_fra(source, paths, curves, models)
    for trade, value in source.npv_base.items():
        gain = result.deflated_gain(trade, source, paths)
        for row in gain:
            se = np.std(row, ddof=1) / np.sqrt(row.size)
            assert abs(np.mean(row) - value) <= 5 * se + 1e-6
    assert np.all(result.marks_eur["averageOIS"][-1] == 0)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_path_binding_rejects_changed_curve_and_stochastic_rate_model():
    source, curves, models, paths = _case(.1)
    changed = dict(curves)
    changed["EUR"] = replace(curves["EUR"], provenance="unrelated-curve")
    with pytest.raises(ValueError, match="curve differs"):
        _price_fra(source, paths, changed, models)
    stochastic = MultiCcyLgmParams(
        {"EUR": LGMParams.constant(.01, 0), "USD": LGMParams.constant(0, 0)},
        models.fx_vols, models.correlation)
    stream = RandomStreamSpec(42, len(paths.grid.calendar_dates) - 1,
                              DOMESTIC_FACTOR_ORDER, (0,))
    alt_paths = simulate_domestic(stochastic, curves,
                                  source.market.roles["pricing"].local_to_eur("USD"),
                                  paths.grid, stream, "EUR", "USD", run_id="stochastic-rate-reject")
    with pytest.raises(ValueError, match="stochastic rates"):
        _price_fra(source, alt_paths, curves, stochastic)
    result = _price_fra(source, paths, curves, models)
    with pytest.raises(ValueError, match="matching scenario identity"):
        result.deflated_gain("fra1", source, replace(paths, identity=alt_paths.identity))
    with pytest.raises(ValueError, match="matching source valuation"):
        result.deflated_gain("fra1", replace(source, cashflows=source.cashflows[:-1]), paths)
    with pytest.raises(ValueError, match="matching source valuation"):
        result.deflated_gain("fra1", replace(source, simulation_market=replace(
            source.simulation_market, source_sha256="different-simulation-xml")), paths)
    with pytest.raises(ValueError, match="matching scenario identity, model, curves, and grid"):
        result.deflated_gain("fra1", source,
                             replace(paths, model_fingerprints=("wrong", paths.model_fingerprints[1])))


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_detached_gain_rejects_tampered_sampled_pricing_curve():
    import QuantLib as ql

    source, curves, models, paths = _case(0)
    result = _price_fra(source, paths, curves, models)
    role = source.simulation_market.selected_role
    original = role.discount_curves["EUR"]
    dates = list(original.dates())
    values = [original.discount(day) for day in dates]
    values[1] = .95122942450
    tampered = ql.DiscountCurve(dates, values, original.dayCounter(),
                                ql.NullCalendar(), ql.LogLinear())
    tampered.enableExtrapolation()
    changed_role = replace(role, discount_curves={**role.discount_curves, "EUR": tampered})
    changed_source = replace(source, simulation_market=replace(
        source.simulation_market, selected_role=changed_role))
    assert changed_source.valuation_digest != source.valuation_digest
    with pytest.raises(ValueError, match="matching source valuation"):
        result.deflated_gain("fra1", changed_source, paths)
    changed_fx = replace(source, simulation_market=replace(
        source.simulation_market,
        selected_role=replace(role, fx_spots={**role.fx_spots, "EURUSD": 1.2})))
    assert changed_fx.valuation_digest != source.valuation_digest
    with pytest.raises(ValueError, match="matching source valuation"):
        result.deflated_gain("fra1", changed_fx, paths)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_same_node_quantlib_jump_at_payment_rejected_on_detached_join():
    import QuantLib as ql

    source, curves, models, paths = _case(0)
    result = _price_fra(source, paths, curves, models)
    role = source.simulation_market.selected_role
    original = role.discount_curves["EUR"]
    dates = list(original.dates())
    payment = ql.Date(9, ql.May, 2016)
    jumps = ql.QuoteHandleVector()
    jumps.push_back(ql.QuoteHandle(ql.SimpleQuote(.5)))
    jump_dates = ql.DateVector()
    jump_dates.push_back(payment)
    jumped = ql.DiscountCurve(
        dates, [original.discount(d) * (1 if d < payment else 2) for d in dates],
        original.dayCounter(), ql.NullCalendar(), jumps, jump_dates, ql.LogLinear())
    jumped.enableExtrapolation()
    assert all(jumped.discount(d) == pytest.approx(original.discount(d), abs=1e-12)
               for d in dates)
    assert abs(jumped.discount(payment) - original.discount(payment)) > .01
    changed = replace(source, simulation_market=replace(
        source.simulation_market,
        selected_role=replace(role, discount_curves={**role.discount_curves, "EUR": jumped})))
    with pytest.raises(ValueError, match="departs from no-jump log-linear"):
        result.deflated_gain("fra1", changed, paths)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_changed_no_jump_sampled_node_rejected_before_path_valuation():
    import QuantLib as ql

    source, curves, models, paths = _case(0)
    role = source.simulation_market.selected_role
    original = role.discount_curves["EUR"]
    dates = list(original.dates())
    values = [original.discount(day) for day in dates]
    values[1] = .95
    changed_curve = ql.DiscountCurve(dates, values, original.dayCounter(),
                                     ql.NullCalendar(), ql.LogLinear())
    changed_curve.enableExtrapolation()
    changed = replace(source, simulation_market=replace(
        source.simulation_market,
        selected_role=replace(role, discount_curves={**role.discount_curves,
                                                     "EUR": changed_curve})))
    with pytest.raises(ValueError, match="canonical source resampling"):
        _price_fra(changed, paths, curves, models)
    changed_fx = replace(source, simulation_market=replace(
        source.simulation_market,
        selected_role=replace(role, fx_spots={**role.fx_spots, "EURUSD": 1.2})))
    with pytest.raises(ValueError, match="canonical source resampling"):
        _price_fra(changed_fx, paths, curves, models)
