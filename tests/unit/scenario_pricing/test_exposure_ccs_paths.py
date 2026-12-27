"""Stochastic source CCS path economics and domestic-measure gain checks."""

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES, NATIVE_ROOT
from datetime import date, timedelta
from dataclasses import replace
from math import ulp
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.curve_views import ContinuousCurveView
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.scenario_inputs.exposure_ccs_path_pricing import price_exposure_ccs_paths
from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathError
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    ccs_closeout_inputs, closeout_with_selected_csa,
    domestic_bank_account_numeraire,
)
from ingot.adapters.report_inputs.exposure_ccs_report import build_original_exposure_ccs_reports
from ingot.collateral import CsaTerms, CloseoutSchedule, MarginEventSchedule
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.lgm import LGM1F
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec


ENTRY = NATIVE_EXAMPLES / 'Exposure/Input/ore_ccs.xml'
ORE = NATIVE_ROOT
ASOF = date(2016, 2, 5)


def _price_ccs(book, paths, models, curves, projections, *, initial_fx_spot, source_market):
    context = ExposureScenarioContext(source_market, paths, models)
    return price_exposure_ccs_paths(
        book, context, curves, projections, initial_fx_spot=initial_fx_spot,
    )


def _raw(path: str) -> bytes:
    return (ORE / path).read_bytes()


@pytest.fixture(scope="module")
def setup():
    if not ENTRY.is_file() or not ORE.exists():
        pytest.skip("pinned raw Exposure CCS inputs unavailable")
    market = assemble_exposure_market(ENTRY)
    book = compile_exposure_ccs(_raw("Examples/Exposure/Input/portfolio_ccs.xml"),
                                _raw("Examples/Input/conventions.xml"))

    def view(name, curve):
        def discount(t):
            day = ASOF + timedelta(days=round(float(t) * 365.0))
            return float(curve.discount(ql.Date.from_date(day)))
        return ContinuousCurveView(ASOF, "ACT/365F", "source-date-lookup", 35.0,
            f"pinned-Exposure:{name}:{curve.referenceDate().ISO()}",
            lambda day: (day-ASOF).days/365.0, discount)

    pricing = market.roles["pricing"]
    curves = {ccy: view(f"discount:{ccy}", curve)
              for ccy, curve in pricing.discount_curves.items()}
    projections = {name: view(f"projection:{name}", curve)
                   for name, curve in pricing.index_curves.items()}
    spot = pricing.local_to_eur("USD")
    deterministic = price_original_exposure_ccs(ENTRY, market=market)
    return book, curves, projections, market, spot, deterministic


def _paths(setup, *, alpha: float, fx_vol: float, count: int = 4):
    book, curves, _, _, spot, _ = setup
    dates = {ASOF}
    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= ASOF:
                continue
            dates.update(d for d in (coupon.accrual_start, coupon.accrual_end,
                                     coupon.payment_date, coupon.fixing_date,
                                     coupon.reset_notional.fixing_date
                                     if coupon.reset_notional else None)
                         if d is not None and d > ASOF)
        for event in contract.principal_events:
            if event.payment_date > ASOF:
                dates.add(event.payment_date)
                if event.reset_notional and event.reset_notional.fixing_date > ASOF:
                    dates.add(event.reset_notional.fixing_date)
    grid_dates = tuple(sorted(dates))
    grid = SimulationGrid(grid_dates, tuple((d-ASOF).days/365.0 for d in grid_dates))
    models = MultiCcyLgmParams(
        {ccy: LGMParams.constant(alpha, 0.03, model_reference_date=ASOF,
                                 model_day_counter="ACT/365F",
                                 provenance="manual-CCS-path-test")
         for ccy in ("EUR", "USD")},
        {"USD/EUR": ((), (fx_vol,))},
        ((1.0, 0.2, 0.25), (0.2, 1.0, -0.1), (0.25, -0.1, 1.0)))
    stream = RandomStreamSpec(7021, len(grid_dates)-1, DOMESTIC_FACTOR_ORDER,
                              tuple(range(count)), antithetic=True)
    paths = simulate_domestic(models, curves, spot, grid, stream, "EUR", "USD",
                              run_id=f"ccs-test-{alpha}-{fx_vol}-{count}")
    return models, paths


@pytest.fixture(scope="module")
def zero_vol_path_values(setup):
    # Both deterministic path checks share this same four-path zero-vol run.
    book, curves, projections, market, spot, _ = setup
    models, paths = _paths(setup, alpha=0.0, fx_vol=0.0, count=4)
    values = _price_ccs(book, paths, models, curves, projections,
                                      initial_fx_spot=spot, source_market=market)
    return setup, paths, values


def test_zero_vol_limit_matches_independent_deterministic_ccs(zero_vol_path_values):
    setup, paths, values = zero_vol_path_values
    book, curves, projections, market, spot, deterministic = setup
    for trade, npv in deterministic.npv_base.items():
        np.testing.assert_allclose(values.marks_eur[trade][0], npv, rtol=0, atol=2e-6)
        assert np.max(np.abs(values.marks_eur[trade]
                             - values.marks_eur[trade][:, :1])) < 2e-8
    assert paths.identity.measure == DOMESTIC_BANK_ACCOUNT


@pytest.fixture(scope="module")
def stochastic_reset_path_values(setup):
    # The report-population identity check has no dependence on a particular
    # path count/volatility. Share the actual nonzero reset coupon scenario
    # with its independent pathwise valuation test instead of rebuilding
    # the same configured source closure merely to test object identity.
    book, curves, projections, market, spot, _ = setup
    models, paths = _paths(setup, alpha=0.004, fx_vol=0.08, count=8)
    values = _price_ccs(book, paths, models, curves, projections,
                                      initial_fx_spot=spot, source_market=market)
    return models, paths, values


def test_deterministic_report_population_reuses_bound_path_marks(setup, stochastic_reset_path_values, monkeypatch):
    book, curves, projections, market, spot, _ = setup
    _, _, values = stochastic_reset_path_values
    import ingot.adapters.report_inputs.exposure_ccs_report as report_module
    price = report_module.price_original_exposure_ccs

    expected_book = book

    def require_shared_market(entrypoint, *, market=None, book=None, include_asof_principal=False):
        assert market is setup[3]
        assert book == expected_book
        assert include_asof_principal is False
        return price(entrypoint, market=market, book=book, include_asof_principal=include_asof_principal)

    monkeypatch.setattr(report_module, "price_original_exposure_ccs", require_shared_market)
    population = build_original_exposure_ccs_reports(
        ENTRY, path_values=values, market=market)
    assert population.path_values is values
    assert population.path_values.marks_eur["XCCY_Swap_EUR_USD_RESET"] is (
        values.marks_eur["XCCY_Swap_EUR_USD_RESET"])
    assert "not converted to the original ORE scenario cube" in population.scenario_limitation


def _closeout_rounding_atol(gross: float) -> float:
    # Raw marks + gap payments - frozen VM is a subtraction of large
    # values. The Linux residual was 0.5 ULP of the gross absolute terms
    # (about EUR83.34m). Keep the original floor and a one-gross-ULP
    # allowance, capped at EUR1.5e-8, not a relative tolerance on exposure.
    return max(1e-9, min(1.5e-8, ulp(gross)))


def test_closeout_rounding_allowance_is_bounded():
    expected = -58437.86883246899
    linux_actual = -58437.86883247644
    gross = 83335437.60275118
    assert abs(linux_actual - expected) > 1e-9
    atol = _closeout_rounding_atol(gross)
    assert atol == ulp(gross) < 1.5e-8
    assert _closeout_rounding_atol(1.) == 1e-9
    assert _closeout_rounding_atol(1e12) == 1.5e-8
    np.testing.assert_allclose(linux_actual, expected, rtol=0, atol=atol)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(expected + 2e-8, expected, rtol=0, atol=atol)


def test_original_ccs_path_values_feed_resolved_active_csa_closeout(zero_vol_path_values):
    setup, paths, values = zero_vol_path_values
    book, curves, projections, market, spot, _ = setup
    netting_set = book.contracts[0].netting_set
    inputs = ccs_closeout_inputs(book, values, netting_set=netting_set)
    candidate = next(row for row in values.ledger
                     if row.trade_id == book.contracts[0].trade_id
                     and row.payment_date > values.dates[0]
                     and values.dates.index(row.payment_date) > 2)
    close_index = values.dates.index(candidate.payment_date)
    default = values.dates[close_index - 1]
    closeout = candidate.payment_date
    numeraire = domestic_bank_account_numeraire(paths)
    schedule = MarginEventSchedule(values.dates, (values.dates[1],))
    result = closeout_with_selected_csa(
        inputs, schedule, CloseoutSchedule((default,), (closeout,)), numeraire,
        CsaTerms(currency="EUR", remuneration_rate=0.01), initial_vm=0.0,
        cashflow_mode="NonePay")

    selected = tuple(i for i, assigned in enumerate(inputs.assignments.netting_sets)
                     if assigned == netting_set)
    close_row = values.dates.index(closeout)
    for path in range(len(values.identity.path_ids)):
        marks = tuple(inputs.marks.marks[i][path][close_row] for i in selected)
        gap_payments = tuple(inputs.payments.amounts[payment][path]
                             * numeraire.values[path][close_row]
                             / numeraire.values[path][values.dates.index(payment_date)]
                             for payment, payment_date in enumerate(inputs.payments.payment_dates)
                             if default < payment_date <= closeout)
        frozen = result.frozen_collateral[0][path]
        expected = sum(marks) + sum(gap_payments) - frozen
        gross = sum(abs(value) for value in (*marks, *gap_payments, frozen))
        np.testing.assert_allclose(result.raw_exposure[0][path], expected, rtol=0,
                                   atol=_closeout_rounding_atol(gross))
    assert any(abs(value) > 1e-8 for value in result.frozen_collateral[0])
    assert result.currency == "EUR"
    assert result.identity == values.identity


def test_reset_coupon_and_principal_use_path_fx_fixing(setup, stochastic_reset_path_values):
    book, curves, projections, market, spot, _ = setup
    models, paths, values = stochastic_reset_path_values
    trade = "XCCY_Swap_EUR_USD_RESET"
    first_reset = next(c for c in book.contracts[2].coupons
                       if c.leg_no == 1 and c.number == 2)
    fix_row = paths.grid.calendar_dates.index(first_reset.reset_notional.fixing_date)
    coupon_id = f"{trade}:1:2:coupon"
    principal_id = f"{trade}:1:2:start"
    ledger = {flow.flow_id: flow for flow in values.ledger}
    fx_calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    spot_value = fx_calendar.advance(fx_calendar.adjust(ql.Date.from_date(ASOF)),
                                     2, ql.Days)
    fx_value = fx_calendar.advance(ql.Date.from_date(first_reset.reset_notional.fixing_date),
                                   2, ql.Days)
    def usd_eur_ratio(day):
        d = date(day.year(), day.month(), day.dayOfMonth())
        return (curves["USD"].discount(curves["USD"].time_from_date(d))
                / curves["EUR"].discount(curves["EUR"].time_from_date(d)))
    adjustment = (usd_eur_ratio(fx_value)
                  / (usd_eur_ratio(spot_value)
                     * usd_eur_ratio(ql.Date.from_date(first_reset.reset_notional.fixing_date))))
    reset_amount = 100_000_000 * paths.fx_spot[fix_row] * adjustment
    index = ql.Euribor6M()
    fixing = ql.Date.from_date(first_reset.fixing_date)
    value_date = index.valueDate(fixing)
    projection_end = index.fixingCalendar().advance(
        index.fixingCalendar().advance(ql.Date.from_date(first_reset.accrual_end),
                                      -2, ql.Days), index.fixingDays(), ql.Days)
    value_day = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
    end_day = date(projection_end.year(), projection_end.month(), projection_end.dayOfMonth())
    model = LGM1F(models.ir_params["EUR"])
    vt, et = projections["EUR-EURIBOR-6M"].time_from_date(value_day), projections[
        "EUR-EURIBOR-6M"].time_from_date(end_day)
    hv, he = model.H(vt), model.H(et)
    a = (projections["EUR-EURIBOR-6M"].discount(vt)
         / projections["EUR-EURIBOR-6M"].discount(et)
         * np.exp(0.5 * (he*he-hv*hv) * model.zeta(paths.grid.model_times[fix_row])))
    tau = index.dayCounter().yearFraction(value_date, projection_end)
    index_rate = (a*np.exp((he-hv)*paths.rate_domestic[fix_row])-1.0)/tau
    expected_local_coupon = -reset_amount * first_reset.accrual * (index_rate + first_reset.spread)
    np.testing.assert_allclose(ledger[coupon_id].local_amount, expected_local_coupon,
                               rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(ledger[principal_id].local_amount, reset_amount,
                               rtol=0, atol=3e-8)
    gain = values.deflated_gain(trade, paths)
    assert gain.shape == paths.fx_spot.shape
    assert np.isfinite(gain).all()
    doubled_account = replace(paths, log_domestic_account=2.0 * paths.log_domestic_account)
    assert doubled_account.identity == paths.identity
    assert doubled_account.model_spec_fingerprint == paths.model_spec_fingerprint
    assert doubled_account.curve_fingerprints == paths.curve_fingerprints
    with pytest.raises(ValueError, match="exact priced path arrays"):
        values.deflated_gain(trade, doubled_account)


def test_deflated_ccs_gain_is_a_martingale_within_sampling_error(setup):
    book, curves, projections, market, spot, _ = setup
    models, paths = _paths(setup, alpha=0.002, fx_vol=0.04, count=512)
    values = _price_ccs(book, paths, models, curves, projections,
                                      initial_fx_spot=spot, source_market=market)
    gain = values.deflated_gain("XCCY_Swap_EUR_USD_RESET", paths)
    reference = float(gain[0].mean())
    for day in (date(2016, 8, 5), date(2018, 2, 5), date(2021, 2, 5)):
        if day not in paths.grid.calendar_dates:
            continue
        row = paths.grid.calendar_dates.index(day)
        standard_error = float(gain[row].std(ddof=1) / np.sqrt(gain.shape[1]))
        assert abs(float(gain[row].mean()) - reference) <= 5.0 * standard_error + 1e-5


def test_unsupported_fx_orientation_and_missing_history_fail_closed(setup):
    book, curves, projections, market, spot, _ = setup
    models, paths = _paths(setup, alpha=0.0, fx_vol=0.0)
    wrong_orientation = MultiCcyLgmParams(models.ir_params,
        {"EUR/USD": ((), (0.0,))}, models.correlation)
    with pytest.raises(ExposureCCSPathError, match="EUR/USD paths"):
        _price_ccs(book, paths, wrong_orientation, curves, projections,
                                 initial_fx_spot=spot, source_market=market)
    source_hashes = dict(market.source_sha256)
    source_hashes["fixingDataFile"] = "0" * 64
    with pytest.raises(ValueError, match="Exposure market assembly source and role identities are incomplete"):
        replace(market, source_sha256=source_hashes)
    context_fixings = ExposureScenarioContext(
        market, paths, models, {("EURUSD", ASOF): spot},
    )
    with pytest.raises(ExposureCCSPathError, match="context fixings differ"):
        price_exposure_ccs_paths(
            book, context_fixings, curves, projections, initial_fx_spot=spot,
        )


def test_alternate_currency_and_curve_identity_fail_closed(setup):
    book, curves, projections, market, spot, _ = setup
    models, paths = _paths(setup, alpha=0.0, fx_vol=0.0)
    alternate_identity = replace(paths.identity, base_currency="CHF",
                                 measure_currency="CHF")
    alternate_paths = replace(paths, identity=alternate_identity,
                              foreign_currency="GBP")
    with pytest.raises(ExposureCCSPathError, match="original EUR/USD"):
        _price_ccs(book, alternate_paths, models, curves, projections,
                                 initial_fx_spot=spot, source_market=market)

    alternate_curves = dict(curves)
    alternate_curves["EUR"] = replace(
        curves["EUR"], provenance=curves["EUR"].provenance + ":independent-identity")
    with pytest.raises(ExposureCCSPathError, match="EUR source discount curve differs"):
        _price_ccs(book, paths, models, alternate_curves, projections,
                                 initial_fx_spot=spot, source_market=market)
