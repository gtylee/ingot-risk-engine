from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import (
    _ConfiguredYieldCurve, _extrapolation_policy, build_ore_mpor_predecessor_run,
)
from ingot.adapters.scenario_inputs.ore_mpor_swaps import (
    _compile_source_portfolio, build_ore_mpor_predecessor_cubes,
    require_scalar_mpor_ledger_compatible,
)
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import (
    build_ore_mpor_remuneration_fixing_ledger,
)
from ingot.collateral import (
    CloseoutSchedule, MarginEventSchedule, MporCloseoutHorizon,
    symmetric_mpor_from_raw_marks,
)
from ingot.errors import UnsupportedInputError
from ingot.exposure import NettingAssignments
from ingot.adapters.scenario_inputs.ore_exposure_paths import _GridCurveView
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings


ROOT = Path(__file__).resolve().parents[4]
CASE = ROOT / "tests/fixtures/ore_mpor_predecessor/Examples/ExposureWithCollateral/Input"
ASOF = date(2016, 2, 5)


@pytest.fixture(scope="module")
def predecessor_run_and_cubes():
    run = build_ore_mpor_predecessor_run(
        CASE / "ore_mpor.xml", CASE / "ore.xml", max_fx_sigma=0.5, path_count=4,
    )
    return run, build_ore_mpor_predecessor_cubes(run)


def test_raw_source_fits_all_targets_and_preserves_full_rates_fx_factor_order(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    assert run.ir_target_count == 55
    assert run.fx_target_count == 24
    assert run.ir_max_abs_price_residual < 1e-8
    assert run.fx_max_abs_price_residual < 1e-8
    assert run.source_factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert run.generated.factor_order == run.source_factor_order
    assert run.unsupported_factor_families == ()
    assert run.extrapolation_enabled is True
    assert len(run.generated.scenarios.grid.calendar_dates) == 291
    run.assert_sources_unchanged()


def test_configured_equity_factor_is_rejected_before_rates_fx_projection(tmp_path):
    examples = tmp_path / "Examples"
    shutil.copytree(CASE.parents[1], examples)
    producer = examples / "ExposureWithCollateral/Input/ore.xml"
    consumer = examples / "ExposureWithCollateral/Input/ore_mpor.xml"
    simulation = examples / "ExposureWithCollateral/Input/simulation.xml"
    root = ET.parse(simulation).getroot()
    model = root.find("./CrossAssetModel")
    assert model is not None
    equity_models = ET.SubElement(model, "EquityModels")
    ET.SubElement(equity_models, "Equity", {"name": "TEST_EQ"})
    ET.ElementTree(root).write(simulation, encoding="utf-8", xml_declaration=True)

    with pytest.raises(UnsupportedInputError, match="EQ:EquityModels"):
        build_ore_mpor_predecessor_run(
            consumer, producer, max_fx_sigma=0.5, path_count=4,
        )


def test_source_swap_compile_keeps_gbp_first_stub_and_eur_thirty_360(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    portfolio = _compile_source_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
    )
    gbp_first = next(flow for flow in portfolio.cashflows
                     if flow.trade_id == "Swap_1" and flow.leg_no == 0
                     and flow.cashflow_no == 1)
    gbp_second = next(flow for flow in portfolio.cashflows
                      if flow.trade_id == "Swap_1" and flow.leg_no == 0
                      and flow.cashflow_no == 2)
    assert (gbp_first.accrual_start, gbp_first.accrual_end) == (
        date(2005, 3, 3), date(2005, 9, 5))
    assert gbp_second.accrual_end == date(2006, 3, 6)
    eur_fixed = next(flow for flow in portfolio.cashflows
                     if flow.trade_id == "Swap_2" and flow.leg_no == 1)
    assert eur_fixed.coupon_day_count == "T360"
    assert ("GBP-LIBOR-6M", "USD-LIBOR-3M", "EUR-EURIBOR-3M") == tuple(
        name for name in portfolio.ibor_indices
    )


def test_source_pseudo_fixings_use_first_event_after_contractual_fixing(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    portfolio = _compile_source_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
    )
    bindings = build_lgm_swap_path_bindings(
        portfolio.cashflows, run.pricing_market,
        ibor_indices=portfolio.ibor_indices,
        fixing_days_by_leg=portfolio.fixing_days_by_leg,
        observed_fixings=portfolio.observed_fixings,
    )
    assert bindings.index_backfills
    dates = run.generated.scenarios.grid.calendar_dates
    by_key = {(flow.trade_id, flow.leg_no, flow.cashflow_no): flow
              for flow in portfolio.cashflows}
    for key, backfill in bindings.index_backfills.items():
        fixing = by_key[key].fixing_date
        assert fixing is not None
        assert backfill.update_date == next(day for day in dates if day > fixing)


def _independent_t0_npv(run, portfolio, bindings):
    market = run.pricing_market
    asof = run.source.asof
    result = {trade.trade_id: 0.0 for trade in portfolio.trades}
    for flow in portfolio.cashflows:
        if flow.pay_date <= asof:
            continue
        if flow.fixed_rate is not None:
            rate = flow.fixed_rate
        elif flow.fixing_date <= asof:
            rate = portfolio.observed_fixings[(flow.index, flow.fixing_date)]
        else:
            period = bindings.index_periods[(flow.trade_id, flow.leg_no, flow.cashflow_no)]
            projection = market.projection_curves[flow.index].curve
            rate = ((projection.discount_at_date(period.value_date)
                     / projection.discount_at_date(period.maturity_date) - 1.0)
                    / period.accrual)
        amount = flow.notional * flow.accrual * (rate + flow.spread)
        if flow.payer:
            amount = -amount
        discount = market.discount_curves[flow.currency].curve.discount_at_date(flow.pay_date)
        fx = (1.0 if flow.currency == market.measure_currency else
              market.fx_spot(flow.currency, market.measure_currency, asof)[0])
        result[flow.trade_id] += amount * discount * fx
    return result


def test_raw_and_deflated_swap_cubes_match_independent_t0_cashflow_valuation(
    predecessor_run_and_cubes,
):
    run, cubes = predecessor_run_and_cubes
    portfolio = _compile_source_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
    )
    bindings = build_lgm_swap_path_bindings(
        portfolio.cashflows, run.pricing_market,
        ibor_indices=portfolio.ibor_indices,
        fixing_days_by_leg=portfolio.fixing_days_by_leg,
        observed_fixings=portfolio.observed_fixings,
    )
    expected = _independent_t0_npv(run, portfolio, bindings)
    assert cubes.grid_raw.trade_ids == ("Swap_1", "Swap_3", "Swap_2")
    assert cubes.grid_raw.currency == "EUR"
    assert cubes.grid_raw.identity == run.generated.scenarios.identity
    for trade_index, trade_id in enumerate(cubes.grid_raw.trade_ids):
        raw_t0 = np.asarray(cubes.grid_raw.marks[trade_index])[:, 0]
        deflated_t0 = np.asarray(cubes.grid_deflated.values[trade_index])[:, 0]
        np.testing.assert_allclose(raw_t0, expected[trade_id], rtol=0, atol=1e-8)
        np.testing.assert_allclose(deflated_t0, expected[trade_id], rtol=0, atol=1e-8)
    assert cubes.assignments == (("Swap_1", "CPTY_A"),
                                 ("Swap_3", "CPTY_A"),
                                 ("Swap_2", "CPTY_A"))


def test_daily_flat_forward_cube_preserves_raw_deflated_and_numeraire_axes(
    predecessor_run_and_cubes,
):
    _run, cubes = predecessor_run_and_cubes
    assert len(cubes.grid_raw.dates) == 291
    assert len(cubes.daily_raw.dates) == (cubes.grid_raw.dates[-1] - ASOF).days + 1
    assert cubes.daily_raw.dates[0] == ASOF
    assert cubes.daily_raw.dates[-1] == cubes.grid_raw.dates[-1]
    daily_index = 1
    successor_row = 1
    for trade_index in range(len(cubes.grid_raw.trade_ids)):
        for path_index in range(len(cubes.grid_raw.path_ids)):
            expected_deflated = cubes.grid_deflated.values[trade_index][path_index][successor_row]
            actual_deflated = cubes.daily_deflated.values[trade_index][path_index][daily_index]
            assert actual_deflated == expected_deflated
            assert cubes.daily_raw.marks[trade_index][path_index][daily_index] == pytest.approx(
                actual_deflated * cubes.daily_numeraires.values[path_index][daily_index],
                rel=0, abs=1e-12,
            )


def test_current_scalar_mpor_ledger_fails_closed_on_selected_pathwise_eonia(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    with pytest.raises(UnsupportedInputError, match="pathwise EUR-EONIA remuneration"):
        require_scalar_mpor_ledger_compatible(run)


def test_actual_predecessor_uses_configured_pathwise_remuneration_fixings(
    predecessor_run_and_cubes,
):
    run, cubes = predecessor_run_and_cubes
    ledger = build_ore_mpor_remuneration_fixing_ledger(run, netting_set_id="CPTY_A")
    assert ledger.index_name == run.request.netting_set("CPTY_A").remuneration_index
    assert ledger.currency == "EUR"
    assert ledger.index_day_counter == "Actual/360"
    assert ledger.projection_curve_reference == \
        run.pricing_market.projection_curves[ledger.index_name].reference
    assert ledger.update_dates == run.generated.scenarios.grid.calendar_dates
    assert ledger.fixing_dates[0] == ASOF
    assert ledger.path_ids == cubes.daily_raw.path_ids
    assert ledger.identity == cubes.daily_raw.identity
    assert len(ledger.rates) == 291
    assert len(set(ledger.rates[0])) == 1  # deterministic as-of state; history used when present
    assert any(len(set(row)) > 1 for row in ledger.rates[1:])
    assert ledger.rates_for_event(ledger.update_dates[1]) == ledger.rates[1]
    midpoint = ledger.update_dates[1] + timedelta(
        days=(ledger.update_dates[2] - ledger.update_dates[1]).days // 2)
    assert ledger.rates_for_event(midpoint) == ledger.rates[2]

    source_terms = run.request.netting_set("CPTY_A")
    # The scalar field is only a fallback; the explicit pathwise ledger below
    # supplies the configured index rate for every accrual interval.
    terms = source_terms.to_kernel_terms(
        flat_remuneration_rate=0.0,
        transfer_settlement_lag_days=source_terms.margin_period_days,
    )
    collateral_horizon = cubes.daily_raw.dates[-1] - timedelta(
        days=terms.settlement_lag_days)
    margin = MarginEventSchedule(
        cubes.daily_raw.dates,
        source_terms.call_dates(ASOF, collateral_horizon),
    )
    default = ASOF + timedelta(days=14)
    closeout = source_terms.closeout_date(default)
    assignments = NettingAssignments(
        tuple(trade for trade, _ in cubes.assignments),
        tuple(netting for _, netting in cubes.assignments),
    )
    selected = tuple(i for i, (_, netting) in enumerate(cubes.assignments)
                     if netting == "CPTY_A")
    t0_mark = sum(cubes.daily_raw.marks[i][0][0] for i in selected)
    initial_vm = source_terms.initial_collateral_from_t0_mark(
        t0_mark, value_date=ASOF,
    ).initial_vm
    raw = symmetric_mpor_from_raw_marks(
        cubes.daily_raw, assignments, "CPTY_A", margin,
        CloseoutSchedule((default,), (closeout,)), source_terms.closeout_horizon,
        terms, expected_identity=run.generated.scenarios.identity,
        initial_vm=initial_vm, cashflow_mode="BothPay",
        remuneration_fixings=ledger,
    )
    assert raw.default_dates == (default,)
    assert len(set(raw.frozen_settled_collateral[0])) > 1
    assert all(np.isfinite(value) for value in raw.frozen_settled_collateral[0])


def test_simulation_curve_extrapolation_policy_is_explicit_and_enforced(tmp_path):
    simulation = CASE / "simulation.xml"
    assert _extrapolation_policy(simulation) is True
    asof = ql.Date(5, 2, 2016)
    maturity = asof + 30
    curve = ql.DiscountCurve([asof, maturity], [1.0, 0.99], ql.Actual365Fixed())
    enabled = _ConfiguredYieldCurve("Yield/AAA/long", curve, True)
    disabled = _ConfiguredYieldCurve("Yield/AAA/long", curve, False)
    assert enabled.allowsExtrapolation()
    assert not disabled.allowsExtrapolation()
    assert enabled.discount(maturity + 1, True) > 0
    with pytest.raises(ValueError, match="forbids extrapolation"):
        disabled.discount(maturity + 1, True)

    edited = tmp_path / "simulation.xml"
    root = ET.parse(simulation).getroot()
    root.find("./Market/YieldCurves/Configuration/Extrapolation").text = "N"
    ET.ElementTree(root).write(edited, encoding="utf-8", xml_declaration=True)
    assert _extrapolation_policy(edited) is False


def test_curve_view_applies_source_extrapolation_flag_to_grid_coverage(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    currency, reference = run.source.model_discount_references[0]
    params = dict(run.source.rate_params)[currency]
    asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    short_curve = ql.DiscountCurve(
        [asof, asof + 30], [1.0, 0.99], ql.Actual365Fixed())
    disabled = _ConfiguredYieldCurve(reference, short_curve, False)
    with pytest.raises(UnsupportedInputError, match="does not cover the ORE simulation grid"):
        _GridCurveView(reference, disabled, run.source, "test-source",
                       model_day_counter=params.model_day_counter)
    enabled = _ConfiguredYieldCurve(reference, short_curve, True)
    view = _GridCurveView(reference, enabled, run.source, "test-source",
                          model_day_counter=params.model_day_counter)
    assert view.extrapolation_policy.startswith("event-grid-bounded;source-extrapolation-enabled")
