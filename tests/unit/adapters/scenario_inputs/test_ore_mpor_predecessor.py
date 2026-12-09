from __future__ import annotations

from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio

from datetime import date, timedelta
from dataclasses import replace
from pathlib import Path
from math import ulp
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import (
    _ConfiguredYieldCurve, _extrapolation_policy, build_ore_mpor_predecessor_run,
)
from ingot.adapters.scenario_inputs.ore_mpor_swaps import (
    require_scalar_mpor_ledger_compatible,
)
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import (
    build_ore_mpor_remuneration_fixing_ledger,
)
from ingot.adapters.scenario_inputs.ore_mpor_xva import (
    build_ore_mpor_predecessor_xva,
)
from ingot.adapters.scenario_inputs.ore_mpor_credit import (
    _source_hazard_curve, build_ore_mpor_source_hazard_curve,
)
from ingot.collateral import (
    CloseoutSchedule, MarginEventSchedule, MporCloseoutHorizon,
    symmetric_mpor_from_raw_marks,
)
from ingot.errors import UnsupportedInputError
from ingot.exposure import NettingAssignments
from ingot.adapters.scenario_inputs.ore_exposure_paths import _GridCurveView
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings
from ingot.reports.mpor_cva_diagnostic import (
    MporCvaDiagnosticRow, render_mpor_cva_diagnostic,
)


ROOT = Path(__file__).resolve().parents[4]
CASE = ROOT / "tests/fixtures/ore_mpor_predecessor/Examples/ExposureWithCollateral/Input"
ASOF = date(2016, 2, 5)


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


@pytest.mark.parametrize(("family", "tag"), (("EQ:EquityModels", "EquityModels"),
                                                ("COM:CommodityModels", "CommodityModels")))
def test_unsupported_factor_family_is_rejected_before_ir_fx_projection(tmp_path, family, tag):
    examples = tmp_path / "Examples"
    shutil.copytree(CASE.parents[1], examples)
    producer = examples / "ExposureWithCollateral/Input/ore.xml"
    consumer = examples / "ExposureWithCollateral/Input/ore_mpor.xml"
    simulation = examples / "ExposureWithCollateral/Input/simulation.xml"
    root = ET.parse(simulation).getroot()
    model = root.find("./CrossAssetModel")
    assert model is not None
    configured_models = ET.SubElement(model, tag)
    ET.SubElement(configured_models, tag[:-6], {"name": "TEST_FACTOR"})
    ET.ElementTree(root).write(simulation, encoding="utf-8", xml_declaration=True)

    with pytest.raises(UnsupportedInputError, match=family):
        build_ore_mpor_predecessor_run(
            consumer, producer, max_fx_sigma=0.5, path_count=4,
        )


def test_source_swap_compile_keeps_gbp_first_stub_and_eur_thirty_360(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    portfolio = compile_ore_term_swap_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True,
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
    portfolio = compile_ore_term_swap_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True,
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
    gross = dict(result)
    for flow in portfolio.cashflows:
        if flow.pay_date <= asof:
            continue
        if flow.fixed_rate is not None:
            rate = flow.fixed_rate
        elif flow.fixing_date <= asof:
            rate = portfolio.observed_fixings[(flow.index, flow.fixing_date)]
        else:
            period = bindings.index_periods[(flow.trade_id, flow.leg_no, flow.cashflow_no)]
            projection = market.conditional_projection_curves[flow.index]
            rate = ((projection.discount_at_date(period.value_date)
                     / projection.discount_at_date(period.maturity_date) - 1.0)
                    / period.accrual)
        amount = flow.notional * flow.accrual * (rate + flow.spread)
        if flow.payer:
            amount = -amount
        discount = market.conditional_discount_curves[flow.currency].discount_at_date(flow.pay_date)
        fx = (1.0 if flow.currency == market.measure_currency else
              market.fx_spot(flow.currency, market.measure_currency, asof)[0])
        pv = amount * discount * fx
        result[flow.trade_id] += pv
        gross[flow.trade_id] += abs(pv)
    return result, gross


def _independent_t0_rounding_atol(gross_pv: float) -> float:
    # The scalar oracle and vector moving-curve pricer evaluate 46--72
    # offsetting cashflows independently. Gross PV, not the much smaller
    # signed net NPV, is the appropriate scale for float64 rounding.
    # Linux Swap_1 differed by 2.75 gross ULPs; the 72-flow Swap_3
    # difference was 14.75 gross ULPs (gross PV about EUR12.90m).
    # Allow sixteen gross ULPs, bounded by the original 1e-8 floor and
    # a 3e-8 currency-unit cap: still below the n-term sum rounding bound.
    return max(1e-8, min(3e-8, 16 * ulp(gross_pv)))


def test_independent_t0_rounding_allowance_is_bounded():
    expected = -1744676.8239533303
    linux_actual = -1744676.82395332
    gross = 17876164.23017037
    atol = _independent_t0_rounding_atol(gross)
    assert abs(linux_actual - expected) > 1e-8
    assert _independent_t0_rounding_atol(1.0) == 1e-8
    assert _independent_t0_rounding_atol(1e7) == 16 * ulp(1e7)
    assert atol == 3e-8
    assert _independent_t0_rounding_atol(1e12) == 3e-8
    np.testing.assert_allclose(linux_actual, expected, rtol=0, atol=atol)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(expected + 4e-8, expected, rtol=0, atol=atol)

    expected = 1629089.3718085818
    linux_actual = 1629089.3718086092
    gross = 12899914.151758801
    assert abs(linux_actual - expected) > 8 * ulp(gross)
    atol = _independent_t0_rounding_atol(gross)
    assert atol == 16 * ulp(gross) < 3e-8
    np.testing.assert_allclose(linux_actual, expected, rtol=0, atol=atol)


def test_raw_and_deflated_swap_cubes_match_independent_t0_cashflow_valuation(
    predecessor_run_and_cubes,
):
    run, cubes = predecessor_run_and_cubes
    portfolio = compile_ore_term_swap_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True,
    )
    bindings = build_lgm_swap_path_bindings(
        portfolio.cashflows, run.pricing_market,
        ibor_indices=portfolio.ibor_indices,
        fixing_days_by_leg=portfolio.fixing_days_by_leg,
        observed_fixings=portfolio.observed_fixings,
    )
    expected, gross = _independent_t0_npv(run, portfolio, bindings)
    assert cubes.grid_raw.trade_ids == ("Swap_1", "Swap_3", "Swap_2")
    assert cubes.grid_raw.currency == "EUR"
    assert cubes.grid_raw.identity == run.generated.scenarios.identity
    assert cubes.grid_deflated.identity == cubes.grid_raw.identity
    numeraires_t0 = np.asarray(run.generated.scenarios.numeraires[cubes.grid_raw.currency])[0]
    np.testing.assert_array_equal(numeraires_t0, np.ones_like(numeraires_t0))
    for trade_index, trade_id in enumerate(cubes.grid_raw.trade_ids):
        raw_t0 = np.asarray(cubes.grid_raw.marks[trade_index])[:, 0]
        deflated_t0 = np.asarray(cubes.grid_deflated.values[trade_index])[:, 0]
        # These identities are exact, not tolerance-based. At t0 every
        # path starts in the same state and the numeraire is exactly one.
        np.testing.assert_array_equal(raw_t0, np.full_like(raw_t0, raw_t0[0]))
        np.testing.assert_array_equal(deflated_t0, raw_t0)
        atol = _independent_t0_rounding_atol(gross[trade_id])
        np.testing.assert_allclose(raw_t0, expected[trade_id], rtol=0, atol=atol)
        np.testing.assert_allclose(deflated_t0, expected[trade_id], rtol=0, atol=atol)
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


def test_source_hazard_curve_uses_pricing_role_quotes_and_pinned_backward_flat(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    curve = build_ore_mpor_source_hazard_curve(run, "CPTY_A")
    assert curve.curve_reference == "Default/USD/CPTY_A_SR_USD"
    assert curve.curve_id == "CPTY_A_SR_USD"
    assert curve.currency == "USD"
    assert curve.market_role_configuration == run.source.market_roles["pricing"].selected_configuration
    assert curve.market_role_source_id == "default"
    assert curve.engine_interpolation == "BackwardFlat"
    assert curve.extrapolation_enabled is True
    assert curve.clock_id == "ACT/365F"
    assert len(curve.quote_keys) == 11
    assert len(curve.hazard_dates) == 11
    assert curve.recovery == pytest.approx(0.4)
    assert curve.hazard_rates == (0.01,) * 11
    assert curve.survival(ASOF) == 1.0
    one_year = ql.Actual365Fixed().yearFraction(
        ql.Date(5, 2, 2016), ql.Date(5, 2, 2017),
    )
    assert curve.survival(date(2017, 2, 5)) == pytest.approx(np.exp(-0.01 * one_year), abs=1e-12)


def test_source_hazard_curve_rejects_in_memory_role_drift(
    predecessor_run_and_cubes,
):
    run, _cubes = predecessor_run_and_cubes
    original_role = run.source.market_roles["pricing"]
    original_mapping = original_role.objects["DefaultCurves"]
    changed_mapping = replace(
        original_mapping,
        values={**original_mapping.values, "CPTY_A": "Default/USD/BANK_SR_USD"},
    )
    changed_role = replace(original_role, objects={
        **original_role.objects, "DefaultCurves": changed_mapping,
    })
    changed_source = replace(run.source, market_roles={
        **run.source.market_roles, "pricing": changed_role,
    })
    changed_run = replace(run, source=changed_source)
    with pytest.raises(UnsupportedInputError, match="pricing roles differ from the selected raw ORE market configuration"):
        build_ore_mpor_source_hazard_curve(changed_run, "CPTY_A")


def test_source_hazard_curve_rejects_non_hazard_definition(predecessor_run_and_cubes):
    run, _cubes = predecessor_run_and_cubes
    curve_text = run.source_files["curveConfigFile"].read_text()
    root = ET.fromstring(curve_text)
    selected = [node for node in root.findall("./DefaultCurves/DefaultCurve")
                if node.findtext("CurveId") == "CPTY_A_SR_USD"]
    assert len(selected) == 1
    selected[0].find("Type").text = "SpreadCDS"
    mutated = ET.tostring(root, encoding="unicode")
    with pytest.raises(UnsupportedInputError, match="direct HazardRate"):
        _source_hazard_curve(
            curve_config_text=mutated,
            conventions_text=run.source_files["conventionsFile"].read_text(),
            market_text=run.source_files["marketDataFile"].read_text(),
            asof=ASOF, curve_reference="Default/USD/CPTY_A_SR_USD",
            role_configuration="xois_eur", role_source_id="default",
        )


def test_actual_predecessor_cva_uses_shared_mpor_ledger_and_narrow_report(
    predecessor_run_and_cubes,
):
    run, cubes = predecessor_run_and_cubes
    result = build_ore_mpor_predecessor_xva(
        run, netting_set_id="CPTY_A", cubes=cubes,
    )
    assert result.path_count == len(run.generated.scenarios.path_ids) == 4
    assert result.stream_algorithm == run.generated.stream_algorithm
    assert result.stream_seed == run.generated.stream_seed == 42
    assert len(result.adjustment.default_dates) == len(run.generated.scenarios.grid.calendar_dates) - 1
    assert result.terminal_default_intervals_omitted == 0
    assert result.adjustment.default_dates == result.adjustment.closeout_dates
    assert result.exposure.convention == "ore_symmetric_lagged_collateral_stored_default_cube"
    assert result.adjustment.currency == "EUR"
    assert result.adjustment.cva >= 0.0
    assert result.adjustment.dva == 0.0  # source request explicitly disables DVA
    assert result.adjustment.credit_provenance.startswith("source-hazard:Default/USD/")
    assert result.adjustment.gap_source_payment_ids == ()
    assert result.adjustment.gap_accumulation_policy_id == "ore-symmetric-stored-default-both-pay-v1"
    assert result.unsupported_factor_families == ()
    assert "CVA diagnostic" in result.scope
    row = MporCvaDiagnosticRow(
        result.netting_set_id, ASOF, result.currency,
        result.exposure.identity.run_id, result.exposure.identity.measure,
        result.exposure.identity.day_counter, result.stream_algorithm,
        result.stream_seed, result.adjustment.cva,
        result.path_count, len(result.adjustment.default_dates), 14,
        result.factor_order, result.unsupported_factor_families,
        result.source_provenance_sha256, result.artifact_sha256,
        result.configuration_sha256, result.generated_horizon_end,
        result.last_supported_valuation_date, result.omitted_terminal_events,
        result.unsupported_analytics, result.scope, result.native_comparison,
    )
    report = render_mpor_cva_diagnostic(row)
    assert "#NettingSetId,AsOf,Currency,RunId,Measure,ModelClock,StreamAlgorithm,StreamSeed,CVA" in report
    assert "ql-sobol-bridge-steps-joekuo-d7-v1,42" in report
    assert "2016-02-05,EUR," in report
    assert result.source_provenance_sha256 in report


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


def test_symmetric_native_netting_report_includes_terminal_valuation(predecessor_run_and_cubes):
    import csv
    from io import StringIO
    from ingot.adapters.scenario_inputs.ore_mpor_reports import render_ore_mpor_netting_report
    run, cubes = predecessor_run_and_cubes
    result = build_ore_mpor_predecessor_xva(run, netting_set_id="CPTY_A", cubes=cubes)
    rows = list(csv.DictReader(StringIO(render_ore_mpor_netting_report(run, result))))
    assert len(rows) == len(cubes.grid_raw.dates)
    assert rows[0]["#NettingSet"] == "CPTY_A"
    assert rows[-1]["Date"] == cubes.grid_raw.dates[-1].isoformat()
    assert rows[-1]["ExpectedCollateral"] == "0.00"
    assert rows[-1]["EPE"] == "0.00"
    assert rows[-1]["ENE"] == "0.00"


def test_raw_source_ordinary_report_and_stored_flow_contract(predecessor_run_and_cubes):
    import csv
    from io import StringIO

    from ingot.adapters.scenario_inputs.ore_mpor_ordinary import render_mpor_ordinary_reports
    from ingot.adapters.scenario_inputs.ore_mpor_stored_flows import stored_swap_flows

    run, cubes = predecessor_run_and_cubes
    portfolio = compile_ore_term_swap_portfolio(
        run.source_files["portfolioFile"], run.source_files["fixingDataFile"], ASOF,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True,
    )
    reports = render_mpor_ordinary_reports(run, portfolio, npv_filename="npv.csv",
                                           flow_filename="flows.csv")
    rows = list(csv.DictReader(StringIO(reports["flows.csv"])))
    assert len(rows) == 172
    assert sum(row["FlowType"] == "InterestProjected" for row in rows) == 99
    bindings = build_lgm_swap_path_bindings(
        portfolio.cashflows, run.pricing_market, ibor_indices=portfolio.ibor_indices,
        fixing_days_by_leg=portfolio.fixing_days_by_leg,
        observed_fixings=portfolio.observed_fixings,
    )
    flow_depths = stored_swap_flows(bindings, cubes.grid_deflated.trade_ids)
    assert flow_depths.shape == (3, 4, 291, 2)
    assert flow_depths.dtype == np.float32
    assert not np.any(flow_depths[:, :, [0, -1], :])
    assert np.any(flow_depths[..., 0] > 0.) and np.any(flow_depths[..., 1] < 0.)
