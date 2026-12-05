from datetime import date
from pathlib import Path
from dataclasses import replace
import json

import numpy as np
import pytest

from ingot.calibration import (SwaptionConvention, SwaptionModelProfile,
                               SwaptionQuoteSpec, source_curve_digest)
from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.curve_views import ModelClockCurveView
from ingot.exposure import CreditInputs
from ingot.adapters.scenario_inputs.orchestration import (price_raw_calibrated_eur_swap_xva,
                                                    price_raw_eur_swap_scenarios)
from ingot.simulation import LGMParams

INPUT = Path(__file__).resolve().parents[3] / "tests/fixtures/scenario_eur_swap/Input"
ASOF = date(2026, 1, 5)
DEFAULT = date(2027, 1, 6)
PAYMENT = date(2027, 1, 7)
CONVENTION = SwaptionConvention(
    profile=SwaptionModelProfile("EUR", "TARGET", "EUR-CMS-1Y", "EUR-EURIBOR-6M"),
    model_day_count="ACT/365F", smile_policy="flat_normal")


def _run(*, close=PAYMENT, cp_survival=.98, own_survival=.99,
         cp_recovery=.4, own_recovery=.4, path_count=6000):
    return price_raw_calibrated_eur_swap_xva(
        INPUT / "ore.xml", swaption_quote_file=INPUT / "swaption_quotes_20260105.txt",
        quote_specs=(SwaptionQuoteSpec("1Y", "5Y"),), convention=CONVENTION,
        kappa=.03, observation_dates=(date(2028, 1, 7),),
        default_dates=(DEFAULT,), closeout_dates=(close,),
        margin_observation_dates=(date(2026, 10, 5),),
        path_count=path_count, seed=53, run_id=f"calibrated-{close}-{path_count}",
        credit=CreditInputs((ASOF, DEFAULT), (1., cp_survival), (1., own_survival),
                            cp_recovery, own_recovery, "ACT/365F", "synthetic:unit"),
        counterparty_obligor="CP", own_obligor="OWN",
    )


@pytest.fixture(scope="module")
def run():
    return _run()


def test_raw_calibration_binds_exact_model_view_and_t0_cashflows(run):
    scenario = run.scenario
    calibration = scenario.calibration_result
    assert calibration is not None and calibration.success
    assert calibration.model_day_counter == "ACT/365F"
    assert scenario.curves["EUR"].source_day_counter == "ACT/360"
    assert calibration.source_curve_digest == source_curve_digest(scenario.curves["EUR"])
    assert calibration.source_curve_digest != source_curve_digest(scenario.curves["EUR"].source)
    assert calibration.source_curve_digest in calibration.provenance
    with pytest.raises(ValueError, match="day counter"):
        to_lgm_params(calibration, simulation_curve=scenario.curves["EUR"].source,
                      simulation_grid=scenario.paths.grid)
    changed_source = replace(scenario.curves["EUR"].source, provenance="changed-source")
    changed_view = ModelClockCurveView(changed_source, scenario.curves["EUR"].dated_knots)
    with pytest.raises(ValueError, match="digest"):
        to_lgm_params(calibration, simulation_curve=changed_view,
                      simulation_grid=scenario.paths.grid)
    assert max(abs(x) for x in calibration.price_residuals) < 1e-8
    deterministic = price_raw_eur_swap_scenarios(
        INPUT / "ore.xml", model_params=LGMParams.constant(0., .03),
        observation_dates=(PAYMENT,), path_count=1, seed=53, run_id="raw-zero-vol-compare")
    assert scenario.npv_t0 == pytest.approx(deterministic.npv_t0, abs=1e-8)
    assert scenario.values.values[-1].shape == (len(scenario.paths.identity.path_ids),)
    assert np.all(scenario.values.values[-1] == 0)


def test_paid_ledger_gap_and_xva_use_same_paths_and_one_numeraire(run):
    scenario = run.scenario
    assert run.marks.identity == run.numeraires.identity == run.raw_closeout.identity
    assert run.credit_adjustment.identity == scenario.paths.identity
    dates = scenario.paths.grid.calendar_dates
    detail = dict(scenario.values.paid_coupon_cashflows)
    for payment_id, amounts in zip(run.paid_ledger.payment_ids, run.paid_ledger.amounts):
        trade_id, leg_no, cashflow_no = json.loads(payment_id)
        np.testing.assert_array_equal(amounts, detail[(trade_id, leg_no, cashflow_no)])
    for payment_date in set(run.paid_ledger.payment_dates):
        rows = [amounts for day, amounts in zip(run.paid_ledger.payment_dates,
                                                  run.paid_ledger.amounts) if day == payment_date]
        np.testing.assert_allclose(np.sum(rows, axis=0),
                                   scenario.values.paid_cashflows[dates.index(payment_date)],
                                   rtol=0, atol=1e-8)
    included = tuple(payment_id for payment_id, day in zip(run.paid_ledger.payment_ids,
                        run.paid_ledger.payment_dates) if DEFAULT < day <= PAYMENT)
    assert run.gap_cashflows.included_payment_ids == (included,)
    ci = dates.index(PAYMENT)
    num = scenario.paths.numeraires["EUR"]
    expected_gap = scenario.values.paid_cashflows[ci] * num[ci] / num[ci]
    np.testing.assert_allclose(run.gap_cashflows.amounts[0], expected_gap, rtol=0, atol=1e-10)
    expected_closeout = scenario.values.values[ci] + expected_gap
    np.testing.assert_allclose(run.raw_closeout.raw_exposure[0], expected_closeout, rtol=0, atol=1e-10)
    deflated = expected_closeout / num[ci]
    np.testing.assert_allclose(run.deflated_closeout.values[0], deflated, rtol=0, atol=1e-10)
    cva = .6 * .02 * np.maximum(deflated, 0).mean()
    dva = .6 * .01 * np.maximum(-deflated, 0).mean()
    assert run.credit_adjustment.cva == pytest.approx(cva, rel=1e-12, abs=1e-10)
    assert run.credit_adjustment.dva == pytest.approx(dva, rel=1e-12, abs=1e-10)
    assert run.credit_adjustment.credit_provenance == "synthetic:unit"
    deflated_marks = scenario.values.values / num
    np.testing.assert_allclose(run.exposure_profiles.epe,
                               np.maximum(deflated_marks, 0).mean(axis=1), rtol=0, atol=1e-8)
    np.testing.assert_allclose(run.exposure_profiles.ene,
                               np.maximum(-deflated_marks, 0).mean(axis=1), rtol=0, atol=1e-8)


def test_zero_mpor_and_credit_endpoints():
    zero_gap = _run(close=DEFAULT, path_count=32)
    assert zero_gap.gap_cashflows.included_payment_ids == ((),)
    assert all(value == 0 for value in zero_gap.gap_cashflows.amounts[0])
    no_default = _run(cp_survival=1., own_survival=1., path_count=32)
    assert no_default.credit_adjustment.cva == no_default.credit_adjustment.dva == 0
    full_recovery = _run(cp_recovery=1., own_recovery=1., path_count=32)
    assert full_recovery.credit_adjustment.cva == full_recovery.credit_adjustment.dva == 0


def test_calibrated_cum_dividend_gain_martingale(run):
    scenario = run.scenario
    num = scenario.paths.numeraires["EUR"]
    gains = (scenario.values.values / num
             + np.cumsum(scenario.values.paid_cashflows / num, axis=0))
    for observation in gains:
        se = observation.std(ddof=1) / np.sqrt(len(observation))
        assert abs(observation.mean() - scenario.npv_t0) <= 5 * se + 1e-8


def test_independent_credit_daycount_and_interior_gap_payment():
    result = price_raw_calibrated_eur_swap_xva(
        INPUT / "ore.xml", swaption_quote_file=INPUT / "swaption_quotes_20260105.txt",
        quote_specs=(SwaptionQuoteSpec("1Y", "5Y"),), convention=CONVENTION,
        kappa=.03, observation_dates=(date(2028, 1, 7),),
        default_dates=(DEFAULT,), closeout_dates=(date(2027, 1, 12),),
        path_count=32, seed=53, run_id="credit-act360-interior",
        credit=CreditInputs((ASOF, DEFAULT), (1., .98), (1., .99),
                            .4, .4, "ACT/360", "synthetic:independent-clock"),
        counterparty_obligor="CP", own_obligor="OWN",
    )
    dates = result.scenario.paths.grid.calendar_dates
    pay_index = dates.index(PAYMENT)
    close_index = dates.index(date(2027, 1, 12))
    num = result.scenario.paths.numeraires["EUR"]
    payment = result.scenario.values.paid_cashflows[pay_index]
    expected_gap = payment * num[close_index] / num[pay_index]
    np.testing.assert_allclose(result.gap_cashflows.amounts[0], expected_gap, rtol=0, atol=1e-10)
    expected_raw = result.scenario.values.values[close_index] + expected_gap
    expected_deflated = expected_raw / num[close_index]
    np.testing.assert_allclose(result.raw_closeout.raw_exposure[0], expected_raw, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.deflated_closeout.values[0], expected_deflated, rtol=0, atol=1e-10)
    assert result.credit_adjustment.cva == pytest.approx(
        .6 * .02 * np.maximum(expected_deflated, 0).mean(), abs=1e-10)
    assert result.credit_adjustment.dva == pytest.approx(
        .6 * .01 * np.maximum(-expected_deflated, 0).mean(), abs=1e-10)


def test_multiple_default_events_use_exact_independent_probability_decrements():
    first = date(2026, 7, 6)
    second = DEFAULT
    result = price_raw_calibrated_eur_swap_xva(
        INPUT / "ore.xml", swaption_quote_file=INPUT / "swaption_quotes_20260105.txt",
        quote_specs=(SwaptionQuoteSpec("1Y", "5Y"),), convention=CONVENTION,
        kappa=.03, observation_dates=(date(2028, 1, 7),),
        default_dates=(first, second),
        closeout_dates=(date(2026, 7, 10), date(2027, 1, 12)),
        path_count=32, seed=53, run_id="credit-two-defaults",
        credit=CreditInputs((ASOF, first, second), (1., .97, .91),
                            (1., .99, .95), .4, .35, "ACT/360", "synthetic:two-events"),
        counterparty_obligor="CP", own_obligor="OWN",
    )
    dates = result.scenario.paths.grid.calendar_dates
    num = result.scenario.paths.numeraires["EUR"]
    expected_cva = expected_dva = 0.0
    for index, (default, close, cp_pd, own_pd) in enumerate(zip(
            (first, second), (date(2026, 7, 10), date(2027, 1, 12)),
            (.03, .06), (.01, .04))):
        close_index = dates.index(close)
        gap = np.zeros(32)
        for pay_date, amounts in zip(result.paid_ledger.payment_dates,
                                     result.paid_ledger.amounts):
            if default < pay_date <= close:
                gap += np.asarray(amounts) * num[close_index] / num[dates.index(pay_date)]
        exposure = (result.scenario.values.values[close_index] + gap) / num[close_index]
        np.testing.assert_allclose(result.deflated_closeout.values[index], exposure,
                                   rtol=0, atol=1e-10)
        expected_cva += .6 * cp_pd * np.maximum(exposure, 0).mean()
        expected_dva += .65 * own_pd * np.maximum(-exposure, 0).mean()
    assert result.credit_adjustment.cva == pytest.approx(expected_cva, abs=1e-10)
    assert result.credit_adjustment.dva == pytest.approx(expected_dva, abs=1e-10)
