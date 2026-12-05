"""Analytic tests for the pinned MinimalSetup post-processing contract."""
from dataclasses import replace
from datetime import date

import pytest

from ingot.exposure.kernels import CreditInputs, DiscountedMarkCube, TradeMarkCube
from ingot.reports.minimal_setup_xva import (
    MINIMAL_SETUP_SOURCE,
    ORE_MINIMAL_SETUP_COMMIT,
    MinimalSetupCreditCurves,
    MinimalSetupDiscountFactors,
    MinimalSetupPathOutput,
    MinimalSetupSource,
    postprocess_minimal_setup,
)
from ingot.scenario_identity import ScenarioIdentity


ASOF = date(2016, 2, 5)
DATES = (ASOF, date(2016, 8, 5), date(2017, 2, 6),
         date(2036, 2, 5), date(2036, 8, 5))
PATH_IDS = (10, 20, 30)
CLOCK = "ActualActualISDA"


@pytest.fixture
def case():
    identity = ScenarioIdentity("minimal-setup-test", "EUR", "EUR",
                                "EUR_BANK_ACCOUNT", ASOF, CLOCK, PATH_IDS)
    values = (((100.0, 150.0, 200.0, 50.0, 0.0),
               (100.0, -50.0, -20.0, 0.0, 0.0),
               (100.0, 60.0, -10.0, 0.0, 0.0)),)
    cube = DiscountedMarkCube(("Swap_20y",), DATES, values, "EUR", CLOCK,
                              PATH_IDS, identity)
    credit = CreditInputs(DATES, (1.0, 0.99, 0.96, 0.90, 0.90),
                          (1.0, 0.98, 0.94, 0.80, 0.80), 0.4, 0.4, CLOCK)
    curves = MinimalSetupCreditCurves(credit)
    discount = MinimalSetupDiscountFactors(DATES, (1.0, 0.99, 0.98, 0.70, 0.70))
    return MinimalSetupPathOutput(cube), curves, discount


def test_inactive_csa_zero_mpor_xva_and_report_contract(case):
    path_output, curves, discount = case
    result = postprocess_minimal_setup(path_output, curves, discount)

    assert result.profile.epe == pytest.approx((100.0, 70.0, 200.0 / 3, 50.0 / 3, 0.0))
    assert result.profile.ene == pytest.approx((0.0, 50.0 / 3, 10.0, 0.0, 0.0))
    assert result.profile.pfe == pytest.approx((100.0, 150.0, 200.0, 50.0, 0.0))
    # CVA/DVA use source-selected survival decrements and recoveries once.
    assert result.cva == pytest.approx(2.22)
    assert result.dva == pytest.approx(0.44)
    # ORE reports the t0 value as expected collateral, then zero for inactive CSA.
    net_rows = result.netting_exposure_report.rows
    assert net_rows[0][6] == 100.0
    assert [row[6] for row in net_rows[1:]] == [0.0] * 4
    assert result.csa_active is False
    assert result.mpor_period == "0W"
    assert result.deflation_count == 1

    assert result.xva_report.columns[0] == "#TradeId"
    assert result.xva_report.columns[2:4] == ("CVA", "DVA")
    assert result.netting_exposure_report.columns == (
        "#NettingSet", "Date", "Time", "EPE", "ENE", "PFE", "ExpectedCollateral",
        "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
    )
    assert result.trade_exposure_report.columns == (
        "#TradeId", "Date", "Time", "EPE", "ENE", "AllocatedEPE", "AllocatedENE",
        "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
    )
    assert result.xva_report.columns == (
        "#TradeId", "NettingSetId", "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP",
        "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP", "COLVA", "MVA", "OurKVACCR",
        "TheirKVACCR", "OurKVACVA", "TheirKVACVA", "CollateralFloor", "AllocatedCVA",
        "AllocatedDVA", "AllocationMethod", "BaselEPE", "BaselEEPE",
    )
    assert result.netting_exposure_report.to_csv().splitlines()[0].startswith("#NettingSet,Date,Time,")
    assert result.trade_exposure_report.to_csv().splitlines()[0].startswith("#TradeId,Date,Time,")
    assert len(result.xva_report.rows) == 2
    aggregate, trade = result.xva_report.rows
    assert aggregate[0:2] == ("", "CPTY_A")
    assert aggregate[2:4] == pytest.approx((2.22, 0.44))
    assert aggregate[17:19] == pytest.approx((2.22, 0.44))
    assert trade[0:2] == ("Swap_20y", "CPTY_A")
    assert trade[2:4] == pytest.approx((2.22, 0.44))
    assert trade[10:17] == (None,) * 7
    assert trade[17:19] == (0.0, 0.0)
    assert "#N/A" in result.xva_report.to_csv()


def test_requested_1000_and_actual_cube_path_count_are_distinct(case):
    result = postprocess_minimal_setup(*case)
    assert result.requested_samples == 1000
    assert result.actual_samples == 3
    assert result.sample_count_status == "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH"
    assert result.source_commit == ORE_MINIMAL_SETUP_COMMIT
    assert len(result.path_cube_sha256) == 64


def test_postprocessor_requires_once_weighted_cube_and_source_credit_selection(case):
    path_output, curves, discount = case
    cube = path_output.cube
    raw = TradeMarkCube(cube.trade_ids, cube.dates, cube.values, cube.currency,
                        cube.clock_id, cube.path_ids, cube.identity)
    with pytest.raises(TypeError, match="source-bound MinimalSetupPathOutput"):
        postprocess_minimal_setup(raw, curves, discount)
    with pytest.raises(ValueError, match="counterparty/own selection"):
        replace(curves, own_curve_id="CPTY_A_SR_EUR")
    with pytest.raises(ValueError, match="40%"):
        MinimalSetupCreditCurves(replace(curves.values, own_recovery=0.5))


def test_wrong_source_settings_or_discount_role_fail_closed(case):
    path_output, curves, discount = case
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        replace(MINIMAL_SETUP_SOURCE, active_csa=True)
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        MinimalSetupSource(input_sha256=(("ore.xml", "0" * 64),))
    with pytest.raises(ValueError, match="EUR1D discount factors"):
        replace(discount, curve_id="Yield/EUR/EUR6M")
    with pytest.raises(ValueError, match="EUR1D discount factors"):
        postprocess_minimal_setup(path_output, curves,
                                  replace(discount, dates=tuple(reversed(discount.dates))))


def test_time_zero_npv_must_be_shared_by_paths(case):
    path_output, curves, discount = case
    cube = path_output.cube
    altered_values = ((cube.values[0][0],
                       (101.0,) + cube.values[0][1][1:],
                       cube.values[0][2]),)
    altered = DiscountedMarkCube(cube.trade_ids, cube.dates, altered_values,
                                 cube.currency, cube.clock_id, cube.path_ids,
                                 cube.identity)
    with pytest.raises(ValueError, match="time-zero NPV"):
        postprocess_minimal_setup(MinimalSetupPathOutput(altered), curves, discount)
