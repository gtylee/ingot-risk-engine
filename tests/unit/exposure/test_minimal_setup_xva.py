"""Analytic and source-binding tests for MinimalSetup XVA post-processing."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.exposure.kernels import (
    CreditInputs,
    DiscountedMarkCube,
    NettingAssignments,
    aggregate_exposures,
    compute_cva_dva,
)
from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.adapters.report_inputs.minimal_setup_xva_source import (
    MINIMAL_SETUP_SOURCE,
    ORE_MINIMAL_SETUP_COMMIT,
    PYTHONORE_MINIMAL_SETUP_COMMIT,
    MinimalSetupCreditCurves,
    MinimalSetupDiscountFactors,
    MinimalSetupSource,
)
from ingot.adapters.report_inputs.minimal_setup_xva_processing import (
    postprocess_minimal_setup,
)
from ingot.adapters.report_inputs.minimal_setup_xva_reporting import (
    OreCsvTable,
    _actual_actual_isda,
    _cube_at_ore_precision,
    _exposure_rows,
    _postprocess_components,
    _profile_at_ore_precision,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.adapters.scenario_inputs.minimal_setup_xva import run_minimal_setup_swap_xva


ASOF = date(2016, 2, 5)
DATES = (ASOF, date(2016, 8, 5), date(2017, 2, 6),
         date(2036, 2, 5), date(2036, 8, 5))
PATH_IDS = (10, 20, 30)
CLOCK = "ACT/365F"
NATIVE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


@pytest.fixture
def synthetic_components():
    identity = ScenarioIdentity("minimal-setup-test", "EUR", "EUR",
                                "EUR_BANK_ACCOUNT", ASOF, CLOCK, PATH_IDS)
    values = (((100.0, 150.0, 200.0, 50.0, 0.0),
               (100.0, -50.0, -20.0, 0.0, 0.0),
               (100.0, 60.0, -10.0, 0.0, 0.0)),)
    cube = DiscountedMarkCube(("Swap_20y",), DATES, values, "EUR", CLOCK,
                              PATH_IDS, identity)
    credit = CreditInputs(DATES, (1.0, 0.99, 0.96, 0.90, 0.90),
                          (1.0, 0.98, 0.94, 0.80, 0.80), 0.4, 0.4,
                          CLOCK, "synthetic-analytic-test")
    discount = (1.0, 0.99, 0.98, 0.70, 0.70)
    return cube, credit, discount


@pytest.fixture(scope="module")
def source_market():
    if not PYTHONORE.is_dir():
        pytest.skip("pinned PythonORE MinimalSetup inputs are unavailable")
    return build_minimal_setup_credit_funding_closure(PYTHONORE)


@pytest.fixture(scope="module")
def source_run():
    if not NATIVE.is_dir() or not PYTHONORE.is_dir():
        pytest.skip("pinned MinimalSetup input snapshots are unavailable")
    return run_minimal_setup_swap_xva(NATIVE, PYTHONORE, path_count=4, seed=42,
                                      run_id="minimal-xva-postprocess-test")


def _report(components):
    cube, credit, discounts = components
    return _postprocess_components(
        cube, credit, DATES, discounts, source=MINIMAL_SETUP_SOURCE,
        path_cube_sha256="a" * 64, credit_market_sha256="b" * 64,
        run_id="analytic-only")


def test_source_cube_precision_reconstructs_native_ene_and_pfe_boundaries():
    dates = (ASOF, date(2017, 2, 5), date(2018, 2, 5))
    path_ids = tuple(range(1000))
    identity = ScenarioIdentity("cube-precision", "EUR", "EUR",
                                "EUR_BANK_ACCOUNT", ASOF, CLOCK, path_ids)
    marks = []
    for path_id in path_ids:
        if path_id < 949:
            pfe_mark = 890_000.0
        elif path_id == 949:
            pfe_mark = 890_730.4721731467
        else:
            pfe_mark = 900_000.0
        marks.append((0.123456789, -71034.49852752891, pfe_mark))
    cube = DiscountedMarkCube(
        ("Swap_20y",), dates, (tuple(marks),), "EUR", CLOCK, path_ids, identity)
    credit = CreditInputs(dates, (1.0, 0.99, 0.98), (1.0, 0.99, 0.98),
                          0.4, 0.4, CLOCK, "precision-test-credit")

    single = _postprocess_components(
        cube, credit, dates, (1.0, 0.99, 0.98), source=MINIMAL_SETUP_SOURCE,
        path_cube_sha256="c" * 64, credit_market_sha256="d" * 64,
        run_id="single-precision")
    assert single.profile.epe[0] == 0.123456789
    assert single.profile.ene[1] == 71034.5
    assert single.profile.pfe[2] == 890730.5

    # This exact source omits the parameter, so callers cannot override its
    # pinned ORE default. The reusable precision helpers retain binary64 when
    # another resolved ORE configuration selects double storage.
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        replace(MINIMAL_SETUP_SOURCE, use_double_precision_cubes=True)
    double_cube = _cube_at_ore_precision(cube, use_double_precision_cubes=True)
    assert double_cube is cube
    double_profile = aggregate_exposures(
        cube, NettingAssignments(("Swap_20y",), ("CPTY_A",)), quantile=0.95
    )["CPTY_A"]
    assert _profile_at_ore_precision(
        double_profile, use_double_precision_cubes=True
    ) is double_profile
    assert double_profile.epe[0] == 0.123456789
    assert double_profile.ene[1] == pytest.approx(71034.49852752891)
    assert double_profile.pfe[2] == pytest.approx(890730.4721731467)


def test_basel_analytics_keep_binary64_means_across_exposure_cube_storage():
    dates = (ASOF, date(2016, 8, 5), date(2017, 2, 5), date(2017, 8, 5))
    path_ids = (101, 202)
    identity = ScenarioIdentity("basel-storage-tie", "EUR", "EUR",
                                "EUR_BANK_ACCOUNT", ASOF, CLOCK, path_ids)
    cube = DiscountedMarkCube(
        ("Swap_20y",), dates,
        (((100.0, 800_000.0, 1_000_000.0, 900_000.0),
          (100.0, 800_000.0, 1_000_000.0625, 900_000.0)),),
        "EUR", CLOCK, path_ids, identity)
    credit = CreditInputs(dates, (1.0,) * len(dates), (1.0,) * len(dates),
                          0.4, 0.4, CLOCK, "basel-storage-tie-credit")
    assignments = NettingAssignments(("Swap_20y",), ("CPTY_A",))

    outputs = {}
    for use_double in (False, True):
        source_cube = _cube_at_ore_precision(
            cube, use_double_precision_cubes=use_double)
        analytic_profile = aggregate_exposures(
            source_cube, assignments, quantile=0.95)["CPTY_A"]
        stored_profile = _profile_at_ore_precision(
            analytic_profile, use_double_precision_cubes=use_double)
        rows = _exposure_rows(
            stored_profile, (1.0,) * len(dates), 100.0,
            basel_profile=analytic_profile)
        outputs[use_double] = stored_profile, rows

        assert rows[0][3] == 100.0  # t0 remains the separate double value.
        assert rows[0][7] == rows[0][8] == 100.0
        assert rows[0][9] == rows[0][10] == 100.0
        assert rows[2][7] == 1_000_000.03125
        assert rows[2][8] == 1_000_000.03125
        assert rows[3][7] == 900_000.0
        assert rows[3][8] == 1_000_000.03125  # running max uses the analytic mean.

        t1 = _actual_actual_isda(ASOF, dates[1])
        t2 = _actual_actual_isda(ASOF, dates[2])
        t3 = _actual_actual_isda(ASOF, dates[3])
        expected_at_t2 = (800_000.0 * t1 + 1_000_000.03125 * (t2 - t1)) / t2
        expected_at_t3 = (800_000.0 * t1
                          + 1_000_000.03125 * (t2 - t1)
                          + 900_000.0 * (t3 - t2)) / t3
        expected_eepe_at_t3 = (800_000.0 * t1
                               + 1_000_000.03125 * (t2 - t1)
                               + 1_000_000.03125 * (t3 - t2)) / t3
        assert rows[2][9] == pytest.approx(expected_at_t2, abs=1e-10)
        assert rows[2][10] == pytest.approx(expected_at_t2, abs=1e-10)
        assert rows[3][9] == pytest.approx(expected_at_t3, abs=1e-10)
        assert rows[3][10] == pytest.approx(expected_eepe_at_t3, abs=1e-10)

    float_profile, float_rows = outputs[False]
    double_profile, double_rows = outputs[True]
    assert float_profile.epe[0] == double_profile.epe[0] == 100.0
    assert float_profile.epe[2] == 1_000_000.0
    assert double_profile.epe[2] == 1_000_000.03125
    assert tuple(row[7:] for row in float_rows) == tuple(
        row[7:] for row in double_rows)

    source_result = _postprocess_components(
        cube, credit, dates, (1.0,) * len(dates), source=MINIMAL_SETUP_SOURCE,
        path_cube_sha256="e" * 64, credit_market_sha256="f" * 64,
        run_id="basel-storage-tie")
    assert source_result.profile.epe[2] == 1_000_000.0
    assert source_result.netting_exposure_report.rows[2][3] == 1_000_000.0
    assert source_result.netting_exposure_report.rows[2][7] == 1_000_000.03125
    assert source_result.netting_exposure_report.rows[2][8] == 1_000_000.03125
    assert source_result.xva_report.rows[0][20] == pytest.approx(
        source_result.netting_exposure_report.rows[2][9], abs=1e-12)
    assert source_result.xva_report.rows[0][21] == pytest.approx(
        source_result.netting_exposure_report.rows[2][10], abs=1e-12)


def test_inactive_csa_zero_mpor_xva_and_report_contract(synthetic_components):
    result = _report(synthetic_components)

    assert result.profile.epe == pytest.approx((100.0, 70.0, 200.0 / 3, 50.0 / 3, 0.0))
    assert result.profile.ene == pytest.approx((0.0, 50.0 / 3, 10.0, 0.0, 0.0))
    assert result.profile.pfe == pytest.approx((100.0, 150.0, 200.0, 50.0, 0.0))
    expected_credit = synthetic_components[1]
    expected = compute_cva_dva(result.profile, expected_credit)
    assert result.cva == pytest.approx(expected.cva)
    assert result.dva == pytest.approx(expected.dva)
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
    assert result.netting_exposure_report.to_csv().splitlines()[0].startswith(
        "#NettingSet,Date,Time,")
    assert result.trade_exposure_report.to_csv().splitlines()[0].startswith(
        "#TradeId,Date,Time,")
    assert len(result.xva_report.rows) == 2
    aggregate, trade = result.xva_report.rows
    assert aggregate[0:2] == ("", "CPTY_A")
    assert aggregate[2:4] == pytest.approx((result.cva, result.dva))
    assert aggregate[17:19] == pytest.approx((result.cva, result.dva))
    assert trade[0:2] == ("Swap_20y", "CPTY_A")
    assert trade[2:4] == pytest.approx((result.cva, result.dva))
    assert trade[10:17] == (None,) * 7
    assert trade[17:19] == (0.0, 0.0)
    assert "#N/A" in result.xva_report.to_csv()


def test_ore_report_precision_uses_quantlib_closest_ties_away_from_zero():
    whole = OreCsvTable(("#Amount",), ((890730.5,), (-890730.5,)), (0,))
    cents = OreCsvTable(("#Amount",), ((1.125,), (-1.125,), (1.124,), (-1.124,)), (2,))

    assert whole.to_csv() == "#Amount\n890731\n-890731\n"
    assert cents.to_csv() == "#Amount\n1.13\n-1.13\n1.12\n-1.12\n"


def test_analytic_kernel_distinguishes_requested_and_actual_paths(synthetic_components):
    result = _report(synthetic_components)
    assert result.requested_samples == 1000
    assert result.actual_samples == 3
    assert result.sample_count_status == "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH"
    assert result.historical_reference_samples == 50
    assert result.historical_reference_status == "DIAGNOSTIC_ONLY"
    assert result.source_commit == ORE_MINIMAL_SETUP_COMMIT
    assert len(result.path_cube_sha256) == 64


def test_public_entrypoint_rejects_arbitrary_cube_and_array_inputs(synthetic_components):
    cube, credit, discounts = synthetic_components
    with pytest.raises(TypeError, match="MinimalSetupSwapXvaDiagnostic"):
        postprocess_minimal_setup(cube)
    with pytest.raises(TypeError, match="source-built MinimalSetup credit/funding closure"):
        MinimalSetupCreditCurves(credit, DATES)
    with pytest.raises(TypeError, match="source-built MinimalSetup credit/funding closure"):
        MinimalSetupDiscountFactors(discounts, DATES)


def test_source_built_credit_and_discount_curves_are_sampled_on_requested_grid(source_market):
    dates = (ASOF, date(2017, 2, 6), date(2017, 3, 20), date(2036, 8, 5))
    credit = MinimalSetupCreditCurves(source_market, dates)
    discount = MinimalSetupDiscountFactors(source_market, dates)
    values = credit.values

    assert values.provenance.startswith("source-MinimalSetup-PythonORE:")
    assert values.counterparty_survival[0] == 1.0
    assert values.own_survival[0] == 1.0
    assert values.counterparty_survival[1] == pytest.approx(np.exp(-0.01 * 367 / 365), abs=1e-14)
    assert values.own_survival[2] == pytest.approx(0.9812446949543379, abs=1e-13)
    assert values.counterparty_recovery == values.own_recovery == 0.4
    assert discount.values[0] == 1.0
    assert 0.0 < discount.values[-1] < 1.0
    assert credit.market_sha256 == discount.market_sha256
    assert len(credit.market_sha256) == 64
    assert dict(source_market.source_hashes) == {
        "conventions.xml": "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62",
        "curveconfig.xml": "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022",
        "market_20160205_flat.txt": "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a",
        "ore.xml": "6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98",
        "todaysmarket.xml": "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3",
    }


def test_wrong_actual360_last_coupon_variant_is_rejected(source_market):
    market = source_market
    anchor = ql.Date(5, 2, 2016)
    previous = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = anchor
        helper = ql.SpreadCdsHelper(
            0.01, ql.Period(1, ql.Years), 0, ql.WeekendsOnly(), ql.Quarterly,
            ql.ModifiedFollowing, ql.DateGeneration.TwentiethIMM, ql.Actual360(),
            0.4, ql.YieldTermStructureHandle(market.cds_discount), True, True,
            lastPeriodDayCounter=ql.Actual360(False))
        wrong_curve = ql.PiecewiseFlatHazardRate(
            anchor, [helper], ql.Actual365Fixed())
        wrong_curve.enableExtrapolation()
        wrong_hazard = float(wrong_curve.hazardRate(helper.latestDate()))
    finally:
        ql.Settings.instance().evaluationDate = previous
    assert abs(wrong_hazard - market.bank_hazard) > 1e-8
    changed = replace(market, bank=wrong_curve, bank_hazard=wrong_hazard)
    with pytest.raises(ValueError, match="pinned PythonORE source closure"):
        MinimalSetupCreditCurves(changed, (ASOF, date(2017, 3, 20)))


def test_curve_tail_tampering_is_rejected_at_every_requested_sample(source_market):
    class SurvivalTail:
        def __init__(self, curve, pivot, multiplier):
            self.curve = curve
            self.pivot = pivot
            self.multiplier = multiplier

        def referenceDate(self):
            return self.curve.referenceDate()

        def hazardRate(self, day):
            return self.curve.hazardRate(day)

        def survivalProbability(self, day):
            value = self.curve.survivalProbability(day)
            return value * self.multiplier if day.to_date() > self.pivot else value

    class DiscountTail:
        def __init__(self, curve, pivot, multiplier):
            self.curve = curve
            self.pivot = pivot
            self.multiplier = multiplier

        def referenceDate(self):
            return self.curve.referenceDate()

        def dayCounter(self):
            return self.curve.dayCounter()

        def discount(self, day):
            value = self.curve.discount(day)
            return value * self.multiplier if day.to_date() > self.pivot else value

    tail = date(2036, 2, 5)
    qtail = ql.Date.from_date(tail)
    source_bank_survival = source_market.bank.survivalProbability(qtail)
    assert source_bank_survival == pytest.approx(0.71307915, abs=1e-8)
    target_bank_survival = 0.51820089
    changed_bank = SurvivalTail(
        source_market.bank, date(2017, 3, 20),
        target_bank_survival / source_bank_survival)
    assert changed_bank.survivalProbability(qtail) == pytest.approx(
        target_bank_survival, abs=1e-12)
    changed_credit = replace(source_market, bank=changed_bank)
    with pytest.raises(ValueError, match="BANK survival sample differs from independent source rebuild"):
        MinimalSetupCreditCurves(changed_credit, (ASOF, date(2017, 3, 20), tail))

    changed_funding = DiscountTail(source_market.funding_lend,
                                   date(2017, 2, 7), 0.9)
    changed_discount = replace(source_market, funding_lend=changed_funding,
                               funding_borrow=changed_funding)
    with pytest.raises(ValueError, match="EUR1D discount sample differs from independent source rebuild"):
        MinimalSetupDiscountFactors(changed_discount, (ASOF, date(2017, 2, 7), tail))


def test_exact_path_result_is_used_and_tampering_is_rejected(source_run):
    result = postprocess_minimal_setup(source_run)
    assert result.requested_samples == 1000
    assert result.actual_samples == 4
    assert result.sample_count_status == "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH"
    assert result.historical_reference_samples == 50
    assert result.historical_reference_status == "DIAGNOSTIC_ONLY"
    assert result.source_commit == ORE_MINIMAL_SETUP_COMMIT
    assert result.credit_market_commit == PYTHONORE_MINIMAL_SETUP_COMMIT
    assert dict(result.credit_market_input_sha256) == dict(source_run.credit_market.source_hashes)
    assert result.run_id == source_run.paths.identity.run_id
    assert result.ordinary_t0_npv == pytest.approx(source_run.cube.t0("Swap_20y", view="ordinary"))
    assert result.simulation_t0_npv == pytest.approx(source_run.cube.t0("Swap_20y", view="simulation"))
    assert result.ordinary_t0_npv != result.simulation_t0_npv
    assert result.profile.epe[0] == pytest.approx(result.ordinary_t0_npv, abs=1e-10)
    assert result.profile.epe[0] != result.simulation_t0_npv

    credit = MinimalSetupCreditCurves(
        source_run.credit_market, result.profile.dates).values
    expected = compute_cva_dva(result.profile, credit)
    assert result.cva == pytest.approx(expected.cva, abs=1e-10)
    assert result.dva == pytest.approx(expected.dva, abs=1e-10)

    changed_marks = np.array(source_run.values.marks_eur, copy=True)
    changed_marks[1, 0] += 1.0
    tampered_values = replace(source_run.values, marks_eur=changed_marks)
    with pytest.raises(ValueError, match="path marks were altered"):
        postprocess_minimal_setup(replace(source_run, values=tampered_values))

    changed_accounts = np.array(source_run.paths.log_domestic_account, copy=True)
    changed_accounts[1, 0] += 0.01
    tampered_paths = replace(source_run.paths, log_domestic_account=changed_accounts)
    with pytest.raises(ValueError, match="path arrays were altered"):
        postprocess_minimal_setup(replace(source_run, paths=tampered_paths))


def test_wrong_source_settings_or_discount_role_fail_closed(synthetic_components, source_market):
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        replace(MINIMAL_SETUP_SOURCE, active_csa=True)
    changed_provenance = MinimalSetupSource(
        input_sha256=(("ore.xml", "0" * 64),),
        base_currency="EUR", discount_curve_id="Yield/EUR/EUR1D")
    assert changed_provenance.input_sha256 == (("ore.xml", "0" * 64),)
    market = source_market
    changed_market = replace(market, funding_lend=market.cds_discount,
                             funding_borrow=market.cds_discount)
    with pytest.raises(ValueError, match="EUR1D discount sample differs"):
        MinimalSetupDiscountFactors(changed_market, (ASOF, date(2017, 3, 20)))
    with pytest.raises(ValueError, match="valuation-first date grid"):
        MinimalSetupDiscountFactors(source_market,
                                    (ASOF, date(2017, 3, 20), date(2017, 2, 6)))


def test_source_currency_and_discount_role_are_explicit_not_constructor_defaults():
    with pytest.raises(TypeError, match="base_currency"):
        MinimalSetupSource()
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        replace(MINIMAL_SETUP_SOURCE, base_currency="GBP")
    with pytest.raises(ValueError, match="pinned MinimalSetup"):
        replace(MINIMAL_SETUP_SOURCE, discount_curve_id="Yield/GBP/GBP-OIS")
