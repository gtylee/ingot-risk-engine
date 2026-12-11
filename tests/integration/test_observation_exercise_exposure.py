"""Opt-in source-grid European and callable exercise diagnostic."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
import csv
import json
import os
from bisect import bisect_left
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import build_observation_exercise_exposure


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_SOURCE") != "1",
                    reason="set INGOT_EXERCISE_SOURCE=1 to run original source-calibrated exercise diagnostic")
def test_original_observation_grid_physical_european_bermudan_and_cva():
    ore = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))
    paths = int(os.environ.get("INGOT_EXERCISE_PATHS", "128"))
    result = build_observation_exercise_exposure(ore/"Exposure/Input/ore_swaption.xml", path_count=paths)
    assert len(result.dates) == 82
    assert set(result.exercises) == {"EuropeanSwaptionPhysical", "EuropeanSwaptionPhysicalPremium",
                                    "Swaption", "CallableSwap", "BermudanSwaptionPhysical",
                                    "EuropeanSwaptionCash", "EuropeanSwaptionCashPremium",
                                    "BermudanSwaptionCash", "AmericanSwaptionCash", "AmericanSwaptionPhysical"}
    assert set(result.marks) == set(result.exercises) | {"ForwardSwap", "Swap", "ShortSwap"}
    assert not result.excluded
    assert set(result.complete_netting_sets) == {"CPTY_A", "CPTY_B"}
    for exercise in result.exercises.values():
        assert exercise.effective_dates == tuple(
            result.dates[bisect_left(result.dates, notice)] for notice in exercise.notice_dates)
        assert len(exercise.exercise_event_by_path) == paths
        assert exercise.marks.shape == (82, paths)
    np.testing.assert_allclose(result.marks["CallableSwap"],
                               result.marks["Swap"] + result.marks["Swaption"], atol=1e-7, rtol=0)
    assert result.exercises["EuropeanSwaptionPhysical"].effective_dates == (date(2026, 5, 5),)
    assert set(result.exercises["EuropeanSwaptionPhysical"].exercise_event_by_path) == {-1, 0}
    bermudan = result.exercises["BermudanSwaptionPhysical"]
    if paths == 128:
        assert set(bermudan.exercise_event_by_path) == {-1,0,1,2,3,4}
    cash_bermudan = result.exercises["BermudanSwaptionCash"]
    assert cash_bermudan.exercise_event_by_path == bermudan.exercise_event_by_path
    assert cash_bermudan.effective_dates == bermudan.effective_dates
    for path, event in enumerate(cash_bermudan.exercise_event_by_path):
        if event < 0:
            np.testing.assert_allclose(cash_bermudan.marks[:,path], bermudan.marks[:,path], atol=1.e-7)
        else:
            row = bisect_left(result.dates, cash_bermudan.notice_dates[event])
            np.testing.assert_allclose(cash_bermudan.marks[:row,path], bermudan.marks[:row,path], atol=1.e-7)
            assert np.all(cash_bermudan.marks[row:,path] == 0)
    assert result.maturity_by_trade["BermudanSwaptionCash"] == cash_bermudan.notice_dates[-1]
    assert result.marks["BermudanSwaptionCash"][0,0] == pytest.approx(1156405.375, abs=.15)
    american = result.exercises["AmericanSwaptionPhysical"]
    cash_american = result.exercises["AmericanSwaptionCash"]
    assert american.exercise_event_by_path == cash_american.exercise_event_by_path
    assert len(american.notice_dates) == 2
    for path, event in enumerate(cash_american.exercise_event_by_path):
        if event >= 0:
            row = bisect_left(result.dates, cash_american.notice_dates[event])
            assert np.all(cash_american.marks[row:,path] == 0)
            np.testing.assert_allclose(cash_american.marks[:row,path], american.marks[:row,path], atol=1e-7)
    assert result.marks["AmericanSwaptionCash"][0,0] == pytest.approx(1168420., rel=0, abs=.05)
    assert len(result.option_calibrations["AmericanSwaptionPhysical"].instruments) == 16
    calibration = result.option_calibrations["BermudanSwaptionPhysical"]
    assert len(calibration.instruments) == 5
    assert len(calibration.fit.alpha_values) == 5
    assert max(abs(v) for v in calibration.fit.price_residuals) < 1e-12
    assert calibration.fit.model_clock == "ACT/365F"
    assert calibration.solver.model.params.shift == pytest.approx(-8.66670279327, abs=1e-10)
    assert result.marks["BermudanSwaptionPhysical"][0,0] == pytest.approx(1156405.375, abs=.15)
    if paths == 128:
        assert result.adjustments["CPTY_B"].cva == pytest.approx(6149.52515, abs=.02)
    assert result.adjustments["CPTY_B"].dva == 0
    assert result.numeraires.dates == result.dates
    assert "native_observation" in result.scope

    # The mixed partition consumes the exact prepared run and delegates to
    # the same mark valuation used by the standalone report.
    from ingot.adapters.scenario_inputs import exposure_observation_exercise_builder as builder
    from ingot.adapters.scenario_inputs.exposure_observation_exercise_partition import (
        price_observation_exercise_partition,
    )
    selected = ("BermudanSwaptionPhysical", "BermudanSwaptionCash")
    original_path_set = result.source.calibrated_run.pricing_market.paths
    old_path_builder = builder.build_exposure_linear_calibrated_run
    old_bermudan_fit = builder.fit_trade_bermudan
    fit_calls = []
    def counted_bermudan_fit(*args, **kwargs):
        fit_calls.append(args[2].trade_id)
        return old_bermudan_fit(*args, **kwargs)
    builder.build_exposure_linear_calibrated_run = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("mixed exercise partition rebuilt portfolio scenarios"))
    builder.fit_trade_bermudan = counted_bermudan_fit
    try:
        partition = price_observation_exercise_partition(result.source, selected)
    finally:
        builder.build_exposure_linear_calibrated_run = old_path_builder
        builder.fit_trade_bermudan = old_bermudan_fit
    assert partition.marks.identity == original_path_set.identity
    assert partition.marks.model_spec_fingerprint == original_path_set.model_spec_fingerprint
    assert partition.source is result.source
    assert sorted(fit_calls) == sorted(selected)
    assert set(partition.marks) == set(selected)
    assert partition.marks.dates == original_path_set.grid.calendar_dates
    for field in ("rate_states", "fx_spots", "numeraires"):
        before, after = getattr(original_path_set, field), getattr(
            partition.source.calibrated_run.pricing_market.paths, field)
        assert before.keys() == after.keys()
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
    for trade_id in selected:
        np.testing.assert_array_equal(partition.marks.values_by_trade[trade_id], result.marks[trade_id])
        assert partition.exercises[trade_id].exercise_event_by_path == result.exercises[trade_id].exercise_event_by_path
        np.testing.assert_array_equal(partition.exercises[trade_id].marks, result.exercises[trade_id].marks)


    from ingot.adapters.report_inputs.exposure_observation_exercise_reports import (
        render_observation_exercise_scoped_reports,
    )
    reports = render_observation_exercise_scoped_reports(result)
    coverage = json.loads(reports["observation_exercise_coverage.json"])
    assert coverage["complete_portfolio"]
    assert not coverage["strict_parity_claim"]
    assert coverage["omitted_incomplete_netting_sets"] == []
    assert "exposure_nettingset_CPTY_A_observation_scoped.csv" in reports
    assert "exposure_nettingset_CPTY_B_observation_scoped.csv" in reports
    xva_rows = tuple(csv.DictReader(reports["xva_observation_scoped.csv"].splitlines()))
    assert any(not row["#TradeId"] and row["NettingSetId"] == "CPTY_A" for row in xva_rows)
    for tid, t0 in (("EuropeanSwaptionCash", 1054075.625),
                    ("EuropeanSwaptionCashPremium", 7691.8286)):
        marks = result.marks[tid]
        exercise = result.exercises[tid]
        assert marks[0,0] == pytest.approx(t0, abs=.05)
        settlement_row = bisect_left(result.dates, exercise.notice_dates[0])
        assert np.all(marks[settlement_row:] == 0)
        assert result.maturity_by_trade[tid] == exercise.notice_dates[0]
        assert f"exposure_trade_{tid}_observation_scoped.csv" in reports

    native_path = os.environ.get("INGOT_EXERCISE_NATIVE_RAWCUBE")
    if native_path:
        # Independent oracle comparison only after the source run and report
        # publication are complete; native outputs are never model inputs.
        raw = tuple(csv.DictReader(Path(native_path).read_text().splitlines()))
        for tid in ("EuropeanSwaptionCash", "EuropeanSwaptionCashPremium"):
            oracle = {(int(row["DateIndex"]), int(row["Sample"])): row for row in raw if row["#Id"] == tid}
            actual = result.deflated_marks[tid]
            assert len(oracle) == 81*paths+1
            for i in range(82):
                for j in range(paths if i else 1):
                    expected = oracle[i, j+1 if i else 0]
                    assert expected["Date"] == result.dates[i].isoformat()
                    # Native stores float32; require economic cent-per-mark
                    # tolerance relative to stored precision, not byte identity.
                    native = float(expected["Value"])
                    assert actual[i,j] == pytest.approx(native, rel=8e-8, abs=.025)
            # Native's CSV prints exposure to whole units and Basel time
            # averages to cents, after float32 cube storage.
            native_rows = list(csv.DictReader(Path(native_path).with_name(
                f"exposure_trade_{tid}.csv").read_text().splitlines()))
            scoped_rows = list(csv.DictReader(reports[
                f"exposure_trade_{tid}_observation_scoped.csv"].splitlines()))
            assert len(native_rows) == len(scoped_rows) == 82
            for native_row, actual_row in zip(native_rows, scoped_rows, strict=True):
                for field in ("#TradeId", "Date", "Time"):
                    assert native_row[field] == actual_row[field]
                for field in ("EPE","ENE","PFE","BaselEE","BaselEEE"):
                    assert float(actual_row[field]) == pytest.approx(float(native_row[field]), abs=1.)
                for field in ("TimeWeightedBaselEPE", "TimeWeightedBaselEEPE"):
                    assert float(actual_row[field]) == pytest.approx(float(native_row[field]), abs=.011)
            native_xva = next(row for row in csv.DictReader(
                Path(native_path).with_name("xva.csv").read_text().splitlines())
                if row["#TradeId"] == tid)
            scoped_xva = next(row for row in xva_rows if row["#TradeId"] == tid)
            for field in ("CVA","BaselEPE","BaselEEPE"):
                assert float(scoped_xva[field]) == pytest.approx(float(native_xva[field]), abs=.011)

        # Numeric LGM Bermudan continuation is an explicitly approximate
        # reconstruction, so compare exercise-state identity and economic
        # materiality rather than representing the residual as bitwise parity.
        tid = "BermudanSwaptionCash"
        oracle = {(int(row["DateIndex"]), int(row["Sample"])): row
                  for row in raw if row["#Id"] == tid}
        assert len(oracle) == 81*paths+1
        native = np.array([[float(oracle[i,j+1]["Value"]) for j in range(paths)]
                           for i in range(1,82)])
        actual = result.deflated_marks[tid][1:]
        np.testing.assert_equal(native == 0, actual == 0)
        relative_rmse = np.sqrt(np.mean((actual-native)**2)/np.mean(native**2))
        assert relative_rmse < 2e-4
        native_xva = next(row for row in csv.DictReader(
            Path(native_path).with_name("xva.csv").read_text().splitlines())
            if row["#TradeId"] == tid)
        scoped_xva = next(row for row in xva_rows if row["#TradeId"] == tid)
        assert float(scoped_xva["CVA"]) == pytest.approx(float(native_xva["CVA"]), rel=5e-4)
