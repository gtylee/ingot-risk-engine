"""Fresh native parity for recorded Bermudan exercise, not future exercise."""
from copy import deepcopy
import csv
from dataclasses import replace
from datetime import date
from xml.etree import ElementTree as ET
import gzip
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from .cases import ROOT, _execute, _raw_hashes, _rows, _stage, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="fresh source-only native Bermudan comparison is opt-in")


def _exercised(template, name, *, position, lag=None, premium=False):
    trade = deepcopy(template)
    trade.set("id", name)
    option = trade.find("./SwaptionData/OptionData")
    option.find("LongShort").text = position
    option.find("ExerciseDates").clear()
    for year in (2016, 2017):
        ET.SubElement(option.find("ExerciseDates"), "ExerciseDate").text = f"{year}-02-10"
    history = ET.SubElement(option, "ExerciseData")
    ET.SubElement(history, "Date").text = "2016-02-04"
    if lag is not None:
        ET.SubElement(history, "Price").text = "125000"
        rules = ET.SubElement(ET.SubElement(option, "PaymentData"), "Rules")
        for key, value in (("Lag", str(lag)), ("Calendar", "TARGET"),
                           ("Convention", "Following"), ("RelativeTo", "Exercise")):
            ET.SubElement(rules, key).text = value
    if premium:
        for key, value in (("PremiumAmount", "250"), ("PremiumCurrency", "EUR"),
                           ("PremiumPayDate", "2016-02-12")):
            ET.SubElement(option, key).text = value
    for leg in trade.findall("./SwaptionData/LegData"):
        rule = leg.find("./ScheduleData/Rules")
        rule.find("StartDate").text = "2016-03-01"
        rule.find("EndDate").text = "2020-03-01"
    return trade


def test_recorded_bermudan_pending_paid_and_physical_delivery(original_sources, tmp_path):
    root = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    cash = root.find("Trade[@id='BermudanSwaptionCash']")
    physical = root.find("Trade[@id='BermudanSwaptionPhysical']")
    physical_trade = _exercised(physical, "PhysicalShort", position="Short")
    # First coupons start before the matched contractual exercise and
    # must not sneak into the delivered physical swap, even when unpaid.
    for leg in physical_trade.findall("./SwaptionData/LegData"):
        leg.find("./ScheduleData/Rules/StartDate").text = "2016-02-08"
    option = physical_trade.find("./SwaptionData/OptionData")
    fees = ET.SubElement(option, "ExerciseFees")
    ET.SubElement(fees, "ExerciseFee").text = "1100"
    ET.SubElement(option, "ExerciseFeeSettlementPeriod").text = "10D"
    ET.SubElement(option, "ExerciseFeeSettlementCalendar").text = "TARGET"
    ET.SubElement(option, "ExerciseFeeSettlementConvention").text = "Following"
    for field in ("CounterParty", "NettingSetId"):
        physical_trade.find(f"./Envelope/{field}").text = "CPTY_B"
    ingot = _stage(original_sources, tmp_path / "ingot", "swaption", (
        _exercised(cash, "CashLong", position="Long", lag=10),
        _exercised(cash, "CashShort", position="Short", lag=10, premium=True),
        _exercised(cash, "CashToday", position="Long", lag=1),
        _exercised(cash, "CashPaid", position="Long", lag=0),
        physical_trade,
    ), analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
    config = ingot / "Input/ore.xml"
    tree = ET.parse(config)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    tree.write(config)
    sim = ingot / "Input/simulation.xml"
    tree = ET.parse(sim)
    tree.find("./Parameters/Grid").text = "3D,7D,13D,14D,1M,1Y,2Y,3Y,4Y,5Y"
    tree.find("./Parameters/Samples").text = "8"
    tree.write(sim)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    assert _raw_hashes(ingot) == _raw_hashes(native)
    run, reference = _execute(ingot), _execute(native, native=True)
    assert run.returncode == reference.returncode == 0, run.stdout + run.stderr + reference.stderr
    assert _raw_hashes(ingot) == _raw_hashes(native)
    actual = _rows(ingot, "npv.csv", ("#TradeId",))
    expected = _rows(native, "npv.csv", ("#TradeId",))
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key]["Maturity"] == expected[key]["Maturity"], key
        if key != ("CashShort",):
            assert float(actual[key]["NPV"]) == pytest.approx(float(expected[key]["NPV"]), abs=1e-5, rel=0), key
    assert actual[("CashLong",)]["Maturity"] == "2016-02-18"
    assert float(actual[("CashToday",)]["NPV"]) == 0.
    assert float(actual[("CashPaid",)]["NPV"]) == 0.
    flows = _rows(ingot, "flows.csv", ("#TradeId", "LegNo", "CashflowNo"))
    oracle = _rows(native, "flows.csv", ("#TradeId", "LegNo", "CashflowNo"))
    assert flows.keys() == oracle.keys()
    for key, row in flows.items():
        for field in ("PayDate", "FlowType", "Amount"):
            assert row[field] == oracle[key][field], (key, field)
        assert float(row["PresentValue"]) == pytest.approx(
            float(oracle[key]["PresentValue"]), abs=1e-6, rel=0), key
    physical_flows = [row for key, row in flows.items() if key[0] == "PhysicalShort"]
    assert all(row["AccrualStartDate"] >= "2016-02-10"
               for row in physical_flows if row["FlowType"].startswith("Interest"))
    assert [(row["PayDate"], float(row["Amount"])) for row in physical_flows
            if row["FlowType"] == "Notional"] == [("2016-02-24", 1100.)]
    cash_flows = [row for key, row in flows.items() if key[0] == "CashLong"]
    assert [(r["PayDate"], float(r["Amount"])) for r in cash_flows] == [("2016-02-18", 125000.)]
    short_premium = next(row for key, row in flows.items()
                         if key[0] == "CashShort" and row["FlowType"] == "Premium")
    premium_pv = float(short_premium["PresentValue"])
    assert float(actual[("CashShort",)]["NPV"]) == pytest.approx(
        -float(actual[("CashLong",)]["NPV"]) + premium_pv, abs=1e-5, rel=0)
    # Pinned ORE adds this premium through both a synthetic swap leg and
    # a separate instrument. INGOT intentionally counts the obligation once.
    assert float(expected[("CashShort",)]["NPV"]) == pytest.approx(
        float(actual[("CashShort",)]["NPV"]) + premium_pv, abs=1e-5, rel=0)
    from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import build_observation_exercise_exposure
    run = build_observation_exercise_exposure(ingot / "Input/ore.xml", path_count=4)
    rows = run.dates
    assert not run.excluded and not run.exercises
    assert np.all(run.marks["CashLong"][0] > 125000)
    assert np.all(run.marks["CashLong"][[d >= date(2016, 2, 18) for d in rows]] == 0)
    for key in ("CashToday", "CashPaid"):
        assert np.all(run.marks[key] == 0)

    marks = _rows(ingot, "rawcube.csv", ("#Id", "DateIndex", "Sample"))
    native_marks = _rows(native, "rawcube.csv", ("#Id", "DateIndex", "Sample"))
    assert marks.keys() == native_marks.keys()
    for key, row in marks.items():
        if key[0] != "CashShort":
            assert float(row["Value"]) == pytest.approx(
                float(native_marks[key]["Value"]), rel=1e-7, abs=.000101), key

    from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_closeout import (
        recorded_cash_bermudan_closeout_inputs,
    )
    from ingot.adapters.scenario_inputs.exposure_product_closeout import closeout_with_selected_csa
    from ingot.collateral import CloseoutSchedule, CsaTerms, MarginEventSchedule

    target = recorded_cash_bermudan_closeout_inputs(run, netting_set="CPTY_A")
    assert target.payments.payment_ids == ('["CashShort","premium"]', '["CashLong","cash"]',
                                          '["CashShort","cash"]')
    assert target.payments.amounts == ((250.,) * 4, (125000.,) * 4, (-125000.,) * 4)
    default = date(2016, 2, 8)
    payment = date(2016, 2, 18)
    premium_date = date(2016, 2, 12)
    closeout = closeout_with_selected_csa(
        target, MarginEventSchedule(rows, ()), CloseoutSchedule((default,), (payment,)),
        run.numeraires, CsaTerms(currency="EUR"), cashflow_mode="NonePay",
    )
    account = np.asarray(run.numeraires.values)
    np.testing.assert_allclose(closeout.raw_exposure,
        [250 * account[:, rows.index(payment)] / account[:, rows.index(premium_date)]],
        rtol=1e-13, atol=1e-9)
    assert closeout.gap_included_payment_ids == (target.payments.payment_ids,)
    with pytest.raises(ValueError, match="recorded cash-settled Bermudans"):
        recorded_cash_bermudan_closeout_inputs(run, netting_set="CPTY_B")


@pytest.mark.parametrize("opposite_positions", (False, True))
def test_recorded_cash_bermudan_matches_native_default_and_closeout_marks(
    original_sources, tmp_path, opposite_positions,
):
    root = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    cash = root.find("Trade[@id='BermudanSwaptionCash']")
    trades = [_exercised(cash, "CashLong", position="Long", lag=10)]
    if opposite_positions:
        trades.append(_exercised(cash, "CashShort", position="Short", lag=10))
    native = _stage(original_sources, tmp_path / "native", "swaption", trades,
        analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
    config = native / "Input/ore.xml"
    tree = ET.parse(config)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
    ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
    tree.write(config)
    sim = native / "Input/simulation.xml"
    tree = ET.parse(sim)
    params = tree.find("./Parameters")
    params.find("Grid").text = "3D,7D,13D,14D,1M,1Y,2Y,3Y,4Y,5Y"
    params.find("Samples").text = "8"
    ET.SubElement(params, "CloseOutLag").text = "1W"
    ET.SubElement(params, "MporMode").text = "ActualDate"
    tree.write(sim)
    csa = native / "Input/netting.xml"
    tree = ET.parse(csa)
    active = tree.find("./NettingSet[NettingSetId='CPTY_A']")
    active.find("ActiveCSAFlag").text = "true"
    active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
    active.find("CSADetails/ThresholdReceive").text = "25000"
    tree.write(csa)
    active_hashes = _raw_hashes(native)
    shutil.copytree(tmp_path / "native", tmp_path / "ingot")
    ingot = tmp_path / "ingot/Examples/Case"
    hashes = _raw_hashes(ingot)
    assert hashes == active_hashes

    expected = _execute(native, native=True)
    assert expected.returncode == 0 and (native / "Output/xva.csv").is_file(), expected.stdout + expected.stderr
    from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
        build_observation_exercise_exposure,
    )
    result = build_observation_exercise_exposure(ingot / "Input/ore.xml")
    assert _raw_hashes(native) == active_hashes and _raw_hashes(ingot) == hashes
    assert not result.exercises and not result.excluded
    if opposite_positions:
        from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
            build_observation_exercise_exposure_from_run,
        )
        with pytest.raises(ValueError, match="complete source portfolio"):
            build_observation_exercise_exposure_from_run(result.source, ("CashLong",))
    market_grid = result.source.calibrated_run.generated_paths.closeout_grid
    dates = dict(market_grid.valuation_to_close_out)
    rows = _rows(native, "rawcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    assert len(rows) == len(trades) * (1 + 2 * len(dates) * 8)
    payment = date(2016, 2, 18)
    assert dates[date(2016, 2, 8)] < payment < dates[date(2016, 2, 12)]
    assert payment in dates
    for tid in result.recorded_cash_payments:
        assert np.all(result.marks[tid][result.dates.index(payment)] == 0.)
    expected_ledger = {"CashLong": 125000.}
    if opposite_positions:
        expected_ledger["CashShort"] = -125000.
    for tid, amount in expected_ledger.items():
        uses = result.recorded_cash_payments[tid]
        assert [(day, signed) for _, day, signed in uses] == [(payment, amount)]
    for (trade_id, row, path, depth), mark in rows.items():
        day = date.fromisoformat(mark["Date"])
        sample = max(0, int(path) - 1)
        if depth == "0":
            value = result.deflated_marks[trade_id][result.dates.index(day), sample]
        else:
            actual_date = dates[day]
            value = result.marks[trade_id][result.dates.index(actual_date), sample]
            sign = 1. if trade_id == "CashLong" else -1.
            assert (sign * value > 0.) == (actual_date < payment)
        # Native cube stores time-zero and default values deflated, but its
        # paired closeout depth stores the raw value on the ActualDate grid.
        assert float(np.float32(value)) == pytest.approx(
            float(mark["Value"]), rel=0, abs=.000051), (trade_id, row, path, depth)

    actual = _execute(ingot)
    assert actual.returncode == 0 and (ingot / "Output/xva.csv").is_file(), actual.stdout + actual.stderr
    keys = ("#Id", "DateIndex", "Sample", "Depth")
    for report in ("rawcube.csv", "netcube.csv"):
        arows, nrows = (_rows(case, report, keys) for case in (ingot, native))
        assert arows.keys() == nrows.keys()
        for key in arows:
            assert arows[key]["Date"] == nrows[key]["Date"]
            assert float(arows[key]["Value"]) == pytest.approx(
                float(nrows[key]["Value"]), rel=0, abs=.000051), (report, key)
    arows, nrows = (_rows(case, "exposure_nettingset_CPTY_A.csv", ("Date",))
                    for case in (ingot, native))
    assert arows.keys() == nrows.keys()
    assert nrows[("2016-02-08",)]["ExpectedCollateral"] == ("0.00" if opposite_positions else "100009.32")
    for key in arows:
        for col in ("EPE", "ENE", "PFE", "ExpectedCollateral"):
            assert arows[key][col] == nrows[key][col], (key, col)
    arows, nrows = (_rows(case, "xva.csv", ("#TradeId", "NettingSetId")) for case in (ingot, native))
    assert nrows[("", "CPTY_A")]["CVA"] == ("0.00" if opposite_positions else "1.23")
    assert arows[("", "CPTY_A")]["CVA"] == nrows[("", "CPTY_A")]["CVA"]
    assert arows[("", "CPTY_A")]["CollateralFloor"] == nrows[("", "CPTY_A")]["CollateralFloor"]
    for name in ("colva_nettingset_CPTY_A.csv", "cva_sensitivity_nettingset_CPTY_A.csv"):
        assert (ingot / "Output" / name).read_bytes() == (native / "Output" / name).read_bytes()
    native_transport = (native / "Output/cube.csv.gz").read_bytes()
    if native_transport.startswith(b"\x1f\x8b"):
        native_transport = gzip.decompress(native_transport)
    assert gzip.decompress((ingot / "Output/cube.csv.gz").read_bytes()) == native_transport
    assert _raw_hashes(native) == _raw_hashes(ingot) == active_hashes


def test_recorded_cash_cva_uses_simulation_credit_role(original_sources, tmp_path):
    """A simulation-only credit change must affect CVA, not recorded marks."""
    from .test_static_xva_market_roles import _configure_alternate_credit, _rows as static_rows

    source = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    trade = _exercised(source.find("Trade[@id='BermudanSwaptionCash']"),
                       "CashLong", position="Long", lag=10)
    outputs = {}
    for arm, pricing, simulation in (
        ("shared", "libor", "libor"),
        ("simulation", "libor", "libor_alternate_credit"),
        ("pricing", "libor_alternate_credit", "libor"),
    ):
        native = _stage(original_sources, tmp_path / arm / "native", "swaption", (trade,),
                        analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
        entry = native / "Input/ore.xml"
        tree = ET.parse(entry)
        tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
        tree.find("./Markets/Parameter[@name='pricing']").text = pricing
        tree.find("./Markets/Parameter[@name='simulation']").text = simulation
        xva = tree.find("./Analytics/Analytic[@type='xva']")
        ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
        ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
        tree.write(entry)
        _configure_alternate_credit(native, obligor="CPTY_A")
        sim = ET.parse(native / "Input/simulation.xml")
        params = sim.find("./Parameters")
        params.find("Grid").text = "3D,7D,13D,14D,1M,1Y,2Y,3Y,4Y,5Y"
        params.find("Samples").text = "8"
        ET.SubElement(params, "CloseOutLag").text = "1W"
        ET.SubElement(params, "MporMode").text = "ActualDate"
        sim.write(native / "Input/simulation.xml")
        csa = ET.parse(native / "Input/netting.xml")
        active = csa.find("./NettingSet[NettingSetId='CPTY_A']")
        active.find("ActiveCSAFlag").text = "true"
        active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
        active.find("CSADetails/ThresholdReceive").text = "25000"
        csa.write(native / "Input/netting.xml")
        shutil.copytree(tmp_path / arm / "native", tmp_path / arm / "ingot")
        ingot = tmp_path / arm / "ingot/Examples/Case"
        assert _raw_hashes(native) == _raw_hashes(ingot)
        expected = _execute(native, native=True)
        assert expected.returncode == 0, expected.stdout + expected.stderr
        actual = _execute(ingot)
        assert actual.returncode == 0, actual.stdout + actual.stderr
        from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
            build_observation_exercise_exposure,
        )
        exposure = build_observation_exercise_exposure(ingot / "Input/ore.xml")
        assert not exposure.exercises
        assert [(day, amount) for _, day, amount in exposure.recorded_cash_payments["CashLong"]] == [
            (date(2016, 2, 18), 125000.)]
        outputs[arm] = (native / "Output", ingot / "Output")

    for owner in (0, 1):
        shared = outputs["shared"][owner]
        simulation = outputs["simulation"][owner]
        pricing = outputs["pricing"][owner]
        for report in ("npv.csv", "flows.csv", "rawcube.csv", "netcube.csv",
                       "exposure_nettingset_CPTY_A.csv"):
            assert (shared / report).read_bytes() == (simulation / report).read_bytes()
            assert (shared / report).read_bytes() == (pricing / report).read_bytes()
    native_cva = {arm: float(static_rows(outputs[arm][0], "xva.csv")[0]["CVA"])
                  for arm in outputs}
    assert native_cva["simulation"] > native_cva["shared"] > 0
    assert native_cva["pricing"] == native_cva["shared"]
    candidate_cva = {arm: float(static_rows(outputs[arm][1], "xva.csv")[0]["CVA"])
                     for arm in outputs}
    assert candidate_cva == native_cva


def test_recorded_physical_cva_credit_role_native_holdout(original_sources, tmp_path):
    """A recorded physical book must use simulation credit, not pricing credit."""
    from .test_static_xva_market_roles import _configure_alternate_credit, _rows as static_rows

    source = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    template = source.find("Trade[@id='BermudanSwaptionPhysical']")
    outputs = {}
    for arm, pricing, simulation in (
        ("shared", "libor", "libor"),
        ("simulation", "libor", "libor_alternate_credit"),
        ("pricing", "libor_alternate_credit", "libor"),
    ):
        trade = _exercised(template, "PhysicalShort", position="Short")
        for leg in trade.findall("./SwaptionData/LegData"):
            rule = leg.find("ScheduleData/Rules")
            for key, value in (("StartDate", "2016-02-10"), ("EndDate", "2016-08-10"),
                               ("Tenor", "3M")):
                rule.find(key).text = value
        option = trade.find("./SwaptionData/OptionData")
        option.findall("./ExerciseDates/ExerciseDate")[1].text = "2016-05-10"
        fees = ET.SubElement(option, "ExerciseFees")
        ET.SubElement(fees, "ExerciseFee").text = "1100"
        for key, value in (("ExerciseFeeSettlementPeriod", "62D"),
                           ("ExerciseFeeSettlementCalendar", "TARGET"),
                           ("ExerciseFeeSettlementConvention", "Following")):
            ET.SubElement(option, key).text = value
        native = _stage(original_sources, tmp_path / arm / "native", "swaption", (trade,),
                        analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
        entry = native / "Input/ore.xml"
        tree = ET.parse(entry)
        tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
        tree.find("./Markets/Parameter[@name='pricing']").text = pricing
        tree.find("./Markets/Parameter[@name='simulation']").text = simulation
        xva = tree.find("./Analytics/Analytic[@type='xva']")
        ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
        ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
        tree.write(entry)
        _configure_alternate_credit(native, obligor="CPTY_A")
        sim = ET.parse(native / "Input/simulation.xml")
        params = sim.find("./Parameters")
        params.find("Grid").text = "3D,7D,13D,14D,1M,3M,98D,6M,1Y"
        params.find("Samples").text = "8"
        ET.SubElement(params, "CloseOutLag").text = "1W"
        ET.SubElement(params, "MporMode").text = "ActualDate"
        sim.write(native / "Input/simulation.xml")
        csa = ET.parse(native / "Input/netting.xml")
        active = csa.find("./NettingSet[NettingSetId='CPTY_A']")
        active.find("ActiveCSAFlag").text = "true"
        active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
        active.find("CSADetails/ThresholdReceive").text = "1000"
        csa.write(native / "Input/netting.xml")
        shutil.copytree(tmp_path / arm / "native", tmp_path / arm / "ingot")
        ingot = tmp_path / arm / "ingot/Examples/Case"
        hashes = _raw_hashes(native)
        assert hashes == _raw_hashes(ingot)
        expected = _execute(native, native=True)
        assert expected.returncode == 0, expected.stdout + expected.stderr
        actual = _execute(ingot)
        assert actual.returncode == 0, actual.stdout + actual.stderr
        from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
            build_observation_exercise_exposure,
        )
        exposure = build_observation_exercise_exposure(ingot / "Input/ore.xml")
        assert len(exposure.recorded_physical_payments["PhysicalShort"]) == 5
        outputs[arm] = (native / "Output", ingot / "Output")

    unchanged = ("npv.csv", "flows.csv", "rawcube.csv", "netcube.csv",
                 "exposure_nettingset_CPTY_A.csv", "exposure_trade_PhysicalShort.csv")
    for owner in (0, 1):
        shared = outputs["shared"][owner]
        simulation = outputs["simulation"][owner]
        pricing = outputs["pricing"][owner]
        for report in unchanged:
            assert (shared / report).read_bytes() == (simulation / report).read_bytes()
            assert (shared / report).read_bytes() == (pricing / report).read_bytes()
    native_cva = {arm: float(static_rows(outputs[arm][0], "xva.csv")[0]["CVA"])
                  for arm in outputs}
    assert native_cva["simulation"] >= 1.9 * native_cva["shared"] > 100
    assert native_cva["simulation"] - native_cva["shared"] > 100
    assert native_cva["pricing"] == native_cva["shared"]
    candidate_cva = {arm: float(static_rows(outputs[arm][1], "xva.csv")[0]["CVA"])
                     for arm in outputs}
    assert candidate_cva == native_cva


@pytest.mark.parametrize("opening_vm", (None, 20_000), ids=("no-opening-file", "opening-cash-vm"))
def test_native_mixed_recorded_cash_physical_active_csa_parity(
    original_sources, tmp_path, opening_vm,
):
    """Reconcile mixed recorded exercise ledgers and CSA closeout to native ORE."""
    source = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    cash = _exercised(source.find("Trade[@id='BermudanSwaptionCash']"),
                      "CashLong", position="Long", lag=10)
    physical = _exercised(source.find("Trade[@id='BermudanSwaptionPhysical']"),
                          "PhysicalShort", position="Short")
    assert {cash.findtext("./Envelope/NettingSetId"),
            physical.findtext("./Envelope/NettingSetId")} == {"CPTY_A"}
    for leg in physical.findall("./SwaptionData/LegData"):
        rule = leg.find("ScheduleData/Rules")
        for key, value in (("StartDate", "2016-02-10"), ("EndDate", "2016-08-10"),
                           ("Tenor", "3M")):
            rule.find(key).text = value
    option = physical.find("./SwaptionData/OptionData")
    option.findall("./ExerciseDates/ExerciseDate")[1].text = "2016-05-10"
    fees = ET.SubElement(option, "ExerciseFees")
    ET.SubElement(fees, "ExerciseFee").text = "1100"
    for key, value in (("ExerciseFeeSettlementPeriod", "62D"),
                       ("ExerciseFeeSettlementCalendar", "TARGET"),
                       ("ExerciseFeeSettlementConvention", "Following")):
        ET.SubElement(option, key).text = value
    native = _stage(original_sources, tmp_path / "native", "swaption", (cash, physical),
                    analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
    entry = native / "Input/ore.xml"
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
    ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
    # The source holiday overrides begin in 2019, after this witness's last
    # closeout. Omit the file so the same case can also exercise the Python API.
    setup = tree.find("Setup")
    setup.remove(setup.find("Parameter[@name='calendarAdjustment']"))
    if opening_vm is not None:
        ET.SubElement(xva, "Parameter", name="collateralBalancesFile").text = "opening.xml"
        balances = ET.Element("CollateralBalances")
        balance = ET.SubElement(balances, "CollateralBalance")
        for field, value in (("NettingSetId", "CPTY_A"), ("Currency", "EUR"),
                             ("InitialMargin", "0"), ("VariationMargin", str(opening_vm))):
            ET.SubElement(balance, field).text = value
        ET.ElementTree(balances).write(native / "Input/opening.xml")
    tree.write(entry)
    sim = ET.parse(native / "Input/simulation.xml")
    params = sim.find("./Parameters")
    params.find("Grid").text = "3D,7D,13D,14D,1M,3M,98D,6M,1Y"
    params.find("Samples").text = "8"
    ET.SubElement(params, "CloseOutLag").text = "1W"
    ET.SubElement(params, "MporMode").text = "ActualDate"
    sim.write(native / "Input/simulation.xml")
    csa = ET.parse(native / "Input/netting.xml")
    active = csa.find("./NettingSet[NettingSetId='CPTY_A']")
    active.find("ActiveCSAFlag").text = "true"
    active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
    active.find("CSADetails/ThresholdReceive").text = "1000"
    csa.write(native / "Input/netting.xml")
    hashes = _raw_hashes(native)
    shutil.copytree(tmp_path / "native", tmp_path / "ingot")
    ingot = tmp_path / "ingot/Examples/Case"
    assert hashes == _raw_hashes(ingot)
    expected = _execute(native, native=True)
    assert expected.returncode == 0 and (native / "Output/xva.csv").is_file(), (
        expected.stdout + expected.stderr)
    native_cva = float(_rows(native, "xva.csv", ("#TradeId", "NettingSetId"))[
                       ("", "CPTY_A")]["CVA"])
    assert native_cva == 123.99
    with (native / "Output/flows.csv").open() as stream:
        flows = tuple(csv.DictReader(stream))
    assert any(row["#TradeId"] == "CashLong" and row["Amount"] == "125000.0000"
               and row["PayDate"] == "2016-02-18" for row in flows)
    assert any(row["#TradeId"] == "PhysicalShort" and row["Amount"] == "1100.0000"
               and row["PayDate"] == "2016-05-10" for row in flows)
    actual = _execute(ingot)
    assert actual.returncode == 0 and (ingot / "Output/xva.csv").is_file(), (
        actual.stdout + actual.stderr)
    assert hashes == _raw_hashes(native) == _raw_hashes(ingot)

    from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
        build_observation_exercise_exposure,
    )
    from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_closeout import (
        recorded_mixed_bermudan_closeout_inputs,
    )
    exposure = build_observation_exercise_exposure(ingot / "Input/ore.xml")
    assert exposure.active_csa is not None
    mixed = recorded_mixed_bermudan_closeout_inputs(exposure, netting_set="CPTY_A")
    payments = mixed.payments
    from ingot.exposure import NettingAssignments
    with pytest.raises(ValueError, match="fully represented source netting set"):
        recorded_mixed_bermudan_closeout_inputs(
            replace(exposure, complete_netting_sets=()), netting_set="CPTY_A")
    with pytest.raises(ValueError, match="exactly one recorded cash or physical"):
        recorded_mixed_bermudan_closeout_inputs(
            replace(exposure, assignments=NettingAssignments(
                ("CashLong", "PhysicalShort", "Unrelated"), ("CPTY_A",) * 3)),
            netting_set="CPTY_A")
    decoded_ids = tuple(tuple(json.loads(value)) for value in payments.payment_ids)
    assert len(decoded_ids) == len(set(decoded_ids)) == 6
    assert sum(tid == "CashLong" for tid, _ in decoded_ids) == 1
    assert sum(tid == "PhysicalShort" for tid, _ in decoded_ids) == 5
    cash_index = decoded_ids.index(("CashLong", "cash"))
    assert payments.payment_dates[cash_index] == date(2016, 2, 18)
    np.testing.assert_array_equal(payments.amounts[cash_index], [125000.] * 8)
    physical_entries = {(kind, day): np.asarray(amounts) for tid, kind, day, amounts in (
        (json.loads(key)[0], json.loads(key)[1], payment_day, amount)
        for key, payment_day, amount in zip(payments.payment_ids, payments.payment_dates,
                                             payments.amounts, strict=True)
        if json.loads(key)[0] == "PhysicalShort")}
    assert set(physical_entries) == {
        ("coupon/0/0", date(2016, 5, 10)), ("coupon/0/1", date(2016, 8, 10)),
        ("coupon/1/0", date(2016, 5, 10)), ("coupon/1/1", date(2016, 8, 10)),
        ("fee", date(2016, 5, 10)),
    }
    np.testing.assert_array_equal(physical_entries["fee", date(2016, 5, 10)], [1100.] * 8)
    for sequence, (pay_date, accrual_days) in enumerate(((date(2016, 5, 10), 90),
                                                          (date(2016, 8, 10), 92))):
        np.testing.assert_allclose(physical_entries[f"coupon/0/{sequence}", pay_date],
                                   -10_000_000 * .02 * accrual_days / 366,
                                   atol=1e-10, rtol=0)

    # Independent floating coupons from native scenario data, not INGOT marks.
    transport = (native / "Output/scenariodata.csv.gz").read_bytes()
    if transport.startswith(b"\x1f\x8b"):
        transport = gzip.decompress(transport)
    header, values = transport.decode().split("#date,sample,key,value\n", 1)
    keys = [line for line in header.splitlines() if line.startswith(("# 0,", "# 1,", "# 2,"))]
    fixing_key = keys.index("# 0,EUR-EURIBOR-3M")
    records = {(int(day), int(path), int(key)): float(value)
               for day, path, key, value in csv.reader(values.splitlines())}
    closeout_pairs = dict(exposure.source.calibrated_run.generated_paths.closeout_grid
                          .valuation_to_close_out)
    for sequence, (update, pay_date, days) in enumerate((
        (date(2016, 2, 12), date(2016, 5, 10), 90),
        (date(2016, 5, 13), date(2016, 8, 10), 92),
    )):
        native_row = tuple(closeout_pairs).index(update) + 1
        expected_amount = [10_000_000 * days / 360 * records[native_row, path, fixing_key]
                           for path in range(8)]
        np.testing.assert_allclose(physical_entries[f"coupon/1/{sequence}", pay_date],
                                   expected_amount, atol=3e-8, rtol=0)

    for report in ("npv.csv", "flows.csv", "rawcube.csv", "netcube.csv",
                   "exposure_nettingset_CPTY_A.csv", "exposure_trade_CashLong.csv",
                   "exposure_trade_PhysicalShort.csv", "xva.csv",
                   "colva_nettingset_CPTY_A.csv", "cva_sensitivity_nettingset_CPTY_A.csv"):
        native_path, ingot_path = native / "Output" / report, ingot / "Output" / report
        assert native_path.read_bytes() == ingot_path.read_bytes(), report
    native_raw = _rows(native, "rawcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    native_net = _rows(native, "netcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    assert native_net
    assert {row["#Id"] for row in native_net.values()} == {"CPTY_A"}
    for key, row in native_raw.items():
        if key[0] == "CashLong" and row["Date"] == "2016-02-12" and key[3] == "1":
            assert float(row["Value"]) == 0.
    may6_to_closeout = closeout_pairs[date(2016, 5, 6)]
    assert may6_to_closeout == date(2016, 5, 13)
    physical_closeout = [(key, row) for key, row in native_raw.items()
                         if key[0] == "PhysicalShort" and row["Date"] == "2016-05-06"
                         and key[3] == "1"]
    assert len(physical_closeout) == 8
    for key, row in physical_closeout:
        sample = int(key[2]) - 1
        candidate_mark = exposure.marks["PhysicalShort"][exposure.dates.index(may6_to_closeout), sample]
        assert float(np.float32(candidate_mark)) == pytest.approx(float(row["Value"]), rel=0, abs=.000051)
    assert all(row["NettingSet"] == "" for row in native_net.values())
    if opening_vm is not None:
        first = next(iter(_rows(native, "exposure_nettingset_CPTY_A.csv", ("Date",)).values()))
        opening_npv = float(first["ExpectedCollateral"])
        assert float(first["EPE"]) == pytest.approx(max(opening_npv - opening_vm, 0.), rel=0, abs=.02)
        assert float(first["ENE"]) == pytest.approx(max(opening_vm - opening_npv, 0.), rel=0, abs=.02)
        assert exposure.source_sha256["collateralBalancesFile"] == hashes["Examples/Case/Input/opening.xml"]

        # Reject unsupported IM and preserve the entire previous report generation.
        output = ingot / "Output"
        previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
        opening = ingot / "Input/opening.xml"
        opening.write_bytes(opening.read_bytes().replace(b"<InitialMargin>0", b"<InitialMargin>1"))
        rejected = subprocess.run([sys.executable, "-m", "ingot", "Input/ore.xml"], cwd=ingot,
                                  env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                                  capture_output=True, text=True, timeout=150)
        assert rejected.returncode == 255 and "finite VM and zero IM" in rejected.stdout
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous


def test_reversed_cash_mixed_net_alternate_fixing_grid_and_missing_fix_guard(
    original_sources, tmp_path,
):
    """A reversed cash leg works on the alternate grid, but missing fixings fail closed."""
    source = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    cash = _exercised(source.find("Trade[@id='BermudanSwaptionCash']"),
                      "CashShort", position="Short", lag=10)
    physical = _exercised(source.find("Trade[@id='BermudanSwaptionPhysical']"),
                          "PhysicalShort", position="Short")
    for leg in physical.findall("./SwaptionData/LegData"):
        rule = leg.find("ScheduleData/Rules")
        for key, value in (("StartDate", "2016-02-10"), ("EndDate", "2016-08-10"),
                           ("Tenor", "3M")):
            rule.find(key).text = value
    option = physical.find("./SwaptionData/OptionData")
    option.findall("./ExerciseDates/ExerciseDate")[1].text = "2016-05-10"
    fees = ET.SubElement(option, "ExerciseFees")
    ET.SubElement(fees, "ExerciseFee").text = "1100"
    for key, value in (("ExerciseFeeSettlementPeriod", "62D"),
                       ("ExerciseFeeSettlementCalendar", "TARGET"),
                       ("ExerciseFeeSettlementConvention", "Following")):
        ET.SubElement(option, key).text = value
    native = _stage(original_sources, tmp_path / "native", "swaption", (cash, physical),
                    analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
    entry = native / "Input/ore.xml"
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
    ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
    tree.write(entry)
    sim = ET.parse(native / "Input/simulation.xml")
    params = sim.find("./Parameters")
    params.find("Grid").text = "3D,7D,13D,14D,1M,3M,6M,1Y"  # no May-13 fixing publication
    params.find("Samples").text = "8"
    ET.SubElement(params, "CloseOutLag").text = "1W"
    ET.SubElement(params, "MporMode").text = "ActualDate"
    sim.write(native / "Input/simulation.xml")
    csa = ET.parse(native / "Input/netting.xml")
    active = csa.find("./NettingSet[NettingSetId='CPTY_A']")
    active.find("ActiveCSAFlag").text = "true"
    active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
    active.find("CSADetails/ThresholdReceive").text = "1000"
    csa.write(native / "Input/netting.xml")
    hashes = _raw_hashes(native)
    shutil.copytree(tmp_path / "native", tmp_path / "ingot")
    ingot = tmp_path / "ingot/Examples/Case"
    assert hashes == _raw_hashes(ingot)
    expected = _execute(native, native=True)
    assert expected.returncode == 0 and (native / "Output/xva.csv").is_file(), (
        expected.stdout + expected.stderr)
    with (native / "Output/flows.csv").open() as stream:
        flows = tuple(csv.DictReader(stream))
    assert any(row["#TradeId"] == "CashShort" and row["Amount"] == "-125000.0000"
               and row["PayDate"] == "2016-02-18" for row in flows)
    assert sum(row["#TradeId"] == "PhysicalShort" for row in flows) == 5
    actual = _execute(ingot)
    assert actual.returncode == 0 and (ingot / "Output/xva.csv").is_file(), (
        actual.stdout + actual.stderr)
    assert hashes == _raw_hashes(native) == _raw_hashes(ingot)
    for report in ("npv.csv", "flows.csv", "rawcube.csv", "netcube.csv",
                   "exposure_nettingset_CPTY_A.csv", "xva.csv"):
        assert (native / "Output" / report).read_bytes() == (ingot / "Output" / report).read_bytes()
    from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
        build_observation_exercise_exposure,
    )
    from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_closeout import (
        recorded_mixed_bermudan_closeout_inputs,
    )
    exposure = build_observation_exercise_exposure(ingot / "Input/ore.xml")
    payments = recorded_mixed_bermudan_closeout_inputs(
        exposure, netting_set="CPTY_A").payments
    decoded_ids = tuple(tuple(json.loads(value)) for value in payments.payment_ids)
    cash_idx = decoded_ids.index(("CashShort", "cash"))
    assert payments.payment_dates[cash_idx] == date(2016, 2, 18)
    np.testing.assert_array_equal(payments.amounts[cash_idx], [-125000.] * 8)
    assert sum(tid == "PhysicalShort" for tid, _ in decoded_ids) == 5

    # Remove the earlier 3M fixing row while leaving this case's other terms
    # untouched: the physical payment ledger must not invent an exact fixing.
    sim_without_fixing = ET.parse(ingot / "Input/simulation.xml")
    grid = sim_without_fixing.find("./Parameters/Grid")
    grid.text = grid.text.replace("3M,", "")
    sim_without_fixing.write(ingot / "Input/simulation.xml")
    with pytest.raises(ValueError, match="exact fixing rows"):
        build_observation_exercise_exposure(ingot / "Input/ore.xml")


@pytest.mark.parametrize("publish_next_fixing", (False, True))
def test_recorded_physical_bermudan_crosses_coupon_and_fee_under_active_csa(
    original_sources, tmp_path, publish_next_fixing,
):
    root = ET.parse(original_sources / "Exposure/Input/portfolio_swaption.xml").getroot()
    source_trade = root.find("Trade[@id='BermudanSwaptionPhysical']")
    trade = _exercised(source_trade, "PhysicalShort", position="Short")
    for leg in trade.findall("./SwaptionData/LegData"):
        rule = leg.find("./ScheduleData/Rules")
        for key, value in (("StartDate", "2016-02-10"), ("EndDate", "2016-08-10"), ("Tenor", "3M")):
            rule.find(key).text = value
    option = trade.find("./SwaptionData/OptionData")
    option.findall("./ExerciseDates/ExerciseDate")[1].text = "2016-05-10"
    fees = ET.SubElement(option, "ExerciseFees")
    ET.SubElement(fees, "ExerciseFee").text = "1100"
    for key, value in (("ExerciseFeeSettlementPeriod", "62D"), ("ExerciseFeeSettlementCalendar", "TARGET"),
                       ("ExerciseFeeSettlementConvention", "Following")):
        ET.SubElement(option, key).text = value
    native = _stage(original_sources, tmp_path / "native", "swaption", (trade,),
                    analytics=("npv", "cashflow", "simulation", "xva"), seed=271)
    config = native / "Input/ore.xml"
    tree = ET.parse(config)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="calculationType").text = "NoLag"
    ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = "BothPay"
    tree.write(config)
    sim = native / "Input/simulation.xml"
    tree = ET.parse(sim)
    params = tree.find("./Parameters")
    params.find("Grid").text = ("3D,7D,13D,14D,1M,3M,98D,6M,1Y" if publish_next_fixing
                               else "3D,7D,13D,14D,1M,3M,6M,1Y")
    params.find("Samples").text = "8"
    ET.SubElement(params, "CloseOutLag").text = "1W"
    ET.SubElement(params, "MporMode").text = "ActualDate"
    tree.write(sim)
    csa = native / "Input/netting.xml"
    tree = ET.parse(csa)
    active = tree.find("./NettingSet[NettingSetId='CPTY_A']")
    active.find("ActiveCSAFlag").text = "true"
    active.find("CSADetails/MarginPeriodOfRisk").text = "1W"
    active.find("CSADetails/ThresholdReceive").text = "1000"
    tree.write(csa)
    shutil.copytree(tmp_path / "native", tmp_path / "ingot")
    ingot = tmp_path / "ingot/Examples/Case"
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(ingot)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(ingot)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
        build_observation_exercise_exposure,
    )
    from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_closeout import (
        _recorded_bermudan_closeout_inputs, recorded_cash_bermudan_closeout_inputs,
    )
    result = build_observation_exercise_exposure(ingot / "Input/ore.xml")
    bundle = _recorded_bermudan_closeout_inputs(result, netting_set="CPTY_A", physical=True)
    with pytest.raises(ValueError, match="cash-settled Bermudans"):
        recorded_cash_bermudan_closeout_inputs(result, netting_set="CPTY_A")
    payments = bundle.payments
    assert len(payments.payment_ids) == 5     # two fixed, two floating, one exercise fee
    assert payments.identity == result.numeraires.identity
    pair = dict(result.source.calibrated_run.generated_paths.closeout_grid.valuation_to_close_out)
    default, payment, next_payment = date(2016, 5, 6), date(2016, 5, 10), date(2016, 8, 10)
    assert default < payment < pair[default] < next_payment
    assert pair[default] == date(2016, 5, 13)
    assert (pair[default] in pair) == publish_next_fixing
    ledger = {(json.loads(key)[1], day): np.asarray(amounts) for key, day, amounts in zip(
        payments.payment_ids, payments.payment_dates, payments.amounts, strict=True)}
    np.testing.assert_array_equal(ledger.pop(("fee", payment)), [1100.] * 8)
    for sequence, (pay_date, accrual_days) in enumerate(((payment, 90), (next_payment, 92))):
        fixed_amount = -10_000_000 * .02 * accrual_days / 366
        np.testing.assert_allclose(ledger.pop((f"coupon/0/{sequence}", pay_date)), fixed_amount,
                                   atol=1e-10, rtol=0)

    # Independent native realised next-update fixings, not the INGOT marks: short
    # receives the floating coupon, so signed amount is nominal × actual accrual × fixing.
    native_aggr = (native / "Output/scenariodata.csv.gz").read_bytes()
    if native_aggr.startswith(b"\x1f\x8b"):
        native_aggr = gzip.decompress(native_aggr)
    header, values = native_aggr.decode().split("#date,sample,key,value\n", 1)
    keys = [line for line in header.splitlines() if line.startswith(("# 0,", "# 1,", "# 2,"))]
    floating_index = keys.index("# 0,EUR-EURIBOR-3M")
    records = {(int(day), int(path), int(key)): float(value)
               for day, path, key, value in csv.reader(values.splitlines())}
    for sequence, (update_date, pay_date, accrual_days) in enumerate((
        (date(2016, 2, 12), payment, 90), (date(2016, 5, 13), next_payment, 92),
    )):
        observed_coupon = ledger.pop((f"coupon/1/{sequence}", pay_date))
        if update_date not in pair:
            # Valued by native at an auxiliary closeout-only date; ASD has
            # no index fixing entry there. The paired variant exposes the
            # same type of next update to the independent amount oracle.
            assert not publish_next_fixing and update_date == pair[default]
            continue
        native_row = tuple(pair).index(update_date) + 1
        independently_valued = [10_000_000 * accrual_days / 360 * records[native_row, path, floating_index]
                                 for path in range(8)]
        np.testing.assert_allclose(observed_coupon,
                                   independently_valued, atol=3e-8, rtol=0)
    assert not ledger
    headers = ("xva.csv", "rawcube.csv", "netcube.csv", "exposure_nettingset_CPTY_A.csv",
               "exposure_trade_PhysicalShort.csv", "colva_nettingset_CPTY_A.csv",
               "cva_sensitivity_nettingset_CPTY_A.csv", "flows.csv", "npv.csv")
    for name in headers:
        assert (ingot / "Output" / name).read_bytes() == (native / "Output" / name).read_bytes(), name
    assert _rows(native, "xva.csv", ("#TradeId", "NettingSetId"))[("", "CPTY_A")]["CVA"] == (
        "124.08" if publish_next_fixing else "133.10")
    assert _raw_hashes(native) == _raw_hashes(ingot) == hashes

    # A native scenario generator may backfill an omitted index fixing. This
    # signed-ledger slice must not pretend to have captured an exact payment.
    if not publish_next_fixing:
        return
    no_fixing = ET.parse(ingot / "Input/simulation.xml")
    grid = no_fixing.find("./Parameters/Grid")
    grid.text = grid.text.replace("3M,", "")
    no_fixing.write(ingot / "Input/simulation.xml")
    with pytest.raises(ValueError, match="exact fixing rows"):
        build_observation_exercise_exposure(ingot / "Input/ore.xml")
