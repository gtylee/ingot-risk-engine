"""Fresh native parity for recorded Bermudan exercise, not future exercise."""
from copy import deepcopy
from datetime import date
from xml.etree import ElementTree as ET
import os
import shutil

import numpy as np
import pytest

from .cases import _execute, _raw_hashes, _rows, _stage, original_sources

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
