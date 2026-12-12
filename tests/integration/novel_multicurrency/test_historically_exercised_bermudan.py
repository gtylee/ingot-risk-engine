"""Fresh native parity for recorded Bermudan exercise, not future exercise."""
from copy import deepcopy
from datetime import date
from xml.etree import ElementTree as ET
import gzip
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
