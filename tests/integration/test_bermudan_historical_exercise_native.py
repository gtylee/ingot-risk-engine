"""Native ORE cash/physical Bermudan ExerciseData lifecycle acceptance.

Opt in with INGOT_HISTORICAL_EXERCISE_NATIVE=1, an ORE executable path, and
the original Examples root. The test runs a disposable, minimally rebased
copy of the original source portfolio; the reference checkout is read-only.
"""
from __future__ import annotations

import csv
from datetime import date
import math
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.ore_exercise import (
    historical_exercise_settlement,
    resolve_ore_exercise_terms,
)
from ingot.lifecycle import (
    CashflowId,
    PathObservation,
    advance,
    compile_lifecycle,
    initial_state,
)
from ingot.scenario_identity import ScenarioIdentity


ASOF = date(2016, 2, 5)
EXERCISE = date(2016, 2, 4)
PAYMENT = date(2016, 2, 18)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.skipif(os.environ.get("INGOT_HISTORICAL_EXERCISE_NATIVE") != "1",
                    reason="set INGOT_HISTORICAL_EXERCISE_NATIVE=1 for native ORE acceptance")
def test_source_historical_bermudan_cash_and_physical_exercise(tmp_path: Path):
    examples = Path(os.environ["INGOT_HISTORICAL_EXERCISE_EXAMPLES"])
    ore_executable = Path(os.environ["INGOT_ORE_EXECUTABLE"])
    assert (examples / "Exposure/Input/ore_swaption.xml").is_file()
    assert ore_executable.is_file()

    target = tmp_path / "Examples"
    shutil.copytree(examples / "Input", target / "Input")
    shutil.copytree(examples / "Exposure/Input", target / "Exposure/Input")
    entrypoint = target / "Exposure/Input/ore_swaption.xml"
    entry_tree = ET.parse(entrypoint)
    entry = entry_tree.getroot()
    entry.find('./Setup/Parameter[@name="portfolioFile"]').text = "portfolio_swaption.xml"
    for analytic in entry.findall("./Analytics/Analytic"):
        kind = analytic.get("type")
        active = analytic.find('./Parameter[@name="active"]')
        active.text = "Y" if kind in {"npv", "cashflow"} else "N"
        if kind == "npv":
            for parameter in list(analytic.findall("./Parameter")):
                if parameter.get("name") not in {"active", "outputFileName", "baseCurrency"}:
                    analytic.remove(parameter)
    entry_tree.write(entrypoint, encoding="utf-8", xml_declaration=True)

    portfolio = target / "Exposure/Input/portfolio_swaption.xml"
    portfolio_tree = ET.parse(examples / "Exposure/Input/portfolio_swaption.xml")
    root = portfolio_tree.getroot()
    for trade_id, price in (("BermudanSwaptionCash", "125000.00"),
                            ("BermudanSwaptionPhysical", None)):
        trade = root.find(f'./Trade[@id="{trade_id}"]')
        option = trade.find("./SwaptionData/OptionData")
        exercise_dates = option.find("./ExerciseDates")
        for node in list(exercise_dates):
            exercise_dates.remove(node)
        for year in range(2016, 2021):
            ET.SubElement(exercise_dates, "ExerciseDate").text = f"{year}-02-04"
        history = ET.SubElement(option, "ExerciseData")
        ET.SubElement(history, "Date").text = EXERCISE.isoformat()
        if price is not None:
            ET.SubElement(history, "Price").text = price
        if trade_id == "BermudanSwaptionCash":
            rules = ET.SubElement(ET.SubElement(option, "PaymentData"), "Rules")
            ET.SubElement(rules, "Lag").text = "10"
            ET.SubElement(rules, "Calendar").text = "TARGET"
            ET.SubElement(rules, "Convention").text = "Following"
            ET.SubElement(rules, "RelativeTo").text = "Exercise"
        for leg in trade.findall("./SwaptionData/LegData"):
            schedule = leg.find("./ScheduleData/Rules")
            schedule.find("StartDate").text = "2016-03-01"
            schedule.find("EndDate").text = "2026-03-01"
    portfolio_tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    run = subprocess.run(
        [str(ore_executable), "Input/ore_swaption.xml"],
        cwd=target / "Exposure", capture_output=True, text=True, timeout=180,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    output = target / "Exposure/Output/swaption"
    npv_rows, flow_rows = _rows(output / "npv.csv"), _rows(output / "flows.csv")
    npvs = {row["#TradeId"]: row for row in npv_rows}
    assert len(npv_rows) == 13

    cash_option = root.find('./Trade[@id="BermudanSwaptionCash"]/SwaptionData/OptionData')
    physical_option = root.find('./Trade[@id="BermudanSwaptionPhysical"]/SwaptionData/OptionData')
    calendar_resolver = lambda name: ql.TARGET() if name == "TARGET" else None
    cash_terms = resolve_ore_exercise_terms(cash_option, asof=ASOF,
                                            calendar_resolver=calendar_resolver)
    physical_terms = resolve_ore_exercise_terms(physical_option, asof=ASOF,
                                                calendar_resolver=calendar_resolver)
    assert cash_terms.historical_exercise.recorded_date == EXERCISE
    assert cash_terms.historical_exercise.matched_exercise_date == EXERCISE
    assert physical_terms.historical_exercise.recorded_date == EXERCISE
    assert physical_terms.historical_exercise.cash_amount is None

    obligation = historical_exercise_settlement(
        cash_terms, cashflow_id=CashflowId("BermudanSwaptionCash", 0, 0),
        netting_set="CPTY_A", currency="EUR", long_position=True,
    )
    assert obligation.payment_date == PAYMENT
    assert obligation.signed_amount == 125000.
    plan = compile_lifecycle((), ASOF, exercise_settlements=(obligation,))
    identity = ScenarioIdentity("bermudan-history-native", "EUR", "EUR", "NPV",
                                ASOF, "Actual/365 Fixed", (0,))
    state = initial_state(plan, identity, 0)
    state = advance(plan, state, PathObservation(ASOF))
    assert state.remaining_cashflow_ids == (obligation.cashflow_id,)
    state = advance(plan, state, PathObservation(PAYMENT))
    assert state.remaining_cashflow_ids == ()
    assert len(state.paid_ledger) == 1
    paid = state.paid_ledger[0]

    native_cash = [row for row in flow_rows if row["#TradeId"] == "BermudanSwaptionCash"]
    assert len(native_cash) == 1
    cash = native_cash[0]
    assert (paid.cashflow_id.trade_id, paid.payment_date.isoformat(), paid.netting_set,
            paid.currency, paid.signed_amount) == (
        cash["#TradeId"], cash["PayDate"], "CPTY_A", cash["Currency"],
        float(cash["Amount"]),
    )
    assert cash["PayDate"] == PAYMENT.isoformat()
    assert npvs["BermudanSwaptionCash"]["Maturity"] == cash["PayDate"]
    assert round(float(cash["PresentValue"]), 6) == float(npvs["BermudanSwaptionCash"]["NPV"])

    native_physical = [row for row in flow_rows if row["#TradeId"] == "BermudanSwaptionPhysical"]
    assert len(native_physical) == 50
    physical_maturity = max(row["PayDate"] for row in native_physical)
    assert physical_maturity == "2026-03-02"
    assert npvs["BermudanSwaptionPhysical"]["Maturity"] == physical_maturity
    physical_pv = math.fsum(float(row["PresentValue"]) for row in native_physical)
    assert round(physical_pv, 6) == float(npvs["BermudanSwaptionPhysical"]["NPV"])
