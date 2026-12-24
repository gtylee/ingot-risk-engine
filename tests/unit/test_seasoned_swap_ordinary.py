"""Ordinary ORE swap reports are ex-payment in both coupon modes."""

import csv
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.engine import run
from ingot.errors import UnsupportedInputError
from ingot.cli import main


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"


def seasoned_case(tmp_path, *, indexed):
    inputs = tmp_path / "Input"
    shutil.copytree(FIXTURE, inputs)
    ore = inputs / "ore.xml"
    config = ET.parse(ore)
    if indexed:
        ET.SubElement(config.find("./Setup"), "Parameter", name="useAtParCouponsTrades").text = "N"
    config.write(ore)
    portfolio = inputs / "portfolio_swap.xml"
    tree = ET.parse(portfolio)
    for schedule in tree.findall("./Trade/SwapData/LegData/ScheduleData/Rules"):
        schedule.find("StartDate").text = "20150205"
        schedule.find("EndDate").text = "20170205"
    tree.write(portfolio)
    fixings = inputs / "fixings_20160205.txt"
    # The very first unpaid coupon requires this fixing; deliberately omit
    # the histories required only by coupons that have already been paid.
    fixings.write_text("2016-02-03 EUR-EURIBOR-6M 0.027\n")
    return ore, fixings


@pytest.mark.parametrize("indexed", [False, True], ids=["default-at-par", "indexed"])
def test_seasoned_ordinary_swap_publishes_only_unpaid_flows(tmp_path, indexed):
    ore, _ = seasoned_case(tmp_path, indexed=indexed)
    result = run(ore)
    with (tmp_path / "Output/flows.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    assert [(row["LegNo"], row["CashflowNo"], row["PayDate"]) for row in rows] == [
        ("0", "2", "2017-02-06"),
        ("1", "3", "2016-08-05"),
        ("1", "4", "2017-02-06"),
    ]
    assert rows[1]["fixingDate"] == "2016-02-03"
    assert float(rows[1]["fixingValue"]) == pytest.approx(0.027)
    assert result.npvs["Swap_20y"] == sum(flow.present_value_base for flow in result.cashflows)


def test_seasoned_swap_requires_first_unpaid_fixing_and_preserves_reports(tmp_path):
    ore, fixings = seasoned_case(tmp_path, indexed=False)
    run(ore)
    reports = [tmp_path / "Output" / name for name in ("flows.csv", "npv.csv")]
    before = [report.read_bytes() for report in reports]

    fixings.write_text("")
    with pytest.raises(UnsupportedInputError, match=r"missing historical fixing .*2016-02-03"):
        run(ore)
    assert [report.read_bytes() for report in reports] == before


@pytest.mark.parametrize("npv_active", [True, False], ids=["npv-and-cashflow", "cashflow-only"])
def test_cashflow_include_past_is_report_only_and_requires_observed_history(
    tmp_path, capsys, npv_active,
):
    case = tmp_path / "Case"
    inputs = case / "Input"
    shutil.copytree(FIXTURE, inputs)
    ore = inputs / "ore.xml"
    ore_tree = ET.parse(ore)
    root = ore_tree.getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='active']").text = (
        "Y" if npv_active else "N")
    ore_tree.write(ore, encoding="utf-8", xml_declaration=True)

    portfolio = inputs / "portfolio_swap.xml"
    tree = ET.parse(portfolio)
    for schedule in tree.findall("./Trade/SwapData/LegData/ScheduleData/Rules"):
        schedule.find("StartDate").text = "20140205"
        schedule.find("EndDate").text = "20170205"
    tree.write(portfolio)
    fixings = inputs / "fixings_20160205.txt"
    fixings.write_text("2016-02-03 EUR-EURIBOR-6M 0.027\n")

    assert main([str(ore)]) == 0
    capsys.readouterr()
    output = case / "Output"
    base_flows = (output / "flows.csv").read_bytes()
    base_npv = (output / "npv.csv").read_bytes() if npv_active else None
    base_rows = list(csv.DictReader((output / "flows.csv").open()))

    # With no observed historical floating fixing, the native-proven behavior
    # is to omit that paid coupon. Historical fixed coupons remain reportable.
    cashflow = root.find("./Analytics/Analytic[@type='cashflow']")
    ET.SubElement(cashflow, "Parameter", name="includePastCashflows").text = "Y"
    ore_tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    capsys.readouterr()
    missing_fix_rows = list(csv.DictReader((output / "flows.csv").open()))
    assert [row for row in missing_fix_rows if row["PayDate"] < "2016-02-05"] == [
        row for row in missing_fix_rows
        if row["LegNo"] == "0" and row["CashflowNo"] == "1"
    ]
    # The historical report view also includes the as-of fixed coupon even
    # though today=N leaves it out of ordinary pricing.
    assert len(missing_fix_rows) == len(base_rows) + 2
    if npv_active:
        assert (output / "npv.csv").read_bytes() == base_npv
    assert {row["PayDate"] for row in missing_fix_rows if row["PayDate"] >= "2016-02-05"} == {
        row["PayDate"] for row in base_rows if row["PayDate"] >= "2016-02-05"} | {
            "2016-02-05"}

    # Adding the exact observed fixing emits the corresponding past float row;
    # no future priced row or NPV is changed.
    fixings.write_text(
        "2015-02-03 EUR-EURIBOR-6M 0.01\n2016-02-03 EUR-EURIBOR-6M 0.027\n")
    assert main([str(ore)]) == 0
    capsys.readouterr()
    rows = list(csv.DictReader((output / "flows.csv").open()))
    historical = [row for row in rows if row["PayDate"] < "2016-02-05"]
    assert [(row["LegNo"], row["CashflowNo"], row["PayDate"]) for row in historical] == [
        ("0", "1", "2015-02-05"), ("1", "3", "2015-08-05"),
    ]
    paid_fixed = historical[0]
    assert paid_fixed["fixingDate"] == "#N/A"
    assert paid_fixed["fixingValue"] == "#N/A"
    assert float(paid_fixed["DiscountFactor"]) == 0.0
    assert float(paid_fixed["PresentValue"]) == 0.0
    assert abs(float(paid_fixed["Amount"])) == pytest.approx(
        float(paid_fixed["Notional"]) * float(paid_fixed["Coupon"])
        * float(paid_fixed["Accrual"]), abs=5e-5)
    paid_float = historical[1]
    assert paid_float["fixingDate"] == "2015-02-03"
    assert float(paid_float["fixingValue"]) == pytest.approx(0.01)
    assert float(paid_float["DiscountFactor"]) == 0.0
    assert float(paid_float["PresentValue"]) == 0.0
    assert float(paid_float["PresentValue(Base)"]) == 0.0
    assert {(row["LegNo"], row["CashflowNo"], row["PayDate"]) for row in rows
            if row["PayDate"] >= "2016-02-05"} == {
        (row["LegNo"], row["CashflowNo"], row["PayDate"])
        for row in base_rows if row["PayDate"] >= "2016-02-05"} | {
            ("0", "2", "2016-02-05")}
    if npv_active:
        assert (output / "npv.csv").read_bytes() == base_npv
    else:
        assert not (output / "npv.csv").exists()
    assert base_flows != (output / "flows.csv").read_bytes()


def test_past_cashflow_view_includes_asof_rows_without_pricing_them(tmp_path, capsys):
    case = tmp_path / "Case"
    inputs = case / "Input"
    shutil.copytree(FIXTURE, inputs)
    ore = inputs / "ore.xml"
    tree = ET.parse(ore)
    root = tree.getroot()
    setup = root.find("./Setup")
    portfolio = inputs / "portfolio_swap.xml"
    portfolio_tree = ET.parse(portfolio)
    for schedule in portfolio_tree.findall("./Trade/SwapData/LegData/ScheduleData/Rules"):
        schedule.find("StartDate").text = "20140205"
        schedule.find("EndDate").text = "20170205"
    portfolio_tree.write(portfolio, encoding="utf-8", xml_declaration=True)
    (inputs / "fixings_20160205.txt").write_text(
        "2014-02-03 EUR-EURIBOR-6M 0.01\n"
        "2014-08-01 EUR-EURIBOR-6M 0.012\n"
        "2015-02-03 EUR-EURIBOR-6M 0.01\n"
        "2015-08-03 EUR-EURIBOR-6M 0.02\n"
        "2016-02-03 EUR-EURIBOR-6M 0.027\n")

    def set_setup(name, value):
        old = setup.find(f"Parameter[@name='{name}']")
        if old is not None:
            setup.remove(old)
        ET.SubElement(setup, "Parameter", name=name).text = value

    def read_reports():
        output = case / "Output"
        with (output / "flows.csv").open() as stream:
            flows = list(csv.DictReader(stream))
        npv = (output / "npv.csv").read_bytes()
        return flows, npv

    set_setup("includeTodaysCashFlows", "N")
    tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    capsys.readouterr()
    ordinary_today_n, npv_today_n = read_reports()

    cashflow = root.find("./Analytics/Analytic[@type='cashflow']")
    ET.SubElement(cashflow, "Parameter", name="includePastCashflows").text = "Y"
    tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    capsys.readouterr()
    past_today_n, past_npv_today_n = read_reports()
    assert past_npv_today_n == npv_today_n
    assert [(row["LegNo"], row["CashflowNo"]) for row in past_today_n] == [
        ("0", "1"), ("0", "2"), ("0", "3"),
        ("1", "1"), ("1", "2"), ("1", "3"),
        ("1", "4"), ("1", "5"), ("1", "6"),
    ]
    asof = [row for row in past_today_n if row["PayDate"] == "2016-02-05"]
    assert [(row["LegNo"], row["CashflowNo"]) for row in asof] == [("0", "2"), ("1", "4")]
    assert [float(row["DiscountFactor"]) for row in asof] == [1.0, 1.0]
    assert [float(row["PresentValue"]) for row in asof] == pytest.approx(
        [212916.666666667, -102222.222222222], abs=1e-8, rel=0)
    assert [float(row["AccruedAmount"]) for row in asof] == pytest.approx(
        [212916.666666667, -102222.222222222], abs=1e-8, rel=0)
    historical = [row for row in past_today_n if row["PayDate"] < "2016-02-05"]
    assert [(row["LegNo"], row["CashflowNo"], row["PayDate"]) for row in historical] == [
        ("0", "1", "2015-02-05"),
        ("1", "1", "2014-08-05"),
        ("1", "2", "2015-02-05"),
        ("1", "3", "2015-08-05"),
    ]
    assert all(float(row["DiscountFactor"]) == 0.0
               and float(row["PresentValue"]) == 0.0 for row in historical)
    assert len(ordinary_today_n) + len(historical) == len(past_today_n) - len(asof)

    set_setup("includeTodaysCashFlows", "Y")
    tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    capsys.readouterr()
    past_today_y, past_npv_today_y = read_reports()
    cashflow.remove(cashflow.find("Parameter[@name='includePastCashflows']"))
    tree.write(ore, encoding="utf-8", xml_declaration=True)
    assert main([str(ore)]) == 0
    capsys.readouterr()
    ordinary_today_y, npv_today_y = read_reports()
    assert past_npv_today_y == npv_today_y
    today_y_keys = {(row["LegNo"], row["CashflowNo"], row["PayDate"])
                    for row in past_today_y if row["PayDate"] >= "2016-02-05"}
    ordinary_today_y_keys = {(row["LegNo"], row["CashflowNo"], row["PayDate"])
                             for row in ordinary_today_y}
    assert today_y_keys == ordinary_today_y_keys
    assert len(ordinary_today_y) == len(ordinary_today_n) + len(asof)
