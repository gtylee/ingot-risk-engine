"""Ordinary ORE swap reports are ex-payment in both coupon modes."""

import csv
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.engine import run
from ingot.errors import UnsupportedInputError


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
