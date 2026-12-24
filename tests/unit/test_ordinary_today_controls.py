"""Price the ordinary valuation-date coupon only when the ORE policy includes it."""
from pathlib import Path
import csv
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest


def _case(tmp_path):
    inputs = tmp_path / "Input"
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "minimal_eur_swap" / "Input"
    shutil.copytree(fixture, inputs)
    portfolio = inputs / "portfolio_swap.xml"
    tree = ET.parse(portfolio)
    swap = tree.find("Trade/SwapData")
    swap.remove(swap[1])  # One fixed leg is already supported by ordinary pricing.
    dates = swap.find("LegData/ScheduleData/Rules")
    dates.find("StartDate").text = "20140205"
    dates.find("EndDate").text = "20180205"
    tree.write(portfolio, encoding="utf-8", xml_declaration=True)
    return inputs / "ore.xml"


def _run(ore_xml, options):
    tree = ET.parse(ore_xml)
    setup = tree.find("Setup")
    for item in list(setup):
        if item.get("name") in {"includeTodaysCashFlows", "includeReferenceDateEvents"}:
            setup.remove(item)
    for key, value in options.items():
        ET.SubElement(setup, "Parameter", name=key).text = value
    tree.write(ore_xml, encoding="utf-8", xml_declaration=True)
    return subprocess.run([sys.executable, "-m", "ingot", "Input/ore.xml"],
                          cwd=ore_xml.parent.parent, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("options", (
    {"includeTodaysCashFlows": "Y"},
    {"includeReferenceDateEvents": "true"},
    {"includeReferenceDateEvents": "N", "includeTodaysCashFlows": "Y"},
))
def test_same_day_policies_price_the_fixed_coupon_and_publish_it(tmp_path, options):
    ore_xml = _case(tmp_path)
    initial = _run(ore_xml, {})
    assert initial.returncode == 0, initial.stdout + initial.stderr
    reports = tuple(tmp_path / "Output" / name for name in ("npv.csv", "flows.csv", "log.txt"))
    baseline = tuple(path.read_bytes() for path in reports)

    # The native default and the explicit today=N override both exclude the
    # valuation-date payment. Either flag enabled alone includes it in ORE.
    rows = list(csv.DictReader(baseline[0].decode().removeprefix("#").splitlines()))
    assert float(rows[0]["NPV"]) == pytest.approx(413772.935558, abs=5e-7, rel=0)
    assert len(baseline[1].splitlines()) == 3
    included = _run(ore_xml, options)
    assert included.returncode == 0, included.stdout + included.stderr
    npv, flows = (list(csv.DictReader(path.read_text().removeprefix("#").splitlines())) for path in reports[:2])
    assert float(npv[0]["NPV"]) == pytest.approx(626689.602225, abs=5e-7, rel=0)
    assert len(flows) == 3
    (today,) = (row for row in flows if row["PayDate"] == "2016-02-05")
    assert today["CashflowNo"] == "2"
    assert float(today["DiscountFactor"]) == 1.
    assert float(today["PresentValue"]) == pytest.approx(212916.6666666671, abs=1e-8, rel=0)


def test_malformed_same_day_setting_keeps_the_previous_generation(tmp_path):
    ore_xml = _case(tmp_path)
    initial = _run(ore_xml, {})
    assert initial.returncode == 0, initial.stdout + initial.stderr
    reports = tuple(tmp_path / "Output" / name for name in ("npv.csv", "flows.csv", "log.txt"))
    baseline = tuple(path.read_bytes() for path in reports)
    unsupported = _run(ore_xml, {"includeTodaysCashFlows": "yes"})
    assert unsupported.returncode == 255
    assert "Setup/includeTodaysCashFlows must be an ORE boolean" in unsupported.stdout
    assert baseline == tuple(path.read_bytes() for path in reports)


def test_explicit_ex_payment_overrides_reference_date_setting_for_swaps(tmp_path):
    ore_xml = _case(tmp_path)
    initial = _run(ore_xml, {})
    assert initial.returncode == 0, initial.stdout + initial.stderr
    reports = tuple(tmp_path / "Output" / name for name in ("npv.csv", "flows.csv"))
    baseline = tuple(path.read_bytes() for path in reports)
    explicit = _run(ore_xml, {"includeReferenceDateEvents": "Y", "includeTodaysCashFlows": "N"})
    assert explicit.returncode == 0, explicit.stdout + explicit.stderr
    assert baseline == tuple(path.read_bytes() for path in reports)
