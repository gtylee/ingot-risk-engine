"""Fail closed when the raw ORE run would include valuation-day payments."""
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


@pytest.mark.parametrize("options,diagnostic", (
    ({"includeTodaysCashFlows": "Y"}, "includeTodaysCashFlows=Y"),
    ({"includeReferenceDateEvents": "true"}, "includeReferenceDateEvents=Y"),
    ({"includeTodaysCashFlows": "yes"}, "includeTodaysCashFlows must be an ORE boolean"),
))
def test_unrepresented_same_day_options_keep_the_previous_generation(tmp_path, options, diagnostic):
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
    unsupported = _run(ore_xml, options)
    assert unsupported.returncode == 255
    assert f"Setup/{diagnostic}" in unsupported.stdout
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
