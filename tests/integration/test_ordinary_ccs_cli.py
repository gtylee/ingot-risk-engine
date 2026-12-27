"""Run an unchanged ORE request and its upstream CCS portfolio through the CLI."""
import csv
from collections import Counter
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES

_ENTRY = Path(__file__).resolve().parents[1] / "fixtures/ordinary_ccs/ore.xml"
_PORTFOLIO = "portfolio_ccs.xml"
_EXPECTED_COUNTS = {"CCSwap": 104, "XCCY_Swap_EUR_USD": 42, "XCCY_Swap_EUR_USD_RESET": 80}


def _stage(case):
    examples = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_EXAMPLES))
    if (not (examples / "Exposure/Input" / _PORTFOLIO).is_file()
            and not os.environ.get("CI") and not os.environ.get("INGOT_ORE_EXAMPLES")):
        pytest.skip("pinned raw Exposure CCS inputs unavailable")
    inputs = case / "Input"
    inputs.mkdir(parents=True)
    entry = inputs / "ore.xml"
    shutil.copyfile(_ENTRY, entry)
    for name in ("market_20160205.txt", "fixings_20160205.txt", "curveconfig.xml",
                 "conventions.xml", "todaysmarket.xml", "pricingengine.xml"):
        shutil.copyfile(examples / "Input" / name, inputs / name)
    shutil.copyfile(examples / "Exposure/Input" / _PORTFOLIO, inputs / _PORTFOLIO)
    return entry


def _keyed(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(r["#TradeId"], r["LegNo"], r["CashflowNo"]): r for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def _run(case):
    return subprocess.run([sys.executable, "-m", "ingot", "Input/ore.xml"], cwd=case,
                          text=True, capture_output=True, timeout=90)


def test_standalone_ccs_uses_native_default_report_names_and_consumes_raw_inputs(tmp_path):
    candidate = tmp_path / "candidate"
    _stage(candidate)
    result = _run(candidate)
    assert result.returncode == 0, result.stdout + result.stderr
    output = candidate / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["capability"] == "ordinary_ccs_pricing"
    assert manifest["complete"] is True
    assert set(manifest["computed_report_files"]) == {"npv.csv", "cashflow.csv"}
    flows = _keyed(output / "cashflow.csv")
    assert Counter(k[0] for k in flows) == _EXPECTED_COUNTS
    assert {"Notional", "InterestProjected"} <= {row["FlowType"] for row in flows.values()}
    assert any(row["fixingDate"] != "#N/A" for row in flows.values())

    original = {path.name: path.read_bytes() for path in output.iterdir()}
    # Unowned loaders and analytic extensions must not replace prior reports.
    entry = candidate / "Input/ore.xml"
    for parent, name, value, diagnostic in (
        ("Setup", "marketDataLoaderInput", "other.bin", "marketDataLoaderInput"),
        ("./Analytics/Analytic[@type='npv']", "additionalResults", "Y", "NPV controls"),
        ("./Analytics/Analytic[@type='cashflow']", "includePastCashflows", "Y", "cashflow controls"),
    ):
        root = ET.parse(_ENTRY)
        ET.SubElement(root.find(parent), "Parameter", name=name).text = value
        root.write(entry)
        result = _run(candidate)
        assert result.returncode != 0
        assert diagnostic in result.stdout + result.stderr
        assert {path.name: path.read_bytes() for path in output.iterdir()} == original


def test_standalone_ccs_matches_native_oracle_by_cashflow_field(tmp_path):
    ore = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not ore:
        pytest.skip("set INGOT_STANDALONE_CCS_ORE_BIN to the pinned native ORE executable")
    native, candidate = (tmp_path / name for name in ("native", "candidate"))
    _stage(native)
    _stage(candidate)
    assert {p.name: p.read_bytes() for p in (native / "Input").iterdir()} == {
        p.name: p.read_bytes() for p in (candidate / "Input").iterdir()}
    subprocess.run([ore, "Input/ore.xml"], cwd=native, check=True, timeout=90)
    result = _run(candidate)
    assert result.returncode == 0, result.stdout + result.stderr
    a, b = native / "Output", candidate / "Output"
    assert (a / "npv.csv").read_bytes() == (b / "npv.csv").read_bytes()
    expected, actual = _keyed(a / "cashflow.csv"), _keyed(b / "cashflow.csv")
    assert expected.keys() == actual.keys()
    for key, oracle_row in expected.items():
        assert oracle_row.keys() == actual[key].keys()
        for field, value in oracle_row.items():
            got = actual[key][field]
            if field in {"PresentValue", "PresentValue(Base)"}:
                assert abs(Decimal(value) - Decimal(got)) <= Decimal("0.0000001"), (key, field)
            else:
                assert value == got, (key, field)


def test_standalone_ccs_dispatch_does_not_claim_simulation_or_xva(tmp_path):
    from ingot.adapters.original_cli_reports import select_original_cli_capability

    entry = _stage(tmp_path / "case")
    assert select_original_cli_capability(entry) == "ordinary_ccs_pricing"
    root = ET.parse(entry)
    analytics = root.find("Analytics")
    for name in ("xva", "simulation"):
        node = ET.SubElement(analytics, "Analytic", type=name)
        ET.SubElement(node, "Parameter", name="active").text = "Y"
        root.write(entry)
        expected = "exposure_ccs_original" if name == "simulation" else None
        assert select_original_cli_capability(entry) == expected
    for node in tuple(analytics):
        if node.get("type") != "xva":
            analytics.remove(node)
    root.write(entry)
    assert select_original_cli_capability(entry) is None
