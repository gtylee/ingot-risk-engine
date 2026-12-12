"""Run genuine selected equity quote controls through the ordinary ORE CLI."""
from __future__ import annotations

import json
import os
import re
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_equity_calibration import EQUITY_CALIBRATION_FILENAME
from .cases import _execute, _named, _raw_hashes, _stage, _treasury, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="independent native ORE CLI comparison is opt-in")
_PREFIXES = (b"yieldCurve,SP5,", b"yieldCurve,Lufthansa,", b"eqVol,SP5,", b"eqVol,Lufthansa,")


def _rewrite(path, change):
    doc = ET.parse(path)
    change(doc.getroot())
    doc.write(path, encoding="utf-8")


def _patch_stock_case(case, control):
    def sim_patch(doc):
        doc.find("./Parameters/Samples").text = "8"
        if control == "no_consumers":
            model, market = doc.find("CrossAssetModel"), doc.find("Market")
            for owner, tags in ((model, ("Equities", "EquityModels")),
                                (market, ("Equities", "EquityVolatilities"))):
                for tag in tags:
                    owner.remove(owner.find(tag))
    _rewrite(case / "Input/simulation.xml", sim_patch)

    def adjust_diagnostic_entrypoint(doc):
        setup = doc.find("Setup")
        setup.find("Parameter[@name='continueOnError']").text = "true"
        # The disclosed original has no custom calendar overlay. The stock
        # cap/floor entrypoint also exercises unrelated adjusted holidays; do
        # not mix that separate convention into these equity quote controls.
        custom_calendars = setup.find("Parameter[@name='calendarAdjustment']")
        if custom_calendars is not None:
            setup.remove(custom_calendars)
    _rewrite(case / "Input/ore.xml", adjust_diagnostic_entrypoint)
    shared = case.parent / "Input"
    quotes = {
        "dividend": (b"EQUITY_DIVIDEND/RATE/SP5/USD/3M", b"0.0105"),
        "forward": (b"EQUITY_FWD/PRICE/Lufthansa/EUR/2016-06-16", b"12.77"),
        "missing": (b"EQUITY_OPTION/RATE_LNVOL/Lufthansa/EUR/2016-06-15/ATMF", None),
        "atm_bump": (b"EQUITY_OPTION/RATE_LNVOL/SP5/USD/6M/ATMF", b"0.2505"),
    }
    if control in quotes:
        key, new = quotes[control]
        raw = shared / "market_20160205.txt"
        p = rb"(?m)^20160205[ \t]+" + re.escape(key) + rb"[ \t]+[-+.eE0-9]+[^\S\r\n]*$"
        value = b"# removed exact quote for an adverse control" if new is None else b"20160205 "+key+b" "+new
        data, count = re.subn(p, value, raw.read_bytes())
        assert count == 1
        raw.write_bytes(data)

    if control == "grid":
        def enable_eq_report_grid(doc):
            equity = doc.find("./EquityVolatilities/EquityVolatility[CurveId='SP5']")
            report = ET.SubElement(equity, "Report")
            ET.SubElement(report, "ReportOnMoneynessGrid").text = "true"
            ET.SubElement(report, "Expiries").text = "1Y"
            ET.SubElement(report, "Moneyness").text = "0.90,1.00,1.10"
        _rewrite(shared / "curveconfig.xml", enable_eq_report_grid)

    if control == "physical_forecast":
        def change_physical_forecast(doc):
            doc.find("./EquityCurves/EquityCurve[CurveId='Lufthansa']/ForecastingCurve").text = "EUR6M"
        _rewrite(shared / "curveconfig.xml", change_physical_forecast)


@pytest.mark.parametrize(("control", "status", "count"), (
    ("original", "COMPLETE", 108),
    ("dividend", "COMPLETE", 108),
    ("forward", "COMPLETE", 108),
    ("physical_forecast", "COMPLETE", 108),
    ("atm_bump", "COMPLETE", 108),
    ("missing", "PARTIAL", 98),
    ("grid", "PARTIAL", 98),
    ("no_consumers", None, 0),
))
def test_equity_calibration_details_are_source_bound(original_sources, tmp_path, control, status, count):
    swap, _, _, fx, _ = _treasury(original_sources)
    candidate = _stage(original_sources, tmp_path/"ingot", "capfloor",
        (swap, _named(fx, "Equity-free-FX", "CPTY_A")),
        analytics=("npv", "cashflow", "curves", "simulation", "xva"), seed=166,
    )
    _patch_stock_case(candidate, control)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    raw = _raw_hashes(candidate)
    assert _raw_hashes(native) == raw
    oracle = _execute(native, native=True)
    assert oracle.returncode == 0 and (native/"Output/xva.csv").is_file(), oracle.stdout + oracle.stderr
    lines = (native/"Output/todaysmarketcalibration.csv").read_bytes().splitlines(keepends=True)
    expected = (lines[0], *(line for line in lines[1:] if line.startswith(_PREFIXES)))
    assert len(expected)-1 == count
    assert not any(line.startswith(_PREFIXES) for line in
        (native/"Output/todaysmarketcalibration_cashflows.csv").read_bytes().splitlines())
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    out = candidate/"Output"
    manifest = json.loads((out/"ingot_original_report_manifest.json").read_text())
    evidence = {row["name"]:row for row in manifest["artifacts"]}
    assert manifest["core_analytics_complete"] and not manifest["complete"]
    assert evidence["curves"]["status"] == "COMPLETE"
    assert evidence["market_calibration"]["status"] == "PARTIAL"
    assert not (out/"todaysmarketcalibration.csv").exists()
    report = out/EQUITY_CALIBRATION_FILENAME
    if count:
        assert report.read_bytes() == b"".join(expected)
        measured = evidence["market_calibration_equity_details"]
        assert measured["status"] == status
        assert measured["row_count"] == count
        assert bool(measured["blockers"]) is (status == "PARTIAL")
        if control == "atm_bump":
            sp5 = next(item for item in measured["objects"] if item["reference"] == "EquityVolatility/USD/SP5")
            assert sp5["node_volatility"] == .2505
        if control == "missing":
            assert "market quote is missing" in measured["blockers"][0]
        if control == "grid":
            assert "report grid" in measured["blockers"][0]
    else:
        assert "market_calibration_equity_details" not in evidence
        assert not report.exists()
    assert _raw_hashes(candidate) == _raw_hashes(native) == raw
