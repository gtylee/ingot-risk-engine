"""Canonical Today's Market reports from raw public ordinary PRICING + XVA inputs."""
from __future__ import annotations

import csv
from decimal import Decimal
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import _execute, _named, _raw_hashes, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native canonical report comparison is opt-in")
DETAILS = "todaysmarketcalibration.csv"
HELPERS = "todaysmarketcalibration_cashflows.csv"


def _edit(path, operation):
    doc = ET.parse(path)
    operation(doc.getroot())
    doc.write(path, encoding="utf-8")


def _stage_mixed_calibration(source, dest, variant):
    case = dest / "Examples/Case"
    case.mkdir(parents=True)
    shutil.copytree(source / "Input", case.parent / "Input")
    shutil.copytree(source / "Exposure/Input", case / "Input")
    inputs = case / "Input"
    portfolio = ET.Element("Portfolio")
    for fname, trade_id in (("portfolio_swap.xml", "Swap_20"), ("portfolio_fra.xml", "averageOIS"),
                            ("portfolio_fx.xml", "FXFWD_EURUSD_10Y")):
        portfolio.append(ET.parse(inputs/fname).find(f"Trade[@id='{trade_id}']"))
    portfolio.append(_named(portfolio[-1], "Second-Net-FX", "CPTY_B"))
    ET.ElementTree(portfolio).write(inputs/"book.xml", encoding="utf-8")
    shutil.copyfile(inputs/"ore_fra.xml", inputs/"ore.xml")

    def entrypoint(doc):
        doc.find("Setup/Parameter[@name='outputPath']").text = "Output"
        doc.find("Setup/Parameter[@name='portfolioFile']").text = "book.xml"
        if variant == "double":
            xva = doc.find("Analytics/Analytic[@type='xva']")
            ET.SubElement(xva, "Parameter", name="useDoublePrecisionCubes").text = "Y"
        if variant == "eager":
            ET.SubElement(doc.find("Setup"), "Parameter", name="lazyMarketBuilding").text = "N"
    _edit(inputs/"ore.xml", entrypoint)

    def simulation(doc):
        doc.find("Parameters/Samples").text = "8"
        if variant == "no_equity_or_commodity":
            for owner, names in ((doc.find("CrossAssetModel"),
                                  ("Equities", "EquityModels", "Commodities", "CommodityModels")),
                                 (doc.find("Market"),
                                  ("Equities", "EquityVolatilities", "Commodities", "CommodityVolatilities"))):
                for name in names:
                    owner.remove(owner.find(name))
        if variant == "invalid_trailing_model":
            model = doc.find("CrossAssetModel/EquityModels/CrossAssetLGM[@name='SP5']")
            model.find("CalibrationType").text = "NOT_A_MODEL_CALIBRATION"
        if variant == "surface_clash":
            surf = ET.SubElement(doc.find("Market/EquityVolatilities"), "Surface")
            ET.SubElement(surf, "Moneyness", name="SP5").text = "0.9,1.1"
            ET.SubElement(surf, "StandardDeviations", name="SP5").text = "-1.0,1.0"
        if variant == "bad_cap_bool":
            ET.SubElement(doc.find("Market/CapFloorVolatilities"),
                          "AdjustOptionletPillars").text = "not_a_native_boolean"
        if variant == "unknown_default":
            ET.SubElement(doc.find("Market/DefaultCurves/Names"), "Name").text = "UNMAPPED_CPTY"
        if variant == "explicit_defaults":
            caps = doc.find("Market/CapFloorVolatilities")
            ET.SubElement(caps, "AdjustOptionletPillars").text = "N"
            ET.SubElement(caps, "UseCapAtm").text = "false"
            ET.SubElement(doc.find("Market/DefaultCurves"), "SimulateRecoveryRates").text = "N"
        if variant == "second_selector":
            vol = doc.find("Market/SwaptionVolatilities")
            # Pinned ORE reads Keys in addition to the existing Currencies.
            ET.SubElement(ET.SubElement(vol, "Keys"), "Key").text = vol.findtext("Currencies/Currency")
    _edit(inputs/"simulation.xml", simulation)
    return case


def assert_canonical_native_rows(native, actual):
    for name in (DETAILS, HELPERS):
        with (native / name).open(newline="") as f:
            native_header, *expected = csv.reader(f)
        with (actual / name).open(newline="") as f:
            actual_header, *rows = csv.reader(f)
        assert actual_header == native_header
        assert len(rows) == len(expected)
        if name == DETAILS:
            keys = tuple(range(7))
        else:
            keys = tuple(range(9))
        def key(row):
            return tuple(row[i] for i in keys)
        assert len({key(row) for row in expected}) == len(expected)
        assert [key(row) for row in rows] == [key(row) for row in expected]
        for row, reference in zip(rows, expected, strict=True):
            for i, (a, b) in enumerate(zip(row, reference, strict=True)):
                if a == b:
                    continue
                if name == DETAILS:
                    assert i == 7 and reference[6] == "double" and Decimal(a) == Decimal(b)
                else:
                    field = native_header[i]
                    limit = {"Amount": Decimal("1e-6"), "PresentValue": Decimal("1e-6"),
                             "PresentValue(Base)": Decimal("1e-6"), "AccruedAmount": Decimal(0)}.get(field)
                    assert limit is not None and abs(Decimal(a)-Decimal(b)) <= limit


@pytest.mark.parametrize("variant", [
    "default", "double", "no_equity_or_commodity", "second_selector", "eager", "invalid_trailing_model",
    "surface_clash", "bad_cap_bool", "unknown_default", "explicit_defaults",
])
def test_canonical_reports_close_native_consumers_not_configured_inventory(original_sources, tmp_path, variant):
    candidate = _stage_mixed_calibration(original_sources, tmp_path/"ingot", variant)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    raw = _raw_hashes(candidate)
    assert raw == _raw_hashes(native)
    native_rejections = {
        "invalid_trailing_model": "NOT_A_MODEL_CALIBRATION",
        "surface_clash": "both moneyness and standard deviations",
        "bad_cap_bool": "not_a_native_boolean",
    }
    for case, oracle in ((candidate, False), (native, True)):
        result = _execute(case, native=oracle)
        if oracle and variant in native_rejections:
            assert result.returncode != 0 and native_rejections[variant] in result.stdout + result.stderr
        else:
            assert result.returncode == 0, result.stdout + result.stderr
        assert _raw_hashes(case) == raw
    native_out, actual = native/"Output", candidate/"Output"
    manifest = json.loads((actual/"ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"]
    artifact = next(a for a in manifest["artifacts"] if a["name"] == "market_calibration")
    negative = {
        "eager": "eager", "second_selector": "/Keys:",
        "invalid_trailing_model": "unsupported native CalibrationType",
        "surface_clash": "conflicting Moneyness/StandardDeviations",
        "bad_cap_bool": "AdjustOptionletPillars",
        "unknown_default": "missing native survival/recovery source",
    }
    if variant in negative:
        assert artifact["status"] == "PARTIAL" and not manifest["complete"]
        assert not (actual/DETAILS).exists() and not (actual/HELPERS).exists()
        assert negative[variant] in str(artifact["blockers"])
        oracle_has_reports = variant not in native_rejections
        assert (native_out/DETAILS).is_file() is oracle_has_reports
        assert (native_out/HELPERS).is_file() is oracle_has_reports
        if variant == "unknown_default":
            logs = (native_out/"log.txt").read_text()
            assert "UNMAPPED_CPTY" in logs and "SurvivalProbability" in logs and "RecoveryRate" in logs
    else:
        assert artifact["status"] == "COMPLETE" and manifest["complete"]
        assert set(artifact["output_files"]) == {DETAILS, HELPERS}
        assert_canonical_native_rows(native_out, actual)
        evidence = artifact["source_objects"]
        assert {item["producer"] for item in evidence} == {"PRICING", "XVA"}
        assert all(item["native_non_reported_quotes"] > 0 for item in evidence if not item["detail_rows"])
        if variant == "no_equity_or_commodity":
            assert not any("equity" in item["family"] or "commodity" in item["family"] for item in evidence)
        if variant == "double":
            assert next(a for a in manifest["artifacts"] if a["name"] == "simulation_scope"
                        )["cube_storage_precision"] == "float64"
