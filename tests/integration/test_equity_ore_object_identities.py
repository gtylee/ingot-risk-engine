"""Native equity object IDs may be economic lookups, not cosmetic labels."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.equity_linear_replay import GOLDEN, run_ingot_equity_case, stage_equity_case


_ORACLE = json.loads((GOLDEN / "manifest.json").read_text())
_CASES = _ORACLE["equity_object_identity_replay"]["native_report_rows"]
_REPORTS = _ORACLE["namespace_replay"]["report_order"]
_FAILURES = {
    "equity_config_id": "equity configuration ID",
    "volatility_config_id": "volatility configuration ID",
    "volatility_config_id_ordinary": "volatility configuration ID",
    "volatility_config_id_forward_only": "volatility configuration ID",
    "underlying_in_index_namespace": "equity sensitivity underlying 'USD-LIBOR-3M' is in the ORE index namespace",
}


def _stage(case: Path, arm: str) -> None:
    stage_equity_case(case, overlay="sol_holdout")
    raw = case / "Input"
    config = raw / "curveconfig.xml"
    today = raw / "todaysmarket.xml"
    market = raw / "marketdata.txt"
    configurations = ET.parse(config)
    if arm.startswith("underlying_in_index_namespace"):
        for filename in ("portfolio.xml", "todaysmarket.xml", "marketdata.txt",
                         "sensitivity.xml", "simulation.xml"):
            path = raw / filename
            path.write_text(path.read_text().replace("ACME", "USD-LIBOR-3M"))
        configurations = ET.ElementTree(ET.fromstring(
            config.read_text().replace("ACME", "USD-LIBOR-3M")))
    elif arm.startswith("equity_config_id"):
        selected = configurations.find("./EquityCurves/EquityCurve")
        selected.find("CurveId").text = "ACME-CURVE"
        for field in ("SpotQuote", "Quotes/Quote"):
            element = selected.find(field)
            element.text = element.text.replace("/ACME/", "/ACME-CURVE/")
        today.write_text(today.read_text().replace("Equity/USD/ACME", "Equity/USD/ACME-CURVE"))
        market.write_text(market.read_text().replace(
            "EQUITY/PRICE/ACME/", "EQUITY/PRICE/ACME-CURVE/").replace(
            "EQUITY_DIVIDEND/RATE/ACME/", "EQUITY_DIVIDEND/RATE/ACME-CURVE/"))
    else:
        configurations.find("./EquityVolatilities/EquityVolatility/CurveId").text = "ACME-VOL"
        today.write_text(today.read_text().replace(
            "EquityVolatility/USD/ACME", "EquityVolatility/USD/ACME-VOL"))
        market.write_text(market.read_text().replace(
            "EQUITY_OPTION/RATE_LNVOL/ACME/", "EQUITY_OPTION/RATE_LNVOL/ACME-VOL/"))
    configurations.write(config, encoding="unicode")
    if arm.endswith("_ordinary"):
        entry = raw / "ore.xml"
        ore = ET.parse(entry)
        ore.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = "N"
        ore.write(entry, encoding="unicode")
    if "_forward_" in arm:
        portfolio = raw / "portfolio.xml"
        tree = ET.parse(portfolio)
        root = tree.getroot()
        for trade in tuple(root):
            if trade.findtext("TradeType") != "EquityForward":
                root.remove(trade)
        tree.write(portfolio, encoding="unicode")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("arm", tuple(_CASES))
def test_public_equity_cli_validates_native_object_identities(tmp_path, arm):
    _stage(tmp_path, arm)
    run = run_ingot_equity_case(tmp_path)
    output = tmp_path / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    if arm in _FAILURES:
        assert run.returncode != 0 and _FAILURES[arm] in run.stdout + run.stderr
        assert manifest["complete"] is False and manifest["core_analytics_complete"] is False
        assert not any((output / name).exists() for name in _REPORTS)
        return
    assert run.returncode == 0, run.stdout + run.stderr
    assert manifest["complete"] is True and manifest["core_analytics_complete"] is True
    assert set(manifest["computed_report_files"]) == {"npv.csv", "flows.csv"}
    for name, count in zip(_REPORTS, _CASES[arm], strict=True):
        if count is None:
            assert not (output / name).exists()
        else:
            expected = _rows(GOLDEN / "sol_holdout" / name)
            if "_forward_" in arm:
                expected = [row for row in expected if row["#TradeId"] == "FWD-SHORT"]
            assert _rows(output / name) == expected


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1", reason="fresh native ORE opt-in")
@pytest.mark.parametrize(("arm", "counts"), tuple(_CASES.items()))
def test_fresh_native_equity_object_identity_effects(tmp_path, arm, counts):
    executable = Path(os.environ["INGOT_ORE_EXECUTABLE"])
    assert sha256(executable.read_bytes()).hexdigest() == _ORACLE["oracle_executable_sha256"]
    _stage(tmp_path, arm)
    subprocess.run([str(executable), "Input/ore.xml"], cwd=tmp_path, check=True,
                   capture_output=True, text=True, timeout=30)
    output = tmp_path / "Output"
    for name, count in zip(_REPORTS, counts, strict=True):
        if count is None:
            assert not (output / name).exists()
            continue
        rows = _rows(output / name)
        assert len(rows) == count
        if name in {"npv.csv", "flows.csv"}:
            expected = _rows(GOLDEN / "sol_holdout" / name)
            if arm.startswith("volatility_config_id") or "_forward_" in arm:
                expected = [row for row in expected if row["#TradeId"] == "FWD-SHORT"]
            assert rows == expected
        if name == "sensitivity.csv" and arm == "equity_config_id":
            # Native ordinary NPV is fine, but sim falls back on payment carry.
            call = next(row for row in rows if row["#TradeId"] == "CALL")
            base_call = next(row for row in _rows(output / "npv.csv") if row["#TradeId"] == "CALL")
            assert abs(float(call["Base NPV"]) - float(base_call["NPV"])) > 10.0
            assert not any(row["Factor_1"].startswith("YieldCurve/") for row in rows)
