"""Fresh native proof of multi-pair rates/FX sensitivity and helper closure."""
from __future__ import annotations

import csv
from copy import deepcopy
import json
import os
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from .cases import original_sources, _execute, _raw_hashes, _swap, _forward

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                               reason="selective fresh native risk comparison is opt-in")


def _case(source, target: Path):
    folder = target / "Examples"
    folder.mkdir(parents=True)
    shutil.copytree(source / "Input", folder / "Input")
    case = folder / "MarketRisk"
    shutil.copytree(source / "MarketRisk/Input", case / "Input")
    portfolio = case / "Input/portfolio_parsensi.xml"
    old = ET.parse(portfolio).getroot()
    original = {tid: old.find(f"Trade[@id='{tid}']") for tid in
                ("SWAP_EUR", "SWAP_USD", "FXFWD_EURUSD_10Y")}
    source_trade = original["SWAP_EUR"]
    swap = _swap(source_trade, "Sterling-IRS", "CPTY_A", "GBP", 4000000, .017,
                 "2016-06-09", "2023-06-09", pay_fixed=True)
    # Preserve native-original directions from template in the new terms.
    for leg in swap.findall("SwapData/LegData"):
        leg.find("Payer").text = source_trade.find(
            f"SwapData/LegData[LegType='{leg.findtext('LegType')}']/Payer").text
    fx = _forward(original["FXFWD_EURUSD_10Y"], "New-EURGBP-FX-forward", "CPTY_A",
                  ("EUR", 3800000), ("GBP", 3100000), "2024-07-15")
    new = ET.Element("Portfolio")
    new.extend([*(deepcopy(trade) for trade in original.values()), swap,fx])
    ET.ElementTree(new).write(portfolio)
    config = ET.parse(case / "Input/ore_sensi.xml")
    config.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    config.write(case / "Input/ore.xml")
    return case


def _rows(path, keys):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {tuple(row[k] for k in keys): row for row in rows}
    assert len(mapping) == len(rows)
    return mapping


def test_three_currency_original_market_rate_fx_risk(original_sources,tmp_path):
    case = _case(original_sources,tmp_path/"ingot")
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    native = tmp_path/"native/Examples/MarketRisk"
    raw = _raw_hashes(case)
    assert raw == _raw_hashes(native)
    # Native and INGOT read only their private identical raw trees. Risk
    # reports are complete for this product slice; other configured analytics
    # and unused risk axes are explicitly still incomplete in the manifest.
    actual, expected = _execute(case), _execute(native,native=True)
    assert actual.returncode == 255, actual.stdout + actual.stderr
    assert expected.returncode == 0, expected.stdout + expected.stderr
    assert raw == _raw_hashes(case) == _raw_hashes(native)
    a,b = case/"Output/Sensi",native/"Output/Sensi"
    expected_ids = {"SWAP_EUR","SWAP_USD","FXFWD_EURUSD_10Y","Sterling-IRS","New-EURGBP-FX-forward"}
    assert {key[0] for key in _rows(b/"npv.csv",("#TradeId",))} == expected_ids
    for name,keys,count in (
        ("sensitivity.csv",("#TradeId","IsPar","Factor_1","Factor_2"),120),
        ("parsensitivity.csv",("#TradeId","IsPar","Factor_1","Factor_2"),137),
        ("scenario.csv",("#TradeId","Factor","Up/Down"),1907),
        ("scenario_par_rates.csv",("#ParKey",),144),
    ):
        candidate = _rows(a/name,keys)
        oracle = _rows(b/name,keys)
        assert len(candidate) == len(oracle) == count
        assert candidate == oracle
    candidate = _rows(a/"sensitivity_config.csv",("#Key",))
    oracle = _rows(b/"sensitivity_config.csv",("#Key",))
    assert len(candidate) == 146
    assert all(candidate[k] == oracle[k] for k in candidate)
    assert {k[0].split("/")[1] for k in candidate if k[0].startswith("FXSpot/")} == {"GBPEUR","USDEUR"}
    for name,keys,column,tol in (
        ("jacobi.csv",("#ParFactor","RawFactor"),"ParSensitivity",5e-12),
        ("jacobi_inverse.csv",("#RawFactor(z)","ParFactor(c)"),"dz/dc",2e-9),
    ):
        candidate = {key:float(row[column]) for key,row in _rows(a/name,keys).items()}
        oracle = {key:float(row[column]) for key,row in _rows(b/name,keys).items()}
        assert max(abs(candidate.get(key,0.)-oracle.get(key,0.)) for key in candidate.keys()|oracle.keys()) < tol
    scope = json.loads((a/"sensitivity_scope.json").read_text())
    assert set(scope["trade_ids"]) == expected_ids and not scope["excluded_trades"]
    manifest = json.loads((a/"ingot_original_report_manifest.json").read_text())
    assert not manifest["complete"]
    assert all(not (a/name).exists() for name in ("npv.csv","flows.csv"))
