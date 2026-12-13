"""Native scoped commodity rows, without adding any commodity trades."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import _execute, _raw_hashes, original_sources
from .test_cpi_curves_reports import _stage_curves_book

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native commodity report comparison is opt-in")
COMPANION = "todaysmarketcalibration_commodity_scoped.csv"
QUOTE = "COMMODITY_OPTION/RATE_LNVOL/WTI_USD_VOLS/USD/1Y/45.0"


def _stage_wti(
    source: Path, target: Path, *, missing_vol: bool,
) -> Path:
    case = _stage_curves_book(source, target, missing_base_fixing=False)
    # Match the disclosed default T+2 calendar scope, not the cap/floor
    # template's explicitly configured calendar override.
    entry = case / "Input/ore.xml"
    model = ET.parse(entry)
    setup = model.find("./Setup")
    adjustment = setup.find("Parameter[@name='calendarAdjustment']")
    if adjustment is not None:
        setup.remove(adjustment)
    model.write(entry)
    if missing_vol:
        quotes = case.parent / "Input/market_20160205.txt"
        before = quotes.read_text().splitlines(keepends=True)
        after = [line for line in before if QUOTE not in line.split()]
        assert len(before) == len(after) + 1
        quotes.write_text("".join(after))
    return case


@pytest.mark.parametrize("missing_vol", [False, True])
def test_wti_calibration_scope_matches_native_without_commodity_trades(
    original_sources, tmp_path, missing_vol,
):
    candidate = _stage_wti(original_sources, tmp_path/"ingot", missing_vol=missing_vol)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    source_hashes = _raw_hashes(candidate)
    assert source_hashes == _raw_hashes(native)
    ingot_run = _execute(candidate)
    native_run = _execute(native, native=True)
    assert native_run.returncode == ingot_run.returncode == 0, (
        ingot_run.stdout + ingot_run.stderr + native_run.stdout + native_run.stderr)
    assert source_hashes == _raw_hashes(candidate) == _raw_hashes(native)

    report = candidate/"Output"/COMPANION
    raw = (native/"Output/todaysmarketcalibration.csv").read_text().splitlines()
    expected = [raw[0], *(row for row in raw[1:] if row.startswith(("commodityCurve,", "commVol,")))]
    assert report.read_text().splitlines() == expected
    assert len(expected) - 1 == (157 if missing_vol else 167)
    with (native/"Output/todaysmarketcalibration_cashflows.csv").open() as stream:
        assert not any(row["#MarketObjectType"] in ("commodityCurve", "commVol")
                       for row in csv.DictReader(stream))
    manifest = json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    artifacts = {r["name"]: r for r in manifest["artifacts"]}
    assert manifest["core_analytics_complete"] and not manifest["complete"]
    assert artifacts["market_calibration"]["status"] == "PARTIAL"
    scoped = artifacts["market_calibration_commodity_details"]
    assert scoped["status"] == ("PARTIAL" if missing_vol else "COMPLETE")
    assert scoped["row_count"] == len(expected) - 1
    assert scoped["objects"][0]["pillar_count"] == 77
    if missing_vol:
        assert len(scoped["objects"]) == 1
        assert QUOTE in scoped["blockers"][0]
    else:
        assert not scoped["blockers"]
        vol = scoped["objects"][1]
        assert vol["node_count"] == 21 and not vol["arbitrage_grid_tested"]
        assert next(n["volatility"] for n in vol["nodes"] if n["quote_id"] == QUOTE) == pytest.approx(0.115)
    assert not list((candidate/"Output").glob("*cashflows_commodity*.csv"))
    with (candidate/"Output/npv.csv").open() as stream:
        assert {r["TradeType"] for r in csv.DictReader(stream)} <= {"Swap", "FxForward"}
    assert (candidate/"Output/xva.csv").is_file()
