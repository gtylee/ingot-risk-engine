"""Expanded original combined scoped native MarketRisk run, independently verified."""
from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.ore_market_risk_combined import reprice_combined_market_risk_scope
from ingot.adapters.report_inputs.market_risk_combined import build_combined_market_risk_reports


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", "/Users/gordonlee/Documents/Engine"))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_TRADES = ("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y",
           "FX_CALL_OPTION", "FX_PUT_OPTION", "EquityOption1", "EquityOption2", "CDS", "INDEX_CDS",
           "CC_SWAP_EUR_USD", "CC_SWAP_EUR_USD_RESET", "SWAP_1M_OIS_EUR", "SWAP_1M_OIS_EUR_OISLEGBPS",
           "CAP_EUR", "FLOOR_EUR", "CAP_USD", "FLOOR_USD", "SWAPTION", "CPI_Swap", "YearOnYear_Swap")
_REPORT_TOLERANCE = 0.005001  # native default precision is two decimals
_PUBLICATION_THRESHOLD = 1e-6


def _archive_raw(destination: Path) -> None:
    exists = subprocess.run(
        ["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
        check=False, capture_output=True,
    )
    if exists.returncode != 0:
        pytest.skip(f"pinned ORE source {_COMMIT} is unavailable")
    raw = subprocess.run(
        ["git", "-C", str(_SOURCE), "archive", _COMMIT,
         "Examples/Input", "Examples/MarketRisk/Input"],
        check=True, capture_output=True,
    )
    destination.mkdir()
    with tarfile.open(fileobj=BytesIO(raw.stdout), mode="r:") as archive:
        archive.extractall(destination, filter="data")


def _scope_native(case: Path) -> None:
    portfolio = case / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio)
    root = tree.getroot()
    assert set(_TRADES) == {row.get("id") for row in root if row.get("id") in _TRADES}
    for row in list(root):
        if row.get("id") not in _TRADES:
            root.remove(row)
    tree.write(portfolio, encoding="utf-8")
    entrypoint = case / "Input/ore_sensi.xml"
    tree = ET.parse(entrypoint)
    # Keep original sensitivity model, par control, market selector,
    # instruments and shifts. Avoid unrelated curves reporting.
    tree.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    tree.write(entrypoint, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))




@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective fresh native combined risk comparison is opt-in")
def test_combined_original_rates_fx_equity_credit_against_same_input_native(tmp_path):
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE",
        str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"),
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    ingot_tree = tmp_path / "ingot"
    _archive_raw(ingot_tree)
    native_tree = tmp_path / "native"
    shutil.copytree(ingot_tree, native_tree)
    native_case, ingot_case = (native_tree / "Examples/MarketRisk",
                                ingot_tree / "Examples/MarketRisk")
    _scope_native(native_case)
    assert not (ingot_case / "Output").exists()
    assert not (ingot_case / "ExpectedOutput").exists()
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case, check=True,
                   capture_output=True, text=True, timeout=120)
    output = native_case / "Output/Sensi"

    valuation = reprice_combined_market_risk_scope(ingot_case / "Input/ore_sensi.xml")
    reports = build_combined_market_risk_reports(valuation)
    assert set(t.trade_id for t in valuation.trades) == set(_TRADES)
    assert len(valuation.source_trades) == 24 and len(valuation.excluded_trades) == 3
    assert len(valuation.axes) == 321 and len(valuation.par_matrix.raw_keys) == 277
    assert [len(block.keys) for block in valuation.par_matrix.blocks] == [233, 32, 12]
    assert len(valuation.source_sha256) == 10
    assert "simulation market omits index USD-SIFMA" in dict(valuation.excluded_trades)["SWAP_SIFMA"]
    for trade in valuation.trades:
        if trade.scope == "cds":
            assert len(trade.source_invariant_keys) == 64
            assert all(key.kind == "INDEX_CURVE" for key in trade.source_invariant_keys)
    assert not reports.complete

    # All sensitivity and par monetary rows, shifts, labels, schema and
    # ordering are exact at native report precision. The only changes to the native raw copy were
    # selected portfolio IDs and disabling unrelated curves reporting.
    for filename, count in (
        ("sensitivity.csv", 879), ("parsensitivity.csv", 667),
    ):
        candidate = list(csv.DictReader(StringIO(reports.files[filename])))
        native = _rows(output / filename)
        assert len(candidate) == len(native) == count
        assert candidate == native

    # Two reset CCS joint scenarios are within one reporting cent on
    # multi-million NPVs; all scenario IDs and other fields remain exact.
    scenarios = list(csv.DictReader(StringIO(reports.files["scenario.csv"])))
    native_scenarios = _rows(output / "scenario.csv")
    assert len(scenarios) == len(native_scenarios) == 15473
    differences = [(a, b) for a, b in zip(scenarios, native_scenarios, strict=True) if a != b]
    assert len(differences) <= 2
    for actual, expected in differences:
        assert {k for k in actual if actual[k] != expected[k]} == {"Scenario NPV"}
        assert actual["#TradeId"] == "CC_SWAP_EUR_USD_RESET"
        assert abs(float(actual["Scenario NPV"]) - float(expected["Scenario NPV"])) <= .010001

    native = {r["#Key"]: r for r in _rows(output / "sensitivity_config.csv")}
    selected = list(csv.DictReader(StringIO(reports.files["sensitivity_config.csv"])))
    assert len(native) == 436 and len(selected) == 321
    assert all(r == native[r["#Key"]] for r in selected)
    # Source native FX option display sentinel must never change actual
    # simulation volatility node values or finite-difference shifts.
    sentinel = [axis for axis in valuation.axes.values() if axis.reported_shift == 0.]
    assert len(sentinel) > 4
    assert all(axis.actual_shift > 0 and axis.base_value > 0 and axis.reported_base == 0
               for axis in sentinel)

    # Normal cap par implied-vol solver has native 1e-6 x-accuracy;
    # preserve exact economic rows and bound its numerical matrix residuals.
    actual_par = list(csv.DictReader(StringIO(reports.files["scenario_par_rates.csv"])))
    native_par = _rows(output / "scenario_par_rates.csv")
    assert len(actual_par) == len(native_par) == 277
    for actual, expected in zip(actual_par, native_par, strict=True):
        assert actual["#ParKey"] == expected["#ParKey"]
        for col in ("BaseParRate", "ScenarioParRate"):
            assert abs(float(actual[col])-float(expected[col])) <= 4e-12
    for filename, keys, column, tolerance in (
        ("jacobi.csv", ("#ParFactor", "RawFactor"), "ParSensitivity", 1e-7),
        ("jacobi_inverse.csv", ("#RawFactor(z)", "ParFactor(c)"), "dz/dc", 5.1e-7),
    ):
        native = {tuple(r[k] for k in keys): float(r[column]) for r in _rows(output / filename)}
        candidate = {tuple(r[k] for k in keys): float(r[column])
                     for r in csv.DictReader(StringIO(reports.files[filename]))}
        assert max((abs(native[k]) for k in native.keys()-candidate.keys()),default=0.) < 4e-12
        assert max((abs(candidate[k]) for k in candidate.keys()-native.keys()),default=0.) < 4e-11
        assert max(abs(candidate.get(k, 0) - native.get(k, 0))
                   for k in candidate.keys() | native.keys()) < tolerance

    receipt = json.loads(reports.files["sensitivity_scope.json"])
    assert receipt["complete"] is False and set(receipt["trade_ids"]) == set(_TRADES)
    assert receipt["source_sha256"] == dict(valuation.source_sha256)
    assert set(receipt["files"]) == set(reports.files)
    assert any(row.status == "unsupported" and row.category == "trade" for row in reports.coverage)
    assert any(row.status == "source_invariant" and row.category == "trade_factor" for row in reports.coverage)
    assert any(row.status == "deferred" and row.identifier == "cashflow/flows.csv" for row in reports.coverage)
    assert not (ingot_case / "Output").exists()
