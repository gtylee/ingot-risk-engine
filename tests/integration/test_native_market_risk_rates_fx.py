"""Original aligned MarketRisk, four linear rates/FX trades and full rate par matrix.

Both computations start from the same pinned raw source. Native only removes
unselected trades and disables unrelated curve reports; INGOT has no oracle files.
"""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from io import BytesIO, StringIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import reprice_market_risk_rates_fx_scope
from ingot.adapters.report_inputs.market_risk_rates_fx import build_market_risk_rates_fx_reports


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_TRADES = ("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y")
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
                    reason="selective fresh native comparison is opt-in")
def test_original_rates_fx_full_par_matrix_and_trade_risk_against_native(tmp_path):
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
    native_case = native_tree / "Examples/MarketRisk"
    ingot_case = ingot_tree / "Examples/MarketRisk"
    _scope_native(native_case)
    assert not (ingot_case / "Output").exists()
    assert not (ingot_case / "ExpectedOutput").exists()
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    output = native_case / "Output/Sensi"

    valuation = reprice_market_risk_rates_fx_scope(ingot_case / "Input/ore_sensi.xml")
    assert set(valuation.scope.selected_trade_ids) == set(_TRADES)
    assert len(valuation.scope.excluded_trades) == 20
    assert len(valuation.base_nodes) == 113
    assert len(valuation.par_rates) == 112
    assert valuation.scope.align_pillars and valuation.scope.par_sensitivity
    assert 50 < np.linalg.cond(np.asarray(valuation.jacobian.values)) < 52
    files = build_market_risk_rates_fx_reports(valuation)

    # Native schemas and every keyed trade result agree at report precision.
    for filename, expected_count, key_columns in (
        ("sensitivity.csv", 155, ("#TradeId", "IsPar", "Factor_1", "Factor_2")),
        ("parsensitivity.csv", 113, ("#TradeId", "IsPar", "Factor_1", "Factor_2")),
        ("scenario.csv", 3070, ("#TradeId", "Factor", "Up/Down")),
        ("scenario_par_rates.csv", 112, ("#ParKey",)),
    ):
        native = _rows(output / filename)
        candidate = list(csv.DictReader(StringIO(files[filename])))
        assert len(candidate) == len(native) == expected_count
        assert candidate[0].keys() == native[0].keys()
        def keyed(rows):
            return {tuple(row[k] for k in key_columns): row for row in rows}
        assert keyed(candidate) == keyed(native)
        if filename != "scenario.csv":
            assert candidate == native

    # The full native raw configuration also includes other asset families.
    native = {row["#Key"]: row for row in _rows(output / "sensitivity_config.csv")}
    candidate = list(csv.DictReader(StringIO(files["sensitivity_config.csv"])))
    native_rates_fx = {key for key in native
                       if key.split("/", 1)[0] in {"DiscountCurve", "IndexCurve", "FXSpot"}}
    assert len(candidate) == len(native_rates_fx) == 210
    assert {row["#Key"] for row in candidate} == native_rates_fx
    assert all(row == native[row["#Key"]] for row in candidate)

    # Compare both expanded sparse matrices as dense key-indexed objects;
    # omitted entries are numerical zero at the source precision.
    for filename, keys, value, tolerance in (
        ("jacobi.csv", ("#ParFactor", "RawFactor"), "ParSensitivity", 5e-12),
        ("jacobi_inverse.csv", ("#RawFactor(z)", "ParFactor(c)"), "dz/dc", 2e-9),
    ):
        native = {tuple(row[k] for k in keys): float(row[value]) for row in _rows(output / filename)}
        candidate = {tuple(row[k] for k in keys): float(row[value])
                     for row in csv.DictReader(StringIO(files[filename]))}
        assert max(abs(candidate.get(key, 0) - native.get(key, 0))
                   for key in set(candidate) | set(native)) < tolerance

    coverage = list(csv.DictReader(StringIO(files["sensitivity_coverage.csv"])))
    assert {row["Identifier"] for row in coverage if row["#Category"] == "trade"
            and row["Status"] == "computed"} == set(_TRADES)
    assert "cashflow/flows.csv" in {row["Identifier"] for row in coverage
                                    if row["Status"] == "deferred"}
    assert not (ingot_case / "Output").exists()


def test_market_risk_rates_fx_inventory_omits_missing_simulation_base_axis(tmp_path):
    """Do not synthesize a config value when ORE has no simulation base axis."""
    from ingot.adapters.risk_inputs.market_risk_rates_fx_inventory import (
        build_market_risk_rates_fx_inventory,
    )
    ingot_tree = tmp_path / "ingot-missing-market"
    _archive_raw(ingot_tree)
    case = ingot_tree / "Examples/MarketRisk"
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    root = tree.getroot()
    for node in root.findall("./Market/Indices/Index"):
        if node.text == "GBP-SONIA":
            root.find("./Market/Indices").remove(node)
    tree.write(simulation, encoding="utf-8")
    inventory = build_market_risk_rates_fx_inventory(
        case / "Input/ore_sensi.xml", trade_ids=_TRADES)
    assert "IndexCurve/GBP-SONIA" in inventory.omitted_factors
    assert not any(entry.shift.key.kind == "INDEX_CURVE"
                   and entry.shift.key.qualifier == "GBP-SONIA" for entry in inventory.entries)
