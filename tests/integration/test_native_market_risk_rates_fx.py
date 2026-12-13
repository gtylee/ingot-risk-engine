"""Original aligned MarketRisk, four linear rates/FX trades and full rate par matrix.

Both computations start from the same pinned raw source. Native only removes
unselected trades and disables unrelated curve reports; INGOT has no oracle files.
"""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from io import BytesIO, StringIO
import json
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
    assert len(candidate) == 113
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


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective fresh native additionalResults comparison is opt-in")
def test_market_risk_additional_results_cli_against_native_and_flag_invariance(
        tmp_path, capsys):
    """The NPV flag adds only a complete typed report for selected linear trades."""
    from ingot.cli import main

    candidate_tree = tmp_path / "candidate"
    _archive_raw(candidate_tree)
    native_tree = tmp_path / "native"
    shutil.copytree(candidate_tree, native_tree)
    candidate_case = candidate_tree / "Examples/MarketRisk"
    native_case = native_tree / "Examples/MarketRisk"
    _scope_native(candidate_case)
    _scope_native(native_case)

    def enable_additional_results(case: Path) -> None:
        entrypoint = case / "Input/ore_sensi.xml"
        tree = ET.parse(entrypoint)
        npv = tree.find("./Analytics/Analytic[@type='npv']")
        ET.SubElement(npv, "Parameter", name="additionalResults").text = "Y"
        ET.SubElement(npv, "Parameter", name="additionalResultsReportPrecision").text = "12"
        tree.write(entrypoint, encoding="utf-8")

    enable_additional_results(candidate_case)
    enable_additional_results(native_case)
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE", str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ore")
    )).resolve()
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    native_output = native_case / "Output/Sensi"
    native_additional = _rows(native_output / "additional_results.csv")
    native_reference = {
        name: (native_output / name).read_bytes()
        for name in ("npv.csv", "flows.csv", "sensitivity.csv", "parsensitivity.csv",
                     "scenario.csv", "sensitivity_config.csv", "jacobi.csv", "jacobi_inverse.csv")
    }

    entrypoint = candidate_case / "Input/ore_sensi.xml"
    assert main([str(entrypoint)]) == 255
    assert "Original request remains incomplete" in capsys.readouterr().out
    candidate_output = candidate_case / "Output/Sensi"
    candidate_additional = _rows(candidate_output / "additional_results.csv")
    manifest = json.loads((candidate_output / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert manifest["core_analytics_complete"] is False
    additional = next(row for row in manifest["artifacts"]
                      if row["name"] == "npv/additional_results.csv")
    assert additional["status"] == "COMPLETE"
    assert additional["output_files"] == ["additional_results.csv"]
    assert len(candidate_additional) == len(native_additional) == 120

    def keyed(rows):
        return {(row["#TradeId"], row["ResultId"]): row for row in rows}

    candidate_by_key, native_by_key = keyed(candidate_additional), keyed(native_additional)
    assert candidate_by_key.keys() == native_by_key.keys()
    for key, expected in native_by_key.items():
        actual = candidate_by_key[key]
        assert actual["ResultType"] == expected["ResultType"]
        if expected["ResultType"] == "double":
            assert abs(float(actual["ResultValue"]) - float(expected["ResultValue"])) <= 1.1e-8
        else:
            assert actual["ResultValue"] == expected["ResultValue"]

    from ingot.adapters.report_inputs.market_risk_additional_results import (
        build_market_risk_additional_results,
    )

    # Adding an unsupported trade makes the NPV report fail closed instead
    # of publishing the selected rates/FX subset as if it were the full book.
    unsupported_examples = tmp_path / "unsupported/Examples"
    unsupported_examples.mkdir(parents=True)
    shutil.copytree(candidate_tree / "Examples/Input", unsupported_examples / "Input")
    shutil.copytree(candidate_case / "Input", unsupported_examples / "MarketRisk/Input")
    portfolio_path = unsupported_examples / "MarketRisk/Input/portfolio_parsensi.xml"
    portfolio = ET.parse(portfolio_path)
    pinned_portfolio = ET.parse(_SOURCE / "Examples/MarketRisk/Input/portfolio_parsensi.xml").getroot()
    unsupported = next(row for row in pinned_portfolio.findall("./Trade")
                       if row.findtext("./TradeType") not in {"Swap", "FxForward"})
    portfolio.getroot().append(ET.fromstring(ET.tostring(unsupported)))
    portfolio.write(portfolio_path, encoding="utf-8")
    with pytest.raises(ValueError, match="complete ordinary Swap/FxForward portfolio"):
        build_market_risk_additional_results(
            unsupported_examples / "MarketRisk/Input/ore_sensi.xml")

    malformed = ET.parse(unsupported_examples / "MarketRisk/Input/ore_sensi.xml")
    malformed_npvs = malformed.find("./Analytics/Analytic[@type='npv']")
    malformed_npvs.find(
        "./Parameter[@name='additionalResultsReportPrecision']").text = "1001"
    malformed.write(unsupported_examples / "MarketRisk/Input/ore_sensi.xml", encoding="utf-8")
    with pytest.raises(ValueError, match="1000-digit limit"):
        build_market_risk_additional_results(
            unsupported_examples / "MarketRisk/Input/ore_sensi.xml")

    malformed_npvs.find(
        "./Parameter[@name='additionalResultsReportPrecision']").text = "12"
    malformed_npvs.find("./Parameter[@name='additionalResults']").text = "maybe"
    malformed.write(unsupported_examples / "MarketRisk/Input/ore_sensi.xml", encoding="utf-8")
    with pytest.raises(ValueError, match="additionalResults"):
        build_market_risk_additional_results(
            unsupported_examples / "MarketRisk/Input/ore_sensi.xml")

    candidate_reference = {
        name: (candidate_output / name).read_bytes()
        for name in ("sensitivity.csv", "parsensitivity.csv", "scenario.csv",
                     "sensitivity_config.csv", "jacobi.csv", "jacobi_inverse.csv")
    }
    # Remove the requested flag, rerun the user-facing CLI, and prove the
    # default report set and sensitivity economics are unchanged.
    tree = ET.parse(entrypoint)
    npv = tree.find("./Analytics/Analytic[@type='npv']")
    for node in list(npv):
        if node.get("name") in {"additionalResults", "additionalResultsReportPrecision"}:
            npv.remove(node)
    tree.write(entrypoint, encoding="utf-8")
    shutil.rmtree(candidate_case / "Output")
    assert main([str(entrypoint)]) == 255
    capsys.readouterr()
    candidate_default = candidate_case / "Output/Sensi"
    assert not (candidate_default / "additional_results.csv").exists()
    assert {name: (candidate_default / name).read_bytes() for name in candidate_reference} == candidate_reference
    tree = ET.parse(entrypoint)
    npv = tree.find("./Analytics/Analytic[@type='npv']")
    ET.SubElement(npv, "Parameter", name="additionalResults").text = "N"
    ET.SubElement(npv, "Parameter", name="additionalResultsReportPrecision").text = "12"
    tree.write(entrypoint, encoding="utf-8")
    shutil.rmtree(candidate_case / "Output")
    assert main([str(entrypoint)]) == 255
    capsys.readouterr()
    candidate_false = candidate_case / "Output/Sensi"
    assert not (candidate_false / "additional_results.csv").exists()
    assert {name: (candidate_false / name).read_bytes() for name in candidate_reference} == candidate_reference

    # ORE itself leaves NPV, cashflows, and risk reports invariant when the
    # optional output is disabled.
    tree = ET.parse(native_case / "Input/ore_sensi.xml")
    npv = tree.find("./Analytics/Analytic[@type='npv']")
    for node in list(npv):
        if node.get("name") in {"additionalResults", "additionalResultsReportPrecision"}:
            npv.remove(node)
    tree.write(native_case / "Input/ore_sensi.xml", encoding="utf-8")
    shutil.rmtree(native_case / "Output")
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    native_default = native_case / "Output/Sensi"
    assert not (native_default / "additional_results.csv").exists()
    assert {name: (native_default / name).read_bytes() for name in native_reference} == native_reference
