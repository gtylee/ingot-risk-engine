"""Ordinary untouched market and book XML against independent native ORE output."""
from __future__ import annotations

import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from math import log
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import date
from xml.etree import ElementTree as ET

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE = _ROOT / "tests/fixtures/ore_equity_mixed_xva"
_RECORDS = _ROOT / "tests/oracle_records/equity_mixed_xva"
_MANIFEST = json.loads((_RECORDS / "manifest.json").read_text())
_TOL = _MANIFEST["absolute_tolerances"]
_EXPOSURE = "exposure_nettingset_NET-SYNTH.csv"


def _stage(case, variant):
    shutil.copytree(_FIXTURE / "Input", case / "Input")
    if variant == "minus":
        shutil.copyfile(_FIXTURE / "minus/simulation.xml", case / "Input/simulation.xml")
    return case / "Input/ore.xml"


def _run(case):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        (str(_ROOT / "src"), str(_ROOT), os.environ.get("PYTHONPATH", "")))}
    return subprocess.run([sys.executable, "-m", "ingot", "Input/ore.xml"], cwd=case,
                          env=env, capture_output=True, text=True, timeout=25)


def _records(variant):
    reports = {}
    for name, storage in _MANIFEST["reports"].items():
        raw = (_RECORDS / variant / storage).read_bytes()
        assert sha256(raw).hexdigest() == _MANIFEST["record_sha256"][f"{variant}/{storage}"]
        raw = gzip.decompress(raw) if storage.endswith(".gz") else raw
        assert sha256(raw).hexdigest() == _MANIFEST["raw_report_sha256"][f"{variant}/{name}"]
        reports[name] = raw
    return reports


def _parse(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf-8"))))


def _compare(output, records):
    running = {}
    counts = {
        "npv.csv": 4, "flows.csv": 8, "xva.csv": 5, _EXPOSURE: 13,
        "rawcube.csv": 4 + 4 * 64 * 12, "netcube.csv": 1 + 64 * 12, "modelscenarios.csv": 64 * 12,
    }
    for name, native in records.items():
        actual = _parse((output / name).read_bytes())
        expected = _parse(native)
        assert len(actual) == len(expected) == counts[name]
        if name == "npv.csv":
            tolerances = {k: _TOL["base_and_local_npv"] for k in ("NPV", "NPV(Base)")}
        elif name == "flows.csv":
            tolerances = {k: _TOL["cashflow_discount_and_pv"] for k in (
                "DiscountFactor", "PresentValue", "PresentValue(Base)", "FXRate(Local-Base)")}
            tolerances["Amount"] = _TOL["signed_cashflow_amount"]
        elif name == "modelscenarios.csv":
            tolerances = dict.fromkeys(set(actual[0]) - {"#Date", "Scenario"},
                                       _TOL["scenario_state_at_native_csv_precision"])
        elif name in {"rawcube.csv", "netcube.csv"}:
            tolerances = {"Value": _TOL["deflated_raw_cube_float32_eur"]}
        else:
            tolerances = dict.fromkeys(
                set(actual[0]) - {"#TradeId", "NettingSetId", "#NettingSet", "Date", "Time", "AllocationMethod"},
                _TOL["xva_and_exposure_published_eur"])
        for row, benchmark in zip(actual, expected, strict=True):
            assert tuple(row) == tuple(benchmark)
            for key, value in row.items():
                ref = benchmark[key]
                if key in tolerances and value != "#N/A" and ref != "#N/A":
                    assert float(value) == pytest.approx(float(ref), abs=tolerances[key], rel=0), (
                        name, key, row, benchmark)
                else:
                    assert value == ref, (name, key, row, benchmark)
        running[name] = actual
    return running


def test_mixed_source_and_native_records_are_immutable():
    for name, digest in _MANIFEST["inputs"].items():
        assert sha256((_FIXTURE / name).read_bytes()).hexdigest() == digest
    for variant in ("plus", "minus"):
        assert len(_records(variant)) == 7


def test_public_mixed_equity_ordinary_xml_reconciles_both_quanto_signs(tmp_path):
    results = {}
    gross = {}
    for variant, target in (("plus", 43.93), ("minus", 43.59)):
        case = tmp_path / variant
        entrypoint = _stage(case, variant)
        result = _run(case)
        assert result.returncode == 0, result.stdout + result.stderr
        output = case / "Output"
        manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
        assert manifest["complete"] and manifest["core_analytics_complete"]
        assert manifest["capability"] == "equity_mixed_xva"
        assert manifest["source_entrypoint_sha256"] == sha256(entrypoint.read_bytes()).hexdigest()
        scope, = [item for item in manifest["artifacts"] if item["name"] == "simulation_scope"]
        assert scope["factor_order"] == scope["full_sobol_factor_order"] == [
            "IR:EUR", "IR:USD", "FX:USDEUR", "EQ:ACME"]
        assert scope["omitted_trailing_factors"] == []
        rows = _compare(output, _records(variant))
        assert float(rows["xva.csv"][0]["CVA"]) == target
        gross[variant] = tuple((output / report).read_bytes() for report in ("npv.csv", "flows.csv"))
        results[variant] = rows["modelscenarios.csv"]
    assert gross["plus"] == gross["minus"]
    asof = date.fromisoformat("2025-02-04")
    for plus, minus in zip(results["plus"][:12], results["minus"][:12], strict=True):
        assert plus["#Date"] == minus["#Date"] and plus["Scenario"] == minus["Scenario"] == "1"
        years = (date.fromisoformat(plus["#Date"]) - asof).days / 365
        assert log(float(plus["EquitySpot/ACME/0"]) / float(minus["EquitySpot/ACME/0"])) == pytest.approx(
            -1.1 * 0.12 * 0.23 * years, abs=_TOL["first_path_quanto_log_ratio"], rel=0)


@pytest.mark.parametrize(("file", "before", "after", "message"), [
    ("ore.xml", '<Parameter name="cva">Y</Parameter>',
     '<Parameter name="cva">Y</Parameter><Parameter name="cvaSensi">Y</Parameter>', "Symmetric CVA"),
    ("netting.xml", "<ActiveCSAFlag>false", "<ActiveCSAFlag>true", "inactive CSA"),
    ("simulation.xml", "<SimulateDividendYield>false", "<SimulateDividendYield>true", "deterministic dividend"),
    ("simulation.xml", "<InitialValue>0.23", "<InitialValue>0.24", "equal model sigma"),
    ("simulation.xml", 'factor2="EQ:ACME">0.55', 'factor2="EQ:ACME">1.0', "positive semidefinite"),
    ("conventions.xml", "<SpotDays>0", "<SpotDays>2", "same-day native FX"),
])
def test_mixed_equity_source_boundary_does_not_publish_unsupported_economics(
    tmp_path, file, before, after, message,
):
    entry = _stage(tmp_path, "plus")
    path = entry.parent / file
    source = path.read_text()
    assert source.count(before) == 1
    path.write_text(source.replace(before, after, 1))
    result = _run(tmp_path)
    assert result.returncode != 0
    output = tmp_path / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["complete"] and not manifest["report_sha256"]
    assert message in manifest["error"]
    assert not (output / "xva.csv").exists() and not (output / "npv.csv").exists()


@pytest.mark.parametrize("analytic", ["npv", "simulation"])
def test_mixed_equity_rejects_different_analytic_reporting_bases(tmp_path, analytic):
    entry = _stage(tmp_path, "plus")
    root = ET.parse(entry)
    root.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='baseCurrency']").text = "USD"
    root.write(entry, encoding="utf-8", xml_declaration=True)
    result = _run(tmp_path)
    assert result.returncode != 0
    manifest = json.loads((tmp_path / "Output/ingot_original_report_manifest.json").read_text())
    assert not manifest["complete"] and not manifest["report_sha256"]
    assert "one explicit NPV, simulation and XVA base currency" in manifest["error"]

    if os.environ.get("INGOT_NATIVE_ORACLE") == "1":
        # Native does support these independent controls, which is why this
        # candidate must not substitute its simulation base and claim COMPLETE.
        engine = Path(os.environ["INGOT_ORE_EXECUTABLE"])
        assert sha256(engine.read_bytes()).hexdigest() == _MANIFEST["oracle_executable_sha256"]
        subprocess.run([str(engine), "Input/ore.xml"], cwd=tmp_path, check=True,
                       capture_output=True, text=True, timeout=35)
        native = tmp_path / "Output"
        if analytic == "npv":
            row = _parse((native / "npv.csv").read_bytes())[0]
            assert row["#TradeId"] == "EQ-CALL"
            assert row["BaseCurrency"] == "USD"
            assert float(row["NPV(Base)"]) == 870.472681
        else:
            net = _parse((native / "xva.csv").read_bytes())[0]
            assert float(net["CVA"]) == 50.93


def _alter_for_holdout(entry):
    portfolio = entry.parent / "portfolio.xml"
    root = ET.parse(portfolio)
    option = root.find("./Trade[@id='EQ-CALL']/EquityOptionData")
    option.find("Quantity").text = "113.75"
    option.find("Strike").text = "98"
    option.find("./OptionData/OptionType").text = "Put"
    option.find("./OptionData/LongShort").text = "Short"
    option.find("./OptionData/ExerciseDates/ExerciseDate").text = "2025-12-04"
    option.find("./OptionData/Premiums/Premium/PayDate").text = "2025-04-04"
    forward = root.find("./Trade[@id='EQ-FWD']/EquityForwardData")
    forward.find("Maturity").text = "2026-01-04"
    forward.find("Strike").text = "109"
    root.write(portfolio, encoding="utf-8", xml_declaration=True)
    market = entry.parent / "marketdata.txt"
    source = market.read_text().replace("USD/EQ-CARRY-USD/A365/1Y 0.054", "USD/EQ-CARRY-USD/A365/1Y 0.059")
    market.write_text(source.replace("ACME/USD/1Y 0.017", "ACME/USD/1Y 0.022"))


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1", reason="fresh native ORE opt-in")
@pytest.mark.parametrize("variant", ["plus", "minus", "holdout"])
def test_fresh_native_equity_mixed_xva(tmp_path, variant):
    engine = Path(os.environ["INGOT_ORE_EXECUTABLE"])
    assert sha256(engine.read_bytes()).hexdigest() == _MANIFEST["oracle_executable_sha256"]
    native = tmp_path / "native"
    entry = _stage(native, variant)
    if variant == "holdout":
        own = tmp_path / "ingot"
        for path in (entry, _stage(own, "plus")):
            _alter_for_holdout(path)
    subprocess.run([str(engine), "Input/ore.xml"], cwd=native, check=True,
                   capture_output=True, text=True, timeout=35)
    output = native / "Output"
    if variant != "holdout":
        for name, frozen in _records(variant).items():
            assert (output / name).read_bytes() == frozen
    else:
        result = _run(own)
        assert result.returncode == 0, result.stdout + result.stderr
        _compare(own / "Output", {name: (output / name).read_bytes() for name in _MANIFEST["reports"]})
