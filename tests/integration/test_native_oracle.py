"""Opt-in acceptance against fresh, independent valuation runs."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = [
    "minimal_eur_swap", "multi_swap", "fx_gbp_usd", "eur_ois_bootstrap",
    "gbp_usd_ois_bootstrap", "eur_cap_floor", "swap_2y_payer",
    "swap_5y_receiver_spread", "swap_10y_payer_spread", "swap_30y_receiver",
]
PYTHONORE_EXPECTED = {
    "minimal_eur_swap": "ACCEPTED",
    "multi_swap": "UNSUPPORTED",
    "fx_gbp_usd": "UNSUPPORTED",
    "eur_ois_bootstrap": "DIAGNOSTIC_ONLY",
    "gbp_usd_ois_bootstrap": "UNSUPPORTED",
    "eur_cap_floor": "EXECUTION_FAILURE",
    "swap_2y_payer": "DIAGNOSTIC_ONLY",
    "swap_5y_receiver_spread": "ACCEPTED",
    "swap_10y_payer_spread": "DIAGNOSTIC_ONLY",
    "swap_30y_receiver": "ACCEPTED",
}
VALIDATION_FIXTURES = {
    "swap_2y_payer", "swap_5y_receiver_spread",
    "swap_10y_payer_spread", "swap_30y_receiver",
}


def load_harness():
    spec = importlib.util.spec_from_file_location("compare_native", ROOT / "scripts/compare_native.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stale_outputs_are_not_in_raw_fixture_copy(tmp_path):
    module = load_harness()
    fixture = tmp_path / "fixture"
    (fixture / "Input").mkdir(parents=True)
    (fixture / "Input/ore.xml").write_text("<ORE/>")
    (fixture / "Output").mkdir()
    (fixture / "Output/npv.csv").write_text("stale")
    (fixture / "ExpectedOutput").mkdir()
    (fixture / "ExpectedOutput/npv.csv").write_text("stale")
    target = tmp_path / "fresh"
    hashes = module.raw_fixture_copy(fixture, target)
    assert set(hashes) == {"Input/ore.xml"}
    assert not list(target.rglob("npv.csv"))


def test_empty_manifest_is_rejected(tmp_path):
    module = load_harness()
    xml = tmp_path / "ore.xml"
    xml.write_text("<ORE><Analytics><Analytic type='npv'><Parameter name='active'>N</Parameter></Analytic></Analytics></ORE>")
    with pytest.raises(ValueError, match="no active Analytics"):
        module.active_manifest(xml)


def test_pythonore_error_extraction_ignores_trailing_run_logs():
    module = load_harness()
    output = "Traceback (most recent call last):\n  EngineRunError: missing_zero_curve:EUR\nPricing: Curves Report OK\n"
    assert module.extract_exception(output) == "EngineRunError: missing_zero_curve:EUR"


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="set INGOT_NATIVE_ORACLE=1 to run native ORE/INGOT")
def test_unavailable_pythonore_does_not_disable_native_gate(tmp_path):
    output = tmp_path / "independent.json"
    command = [
        sys.executable, str(ROOT / "scripts/compare_native.py"),
        "--fixture", str(ROOT / "tests/fixtures/minimal_eur_swap"),
        "--pythonore-root", str(tmp_path / "missing-pythonore"),
        "--provenance-output", str(output),
    ]
    ore = os.environ.get("INGOT_ORE_EXECUTABLE")
    if ore:
        command += ["--native-ore", ore]
    result = subprocess.run(command, cwd=ROOT)
    report = json.loads(output.read_text())
    assert result.returncode == 0
    assert report["native_gate"]["status"] == "ACCEPTED"
    assert report["pythonore_status"] == "UNSUPPORTED"


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="set INGOT_NATIVE_ORACLE=1 to run native ORE/PythonORE/INGOT")
@pytest.mark.parametrize("fixture_name", FIXTURES)
def test_native_gate_and_independent_pythonore_outcomes(fixture_name, tmp_path):
    output = tmp_path / f"{fixture_name}.json"
    command = [
        sys.executable, str(ROOT / "scripts/compare_native.py"),
        "--fixture", str(
            ROOT / "tests/fixtures" /
            (Path("validation") / fixture_name if fixture_name in VALIDATION_FIXTURES else Path(fixture_name))
        ),
        "--provenance-output", str(output),
    ]
    ore = os.environ.get("INGOT_ORE_EXECUTABLE")
    if ore:
        command += ["--native-ore", ore]
    result = subprocess.run(command, cwd=ROOT)
    report = json.loads(output.read_text())
    assert report["native_gate"]["status"] == "ACCEPTED"
    assert report["status"] == "ACCEPTED"
    assert report["engines"]["native"]["exit_code"] == 0
    assert report["engines"]["ingot"]["exit_code"] == 0
    assert report["input_sha256"]
    assert report["native_gate"]["comparisons"]
    assert all(row["status"] == "ACCEPTED" for row in report["native_gate"]["comparisons"])
    assert result.returncode == 0
    assert report["ingot_source"]["commit"]
    assert report["ingot_source"]["source_tree_sha256"]
    versions = json.loads(report["engines"]["ingot"]["runtime_versions"]["output"])
    assert versions["QuantLib"]
    assert versions["numpy"]
    if fixture_name == "eur_cap_floor":
        pv_tolerances = [
            row["effective_tolerances"]
            for row in report["native_gate"]["comparisons"]
            if row["file"] == "flows.csv"
        ]
        assert pv_tolerances
        assert pv_tolerances[0]["PresentValue"] == {"atol": 2e-7, "rtol": 0.0}
        assert pv_tolerances[0]["PresentValue(Base)"] == {"atol": 2e-7, "rtol": 0.0}
        npv_tolerances = [
            row["effective_tolerances"]
            for row in report["native_gate"]["comparisons"]
            if row["file"] == "npv.csv"
        ]
        assert npv_tolerances[0]["NPV"] == {"atol": 5e-7, "rtol": 0.0}
    assert report["pythonore_status"] == PYTHONORE_EXPECTED[fixture_name]
    if fixture_name in {"swap_2y_payer", "swap_10y_payer_spread"}:
        payer_rows = report["pythonore_comparisons"]
        npv_rows = [row for row in payer_rows if row["file"] == "npv.csv"]
        flow_rows = [row for row in payer_rows if row["file"] == "flows.csv"]
        assert npv_rows and all(row["status"] == "ACCEPTED" for row in npv_rows)
        assert flow_rows and all(row["status"] == "DIAGNOSTIC_ONLY" for row in flow_rows)
        amount_pair = {
            "swap_2y_payer": "-14194.4444 vs 14194.4444",
            "swap_10y_payer_spread": "-50694.4444 vs 50694.4444",
        }[fixture_name]
        assert all("Amount mismatch" in row["error"] for row in flow_rows)
        assert all(amount_pair in row["error"] for row in flow_rows)
        assert all("PresentValue mismatch" in row["error"] for row in flow_rows)
    if fixture_name == "eur_ois_bootstrap":
        npv_rows = [row for row in report["pythonore_comparisons"] if row["file"] == "npv.csv"]
        assert npv_rows and all("268.285" in row["error"] for row in npv_rows)
    if fixture_name in {"multi_swap", "fx_gbp_usd", "gbp_usd_ois_bootstrap"}:
        assert "NotImplementedError:" in report["engines"]["pythonore"]["reason"]
    if fixture_name == "eur_cap_floor":
        assert "EngineRunError:" in report["engines"]["pythonore"]["reason"]
        assert "missing_zero_curve:EUR" in report["engines"]["pythonore"]["reason"]
