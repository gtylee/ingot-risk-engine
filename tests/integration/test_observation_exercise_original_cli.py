"""Opt-in actual original XML CLI publication with a raw-only staged source."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import csv
import json
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.cli import main


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_CLI") != "1",
                    reason="set INGOT_EXERCISE_CLI=1 for the raw-source CLI gate")
def test_original_exercise_cli_publishes_only_verified_scope(tmp_path, capsys):
    examples = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))
    if not (examples / "Exposure/Input/ore_swaption.xml").exists():
        pytest.skip("raw ORE source unavailable")
    target = tmp_path / "Examples"
    shutil.copytree(examples / "Input", target / "Input")
    shutil.copytree(examples / "Exposure/Input", target / "Exposure/Input")
    entrypoint = target / "Exposure/Input/ore_swaption.xml"
    simulation = entrypoint.with_name("simulation.xml")
    tree = ET.parse(simulation)
    samples = tree.find("./Parameters/Samples")
    if samples is None:
        samples = tree.find(".//Samples")
    assert samples is not None
    samples.text = "16"
    tree.write(simulation)
    output = target / "Exposure/Output/swaption"
    assert not output.exists()
    assert main([str(entrypoint)]) == 255
    assert "Original request remains incomplete" in capsys.readouterr().out

    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["capability"] == "exposure_observation_exercise"
    assert manifest["error"] is None and not manifest["complete"]
    scope = next(row for row in manifest["artifacts"] if row["name"] == "observation_exercise")
    assert scope["status"] == "COMPLETE"
    assert len(scope["included_trades"]) == 13 and not scope["excluded_trades"]
    assert scope["complete_netting_sets"] == ["CPTY_A", "CPTY_B"]
    assert not scope["omitted_incomplete_netting_sets"]
    assert not scope["strict_parity_claim"]
    simulation_scope = next(row for row in manifest["artifacts"] if row["name"] == "simulation")
    assert simulation_scope["status"] == "COMPLETE"
    assert scope["path_count"] == 16 and scope["observation_count"] == 82
    assert all(not (output / name).exists() for name in (
        "additional_results.csv", "calibration.csv", "curves.csv", "rawcube_observation_scoped.csv",
        "netcube_observation_scoped.csv", "xva_observation_scoped.csv"))
    assert all((output / name).is_file() for name in (
        "npv.csv", "flows.csv", "additional_results_pricing_scoped.csv",
        "calibration_rates_fx_scoped.csv",
        "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv", "xva.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_nettingset_CPTY_B.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "cva_sensitivity_nettingset_CPTY_B.csv",
        "colva_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_B.csv"))
    statuses = {a["name"]: a["status"] for a in manifest["artifacts"]}
    assert statuses["npv"] == statuses["cashflow"] == "COMPLETE"
    assert statuses["additional_results"] == statuses["calibration"] == "PARTIAL"
    assert len(tuple(csv.DictReader((output / "npv.csv").open()))) == 13
    assert len(tuple(csv.DictReader((output / "flows.csv").open()))) == 794
    assert all((output / name).is_file() for name in manifest["computed_report_files"])
    assert set(manifest["computed_report_files"]) == {
        path.name for path in output.iterdir()
        if path.name not in {"ingot_original_report_manifest.json", "log.txt"}}

    def cube(path):
        with path.open() as stream:
            return {(r["#Id"], r["DateIndex"], r["Sample"]): r for r in csv.DictReader(stream)}

    rows = cube(output / "rawcube.csv")
    assert len(rows) == 13 * (81 * 16 + 1)
    netrows = cube(output / "netcube.csv")
    assert len(netrows) == 2 * (81 * 16 + 1)
    xva = tuple(csv.DictReader((output / "xva.csv").read_text().splitlines()))
    assert len(xva) == 15
    assert {row["NettingSetId"] for row in xva if not row["#TradeId"]} == {"CPTY_A", "CPTY_B"}

    native_path = os.environ.get("INGOT_EXERCISE_CLI_NATIVE_OUTPUT")
    if native_path:
        # Independently generated native outputs are used only after CLI
        # completion, never copied into the raw source directory.
        native = Path(native_path)
        assert (output / "npv.csv").read_bytes() == (native / "npv.csv").read_bytes()
        def keyed(path, keys):
            with path.open() as stream:
                return {tuple(row[k] for k in keys): row for row in csv.DictReader(stream)}
        flow_keys = ("#TradeId", "LegNo", "CashflowNo")
        actual = keyed(output / "flows.csv", flow_keys)
        expected = keyed(native / "flows.csv", flow_keys)
        assert actual.keys() == expected.keys()
        for key, row in actual.items():
            for field, value in row.items():
                if field in ("PresentValue", "PresentValue(Base)"):
                    assert float(value) == pytest.approx(float(expected[key][field]), abs=1e-7, rel=0.)
                else:
                    assert value == expected[key][field]
        add_keys = ("#TradeId", "ResultId", "ResultType")
        actual = keyed(output / "additional_results_pricing_scoped.csv", add_keys)
        expected = keyed(native / "additional_results.csv", add_keys)
        assert len(actual) == 134 and actual.keys() <= expected.keys()
        for key,row in actual.items():
            if key[2] == "double":
                assert float(row["ResultValue"]) == pytest.approx(
                    float(expected[key]["ResultValue"]), abs=1e-7, rel=0.)
            else:
                assert row["ResultValue"] == expected[key]["ResultValue"]
        # Native model serialization prints the first knot/value at six
        # significant digits, subsequent values at full precision. Compare
        # each independently generated retained schedule at its printed bound.
        _assert_retained_calibrated_model(output, native)
        reference = cube(native / "rawcube.csv")
        assert set(rows) == set(reference)
        assert all(rows[key]["Date"] == reference[key]["Date"] for key in rows)
        for tid in scope["included_trades"]:
            keys = [key for key in rows if key[0] == tid]
            actual = np.array([float(rows[key]["Value"]) for key in keys])
            expected = np.array([float(reference[key]["Value"]) for key in keys])
            assert np.sqrt(np.mean((actual-expected)**2)/np.mean(expected**2)) < 2e-4
        ref_xva = {(r["#TradeId"],r["NettingSetId"]): float(r["CVA"])
                   for r in csv.DictReader((native / "xva.csv").read_text().splitlines())}
        for row in xva:
            assert float(row["CVA"]) == pytest.approx(
                ref_xva[row["#TradeId"], row["NettingSetId"]], rel=5e-4, abs=.01)


def _assert_retained_calibrated_model(output, native):
    actual = {}
    with (output / "calibration_rates_fx_scoped.csv").open() as stream:
        for row in csv.DictReader(stream):
            actual.setdefault((row["#Factor"],row["Parameter"]), []).append(
                (float(row["StartTime"]),float(row["Value"])))
    with (native / "calibration.csv").open() as stream:
        model = ET.fromstring(list(csv.reader(stream))[1][0])
    def check(factor, parameter, branch):
        times = [float(t.strip()) for t in branch.findtext("TimeGrid","").split(",") if t.strip()]
        values = [float(t.strip()) for t in branch.findtext("InitialValue").split(",")]
        observed = actual.pop((factor,parameter))
        assert len(observed) == len(values) == len(times)+1
        for i,((start,value),time,expected) in enumerate(zip(observed, (0.,*times),values)):
            assert start == pytest.approx(time, rel=0., abs=1e-6 if i == 1 else 1e-14)
            assert value == pytest.approx(expected, rel=0., abs=5e-7 if i == 0 else 1e-11)
    for ir in model.findall("./InterestRateModels/LGM"):
        factor = f"IR:{ir.get('key')}"
        check(factor, "alpha", ir.find("Volatility"))
        check(factor, "kappa", ir.find("Reversion"))
        # The original source sets shift horizon zero and scaling one.
        assert actual.pop((factor,"shift")) == [(0.,0.)]
        assert actual.pop((factor,"scaling")) == [(0.,1.)]
    for fx in model.findall("./ForeignExchangeModels/CrossCcyLGM"):
        factor = f"FX:{fx.get('foreignCcy')}{fx.findtext('DomesticCcy')}"
        check(factor, "sigma", fx.find("Sigma"))
    assert not actual
