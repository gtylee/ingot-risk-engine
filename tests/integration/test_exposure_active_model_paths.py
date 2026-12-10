"""Active ORE calibrations cannot silently fall back to configured seeds."""
from dataclasses import replace
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


ENTRY = NATIVE_EXAMPLES / "Exposure/Input/ore_ccs.xml"
ORACLE = Path(os.environ.get(
    "INGOT_ORE_EXECUTABLE",
    os.environ.get("INGOT_PINNED_ENGINE_SOURCE", "/Users/gordonlee/Documents/Engine")
    + "/build/apple-make-relwithdebinfo-arm64/App/ore",
))


@pytest.mark.skipif(not ENTRY.is_file(), reason="pinned ORE CCS input is unavailable")
def test_active_ore_model_rejects_unfitted_override_source():
    from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
    from ingot.errors import UnsupportedInputError

    with pytest.raises(UnsupportedInputError, match="active LGM calibration; its selected calibrated fit is required"):
        load_ore_exposure_model(ENTRY)


@pytest.mark.skipif(not ENTRY.is_file(), reason="pinned ORE CCS input is unavailable")
def test_active_ccs_fx_fit_uses_exact_selected_curve_from_source_assembly(tmp_path):
    from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
        build_exposure_ccs_fx_calibration_inputs,
        fit_exposure_ccs_fx_basket,
    )
    from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
        build_exposure_ccs_ir_calibration_inputs,
        fit_exposure_ccs_ir_basket,
    )
    from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
        generate_exposure_ccs_calibrated_paths,
    )

    examples = tmp_path / "Examples"
    shutil.copytree(NATIVE_EXAMPLES / "Input", examples / "Input")
    shutil.copytree(NATIVE_EXAMPLES / "Exposure/Input", examples / "Exposure/Input")
    entry = examples / "Exposure/Input/ore_ccs.xml"
    assembly = assemble_exposure_market(entry)
    selected = assembly.ccs_calibration_market
    assert selected is not None
    curve_reference = "Yield/USD/USD-IN-EUR"
    assert curve_reference in selected.curve_objects
    assert curve_reference in assembly.available_curves
    assert selected.curve_max_abs_quote_residual[curve_reference] < 1e-8
    assert curve_reference in assembly.curve_quote_evidence
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=selected,
        role=assembly.roles["lgmcalibration"].selector,
        source_files=assembly.source_files,
    )
    ir_results = {
        factor: fit_exposure_ccs_ir_basket(basket)
        for factor, basket in ir_inputs.baskets.items()
    }
    assert ir_results and all(result.success for result in ir_results.values())

    # Model a source route where this selected object is available to the
    # assembly but omitted from the CCS calibration closure. The exact
    # selected reference must still bind; no alternate curve may be inferred.
    curves = dict(selected.curve_objects)
    curves.pop(curve_reference)
    blockers = dict(selected.curve_blockers)
    blockers[curve_reference] = "omitted by the calibration closure"
    curve_hashes = dict(selected.curve_quote_key_sha256)
    curve_hashes.pop(curve_reference, None)
    residuals = dict(selected.curve_max_abs_quote_residual)
    residuals.pop(curve_reference, None)
    incomplete = replace(
        selected,
        curve_objects=curves,
        curve_blockers=blockers,
        curve_quote_key_sha256=curve_hashes,
        curve_max_abs_quote_residual=residuals,
    )

    with pytest.raises(ExposureCcsMarketError, match="selected FX discount curves are unavailable"):
        build_exposure_ccs_fx_calibration_inputs(
            market=incomplete,
            source_files=assembly.source_files,
            ir_inputs=ir_inputs,
            ir_results=ir_results,
        )

    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=incomplete,
        source_files=assembly.source_files,
        ir_inputs=ir_inputs,
        ir_results=ir_results,
        available_curves=assembly.available_curves,
    )
    assert len(fx_inputs.baskets) == 4
    fx_results = {
        factor: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
        for factor, basket in fx_inputs.baskets.items()
    }
    assert all(result.sigma_values for result in fx_results.values())
    paths = generate_exposure_ccs_calibrated_paths(
        assembly, ir_inputs, ir_results, fx_results
    )
    assert paths.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert paths.scenarios.path_ids == tuple(range(1000))
    assert len(paths.scenarios.grid.calendar_dates) == 243
    replay = generate_exposure_ccs_calibrated_paths(
        assembly, ir_inputs, ir_results, fx_results
    )
    assert (paths.stream_algorithm, paths.stream_seed) == (
        replay.stream_algorithm, replay.stream_seed)
    for field in ("rate_states", "fx_spots", "numeraires"):
        left, right = getattr(paths.scenarios, field), getattr(replay.scenarios, field)
        assert left.keys() == right.keys()
        assert all((left[key] == right[key]).all() for key in left)


@pytest.mark.parametrize(("field", "value"), (("PaymentLag", "30"), ("EOM", "true")))
def test_active_resettable_ccs_curve_rejects_unimplemented_convention_fields(
    tmp_path, field, value,
):
    """Unsupported resettable fields become selected-curve blockers, not ignored inputs."""
    from ingot.adapters.ore_exposure_market import assemble_exposure_market

    examples = tmp_path / "Examples"
    shutil.copytree(NATIVE_EXAMPLES / "Input", examples / "Input")
    shutil.copytree(NATIVE_EXAMPLES / "Exposure/Input", examples / "Exposure/Input")
    conventions = examples / "Input/conventions.xml"
    tree = ET.parse(conventions)
    selected = next(node for node in tree.getroot().findall("./CrossCurrencyBasis")
                    if node.findtext("./Id") == "EUR-USD-XCCY-BASIS-CONVENTIONS")
    ET.SubElement(selected, field).text = value
    tree.write(conventions, encoding="utf-8", xml_declaration=True)

    assembly = assemble_exposure_market(examples / "Exposure/Input/ore_ccs.xml")
    assert assembly.ccs_calibration_market is not None
    blocker = assembly.ccs_calibration_market.curve_blockers[
        "Yield/USD/USD-IN-EUR"
    ]
    assert f"unsupported fields: {field}" in blocker


@pytest.mark.parametrize(("quote", "replacement", "reason"), (
    ("FXFWD/RATE/EUR/USD/3M", "FXFWD/RATE/USD/EUR/3M", "pair orientation"),
    ("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/2Y",
     "CC_BASIS_SWAP/BASIS_SPREAD/USD/6M/EUR/3M/2Y", "tenor differs"),
))
def test_active_resettable_ccs_curve_rejects_wrong_quote_orientation_or_tenor(
    tmp_path, quote, replacement, reason,
):
    from ingot.adapters.ore_exposure_market import assemble_exposure_market

    examples = tmp_path / "Examples"
    shutil.copytree(NATIVE_EXAMPLES / "Input", examples / "Input")
    shutil.copytree(NATIVE_EXAMPLES / "Exposure/Input", examples / "Exposure/Input")
    curve_config = examples / "Input/curveconfig.xml"
    tree = ET.parse(curve_config)
    selected_curve = next(node for node in tree.getroot().findall("./YieldCurves/YieldCurve")
                          if node.findtext("./CurveId") == "USD-IN-EUR")
    matches = [node for node in selected_curve.findall(".//Quote") if node.text == quote]
    assert len(matches) == 1
    matches[0].text = replacement
    tree.write(curve_config, encoding="utf-8", xml_declaration=True)

    assembly = assemble_exposure_market(examples / "Exposure/Input/ore_ccs.xml")
    assert assembly.ccs_calibration_market is not None
    blocker = assembly.ccs_calibration_market.curve_blockers["Yield/USD/USD-IN-EUR"]
    assert reason in blocker


@pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not ORACLE.is_file(),
    reason="fresh original CCS native oracle comparison is opt-in",
)
def test_original_ccs_cli_matches_fresh_native_pathwise_outputs(tmp_path):
    """Exercise the user CLI against native ORE from separate raw input copies."""
    examples = tmp_path / "Examples"
    native_examples = tmp_path / "NativeExamples"
    for root in (examples, native_examples):
        shutil.copytree(NATIVE_EXAMPLES / "Input", root / "Input")
        shutil.copytree(NATIVE_EXAMPLES / "Exposure/Input", root / "Exposure/Input")
    candidate = examples / "Exposure"
    native = native_examples / "Exposure"

    def raw_hashes(root):
        return {
            path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()
        }

    assert raw_hashes(examples) == raw_hashes(native_examples)
    native_run = subprocess.run(
        [str(ORACLE), "Input/ore_ccs.xml"], cwd=native,
        capture_output=True, text=True, check=False,
    )
    assert native_run.returncode == 0, native_run.stdout + native_run.stderr
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    candidate_run = subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore_ccs.xml"], cwd=candidate,
        env=env, capture_output=True, text=True, check=False,
    )
    # The public CLI returns success once requested core analytics complete;
    # supplemental market reports remain explicitly incomplete in the receipt.
    assert candidate_run.returncode == 0, candidate_run.stdout + candidate_run.stderr
    candidate_output = candidate / "Output/ccs"
    native_output = native / "Output/ccs"
    manifest = json.loads((candidate_output / "ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"] is True
    assert manifest["complete"] is False
    artifact_status = {row["name"]: row["status"] for row in manifest["artifacts"]}
    assert artifact_status["npv"] == "COMPLETE"
    assert artifact_status["scenario_cube"] == "COMPLETE"
    assert artifact_status["cva_and_exposure"] == "COMPLETE"
    assert any(status in {"PARTIAL", "UNSUPPORTED"} for status in artifact_status.values())
    for name in ("npv.csv", "rawcube.csv", "xva.csv"):
        assert (candidate_output / name).is_file()
        assert (native_output / name).is_file()

    with (candidate_output / "npv.csv").open(newline="") as stream:
        candidate_npv = {row["#TradeId"]: float(row["NPV(Base)"])
                         for row in csv.DictReader(stream)}
    with (native_output / "npv.csv").open(newline="") as stream:
        native_npv = {row["#TradeId"]: float(row["NPV(Base)"])
                      for row in csv.DictReader(stream)}
    assert candidate_npv.keys() == native_npv.keys()
    assert len(candidate_npv) == 3
    assert all(abs(candidate_npv[key] - native_npv[key]) <= 5e-5
               for key in candidate_npv)

    import numpy as np

    rows = 0
    with (candidate_output / "rawcube.csv").open(newline="") as left, \
            (native_output / "rawcube.csv").open(newline="") as right:
        candidate_rows, native_rows = csv.DictReader(left), csv.DictReader(right)
        for candidate_row, native_row in zip(candidate_rows, native_rows):
            key_fields = ("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth")
            assert tuple(candidate_row[key] for key in key_fields) == tuple(
                native_row[key] for key in key_fields)
            actual, expected = float(candidate_row["Value"]), float(native_row["Value"])
            tolerance = abs(float(np.spacing(np.float32(expected)))) + 0.000101
            assert abs(actual - expected) <= tolerance
            rows += 1
        assert next(candidate_rows, None) is None
        assert next(native_rows, None) is None
    assert rows == 726_003
    assert (candidate_output / "xva.csv").read_bytes() == (native_output / "xva.csv").read_bytes()
