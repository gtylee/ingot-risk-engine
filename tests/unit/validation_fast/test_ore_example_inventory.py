from __future__ import annotations

import csv
from hashlib import sha256
import importlib.util
import json
import sys
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


inventory = load_script("ore_example_inventory")
runner = load_script("run_ore_examples_fast")


def _minimal_setup_source_files(source_input: Path) -> dict[str, Path]:
    from ingot.adapters.minimal_setup_request import resolve_minimal_setup_request

    request = resolve_minimal_setup_request(
        source_input / "ore.xml", working_directory=source_input.parent)
    root = source_input.resolve()
    return {name: path for name, path in request.files.items() if path.parent == root}


def test_recorded_example51_comparison_is_post_run_and_npv_byte_exact(tmp_path):
    case = {"entrypoint": "Examples/Legacy/Example_51/Input/ore.xml",
            "case_root": "Examples/Legacy/Example_51"}
    active = [{"type": "npv", "parameters": {"outputFileName": "npv.csv"}}]
    recorded_path = "Examples/Legacy/Example_51/ExpectedOutput/npv.csv"
    recorded = b"#TradeId,NPV\nA,1.000000\nB,2.000000\n"
    source = MemorySource({recorded_path: recorded})
    (tmp_path / "npv.csv").write_bytes(recorded)
    result = runner.compare_recorded_example51(source, case, tmp_path, active)
    assert result["status"] == "PASS"
    assert result["reports"]["npv"]["byte_identical"]
    (tmp_path / "npv.csv").write_bytes(recorded.replace(b"1.000000", b"1.000001"))
    changed = runner.compare_recorded_example51(source, case, tmp_path, active)
    assert changed["status"] == "FAIL"
    assert not changed["reports"]["npv"]["byte_identical"]


def _acceptance_case(entrypoint="Examples/Legacy/Example_51/Input/ore.xml", *,
                    recorded=None, original_status="ACCEPTED_COMPLETE_REPORT_MANIFEST"):
    original = {"status": original_status}
    if recorded is not None:
        original["recorded_comparison"] = {"status": recorded}
    return {"entrypoint": entrypoint, "ingot_original": original}


def test_numerical_acceptance_is_not_run_when_comparisons_are_disabled():
    report = runner._numerical_acceptance_evidence(
        [_acceptance_case(recorded="PASS")], compare_recorded=False,
        compare_pythonore=False, reference_lanes=[])

    assert report["numerical_acceptance_status"] == "NOT_RUN"
    assert report["recorded_output_diagnostic_status"] == "NOT_RUN"
    assert report["fresh_matched_native_acceptance_status"] == "NOT_RUN"
    assert report["numerical_evidence_by_case"][0]["numerical_acceptance_status"] == "NOT_RUN"


def test_recorded_not_applicable_is_not_numerical_evidence():
    report = runner._numerical_acceptance_evidence(
        [_acceptance_case("Examples/Exposure/Input/ore_fx.xml", recorded="NOT_APPLICABLE")],
        compare_recorded=True, compare_pythonore=False, reference_lanes=[])

    assert report["numerical_acceptance_status"] == "NOT_RUN"
    assert report["recorded_output_diagnostic_status"] == "NOT_APPLICABLE"
    assert report["numerical_evidence_by_case"][0]["numerical_acceptance_status"] == "NOT_RUN"


def test_example51_recorded_output_pass_remains_bounded_acceptance_not_native():
    report = runner._numerical_acceptance_evidence(
        [_acceptance_case(recorded="PASS")], compare_recorded=True,
        compare_pythonore=False, reference_lanes=[])

    assert report["numerical_acceptance_status"] == "PASS"
    assert report["numerical_evidence_by_case"][0]["numerical_acceptance_basis"] == [
        "RECORDED_OUTPUT_DIAGNOSTIC"]
    assert report["fresh_matched_native_acceptance_status"] == "NOT_RUN"


def test_derived_pythonore_pricing_comparison_cannot_accept_original_request():
    case = _acceptance_case(
        "Examples/MinimalSetup/Input/ore.xml", original_status="INCOMPLETE_REQUESTED_ANALYTICS")
    case["pythonore_reference_input_lane"] = "DERIVED_PRICING_ONLY"
    case["pythonore_reference_lanes"] = {
        "historical": {"comparison": {"status": "PASS"}},
    }

    report = runner._numerical_acceptance_evidence(
        [case], compare_recorded=False, compare_pythonore=True,
        reference_lanes=["historical"])

    assert report["numerical_acceptance_status"] == "NOT_ACHIEVED"
    assert report["pythonore_original_raw_comparison_status"] == "NOT_RUN"
    assert report["pythonore_derived_pricing_only_comparison_status"] == "PASS"
    assert report["numerical_evidence_by_case"][0][
        "pythonore_derived_pricing_only_comparison_status"] == "PASS"
    assert report["numerical_evidence_by_case"][0]["numerical_acceptance_basis"] == []


class MemorySource:
    def __init__(self, files: dict[str, bytes]):
        self.repo = "memory"
        self.commit = inventory.ORE_COMMIT
        self.files = {
            path: inventory.GitFile(path, "100644", f"blob-{index}")
            for index, path in enumerate(files)
        }
        self._values = files

    def read(self, path: str) -> bytes:
        return self._values[path]


def test_minimal_setup_pythonore_reference_view_is_explicit_and_pinned(tmp_path):
    source_input = Path(runner.DEFAULT_ORE_ROOT) / "Examples/MinimalSetup/Input"
    source_examples = Path(runner.DEFAULT_ORE_ROOT) / "Examples"
    examples = tmp_path / "Examples"
    case_root = examples / "MinimalSetup"
    entrypoint = case_root / "Input" / "alternate-entrypoint.xml"
    entrypoint.parent.mkdir(parents=True)
    for name, source in _minimal_setup_source_files(source_input).items():
        shutil.copyfile(source, entrypoint.parent / name)
    shared = examples / "Input"
    shared.mkdir(parents=True)
    shutil.copyfile(source_examples / "Input/pricingengine.xml", shared / "pricingengine.xml")
    root=ET.parse(source_input/"ore.xml").getroot()
    for node in root.findall("./Markets/Parameter"):
        node.text="default"
    entrypoint.write_bytes(ET.tostring(root,encoding="utf-8",xml_declaration=True))
    case = {
        "entrypoint": "renamed.xml",
        "source_xml_sha256": "0" * 64,
    }

    projection = runner._normalize_minimal_setup_pythonore_selector(
        runner.MINIMAL_SETUP_SOURCE_COMMIT, case, entrypoint)

    assert projection["status"] == "SOURCE_BOUNDED_REFERENCE_VIEW"
    assert projection["source_entrypoint_sha256"] != "0" * 64
    assert projection["projected_entrypoint_sha256"] == sha256(entrypoint.read_bytes()).hexdigest()
    root = ET.parse(entrypoint).getroot()
    assert [(row.get("name"), row.text) for row in root.findall("./Markets/Parameter")] == [
        (name, "default") for name in
        ("lgmcalibration","fxcalibration","pricing","simulation")]


def test_minimal_setup_pythonore_reference_view_ignores_unrelated_xml(tmp_path):
    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE><Markets/></ORE>", encoding="utf-8")
    case = {"entrypoint": runner.MINIMAL_SETUP_ENTRYPOINT,
            "source_xml_sha256": "0" * 64}

    assert runner._normalize_minimal_setup_pythonore_selector(
        runner.MINIMAL_SETUP_SOURCE_COMMIT, case, entrypoint) is None


def _xva_csv(*, cva_delta=0.0, dva_delta=0.0):
    schema = runner.REPORT_SCHEMAS["xva"]
    output = __import__("io").StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(schema.columns)
    for trade_id in ("", "Swap_20y"):
        row = []
        for name in schema.columns:
            if name == "#TradeId":
                value = trade_id
            elif name == "NettingSetId":
                value = "CPTY_A"
            elif name == "AllocationMethod":
                value = "None"
            elif name == "CVA":
                value = str(10.0 + cva_delta)
            elif name == "DVA":
                value = str(20.0 + dva_delta)
            elif name in schema.numeric:
                value = "0.0"
            else:
                value = ""
            row.append(value)
        writer.writerow(row)
    return output.getvalue().encode()


def test_minimal_setup_recorded_xva_is_reported_as_diagnostic_not_acceptance(tmp_path):
    reference_path = "Examples/MinimalSetup/ExpectedOutput/xva.csv"
    source = MemorySource({reference_path: _xva_csv()})
    case = {"case_root": "Examples/MinimalSetup"}
    (tmp_path / "xva.csv").write_bytes(_xva_csv(cva_delta=2.5, dva_delta=0.5))

    result = runner._compare_minimal_setup_recorded_xva(source, case, tmp_path)

    assert result["classification"] == "DIAGNOSTIC_ONLY"
    assert result["status"] == "DIFFERS_FROM_RECORDED"
    assert result["structural_schema_and_keys"] == "PASS"
    assert result["max_absolute_error_by_column_eur"]["CVA"] == 2.5
    assert result["max_absolute_error_by_column_eur"]["DVA"] == 0.5
    assert result["native_numerical_acceptance"] == "NOT_RUN"


def test_minimal_setup_xva_recorded_diagnostic_never_accepts_original_request():
    case = _acceptance_case(
        runner.MINIMAL_SETUP_ENTRYPOINT,
        original_status="INCOMPLETE_REQUESTED_ANALYTICS")
    case["ingot_original"]["recorded_minimal_setup_xva_diagnostic"] = {
        "classification": "DIAGNOSTIC_ONLY", "status": "DIFFERS_FROM_RECORDED",
        "max_absolute_error_by_column_eur": {"CVA": 420.1539},
    }

    report = runner._numerical_acceptance_evidence(
        [case], compare_recorded=True, compare_pythonore=False, reference_lanes=[])

    assert report["numerical_acceptance_status"] == "NOT_ACHIEVED"
    assert report["minimal_setup_xva_recorded_output_diagnostic_status"] == "DIFFERS_FROM_RECORDED"
    evidence = report["numerical_evidence_by_case"][0]
    assert evidence["recorded_minimal_setup_xva_diagnostic_status"] == "DIFFERS_FROM_RECORDED"
    assert evidence["fresh_matched_native_acceptance_status"] == "NOT_RUN"
    assert "RECORDED_MINIMAL_SETUP_XVA_DIAGNOSTIC_ONLY" in evidence["numerical_acceptance_basis"]


def source_case() -> MemorySource:
    prefix = "Examples/Acceptance/Input/"
    files = {
        prefix + "ore.xml": b"""<ORE>
          <Setup>
            <Parameter name="asofDate">2025-01-02</Parameter>
            <Parameter name="inputPath">Input</Parameter>
            <Parameter name="outputPath">Output</Parameter>
            <Parameter name="marketDataFile">market.txt</Parameter>
            <Parameter name="fixingDataFile">fixings.txt</Parameter>
            <Parameter name="curveConfigFile">curveconfig.xml</Parameter>
            <Parameter name="conventionsFile">conventions.xml</Parameter>
            <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
            <Parameter name="portfolioFile">portfolio.xml</Parameter>
          </Setup>
          <Markets><Parameter name="pricing">default</Parameter></Markets>
          <Analytics>
            <Analytic type="npv"><Parameter name="active">Y</Parameter><Parameter name="outputFileName">npv.csv</Parameter></Analytic>
            <Analytic type="cashflow"><Parameter name="active">Y</Parameter><Parameter name="outputFileName">flows.csv</Parameter></Analytic>
            <Analytic type="sensitivity">
              <Parameter name="active">Y</Parameter>
              <Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
              <Parameter name="marketConfigFile">simulation.xml</Parameter>
              <Parameter name="parSensitivity">Y</Parameter>
              <Parameter name="sensitivityOutputFile">sensitivity.csv</Parameter>
              <Parameter name="parSensitivityOutputFile">parsensitivity.csv</Parameter>
              <Parameter name="outputSensitivityThreshold">0.000001</Parameter>
            </Analytic>
          </Analytics>
        </ORE>""",
        prefix + "market.txt": b"EUR,2025-01-02,0.02\n",
        prefix + "fixings.txt": b"EUR-EURIBOR-6M,2025-01-02,0.02\n",
        prefix + "curveconfig.xml": b"<CurveConfig><CurveId>EUR6M</CurveId><DayCounter>A360</DayCounter></CurveConfig>",
        prefix + "conventions.xml": b"<Conventions><Convention id=\"EUR-6M\"><Calendar>TARGET</Calendar></Convention></Conventions>",
        prefix + "todaysmarket.xml": b"<TodaysMarket><Configuration id=\"default\"/><DiscountingCurves id=\"default\"><DiscountingCurve currency=\"EUR\">EUR6M</DiscountingCurve></DiscountingCurves></TodaysMarket>",
        prefix + "portfolio.xml": b"<Portfolio><Trade id=\"swap-1\"><TradeType>Swap</TradeType><SwapData><LegType>Fixed</LegType><Currency>EUR</Currency></SwapData></Trade></Portfolio>",
        prefix + "sensitivity.xml": b"""<SensitivityAnalysis>
          <DiscountCurves><DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize><ShiftScheme>Central</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors><ParConversion><Instruments>IRS,IRS</Instruments></ParConversion></DiscountCurve></DiscountCurves>
          <QuoteCurves><QuoteCurve id="EUR6M"><ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize><ShiftQuotes>DEP,IRS</ShiftQuotes></QuoteCurve></QuoteCurves>
          <CrossGammaFilter><Filter key="IR_FD">EUR</Filter></CrossGammaFilter>
        </SensitivityAnalysis>""",
        prefix + "simulation.xml": b"<Simulation><Market><BaseCurrency>EUR</BaseCurrency><YieldCurves><Tenors>1Y,5Y</Tenors></YieldCurves><Indices><Index>EUR-EURIBOR-6M</Index></Indices></Market></Simulation>",
    }
    return MemorySource(files)


def test_inventory_closes_raw_inputs_and_records_sensitivity_risk_dimensions():
    source = source_case()
    report = inventory.build_inventory(source)
    assert report["source"]["commit"] == inventory.ORE_COMMIT
    assert report["summary"]["entrypoint_count"] == 1
    case = report["cases"][0]
    assert case["dependency_closed"] is True
    assert case["inventory_status"] == "INVENTORIED"
    assert case["static_ingot_analytics_status"] == "REQUESTS_ANALYTICS_OUTSIDE_PRICING_SLICE"
    assert case["requested_scope"] == "FULL_REQUESTED_ANALYTICS"
    assert case["sensitivity"]["state"] == "ACTIVE"
    assert case["sensitivity"]["ingot_sensitivity_executable"] is False
    assert case["sensitivity"]["risk_factor_categories"] == ["DiscountCurves", "QuoteCurves"]
    assert case["sensitivity"]["par_zero_quote_risk"] == {
        "par": "DECLARED", "zero": "NOT_DECLARED", "quote": "DECLARED"
    }
    assert case["sensitivity"]["report_keys"].startswith("NOT_IN_INPUT_XML")
    config = report["sensitivity_configs"]["Examples/Acceptance/Input/sensitivity.xml"]
    assert config["risk_factor_categories"] == ["DiscountCurves", "QuoteCurves"]
    assert config["control_sections"] == ["CrossGammaFilter"]
    assert any(item["tag"] == "CrossGammaFilter"
               for item in config["scheme_delta_gamma_fields"])
    assert config["risk_dimensions"][0]["bump"] == {
        "ShiftType": "Absolute", "ShiftSize": "0.0001",
        "ShiftScheme": "Central", "ShiftTenors": "1Y,5Y",
    }
    assert case["simulation_market_nodes"][0]["tag"] == "Market"
    assert case["bermudan_coverage"]["state"] == "N/A"
    assert {item["path"] for item in case["raw_dependency_closure"]} == set(source.files)


def test_file_parameter_classifier_does_not_treat_boolean_flags_as_paths():
    assert not inventory._is_file_parameter("exposureProfiles", "Y")
    assert not inventory._is_file_parameter("outputSensitivityThreshold", "0.000001")
    assert inventory._is_file_parameter("sensitivityConfigFile", "sensitivity.xml")


def test_exact_source_minimal_setup_routes_before_generic_parser(monkeypatch,tmp_path):
    from ingot.engine import EngineCapabilityDispatch, EngineCapabilityStatus
    from ingot import engine

    entrypoint=tmp_path/'Input'/'ore.xml'
    entrypoint.parent.mkdir()
    entrypoint.write_text('<ORE/>',encoding='utf-8')
    monkeypatch.setattr(engine,"dispatch_ore_capability",lambda path,working_directory=None:
        EngineCapabilityDispatch("minimal_setup_joint_eur_gbp_diagnostic",
                                 EngineCapabilityStatus.RESOLVED,request=object()))

    result=runner._parse_probe(entrypoint)

    assert result["status"]=="ROUTED_MINIMAL_SETUP_DIAGNOSTIC"
    assert "joint EUR/GBP diagnostic capability" in result["reason"]


def test_minimal_setup_partial_reports_validate_real_cli_artifacts(tmp_path,monkeypatch):
    from hashlib import sha256
    from ingot.cli import main

    source_input = Path(runner.DEFAULT_ORE_ROOT) / "Examples/MinimalSetup/Input"
    source_files = _minimal_setup_source_files(source_input)
    if not source_files or any(not path.is_file() for path in source_files.values()):
        pytest.skip("pinned raw MinimalSetup input is not available")

    examples = tmp_path / "Examples"
    entrypoint = examples / "MinimalSetup" / "Input" / "ore.xml"
    entrypoint.parent.mkdir(parents=True)
    for name, source in source_files.items():
        shutil.copyfile(source, entrypoint.parent / name)
    shutil.copyfile(source_input / "ore.xml", entrypoint)
    shared_engine = examples / "Input" / "pricingengine.xml"
    shared_engine.parent.mkdir(parents=True)
    shared_engine.write_bytes((Path(runner.DEFAULT_ORE_ROOT) / "Examples/Input/pricingengine.xml").read_bytes())
    monkeypatch.chdir(entrypoint.parent.parent)
    assert main([str(entrypoint)]) == 255

    active = runner._analytics_from_file(entrypoint)
    output = entrypoint.parent.parent / "Output"
    parsed, full = runner._validate_minimal_setup_partial_outputs(
        output, entrypoint, active)
    assert parsed["ordinary_request_complete"] is False
    assert full["complete"] is True
    report_status = {item["file"]: item["status"] for item in full["reports"]}
    assert report_status == {
        "cube.csv.gz": "PASS",
        "scenariodata.csv.gz": "PASS",
        "npv.csv": "PASS",
        "flows.csv": "PASS",
        "curves.csv": "PASS",
        "todaysmarketcalibration.csv": "PASS",
        "todaysmarketcalibration_cashflows.csv": "PASS",
        "rawcube.csv": "PASS",
        "netcube.csv": "PASS",
        "exposure_nettingset_CPTY_A.csv": "PASS",
        "exposure_trade_Swap_20y.csv": "PASS",
        "xva.csv": "PASS",
    }
    assert full["expected_report_count"] == 12
    assert full["missing"] == []
    assert full["issues"] == []
    assert full["complete"] is True
    request_contract = full["analytic_report_contract"]
    assert request_contract["simulation"]["status"] == (
        "SOURCE_FORMAT_EMITTED_NATIVE_COMPARISON_PENDING")
    assert request_contract["xva"]["requested_components"] == {
        "CVA": True, "DVA": False, "FVA": False, "COLVA": False,
        "exposureProfiles": True, "exposureProfilesByTrade": True,
        "rawCube": True, "netCube": True,
    }
    assert request_contract["xva"]["reported_but_not_requested_components"]["DVA"][
        "classification"] == "DIAGNOSTIC_ONLY"
    assert request_contract["xva"]["reported_but_not_requested_components"]["DVA"][
        "included_in_requested_acceptance"] is False
    assert full["pathwise_diagnostic_validation"]["structural_report_validation"] == "PASS"
    assert full["pathwise_diagnostic_validation"]["internal_numeric_consistency"] == "PASS"
    assert full["pathwise_diagnostic_validation"]["native_numerical_acceptance"] == "NOT_RUN"
    assert full["acceptance_separation"] == {
        "report_schema_validation":"PASS",
        "internal_numeric_consistency":"PASS",
        "native_numerical_acceptance":"NOT_RUN",
        "full_requested_analytics":"NOT_ACHIEVED",
    }
    helper_report = next(item for item in full["reports"]
                         if item["file"] == "todaysmarketcalibration_cashflows.csv")
    assert helper_report["empty_report_exception"] == "source-proven empty helper report"
    assert parsed["native_ore_executable_run"] is False
    assert parsed["reference_outputs_read"] is False

    claim = runner._partial_diagnostic_validation_metadata()
    assert claim["partial_diagnostic_schema_validated"] is True
    assert claim["partial_diagnostic_independent_numeric_validation"] == "NOT_PERFORMED"
    assert "source pricing and XVA are not independently repriced" in claim[
        "partial_diagnostic_validation_scope"]
    assert "partial_diagnostic_validated" not in claim

    def check_mutation(filename, mutate, expected_error=None):
        path = output / filename
        original = path.read_bytes()
        temporary = path.with_name(f".{path.name}.mutation")
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as source, \
                    temporary.open("w", encoding="utf-8", newline="") as target:
                reader = csv.reader(source, strict=True)
                writer = csv.writer(target, lineterminator="\n")
                for row_number, row in enumerate(reader):
                    changed = mutate(row_number, row)
                    if changed is not None:
                        writer.writerow(changed)
            temporary.replace(path)
            if expected_error is None:
                mutated_manifest, mutated_full = runner._validate_minimal_setup_partial_outputs(
                    output, entrypoint, active)
                assert mutated_manifest["ordinary_request_complete"] is False
                assert mutated_full["complete"] is True
            else:
                with pytest.raises(ValueError, match=expected_error):
                    runner._validate_minimal_setup_partial_outputs(
                        output, entrypoint, active)
        finally:
            temporary.unlink(missing_ok=True)
            path.write_bytes(original)

    check_mutation("npv.csv", lambda index, row: ["TradeId", *row[1:]] if index == 0 else row,
                   "header differs")
    check_mutation("flows.csv", lambda index, row: row[:-1] if index == 1 else row,
                   "width differs")
    check_mutation("todaysmarketcalibration.csv",
                   lambda index, row: None if index == 222 else row,
                   "row count")

    with (output / "todaysmarketcalibration.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        calibration_reader = csv.reader(stream)
        next(calibration_reader)
        first_key = next(calibration_reader)[:6]
    with (output / "todaysmarketcalibration.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        calibration_reader = csv.reader(stream)
        next(calibration_reader)
        first_double_row = next(
            index for index, row in enumerate(calibration_reader, start=1)
            if row[6] == "double")
    check_mutation(
        "todaysmarketcalibration.csv",
        lambda index, row: [*first_key, *row[6:]] if index == 2 else row,
        "duplicates report key")
    check_mutation(
        "todaysmarketcalibration.csv",
        lambda index, row: [*row[:7], "NaN"] if index == first_double_row else row,
        "non-finite numeric ResultValue")
    check_mutation(
        "ingot_compatibility_cube.csv",
        lambda index, row: [*row[:6], "Infinity", *row[7:]] if index == 1 else row,
        "non-finite numeric Value")
    check_mutation(
        "ingot_compatibility_cube.csv",
        lambda index, row: [*row[:6], format(float(row[6]) + 1e-12, ".17g"), *row[7:]]
        if index == 2 else row,
        "high-precision diagnostic cube hash")
    check_mutation(
        "rawcube.csv",
        lambda index, row: [*row[:6], format(float(row[6]) + 1.0, ".15g"), *row[7:]]
        if index == 1 else row,
        "rawcube.csv/netcube.csv row")
    check_mutation(
        "xva.csv",
        lambda index, row: [*row[:2], format(float(row[2]) + 1.0, ".15g"), *row[3:]]
        if index == 1 else row,
        "xva.csv row")

    check_mutation(
        "todaysmarketcalibration.csv",
        lambda index, row: [*row[:7], format(float(row[7]) + 1e-8, ".15g")]
        if index == first_double_row else row)
    check_mutation(
        "curves.csv",
        lambda index, row: [*row[:2], format(float(row[2]) * 0.999999, ".15g"),
                            *row[3:]] if index == 1 else row)
    check_mutation(
        "ingot_compatibility_exposure.csv",
        lambda index, row: [*row[:2], format(float(row[2]) + 0.001, ".15g"),
                            *row[3:]] if index == 2 else row)

    manifest_path = output / "ingot_compatibility_xva.json"
    original_manifest = manifest_path.read_bytes()
    try:
        changed_manifest = json.loads(original_manifest)
        changed_manifest["analytic_report_contract"]["xva"][
            "requested_components"]["DVA"] = True
        manifest_path.write_text(json.dumps(changed_manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="simulation/XVA request contract differs"):
            runner._validate_minimal_setup_partial_outputs(
                output, entrypoint, active)
    finally:
        manifest_path.write_bytes(original_manifest)

def test_exercise_fee_classification_excludes_unrelated_upfront_fees():
    assert inventory._is_exercise_penalty_or_fee({"tag": "ExerciseFees"})
    assert inventory._is_exercise_penalty_or_fee({"tag": "ExerciseFeeSettlementPeriod"})
    assert inventory._is_exercise_penalty_or_fee({"tag": "ExercisePenalty"})
    assert not inventory._is_exercise_penalty_or_fee({"tag": "UpfrontFee"})


def test_derived_lane_is_separate_and_preserves_source_xml_bytes(tmp_path):
    source = source_case()
    case = inventory.build_inventory(source)["cases"][0]
    raw_entry = "Examples/Acceptance/Input/ore.xml"
    original = source.read(raw_entry)
    staged = runner.stage_case(source, case, tmp_path / "lane", derived_pricing_only=True)
    effective_path = Path(staged["staged_entrypoint"])
    effective = effective_path.read_bytes()
    assert staged["derived_pricing_only"] is True
    assert staged["disabled_analytics"] == ["sensitivity"]
    assert staged["source_xml_sha256"] != staged["effective_xml_sha256"]
    assert source.read(raw_entry) == original
    assert b"<Parameter name=\"active\">Y</Parameter>" in original
    assert b"<Parameter name=\"active\">N</Parameter>" in effective
    assert "Output" not in staged["staged_input_sha256"]
    case_root = effective_path.parents[1]
    examples_root = effective_path.parents[2]
    assert runner._validated_input_directory(
        effective_path, case_root, examples_root
    ) == case_root / "Input"
    escaped = effective.replace(
        b'<Parameter name="inputPath">Input</Parameter>',
        b'<Parameter name="inputPath">../../../../../../etc</Parameter>',
        1,
    )
    effective_path.write_bytes(escaped)
    with pytest.raises(ValueError, match="inputPath escapes staging root"):
        runner._validated_input_directory(effective_path, case_root, examples_root)
    effective_path.write_bytes(effective)
    outside = tmp_path / "outside-market.txt"
    outside.write_text("EUR,2025-01-02,0.02\n", encoding="utf-8")
    staged_market = case_root / "Input" / "market.txt"
    staged_market.unlink()
    staged_market.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink Setup.marketDataFile is blocked"):
        runner._validated_input_directory(effective_path, case_root, examples_root)


def test_report_acceptance_requires_declared_headers_and_unique_keys(tmp_path):
    from ingot.validation.fast import REPORT_SCHEMAS

    schema = REPORT_SCHEMAS["npv"]
    output = tmp_path / "Output"
    output.mkdir()
    path = output / "npv.csv"
    row = {column: "0" for column in schema.columns}
    row["#TradeId"] = "swap-1"
    row.update({"TradeType": "Swap", "Maturity": "2028-01-01",
                "NpvCurrency": "EUR", "BaseCurrency": "EUR",
                "NotionalCurrency": "EUR"})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writeheader()
        writer.writerow(row)
    active = [{"type": "npv", "parameters": {"outputFileName": "npv.csv"}}]
    manifest = runner.build_report_manifest(output, active)
    assert manifest["complete"] is True
    assert manifest["reports"][0]["key_columns"] == ["#TradeId"]

    for bad in ("NaN", "Infinity", "not-a-number", "", "#N/A"):
        altered = dict(row, NPV=bad)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=schema.columns)
            writer.writeheader()
            writer.writerow(altered)
        rejected = runner.build_report_manifest(output, active)
        assert rejected["complete"] is False
        assert rejected["reports"][0]["validation_errors"]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writeheader()
        writer.writerow(row)

    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writerow(row)
    duplicate = runner.build_report_manifest(output, active)
    assert duplicate["complete"] is False
    assert duplicate["reports"][0]["key_status"] == "MISSING_OR_DUPLICATE_KEYS"

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writeheader()
        writer.writerow({**row, "Maturity": "2028-13-01"})
    assert runner.build_report_manifest(output, active)["complete"] is False
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writeheader()
        writer.writerow(row)

    unsupported = runner.build_report_manifest(
        output, [{"type": "sensitivity", "parameters": {"sensitivityOutputFile": "npv.csv"}}]
    )
    assert unsupported["complete"] is False
    assert any("no declared report/key contract" in issue for issue in unsupported["issues"])

    outside = tmp_path / "outside.csv"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    linked = runner.build_report_manifest(output, active)
    assert linked["complete"] is False
    assert any("traverses a symlink" in issue for issue in linked["issues"])


def test_fx_forward_settlement_na_is_limited_to_nonapplicable_fields():
    from ingot.validation.fast import REPORT_SCHEMAS

    schema = REPORT_SCHEMAS["cashflow"]
    row = {column: "0" for column in schema.columns}
    row.update({"#TradeId": "FXFWD_1Y", "Type": "FxForward", "CashflowNo": "0",
                "LegNo": "0", "PayDate": "2016-03-07", "FlowType": "Notional",
                "Currency": "EUR", "BaseCurrency": "USD"})
    for column in runner.OPTIONAL_NUMERIC_ABSENCE["cashflow"]:
        row[column] = "#N/A"
    for column in runner.FX_FORWARD_SETTLEMENT_NUMERIC_ABSENCE:
        row[column] = "#N/A"
    row["fixingDate"] = "#N/A"
    for column in runner.FX_FORWARD_SETTLEMENT_DATE_ABSENCE:
        row[column] = "#N/A"

    assert runner._validate_report_rows("cashflow", schema, [row]) == []

    unrelated_trade = dict(row, Type="Swap")
    errors = runner._validate_report_rows("cashflow", schema, [unrelated_trade])
    assert any("Coupon='#N/A'" in error for error in errors)
    unrelated_flow = dict(row, FlowType="Fixed")
    errors = runner._validate_report_rows("cashflow", schema, [unrelated_flow])
    assert any("AccrualStartDate='#N/A'" in error for error in errors)
    missing_payment_amount = dict(row, Amount="#N/A")
    errors = runner._validate_report_rows("cashflow", schema, [missing_payment_amount])
    assert any("Amount='#N/A'" in error for error in errors)


def test_curve_report_schema_uses_active_selected_market_header(tmp_path):
    from ingot.validation.fast import REPORT_SCHEMAS

    source_root = Path(runner.DEFAULT_ORE_ROOT) / "Examples"
    case_root = source_root / "CurveBuilding"
    entrypoint = case_root / "Input" / "ore_discountratio_eur.xml"
    if not entrypoint.is_file():
        pytest.skip("pinned raw DiscountRatio input is unavailable")

    schema = runner._source_selected_curves_schema(entrypoint, case_root, source_root)

    expected = (
        "#Tenor", "Date", "EUR", "GBP", "EUR-IN-USD", "GBP-IN-USD",
        "EUR-EURIBOR-3M", "GBP-LIBOR-3M", "GBP-LIBOR-6M", "GBP-SONIA",
        "USD-FedFunds", "USD-LIBOR-3M",
    )
    assert schema.columns == expected
    assert schema.columns != REPORT_SCHEMAS["curves"].columns
    output = tmp_path / "Output"
    output.mkdir()
    row = {column: "0.999" for column in schema.columns}
    row.update({"#Tenor": "1M", "Date": "2016-03-07"})
    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema.columns)
        writer.writeheader()
        writer.writerow(row)
    active = [{"type": "curves", "parameters": {
        "outputFileName": "curves.csv", "outputTodaysMarketCalibration": "N"}}]

    accepted = runner.build_report_manifest(
        output, active, schema_overrides={"curves": schema})

    assert accepted["complete"] is True
    assert accepted["reports"][0]["columns"] == list(expected)
    assert accepted["reports"][0]["key_status"] == "PASS"

    wrong = runner.build_report_manifest(output, active)
    assert wrong["complete"] is False
    assert wrong["reports"][0]["key_status"] == "HEADER_MISMATCH"
    unresolved = runner.build_report_manifest(
        output, active, schema_errors={"curves": "selected market schema is unavailable"})
    assert unresolved["complete"] is False
    assert unresolved["reports"][0]["key_status"] == "SOURCE_SCHEMA_UNRESOLVED"


def test_curves_and_market_calibration_reports_have_declared_native_contracts(tmp_path):
    from ingot.validation.fast import REPORT_SCHEMAS

    output = tmp_path / "Output"
    output.mkdir()
    curves = REPORT_SCHEMAS["curves"]
    curve_row = {column: "0.999" for column in curves.columns}
    curve_row.update({"#Tenor": "1M", "Date": "2025-02-03"})
    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=curves.columns)
        writer.writeheader()
        writer.writerow(curve_row)

    calibration = REPORT_SCHEMAS["market_calibration"]
    calibration_rows = [
        {"#MarketObjectType": "yieldCurve", "MarketObjectId": "EUR1D",
         "ResultId": "discountFactor", "ResultKey1": "2025-02-03",
         "ResultKey2": "", "ResultKey3": "", "ResultType": "double",
         "ResultValue": "0.999"},
        {"#MarketObjectType": "yieldCurve", "MarketObjectId": "EUR1D",
         "ResultId": "isInterpolated", "ResultKey1": "", "ResultKey2": "",
         "ResultKey3": "", "ResultType": "bool", "ResultValue": "true"},
        {"#MarketObjectType": "yieldCurve", "MarketObjectId": "EUR1D",
         "ResultId": "dayCounter", "ResultKey1": "", "ResultKey2": "",
         "ResultKey3": "", "ResultType": "string", "ResultValue": "Actual/360"},
    ]
    with (output / "todaysmarketcalibration.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibration.columns)
        writer.writeheader()
        writer.writerows(calibration_rows)

    helper_cashflows = REPORT_SCHEMAS["market_calibration_cashflows"]
    assert helper_cashflows.keys == (
        "#MarketObjectType", "MarketObjectId", "MdLabel", "CashflowNo", "LegNo")
    helper_identity_rows = [
        {"#MarketObjectType": "yieldCurve", "MarketObjectId": "EUR-IN-USD",
         "MdLabel": label, "CashflowNo": "1", "LegNo": "0"}
        for label in ("CC_BASIS_SWAP/A", "CC_BASIS_SWAP/B")
    ]
    assert len({tuple(row[key] for key in helper_cashflows.keys)
                for row in helper_identity_rows}) == 2
    assert len({tuple(row[key] for key in ("#MarketObjectType", "MarketObjectId",
                                           "CashflowNo", "LegNo"))
                for row in helper_identity_rows}) == 1
    with (output / "todaysmarketcalibration_cashflows.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(helper_cashflows.columns)

    active = [{"type": "curves", "parameters": {"outputFileName": "curves.csv"}}]
    manifest = runner.build_report_manifest(output, active)
    assert manifest["complete"] is False
    helper_item = next(item for item in manifest["reports"]
                       if item["file"] == "todaysmarketcalibration_cashflows.csv")
    assert helper_item["status"] == "INCOMPLETE"
    manifest = runner.build_report_manifest(
        output, active,
        source_proven_empty_reports=frozenset({"todaysmarketcalibration_cashflows.csv"}))
    assert manifest["complete"] is True
    assert manifest["expected_report_count"] == 3
    assert {item["file"]: item["status"] for item in manifest["reports"]} == {
        "curves.csv": "PASS",
        "todaysmarketcalibration.csv": "PASS",
        "todaysmarketcalibration_cashflows.csv": "PASS",
    }
    defaulted_name = runner.build_report_manifest(
        output, [{"type": "curves", "parameters": {}}],
        source_proven_empty_reports=frozenset({"todaysmarketcalibration_cashflows.csv"}))
    assert defaulted_name["complete"] is True
    empty_name = runner.build_report_manifest(
        output, [{"type": "curves", "parameters": {"outputFileName": ""}}],
        source_proven_empty_reports=frozenset({"todaysmarketcalibration_cashflows.csv"}))
    assert empty_name["complete"] is False
    assert any("outputFileName cannot be empty" in issue for issue in empty_name["issues"])

    calibration_rows[0]["ResultValue"] = "NaN"
    with (output / "todaysmarketcalibration.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibration.columns)
        writer.writeheader()
        writer.writerows(calibration_rows)
    rejected = runner.build_report_manifest(output, active)
    assert rejected["complete"] is False
    calibration_item = next(item for item in rejected["reports"]
                            if item["file"] == "todaysmarketcalibration.csv")
    assert calibration_item["validation_errors"]

    calibration_rows[0]["ResultValue"] = "0.999"
    calibration_rows.append(dict(calibration_rows[0]))
    with (output / "todaysmarketcalibration.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibration.columns)
        writer.writeheader()
        writer.writerows(calibration_rows)
    duplicate = runner.build_report_manifest(output, active)
    assert duplicate["complete"] is False
    duplicate_calibration = next(item for item in duplicate["reports"]
                                 if item["file"] == "todaysmarketcalibration.csv")
    assert duplicate_calibration["key_status"] == "MISSING_OR_DUPLICATE_KEYS"

    invalid_flag = runner.build_report_manifest(
        output, [{"type": "curves", "parameters": {
            "outputFileName": "curves.csv", "outputTodaysMarketCalibration": "maybe"}}])
    assert invalid_flag["complete"] is False
    assert any("not a native ORE boolean" in issue for issue in invalid_flag["issues"])
    disabled_flag = runner.build_report_manifest(
        output, [{"type": "curves", "parameters": {
            "outputFileName": "curves.csv", "outputTodaysMarketCalibration": "n"}}])
    assert "todaysmarketcalibration.csv" not in {
        report["file"] for report in disabled_flag["reports"]}
    assert "todaysmarketcalibration_cashflows.csv" not in {
        report["file"] for report in disabled_flag["reports"]}
    disabled_output = tmp_path / "disabled-calibration"
    disabled_output.mkdir()
    runner._validate_minimal_setup_partial_calibration(
        disabled_output, requested=False)
    (disabled_output / "todaysmarketcalibration.csv").write_text("stale output")
    with pytest.raises(ValueError, match="disabled MinimalSetup market calibration"):
        runner._validate_minimal_setup_partial_calibration(
            disabled_output, requested=False)


def test_runner_report_records_contract_and_effective_source_hash():
    contracts = runner._report_contract_manifest([
        {"active_analytics": [
            {"type": "npv", "parameters": {}},
            {"type": "sensitivity", "parameters": {}},
            {"type": "curves", "parameters": {"outputFileName": "curves.csv"}},
        ]}
    ])
    assert contracts["npv"]["status"] == "DECLARED"
    assert contracts["npv"]["version"] >= 1
    assert contracts["npv"]["keys"] == ["#TradeId"]
    assert contracts["curves"]["status"] == "DECLARED"
    assert contracts["market_calibration"]["status"] == "DECLARED"
    assert contracts["market_calibration_cashflows"]["allow_empty"] is False
    assert contracts["sensitivity"]["status"] == "UNDECLARED"
    minimal_setup_contracts = runner._report_contract_manifest([{
        "entrypoint":"Examples/MinimalSetup/Input/ore.xml",
        "active_analytics":[
            {"type":"simulation", "parameters":{
                "cubeFile":"cube.csv.gz",
                "aggregationScenarioDataFileName":"scenariodata.csv.gz"}},
            {"type":"xva", "parameters":{
                "rawCubeOutputFile":"rawcube.csv",
                "netCubeOutputFile":"netcube.csv"}},
        ],
    }])
    assert minimal_setup_contracts["simulation"]["status"] == (
        "DECLARED_SOURCE_FORMATS")
    assert minimal_setup_contracts["ore_npv_cube"]["native_acceptance"] == (
        "NOT_ESTABLISHED_BY_SCHEMA_VALIDATION")
    assert minimal_setup_contracts["ore_aggregation_scenario_data"]["native_acceptance"] == (
        "NOT_ESTABLISHED_BY_SCHEMA_VALIDATION")
    assert minimal_setup_contracts["rawcube"]["status"] == "DECLARED"
    assert minimal_setup_contracts["netcube"]["status"] == "DECLARED"
    assert minimal_setup_contracts["exposure_nettingset"]["status"] == "DECLARED"
    assert minimal_setup_contracts["exposure_trade"]["status"] == "DECLARED"
    assert minimal_setup_contracts["xva"]["status"] == "DECLARED"

    source = runner._source_provenance()
    assert len(source["ingot_commit"]) == 40
    assert len(source["effective_python_source_sha256"]) == 64
    assert source["source_file_count"] > 0
    assert "adapters" in source["source_hash_scope"]
    assert "src/ingot/capfloor/__init__.py" in source["source_file_sha256"]
    assert "src/ingot/capfloor.py" not in source["source_file_sha256"]


def test_report_row_types_width_and_declared_absence_markers():
    from ingot.validation.fast import REPORT_SCHEMAS

    schema = REPORT_SCHEMAS["cashflow"]
    row = {column: "0" for column in schema.columns}
    row.update({"#TradeId": "swap-1", "Type": "Swap", "CashflowNo": "1",
                "LegNo": "0", "PayDate": "2028-01-01", "FlowType": "Interest",
                "Currency": "EUR", "AccrualStartDate": "2027-07-01",
                "AccrualEndDate": "2028-01-01", "fixingDate": "#N/A",
                "fixingValue": "#N/A", "BaseCurrency": "EUR",
                "FloorStrike": "#N/A", "CapStrike": "#N/A",
                "FloorVolatility": "#N/A", "CapVolatility": "#N/A",
                "EffectiveFloorVolatility": "#N/A",
                "EffectiveCapVolatility": "#N/A"})
    assert runner._validate_report_rows("cashflow", schema, [row]) == []
    assert runner._validate_report_rows("cashflow", schema, [{**row, "Amount": "#N/A"}])
    assert runner._validate_report_rows("cashflow", schema, [{**row, "LegNo": "one"}])
    assert runner._validate_report_rows("cashflow", schema, [{**row, None: ["extra"]}])
    assert runner._validate_report_rows("cashflow", schema, [{**row, "PayDate": "2028-02-30"}])
