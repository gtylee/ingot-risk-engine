from __future__ import annotations

from importlib.metadata import version as distribution_version

from tests.fixtures.test_source_roots import NATIVE_ROOT

import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from ingot import cli as cli_module, cli_calibration, engine
from ingot.adapters import minimal_setup_original_cli as original_cli
from ingot.adapters.original_cli_reports import OriginalCliReportBundle
from ingot.engine import EngineCapabilityDispatch, EngineCapabilityStatus


REPOSITORY = Path(__file__).resolve().parents[2]
NATIVE_EXAMPLE_INPUT = NATIVE_ROOT / 'Examples/Legacy/Example_51/Input'
NATIVE_SHARED_INPUT = NATIVE_ROOT / 'Examples/Input'
NATIVE_MINIMAL_SETUP_INPUT = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
MINIMAL_SETUP_FILES = (
    "ore.xml", "simulation.xml", "curveconfig.xml", "conventions.xml",
    "todaysmarket.xml", "market_20160205_flat.txt", "fixings_20160205.txt",
    "netting.xml", "portfolio_swap.xml", "pricingengine.xml",
)


def _stage_fixture(tmp_path: Path) -> Path:
    if not NATIVE_EXAMPLE_INPUT.is_dir() or not NATIVE_SHARED_INPUT.is_dir():
        import pytest

        pytest.skip("raw native Example 51 input is not available")
    examples = tmp_path / "Examples"
    case = examples / "Legacy/Example_51"
    case.parent.mkdir(parents=True)
    shutil.copytree(NATIVE_EXAMPLE_INPUT, case / "Input")
    shutil.copytree(NATIVE_SHARED_INPUT, examples / "Input")
    return case


def _stage_minimal_setup_fixture(
    tmp_path: Path, *, log_file: str, simulation_active: bool = True,
) -> tuple[Path, Path, Path]:
    if not NATIVE_MINIMAL_SETUP_INPUT.is_dir() or not NATIVE_SHARED_INPUT.is_dir():
        pytest.skip("raw native MinimalSetup input is not available")
    examples = tmp_path / "Examples"
    case = examples / "MinimalSetup"
    input_dir = case / "Input"
    shared = examples / "Input"
    input_dir.mkdir(parents=True)
    shared.mkdir(parents=True)
    for name in MINIMAL_SETUP_FILES:
        shutil.copyfile(NATIVE_MINIMAL_SETUP_INPUT / name, input_dir / name)
    shutil.copyfile(NATIVE_SHARED_INPUT / "pricingengine.xml", shared / "pricingengine.xml")
    ore = input_dir / "ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = log_file
    if not simulation_active:
        for kind in ("simulation", "xva"):
            root.find(f"./Analytics/Analytic[@type='{kind}']/Parameter[@name='active']").text = "N"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)
    return case, ore, case / "Output"


def _block_pricing(monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("preflight must reject before valuation")

    monkeypatch.setattr(engine, "run_ordinary_pricing", unexpected)
    monkeypatch.setattr(original_cli, "run_original_minimal_setup_cli", unexpected)


def _force_generic_route(monkeypatch) -> None:
    monkeypatch.setattr(
        engine, "dispatch_ore_capability",
        lambda path, **kwargs: EngineCapabilityDispatch(
            "test-generic", EngineCapabilityStatus.NOT_APPLICABLE),
    )


def test_minimal_setup_plan_enumerates_generated_publication_files(tmp_path):
    case, ore, _ = _stage_minimal_setup_fixture(tmp_path, log_file="ingot-run.log")
    dispatch = engine.dispatch_ore_capability(ore, working_directory=case)
    assert dispatch.status is EngineCapabilityStatus.RESOLVED
    request = dispatch.request
    assert request is not None

    names = cli_module._minimal_setup_report_names(request)
    assert names == (
        "npv.csv", "flows.csv", "curves.csv",
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
        request.analytics["simulation"]["cubeFile"],
        request.analytics["simulation"]["aggregationScenarioDataFileName"],
        request.analytics["xva"]["rawCubeOutputFile"],
        request.analytics["xva"]["netCubeOutputFile"],
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_Swap_20y.csv", "xva.csv",
        "ingot_compatibility_xva.json", "ingot_compatibility_cube.csv",
        "ingot_compatibility_exposure.csv",
    )


def test_missing_and_extra_arguments_match_ore_failure_channel(capsys):
    assert main([]) == 255
    result = capsys.readouterr()
    assert result.out == "\nusage: ingot path/to/ore.xml\n\n"
    assert result.err == ""

    assert main(["one.xml", "two.xml"]) == 255
    result = capsys.readouterr()
    assert result.out == "\nusage: ingot path/to/ore.xml\n\n"
    assert result.err == ""


def test_version_and_hash_switches_are_available_without_ore_xml(capsys):
    expected = f"INGOT version {distribution_version('ingot')}\n"
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == expected
    assert main(["-v"]) == 0
    assert capsys.readouterr().out == expected
    assert main(["--hash"]) == 0
    result = capsys.readouterr()
    assert "INGOT source hash unavailable" in result.out
    assert result.err == ""
    assert main(["-h"]) == 0
    assert "INGOT source hash unavailable" in capsys.readouterr().out


def test_help_is_not_a_native_ore_option_and_is_treated_as_input(capsys):
    assert main(["--help"]) == 255
    result = capsys.readouterr()
    assert "an error occurred:" in result.out
    assert "--help" in result.out
    assert result.err == ""


def test_invalid_xml_fails_on_stdout_without_publishing_outputs(tmp_path, capsys):
    case = tmp_path / "case"
    case.mkdir()
    invalid = case / "bad.xml"
    invalid.write_text("<ORE><broken></ORE>", encoding="utf-8")
    assert main([str(invalid)]) == 255
    result = capsys.readouterr()
    assert "an error occurred:" in result.out
    assert result.err == ""
    assert not (case / "Output").exists()


def test_missing_xml_file_fails_on_stdout_without_publishing_outputs(tmp_path, capsys):
    missing = tmp_path / "missing.xml"
    assert main([str(missing)]) == 255
    result = capsys.readouterr()
    assert "an error occurred:" in result.out
    assert "missing.xml" in result.out
    assert result.err == ""
    assert not (tmp_path / "Output").exists()


def test_ordinary_past_cashflow_planning_is_explicitly_scope_gated():
    root = ET.fromstring(
        "<ORE><Analytics><Analytic type='cashflow'>"
        "<Parameter name='active'>Y</Parameter><Parameter name='outputFileName'>flows.csv</Parameter>"
        "<Parameter name='includePastCashflows'>Y</Parameter></Analytic></Analytics></ORE>")
    with pytest.raises(ValueError, match="unrepresented active cashflow parameters"):
        cli_module._ordinary_report_names(root)
    assert cli_module._ordinary_report_names(root, allow_past_cashflows=True) == ("flows.csv",)


def test_ordinary_npv_accepts_only_inactive_additional_results_flag():
    root = ET.fromstring(
        "<ORE><Analytics>"
        "<Analytic type='npv'><Parameter name='active'>Y</Parameter>"
        "<Parameter name='outputFileName'>npv.csv</Parameter>"
        "<Parameter name='additionalResults'>N</Parameter></Analytic>"
        "<Analytic type='cashflow'><Parameter name='active'>Y</Parameter>"
        "<Parameter name='outputFileName'>flows.csv</Parameter></Analytic>"
        "</Analytics></ORE>")
    assert cli_module._ordinary_report_names(root) == ("npv.csv", "flows.csv")

    npv = root.find("./Analytics/Analytic[@type='npv']")
    assert npv is not None
    flag = npv.find("./Parameter[@name='additionalResults']")
    assert flag is not None
    for value in ("Y", "yes", "", "unexpected"):
        flag.text = value
        with pytest.raises(ValueError, match="additionalResults='N'"):
            cli_module._ordinary_report_names(root)

    flag.text = "N"
    ET.SubElement(npv, "Parameter", {"name": "additionalResultsReportPrecision"}).text = "12"
    with pytest.raises(ValueError, match="unrepresented active npv parameters"):
        cli_module._ordinary_report_names(root)


def test_cli_rejects_log_path_escape_before_writing_reports(tmp_path, monkeypatch, capsys):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = "../escaped.log"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)
    monkeypatch.chdir(case)

    assert main(["Input/ore.xml"]) == 255
    result = capsys.readouterr()
    assert "logFile must stay within outputPath" in result.out
    assert result.err == ""
    assert not (case / "Output").exists()
    assert not (case.parent / "escaped.log").exists()


def test_cli_rejects_log_collision_with_any_active_report_before_writing(
    tmp_path, monkeypatch, capsys,
):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = "NPV.csv"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)
    output = case / "Output"
    output.mkdir()
    original_report = "keep existing NPV report\n"
    (output / "npv.csv").write_text(original_report, encoding="utf-8")

    _force_generic_route(monkeypatch)
    _block_pricing(monkeypatch)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "planned output files collide" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == ["npv.csv"]
    assert (output / "npv.csv").read_text(encoding="utf-8") == original_report


@pytest.mark.parametrize("log_file", [
    "./todaysmarketcalibration.csv",
    "./todaysmarketcalibration_cashflows.csv",
])
def test_zero_to_par_plan_reserves_deferred_native_calibration_destinations(tmp_path, log_file):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ore = input_dir / "ore.xml"
    ore.write_text("""<ORE><Setup>
      <Parameter name="inputPath">Input</Parameter>
      <Parameter name="outputPath">Output</Parameter>
      <Parameter name="logFile">unused.log</Parameter>
    </Setup><Analytics><Analytic type="zeroToParShift"/>
    </Analytics></ORE>""", encoding="utf-8")
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = log_file
    bundle = OriginalCliReportBundle(
        "zero_to_par_shift", ore.resolve(), "a" * 64, ("zeroToParShift",),
        {"parshifts.csv": "ScenarioLabel,ParKey,ParShift\n"}, False,
        "private zero-to-par test",
        ({"name": "market_calibration", "requested": True, "status": "DEFERRED",
          "unavailable_native_outputs": ("todaysmarketcalibration.csv",
                                          "todaysmarketcalibration_cashflows.csv")},),
    )
    dispatch = EngineCapabilityDispatch(
        "original_cli_reports", EngineCapabilityStatus.RESOLVED, prepared_result=bundle)

    with pytest.raises(ValueError, match="planned output files collide"):
        cli_module._plan_ordinary_publication(ore, dispatch, root=root)


def test_zero_to_par_plan_does_not_reserve_opted_out_calibration_destinations(tmp_path):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ore = input_dir / "ore.xml"
    ore.write_text("""<ORE><Setup>
      <Parameter name="inputPath">Input</Parameter>
      <Parameter name="outputPath">Output</Parameter>
      <Parameter name="logFile">./todaysmarketcalibration.csv</Parameter>
    </Setup><Analytics><Analytic type="zeroToParShift"/>
    </Analytics></ORE>""", encoding="utf-8")
    root = ET.parse(ore).getroot()
    bundle = OriginalCliReportBundle(
        "zero_to_par_shift", ore.resolve(), "b" * 64, ("zeroToParShift",),
        {"parshifts.csv": "ScenarioLabel,ParKey,ParShift\n"}, True,
        "private zero-to-par test", (),
    )
    dispatch = EngineCapabilityDispatch(
        "original_cli_reports", EngineCapabilityStatus.RESOLVED, prepared_result=bundle)

    plan = cli_module._plan_ordinary_publication(ore, dispatch, root=root)

    assert plan.log_path.name == "todaysmarketcalibration.csv"


def test_cli_rejects_log_collision_with_active_cube_output_before_writing(
    tmp_path, monkeypatch, capsys,
):
    _, ore, output = _stage_minimal_setup_fixture(tmp_path, log_file="cube.csv.gz")
    output.mkdir()
    original_log = "preserve existing log\n"
    (output / "cube.csv.gz").write_text(original_log, encoding="utf-8")
    _block_pricing(monkeypatch)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "planned output files collide" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == ["cube.csv.gz"]
    assert (output / "cube.csv.gz").read_text(encoding="utf-8") == original_log


def test_cli_rejects_collision_with_implicit_minimal_setup_manifest(
    tmp_path, monkeypatch, capsys,
):
    _, ore, output = _stage_minimal_setup_fixture(
        tmp_path, log_file="ingot_minimal_setup_manifest.json", simulation_active=False)
    output.mkdir()
    sentinel = output / "ingot_minimal_setup_manifest.json"
    sentinel.write_text("preserve manifest\n", encoding="utf-8")
    _block_pricing(monkeypatch)

    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "planned output files collide" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == [sentinel.name]
    assert sentinel.read_text(encoding="utf-8") == "preserve manifest\n"


def test_cli_rejects_collision_with_implicit_minimal_setup_xva_report(
    tmp_path, monkeypatch, capsys,
):
    _, ore, output = _stage_minimal_setup_fixture(tmp_path, log_file="xva.csv")
    output.mkdir()
    sentinel = output / "xva.csv"
    sentinel.write_text("preserve XVA report\n", encoding="utf-8")
    _block_pricing(monkeypatch)

    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "planned output files collide" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == [sentinel.name]
    assert sentinel.read_text(encoding="utf-8") == "preserve XVA report\n"


def test_cli_rejects_output_path_escaping_through_ancestor_symlink(
    tmp_path, monkeypatch, capsys,
):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "Output").mkdir()
    sentinel = outside / "Output/npv.csv"
    sentinel.write_text("preserve external report\n", encoding="utf-8")
    (case / "output-link").symlink_to(outside, target_is_directory=True)
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "output-link/Output"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)

    _force_generic_route(monkeypatch)
    _block_pricing(monkeypatch)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "outputPath must stay within the ORE case directory" in result.out
    assert result.err == ""
    assert sentinel.read_text(encoding="utf-8") == "preserve external report\n"
    assert sorted(path.name for path in (outside / "Output").iterdir()) == ["npv.csv"]
    assert not (case / "Output").exists()


def test_cli_rejects_log_ancestor_symlink_escape_before_writing(
    tmp_path, monkeypatch, capsys,
):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    outside = tmp_path / "outside-log"
    outside.mkdir()
    sentinel = outside / "keep.log"
    sentinel.write_text("preserve existing log\n", encoding="utf-8")
    output = case / "Output"
    output.mkdir()
    (output / "log-link").symlink_to(outside, target_is_directory=True)
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = "log-link/keep.log"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)

    _force_generic_route(monkeypatch)
    _block_pricing(monkeypatch)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "logFile must stay within outputPath after resolving symlinks" in result.out
    assert result.err == ""
    assert sentinel.read_text(encoding="utf-8") == "preserve existing log\n"
    assert sorted(path.name for path in output.iterdir()) == ["log-link"]


def test_python_module_entrypoint_honors_cwd_and_configured_output_names(tmp_path):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "Published"
    root.find("./Setup/Parameter[@name='logFile']").text = "logs/ingot-run.log"
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = "price.csv"
    root.find("./Analytics/Analytic[@type='cashflow']/Parameter[@name='outputFileName']").text = "cashflows.csv"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)

    environment = os.environ.copy()
    source = str(REPOSITORY / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source if not existing else f"{source}{os.pathsep}{existing}"
    caller_directory = case.with_name("unrelated-cwd")
    shutil.copytree(ore.parent, caller_directory / "Input")
    result = subprocess.run(
        [sys.executable, "-m", "ingot", str(ore)],
        cwd=caller_directory,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "INGOT Priced" in result.stdout
    assert result.stderr == ""
    assert not (case / "Published").exists()
    assert (caller_directory / "Published/price.csv").is_file()
    assert (caller_directory / "Published/cashflows.csv").is_file()
    log = (caller_directory / "Published/logs/ingot-run.log").read_text(encoding="utf-8")
    assert "INGOT run log" in log
    assert "status: partial" in log
    assert "broader calibration families remain deferred" in log
    assert "price.csv, cashflows.csv" in log
    coverage = (caller_directory / "Published/todaysmarketcalibration_coverage.json").read_text()
    assert '"status": "DEFERRED"' in coverage
    assert not (caller_directory / "Published/todaysmarketcalibration_rates_scoped.csv").exists()
    assert not (caller_directory / "Published/todaysmarketcalibration_cashflows_rates_scoped.csv").exists()
    assert not (caller_directory / "Output").exists()


def test_cli_rejects_nested_generic_report_destination_before_valuation(
    tmp_path, monkeypatch, capsys,
):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = (
        "nested/price.csv")
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)
    _force_generic_route(monkeypatch)
    _block_pricing(monkeypatch)

    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "report destination must be a plain filename" in result.out
    assert result.err == ""
    assert not (case / "Output").exists()


def test_cli_returns_incomplete_status_when_planned_reports_are_missing(
    tmp_path, monkeypatch, capsys,
):
    from types import SimpleNamespace

    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    monkeypatch.chdir(case)
    _force_generic_route(monkeypatch)
    monkeypatch.setattr(engine, "run_ordinary_pricing", lambda path, **kwargs: SimpleNamespace(trades=("Swap",)))

    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "Planned reports were not published:" in result.out
    assert "npv.csv, flows.csv" in result.out
    assert result.err == ""
    output = case / "Output"
    assert {path.name for path in output.iterdir()} == {"log.txt"}
    assert "status: incomplete" in (output / "log.txt").read_text()


def test_staged_calibration_does_not_publish_when_ordinary_result_is_untyped(
    tmp_path, monkeypatch, capsys,
):
    from types import SimpleNamespace

    from ingot.adapters.report_inputs.source_calibration_stage import CalibrationReportStage

    case = tmp_path / "Case"
    inputs = case / "Input"
    shutil.copytree(REPOSITORY / "tests/fixtures/minimal_eur_swap/Input", inputs)
    ore = inputs / "ore.xml"
    monkeypatch.chdir(case)
    _force_generic_route(monkeypatch)
    monkeypatch.setattr(
        cli_calibration, "stage_ordinary_cli_calibration",
        lambda *args, **kwargs: CalibrationReportStage("STAGED", {"details.csv": "x\n"}),
    )
    monkeypatch.setattr(
        engine, "run_ordinary_pricing",
        lambda path, **kwargs: SimpleNamespace(trades=("Swap",)),
    )

    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "Planned reports were not published:" in result.out
    assert result.err == ""
    output = case / "Output"
    assert {path.name for path in output.iterdir()} == {"log.txt"}
    assert "status: incomplete" in (output / "log.txt").read_text()
