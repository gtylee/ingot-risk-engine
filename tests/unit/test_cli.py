from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

from ingot.cli import main
from ingot import cli as cli_module


REPOSITORY = Path(__file__).resolve().parents[2]
NATIVE_EXAMPLE_INPUT = Path(
    "/Users/gordonlee/Documents/Engine/Examples/Legacy/Example_51/Input")
NATIVE_SHARED_INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Input")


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
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == "INGOT version 0.1.0\n"
    assert main(["-v"]) == 0
    assert capsys.readouterr().out == "INGOT version 0.1.0\n"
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

    def valuation_must_not_start(*args, **kwargs):
        raise AssertionError("validation must reject the collision before valuation")

    monkeypatch.setattr(cli_module, "dispatch_ore_capability", valuation_must_not_start)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "logFile collides with active report destination 'npv.csv'" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == ["npv.csv"]
    assert (output / "npv.csv").read_text(encoding="utf-8") == original_report


def test_cli_rejects_log_collision_with_active_cube_output_before_writing(
    tmp_path, monkeypatch, capsys,
):
    case = _stage_fixture(tmp_path)
    ore = case / "Input/ore.xml"
    root = ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='logFile']").text = "cube.csv.gz"
    simulation = ET.SubElement(root.find("./Analytics"), "Analytic", {"type": "simulation"})
    ET.SubElement(simulation, "Parameter", {"name": "active"}).text = "Y"
    ET.SubElement(simulation, "Parameter", {"name": "cubeFile"}).text = "cube.csv.gz"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)
    output = case / "Output"
    output.mkdir()
    original_log = "preserve existing log\n"
    (output / "cube.csv.gz").write_text(original_log, encoding="utf-8")

    def valuation_must_not_start(*args, **kwargs):
        raise AssertionError("active output collision must be rejected before valuation")

    monkeypatch.setattr(cli_module, "dispatch_ore_capability", valuation_must_not_start)
    assert main([str(ore)]) == 255
    result = capsys.readouterr()
    assert "logFile collides with active report destination 'cube.csv.gz'" in result.out
    assert result.err == ""
    assert sorted(path.name for path in output.iterdir()) == ["cube.csv.gz"]
    assert (output / "cube.csv.gz").read_text(encoding="utf-8") == original_log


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

    def valuation_must_not_start(*args, **kwargs):
        raise AssertionError("output containment must be checked before valuation")

    monkeypatch.setattr(cli_module, "dispatch_ore_capability", valuation_must_not_start)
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

    def valuation_must_not_start(*args, **kwargs):
        raise AssertionError("log containment must be checked before valuation")

    monkeypatch.setattr(cli_module, "dispatch_ore_capability", valuation_must_not_start)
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
    root.find("./Setup/Parameter[@name='logFile']").text = "ingot-run.log"
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = "price.csv"
    root.find("./Analytics/Analytic[@type='cashflow']/Parameter[@name='outputFileName']").text = "cashflows.csv"
    ET.ElementTree(root).write(ore, encoding="utf-8", xml_declaration=True)

    environment = os.environ.copy()
    source = str(REPOSITORY / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source if not existing else f"{source}{os.pathsep}{existing}"
    caller_directory = tmp_path / "unrelated-cwd"
    caller_directory.mkdir()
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
    assert (case / "Published/price.csv").is_file()
    assert (case / "Published/cashflows.csv").is_file()
    log = (case / "Published/ingot-run.log").read_text(encoding="utf-8")
    assert "INGOT run log" in log
    assert "status: complete" in log
    assert "price.csv, cashflows.csv" in log
    assert not (caller_directory / "Published").exists()
    assert not (caller_directory / "Output").exists()
