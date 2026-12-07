from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

from ingot.cli import main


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
    result = subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore.xml"],
        cwd=case,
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
    assert not (case / "Output").exists()
