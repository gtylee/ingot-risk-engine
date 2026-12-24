from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from ingot.engine import run, run_ordinary_pricing


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "minimal_eur_swap" / "Input"


def _case(tmp_path: Path) -> Path:
    inputs = tmp_path / "Input"
    inputs.mkdir()
    for source in FIXTURE.iterdir():
        if source.is_file():
            (inputs / source.name).write_bytes(source.read_bytes())
    entry = inputs / "ore.xml"
    tree = ET.parse(entry)
    tree.find("Setup/Parameter[@name='inputPath']").text = str(inputs.resolve())
    tree.find("Setup/Parameter[@name='outputPath']").text = "Output"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    return entry


def _activate_override(entry: Path, parameter: str, value: str) -> None:
    tree = ET.parse(entry)
    ET.SubElement(tree.find("Setup"), "Parameter", name=parameter).text = value
    tree.write(entry, encoding="utf-8", xml_declaration=True)


def _reports(entry: Path) -> dict[str, bytes]:
    output = entry.parent.parent / "Output"
    return {name: (output / name).read_bytes() for name in ("npv.csv", "flows.csv")}


@pytest.mark.parametrize(("parameter", "value"), (
    ("curveConfigOverride", "curveconfig.xml"),
    ("conventionsOverride", "conventions.xml"),
    ("referenceDataOverride", "missing-reference-data.xml"),
))
def test_engine_and_cli_reject_active_overrides_before_publication(
        tmp_path: Path, capsys, parameter: str, value: str,
) -> None:
    entry = _case(tmp_path)
    run(entry)
    prior = _reports(entry)

    _activate_override(entry, parameter, value)
    with pytest.raises(ValueError, match=f"unsupported ORE Setup parameter {parameter}"):
        run(entry)
    assert _reports(entry) == prior

    assert main([str(entry)]) == 255
    assert parameter in capsys.readouterr().out
    assert _reports(entry) == prior


def test_direct_ordinary_pricing_guard_and_default_api_route(tmp_path: Path) -> None:
    entry = _case(tmp_path)
    result = run(entry)
    assert result is not None
    prior = _reports(entry)
    _activate_override(entry, "curveConfigOverride", "curveconfig.xml")
    with pytest.raises(ValueError, match="curveConfigOverride.*not applied by Ingot"):
        run_ordinary_pricing(entry)
    assert _reports(entry) == prior

    tree = ET.parse(entry)
    setup = tree.find("Setup")
    for parameter in list(setup.findall("Parameter")):
        if parameter.get("name") == "curveConfigOverride":
            setup.remove(parameter)
    ET.SubElement(setup, "Parameter", name="curveConfigOverride").text = "  "
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    run(entry)
    assert _reports(entry) == prior


def test_unowned_csv_header_format_is_refused_before_reports_change(tmp_path: Path, capsys) -> None:
    entry = _case(tmp_path)
    run(entry)
    prior = _reports(entry)
    _activate_override(entry, "csvCommentReportHeader", "!")

    with pytest.raises(ValueError, match="csvCommentReportHeader"):
        run(entry)
    assert main([str(entry)]) == 255
    assert "csvCommentReportHeader" in capsys.readouterr().out
    assert _reports(entry) == prior


def test_installed_cli_csv_separator_preserves_report_rows(tmp_path: Path) -> None:
    import csv
    from io import StringIO

    entry = _case(tmp_path)
    assert main([str(entry)]) == 0
    prior = _reports(entry)
    baseline = {name: list(csv.reader(StringIO(content.decode()), delimiter=","))
                for name, content in prior.items()}

    _activate_override(entry, "csvSeparator", ";")
    assert main([str(entry)]) == 0
    semicolon = _reports(entry)
    for name, content in semicolon.items():
        rows = list(csv.reader(StringIO(content.decode()), delimiter=";"))
        assert rows == baseline[name]


def test_installed_cli_custom_na_marker_is_consumed(tmp_path: Path) -> None:
    entry = _case(tmp_path)
    _activate_override(entry, "reportNaString", "NA")
    assert main([str(entry)]) == 0
    flows = (entry.parent.parent / "Output/flows.csv").read_text()
    assert ",NA," in flows
    assert "#N/A" not in flows


def test_explicit_compatibility_cli_rejects_unowned_override_before_output(
        tmp_path: Path) -> None:
    entry = _case(tmp_path)
    run(entry)
    prior = _reports(entry)
    _activate_override(entry, "referenceDataOverride", "missing-reference-data.xml")
    assert main([
        str(entry), "--minimal-setup-compatibility",
        "--pinned-input", str(tmp_path / "unused-native-reference"),
        "--diagnostic-output", str(tmp_path / "diagnostic"),
    ]) == 255
    assert _reports(entry) == prior
