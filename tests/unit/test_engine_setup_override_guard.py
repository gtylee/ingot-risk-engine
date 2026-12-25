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


def _curve_override(entry: Path, curve_id: str, *, quote_id: str | None = None,
                    override_id: str | None = None, family: str = "YieldCurves") -> None:
    source = ET.parse(entry.parent / "curveconfig.xml").getroot()
    curve = next(node for node in source.findall("./YieldCurves/YieldCurve")
                 if node.findtext("CurveId") == curve_id)
    curve = ET.fromstring(ET.tostring(curve, encoding="utf-8"))
    if override_id is not None:
        curve.find("./CurveId").text = override_id
    if quote_id is not None:
        curve.find("./Segments/Direct/Quotes/Quote").text = quote_id
    root = ET.Element("CurveConfiguration")
    section = ET.SubElement(root, family)
    section.append(curve)
    (entry.parent / "curve-override.xml").write_bytes(
        ET.tostring(root, encoding="utf-8", xml_declaration=True))


def _reports(entry: Path) -> dict[str, bytes]:
    output = entry.parent.parent / "Output"
    return {name: (output / name).read_bytes() for name in ("npv.csv", "flows.csv")}


@pytest.mark.parametrize(("parameter", "value"), (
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
    result = run_ordinary_pricing(entry)
    assert result is not None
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


def test_curve_config_override_is_id_scoped_for_one_ordinary_swap(
        tmp_path: Path, capsys) -> None:
    entry = _case(tmp_path)
    assert main([str(entry)]) == 0
    baseline = _reports(entry)

    _curve_override(entry, "EUR1D", quote_id="ZERO/RATE/EUR/EUR6M/A360/1Y")
    _activate_override(entry, "curveConfigOverride", "curve-override.xml")
    assert main([str(entry)]) == 0
    live = _reports(entry)
    assert live["npv.csv"] != baseline["npv.csv"]
    assert b"464.388735" in live["npv.csv"]

    _curve_override(entry, "GBP1D")
    assert main([str(entry)]) == 0
    assert _reports(entry) == baseline

    _curve_override(entry, "EUR1D", quote_id="ZERO/RATE/EUR/EUR6M/A360/1Y",
                    override_id="EUR1D_UNUSED")
    assert main([str(entry)]) == 0
    assert _reports(entry) == baseline
    assert "" == capsys.readouterr().err


@pytest.mark.parametrize("kind", ["missing", "malformed", "duplicate_id", "unsupported_family"])
def test_curve_config_override_invalid_inputs_preserve_seeded_reports(
        tmp_path: Path, capsys, kind: str) -> None:
    entry = _case(tmp_path)
    assert main([str(entry)]) == 0
    prior = _reports(entry)
    if kind == "missing":
        _activate_override(entry, "curveConfigOverride", "absent-override.xml")
    elif kind == "malformed":
        (entry.parent / "curve-override.xml").write_text("<CurveConfiguration><YieldCurves>")
        _activate_override(entry, "curveConfigOverride", "curve-override.xml")
    elif kind == "duplicate_id":
        _curve_override(entry, "EUR1D")
        override = ET.parse(entry.parent / "curve-override.xml")
        override.find("./YieldCurves").append(
            ET.fromstring(ET.tostring(override.find("./YieldCurves/YieldCurve"))))
        override.write(entry.parent / "curve-override.xml", encoding="utf-8", xml_declaration=True)
        _activate_override(entry, "curveConfigOverride", "curve-override.xml")
    else:
        _curve_override(entry, "EUR1D", family="Conventions")
        _activate_override(entry, "curveConfigOverride", "curve-override.xml")

    assert main([str(entry)]) == 255
    assert _reports(entry) == prior
    assert capsys.readouterr().out


def test_curve_config_override_source_is_revalidated_after_binding(tmp_path: Path) -> None:
    from ingot.adapters.ore_input import resolve_pricing_request
    from ingot.adapters.ore_market_snapshot import load_market_snapshot

    entry = _case(tmp_path)
    _curve_override(entry, "EUR1D")
    _activate_override(entry, "curveConfigOverride", "curve-override.xml")
    request, _ = resolve_pricing_request(entry)
    snapshot = load_market_snapshot(request)
    assert snapshot.source_sha256["curve_config_override_file"] == request.curve_config_override_sha256
    (entry.parent / "curve-override.xml").write_text("<CurveConfiguration/>")
    with pytest.raises(ValueError, match="curveConfigOverride source changed"):
        request.validate_sources_current()


def test_curve_config_override_remains_guarded_for_market_risk(tmp_path: Path, capsys) -> None:
    entry = _case(tmp_path)
    assert main([str(entry)]) == 0
    prior = _reports(entry)
    _curve_override(entry, "EUR1D", quote_id="ZERO/RATE/EUR/EUR6M/A360/1Y")
    _activate_override(entry, "curveConfigOverride", "curve-override.xml")
    tree = ET.parse(entry)
    sensitivity = ET.SubElement(tree.getroot().find("Analytics"), "Analytic", type="sensitivity")
    ET.SubElement(sensitivity, "Parameter", name="active").text = "Y"
    ET.SubElement(sensitivity, "Parameter", name="outputFileName").text = "scenario.csv"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    assert main([str(entry)]) == 255
    assert "curveConfigOverride" in capsys.readouterr().out
    assert _reports(entry) == prior
