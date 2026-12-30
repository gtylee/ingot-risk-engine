"""Exercise real source CLI publication, not just request parsing."""
import json
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def _stage(tmp_path, directory, filename):
    if not (NATIVE_EXAMPLES / directory / "Input" / filename).exists():
        pytest.skip("pinned raw native source unavailable")
    examples = tmp_path / "Examples"
    shutil.copytree(NATIVE_EXAMPLES / "Input", examples / "Input")
    target = examples / directory / "Input"
    shutil.copytree(NATIVE_EXAMPLES / directory / "Input", target)
    return target / filename


def _set(root, analytic, field, value):
    section = root.find(f"./Analytics/Analytic[@type='{analytic}']")
    assert section is not None
    node = section.find(f"./Parameter[@name='{field}']")
    if node is None:
        node = ET.SubElement(section, "Parameter", name=field)
    node.text = value


def _write(source, root):
    ET.ElementTree(root).write(source, encoding="utf-8", xml_declaration=True)


def _output(source, root):
    return source.parent.parent / root.findtext("./Setup/Parameter[@name='outputPath']")


def _financial_files(output):
    return {p.name: p.read_bytes() for p in output.glob("*.csv")}


def _manifest(output):
    return json.loads((output / "ingot_original_report_manifest.json").read_text())


def _artifact(manifest, name):
    return next(item for item in manifest["artifacts"] if item["name"] == name)


def test_fra_ordinary_cli_flags_and_invalid_preserves_previous_output(tmp_path):
    source = _stage(tmp_path, "Exposure", "ore_fra.xml")
    root = ET.parse(source).getroot()
    _set(root, "xva", "active", "N")
    _set(root, "curves", "outputTodaysMarketCalibration", "false")
    _set(root, "npv", "additionalResults", "0")
    _set(root, "cashflow", "includePastCashflows", "false")
    _write(source, root)
    output = _output(source, root)
    assert main([str(source)]) == 255  # simulation remains explicitly unavailable
    manifest = _manifest(output)
    assert manifest["capability"] == "exposure_fra_deterministic"
    assert not manifest["complete"]
    baseline = _financial_files(output)
    assert baseline.keys() == {"npv.csv", "flows.csv", "curves.csv"}
    assert not _artifact(manifest, "additional_results")["requested"]

    _set(root, "npv", "additionalResults", "true")
    _write(source, root)
    assert main([str(source)]) == 255  # both simulation and additional report unavailable
    manifest = _manifest(output)
    assert not manifest["complete"] and not manifest["core_analytics_complete"]
    assert _artifact(manifest, "additional_results")["status"] == "UNSUPPORTED"
    assert _artifact(manifest, "additional_results")["requested"]
    assert _financial_files(output) == baseline
    log = (output / "log.txt").read_text()
    assert "not produced: additional_results.csv" in log
    assert "published: additional_results.csv" not in log

    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    _set(root, "npv", "additionalResults", "garbage")
    _write(source, root)
    assert main([str(source)]) == 255
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous


@pytest.mark.parametrize("token", ("true", "1", "garbage"))
def test_fixed_float_ccs_rejects_unsupported_additional_results_without_publication(tmp_path, token):
    source = _stage(tmp_path, "CurveBuilding", "ore_fixedfloatccs.xml")
    root = ET.parse(source).getroot()
    _set(root, "npv", "additionalResults", token)
    _write(source, root)
    output = _output(source, root)
    output.mkdir(parents=True)
    (output / "npv.csv").write_bytes(b"prior npv\n")
    assert main([str(source)]) == 255
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == {
        "npv.csv": b"prior npv\n"}


def test_fx_invalid_calibration_flag_preserves_previous_output(tmp_path):
    source = _stage(tmp_path, "Exposure", "ore_fx.xml")
    root = ET.parse(source).getroot()
    _set(root, "xva", "active", "N")
    # The deterministic FX fallback intentionally does not support effective
    # calendar overrides. This case requests the unadjusted source calendar
    # so it exercises the boolean/publication contract, not that boundary.
    setup = root.find("./Setup")
    setup.remove(setup.find("./Parameter[@name='calendarAdjustment']"))
    _set(root, "curves", "outputTodaysMarketCalibration", "false")
    _write(source, root)
    output = _output(source, root)
    assert main([str(source)]) == 255  # the deterministic fallback has no ordinary FX cashflow file
    manifest = _manifest(output)
    assert manifest["capability"] == "exposure_fx_deterministic"
    assert _artifact(manifest, "market_calibration")["status"] == "INACTIVE"
    assert set(_financial_files(output)) == {"npv.csv", "additional_results.csv", "curves.csv"}
    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}

    _set(root, "curves", "outputTodaysMarketCalibration", "garbage")
    _write(source, root)
    assert main([str(source)]) == 255
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
