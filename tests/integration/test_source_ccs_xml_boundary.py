"""Native differential tests for paired CCS XVA XML boundary."""
from pathlib import Path
import os
import json
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from tests.integration.test_source_ccs_paired_collateral import _assert_report, _stage


@pytest.fixture
def oracle():
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and native ORE executable")
    return Path(source) / "ActualPairBoth/Examples", executable


def _run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)


def _success(result):
    assert result.returncode == 0, result.stdout + result.stderr


def _reports(actual, expected):
    for name in ("npv.csv", "xva.csv", "rawcube.csv", "netcube.csv"):
        _assert_report(actual, expected, name)


def _split(source, examples):
    run = _stage(source, examples, "directional-EUR")
    run_input = run / "inputs"
    (run / "Input").rename(run_input)
    config = examples / "config"
    config.mkdir()
    xml = config / "ore.xml"
    (run_input / "pilot.xml").rename(xml)
    root = ET.parse(xml)
    setup = root.find("./Setup")
    setup.find("./Parameter[@name='inputPath']").text = "inputs"
    setup.find("./Parameter[@name='outputPath']").text = "published/reports"
    setup.find("./Parameter[@name='calendarAdjustment']").text = "calendar.xml"
    shutil.copyfile(examples / "Input/calendaradjustment.xml", run_input / "calendar.xml")
    root.write(xml)

    # Same names, valid unrelated values. Calibrations can still use the
    # shared Examples/Input corpus so a fallback would genuinely price.
    shutil.copytree(run_input, config / "inputs")
    for directory, threshold in ((config, "0"), (config / "inputs", "500000")):
        decoy = ET.parse(run_input / "netting.xml")
        decoy.find("./NettingSet/CSADetails/ThresholdPay").text = threshold
        decoy.write(directory / "netting.xml")
        book = ET.parse(run_input / "book.xml")
        for node in book.findall(".//Notional"):
            node.text = str(float(node.text) / 2)
        book.write(directory / "book.xml")
        (directory / "calendar.xml").write_text("<CalendarAdjustments/>")
    decoy_output = config / "published/reports"
    decoy_output.mkdir(parents=True)
    (decoy_output / "xva.csv").write_text("decoy output must not change")
    return run, xml, run_input, run / "published/reports", decoy_output


def test_split_csa_binding(oracle, tmp_path):
    source, executable = oracle
    run, xml, _, native_out, native_decoy = _split(source, tmp_path / "native/Examples")
    native = _run((executable, str(xml)), run)
    _success(native)
    assert "ORE done." in native.stdout
    assert b",CPTY_A,3196.64,3168.49," in (native_out / "xva.csv").read_bytes()
    run_i, xml_i, intended, ingot_out, decoy = _split(source, tmp_path / "ingot/Examples")
    cli = (sys.executable, "-m", "ingot", str(xml_i))
    _success(_run(cli, run_i))
    _reports(ingot_out, native_out)
    assert (native_decoy / "xva.csv").read_text() == "decoy output must not change"

    # Saved replay must consume the cubes from the same launch-bound output
    # directory, preserve their bytes and retain the producer generation.
    receipt_name = "ingot_original_report_manifest.json"
    producer = json.loads((ingot_out / receipt_name).read_text())
    names = ("cube.csv.gz", "scenariodata.csv.gz")
    previous = {name: (ingot_out / name).read_bytes() for name in names}
    for name, data in previous.items():
        (decoy / name).write_bytes(data)
    tree = ET.parse(xml_i)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(xml_i)
    replay = _run(cli, run_i)
    assert replay.returncode == 255 and "published supported raw reports" in replay.stdout
    receipt = json.loads((ingot_out / receipt_name).read_text())
    artifact = next(row for row in receipt["artifacts"] if row["name"] == "xva")
    assert artifact["producer_generation_id"] == producer["generation_id"]
    for name in artifact["output_files"]:
        _assert_report(ingot_out, native_out, name)
    assert {name: (ingot_out / name).read_bytes() for name in names} == previous
    assert {name: (decoy / name).read_bytes() for name in names} == previous

    before = {p.name: p.read_bytes() for p in ingot_out.iterdir() if p.is_file()}
    for name in ("netting.xml", "book.xml", "calendar.xml"):
        path = intended / name
        original = path.read_bytes()
        path.unlink()
        failure = _run(cli, run_i)
        assert failure.returncode != 0 and "published supported raw reports" not in failure.stdout
        assert {p.name: p.read_bytes() for p in ingot_out.iterdir() if p.is_file()} == before
        path.write_bytes(original)
    (ingot_out / names[0]).unlink()
    missing_cube = _run(cli, run_i)
    assert missing_cube.returncode != 0 and "published supported raw reports" not in missing_cube.stdout
    assert (decoy / "xva.csv").read_text() == "decoy output must not change"
    assert not (ingot_out / names[0]).exists()


def test_minimal_inactive_csa_and_true_cva(oracle, tmp_path):
    source, executable = oracle
    outputs = {}
    for details_style in ("padded", "absent", "empty"):
        for engine in ("native", "ingot"):
            # Existing regular unsecured route, not a new mixture of secured
            # and unsecured sets in the single-netting paired policy.
            case = _stage(source.parent.parent / "RegularBoth/Examples",
                          tmp_path / details_style / engine / "Examples", "zero-EUR")
            net = case / "Input/netting.xml"
            tree = ET.parse(net)
            definition = tree.find("./NettingSet[NettingSetId='CPTY_A']")
            definition.find("ActiveCSAFlag").text = "false"
            details = definition.find("CSADetails")
            if details_style == "absent":
                definition.remove(details)
            elif details_style == "empty":
                details.clear()
            tree.write(net)
            config = case / "Input/pilot.xml"
            tree = ET.parse(config)
            xva = tree.find(".//Analytic[@type='xva']")
            xva.find("Parameter[@name='cva']").text = "Y" if details_style == "padded" else "true"
            for key in ("calculationType", "MporMode", "mporCashFlowMode"):
                xva.remove(xva.find(f"Parameter[@name='{key}']"))
            tree.write(config)
            cmd = ((executable, str(config)) if engine == "native"
                   else (sys.executable, "-m", "ingot", str(config)))
            _success(_run(cmd, case))
            outputs[details_style, engine] = case / "Output"
            if details_style != "padded":
                # Both marked cubes are invariant within each engine; the
                # regular source route has separate native rounding gaps.
                for name in ("rawcube.csv", "netcube.csv"):
                    _assert_report(case / "Output", outputs["padded", engine], name)
        ingot = outputs[details_style, "ingot"]
        native = outputs[details_style, "native"]
        for path in sorted(ingot.glob("*.csv")):
            if path.name not in {"rawcube.csv", "netcube.csv"}:
                _assert_report(ingot, native, path.name)
        assert b",CPTY_A,13294.56,37587.87," in (ingot / "xva.csv").read_bytes()
