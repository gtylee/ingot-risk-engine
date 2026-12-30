"""Native differential tests for paired CCS XVA XML boundary."""
from pathlib import Path
import os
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


def _split(source, examples, absolute):
    run = _stage(source, examples, "directional-EUR")
    run_input = run / "inputs"
    (run / "Input").rename(run_input)
    config = examples / "config"
    config.mkdir()
    xml = config / "ore.xml"
    (run_input / "pilot.xml").rename(xml)
    root = ET.parse(xml)
    root.find("./Setup/Parameter[@name='inputPath']").text = str(run_input) if absolute else "inputs"
    # Absolute output stays within config directory, satisfying Ingot's
    # existing publication containment contract.
    out = config / "Output"
    root.find("./Setup/Parameter[@name='outputPath']").text = str(out)
    root.write(xml)
    for directory, threshold in ((config, "0"), (config / "inputs", "500000")):
        directory.mkdir(exist_ok=True)
        decoy = ET.parse(run_input / "netting.xml")
        decoy.find("./NettingSet/CSADetails/ThresholdPay").text = threshold
        decoy.write(directory / "netting.xml")
    return run, xml, run_input / "netting.xml", out


def test_split_csa_binding(oracle, tmp_path):
    source, executable = oracle
    # Prove native relative launch semantics first, not from the XML directory.
    run, xml, intended, native_out = _split(source, tmp_path / "native/Examples", False)
    native = _run((executable, str(xml)), run)
    _success(native)
    assert "ORE done." in native.stdout
    assert b",CPTY_A,3196.64,3168.49," in (native_out / "xva.csv").read_bytes()
    # Ingot supports the same configured source when the paths are explicit.
    run_i, xml_i, intended_i, ingot_out = _split(source, tmp_path / "ingot/Examples", True)
    _success(_run((sys.executable, "-m", "ingot", str(xml_i)), run_i))
    _reports(ingot_out, native_out)

    # A missing intended file must never fall back to either valid decoy.
    before = (ingot_out / "xva.csv").read_bytes()
    intended_i.unlink()
    result = _run((sys.executable, "-m", "ingot", str(xml_i)), run_i)
    assert result.returncode != 0
    assert "configured Setup inputPath" in result.stdout
    assert (ingot_out / "xva.csv").read_bytes() == before
    intended.unlink()
    native_missing = _run((executable, str(xml)), run)
    assert native_missing.returncode != 0 or "ORE done." not in native_missing.stdout

    # Relative split paths are deliberately unsupported rather than silently
    # using the XML-derived case root (the broader CLI still owns that policy).
    root = ET.parse(xml_i)
    root.find("./Setup/Parameter[@name='inputPath']").text = "inputs"
    root.write(xml_i)
    result = _run((sys.executable, "-m", "ingot", str(xml_i)), run_i)
    assert result.returncode != 0
    assert "relative Setup inputPath requires launching" in result.stdout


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
