"""A genuine linear source run with XML outside Input must use configured CSA."""
import json
import os
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES
from tests.integration.test_paired_mpor_native_golden import _pinned_executable
from tests.integration.novel_multicurrency.test_double_precision_linear_xva import _tiny_linear_book


def test_linear_cli_configured_csa_when_entrypoint_is_in_case_root(tmp_path):
    if not (NATIVE_EXAMPLES / "Input").is_dir():
        pytest.skip("stage pinned ORE raw source corpus")
    case = _tiny_linear_book(NATIVE_EXAMPLES, tmp_path / "candidate")
    selected = case / "Input/netting.xml"
    selected_bytes = selected.read_bytes()
    # Valid active agreement beside XML conflicts with selected inactive
    # agreement, which is required by useDoublePrecisionCubes.
    decoy = case / "netting.xml"
    csa = ET.parse(selected)
    for flag in csa.findall(".//ActiveCSAFlag"):
        flag.text = "true"
    csa.write(decoy)
    source = case / "ore.xml"
    shutil.move(case / "Input/ore.xml", source)
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if executable:
        oracle = tmp_path / "native"
        shutil.copytree(case.parents[1], oracle)
        native_case = oracle / "Examples/Case"
        native_run = subprocess.run((_pinned_executable(executable), "ore.xml"), cwd=native_case,
                                    capture_output=True, text=True, timeout=150)
        assert native_run.returncode == 0 and "ORE done." in native_run.stdout, native_run.stdout + native_run.stderr
    cli = (sys.executable, "-m", "ingot", "ore.xml")
    result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=150)
    assert result.returncode == 0, result.stdout + result.stderr
    output = case / "Output"
    receipt = json.loads((output / "ingot_original_report_manifest.json").read_bytes())
    assert receipt["core_analytics_complete"]
    assert (output / "xva.csv").is_file()
    if executable:
        for name in ("npv.csv", "xva.csv", "exposure_nettingset_CPTY_A.csv"):
            assert (output / name).read_bytes() == (native_case / "Output" / name).read_bytes(), name
    assert selected.read_bytes() == selected_bytes and decoy.is_file()
    prior = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}

    selected.unlink()
    for symlink in (False, True):
        if symlink:
            selected.symlink_to(decoy)
        refused = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=150)
        assert refused.returncode == 255
        assert "configured Setup inputPath" in refused.stdout + refused.stderr
        # Diagnostic logging is permitted; committed reports and receipt are
        # not replaced by partial or wrong-agreement calculations.
        assert {name: (output / name).read_bytes() for name in prior if name != "log.txt"} == {
            name: value for name, value in prior.items() if name != "log.txt"}


def test_legacy_mpor_cli_refuses_non_sibling_input_layout_before_pair_discovery(tmp_path):
    from tests.unit.adapters.scenario_inputs.test_ore_mpor_cli_pair import CASE

    root = tmp_path / "Examples"
    shutil.copytree(CASE, root)
    case = root / "ExposureWithCollateral"
    for name in ("ore.xml", "ore_mpor.xml", "netting.xml", "netting_mpor.xml"):
        shutil.copyfile(case / "Input" / name, case / name)
    # Both producer and consumer look like valid sibling sources beside
    # their XML, but the legacy receipt assumes the shared configured Input.
    # Explicit refusal must leave any previous output intact.
    output = case / "Output"
    output.mkdir()
    prior = output / "previous.csv"
    prior.write_bytes(b"prior report")
    for name in ("ore.xml", "ore_mpor.xml"):
        result = subprocess.run((sys.executable, "-m", "ingot", name),
                                cwd=case, capture_output=True, text=True, timeout=60)
        assert result.returncode == 255
        assert "legacy MPOR predecessor requires configured Input" in result.stdout + result.stderr
        assert prior.read_bytes() == b"prior report"
        assert sorted(p.name for p in output.iterdir()) == ["previous.csv"]
