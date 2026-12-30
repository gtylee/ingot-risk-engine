"""Ordinary unsecured CCS CVA/DVA at native exposure-cube precision."""
import csv
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

from tests.integration.test_source_ccs_paired_collateral import _assert_report, _run, _stage


@pytest.mark.parametrize("dva", [True, False], ids=["dva-on", "dva-off"])
def test_ordinary_ccs_credit_switch_matches_native(tmp_path, dva):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide pinned ORE executable and CCS witness inputs")
    source = Path(source) / "RegularBoth/Examples"
    cases = {}
    for engine in ("native", "ingot"):
        case = _stage(source, tmp_path / engine / "Examples", "zero-EUR")
        terms = case / "Input/netting.xml"
        definition = ET.parse(terms)
        definition.find("./NettingSet[NettingSetId='CPTY_A']/ActiveCSAFlag").text = "false"
        definition.write(terms)
        config = case / "Input/pilot.xml"
        tree = ET.parse(config)
        xva = tree.find("./Analytics/Analytic[@type='xva']")
        for key in ("calculationType", "MporMode", "mporCashFlowMode"):
            xva.remove(xva.find(f"Parameter[@name='{key}']"))
        if not dva:
            xva.find("Parameter[@name='dva']").text = "N"
            xva.remove(xva.find("Parameter[@name='dvaName']"))
        tree.write(config)
        argv = (executable,) if engine == "native" else (sys.executable, "-m", "ingot")
        stdout = _run((*argv, "Input/pilot.xml"), case)
        if engine == "native":
            assert "ORE done." in stdout
        cases[engine] = case / "Output"
    reports = ("npv.csv", "xva.csv", "exposure_nettingset_CPTY_A.csv")
    for name in reports:
        _assert_report(cases["ingot"], cases["native"], name)
    with (cases["ingot"] / "xva.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["CVA"] == "13294.56"
    assert row["DVA"] == row["AllocatedDVA"] == ("37587.87" if dva else "0.00")
