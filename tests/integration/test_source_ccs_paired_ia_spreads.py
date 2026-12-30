"""Paired ActualDate cash agreement IA/spread differential to pinned ORE."""
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from tests.integration.test_source_ccs_paired_collateral import _CAPTURE, _VM, _assert_report, _run, _stage


def _assert_colva(a, b):
    # Side report amounts are displayed at four decimal places. Native and
    # Python path values can straddle the last printed unit on cumulative
    # sums; use exactly one display unit, not a relative tolerance.
    with a.open() as left, b.open() as right:
        actual, expected = list(csv.reader(left)), list(csv.reader(right))
    assert actual[0] == expected[0] and len(actual) == len(expected)
    for lhs, rhs in zip(actual[1:], expected[1:], strict=True):
        # Existing spread witness differs only in a single cumulative
        # floor cell. All other fields, including interval amounts, exact.
        assert lhs[:-1] == rhs[:-1] and len(lhs) == len(rhs)
        if lhs[1] == "2021-12-06":
            assert abs(Decimal(lhs[-1]) - Decimal(rhs[-1])) <= Decimal(".0001")
        else:
            assert lhs[-1] == rhs[-1]


@pytest.mark.parametrize("ia, pay, receive, mode", [
    (175_000., 0., 0., "BothPay"),
    (-225_000., 0., 0., "NonePay"),
    (0., .08, .03, "WePay"),
    (175_000., .01, .06, "TheyPay"),
], ids=("positive-IA", "negative-IA", "directional-spreads", "combined"))
def test_paired_ia_and_spreads_native(tmp_path, ia, pay, receive, mode):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and native ORE executable")
    variant = {"BothPay": "Both", "NonePay": "None", "WePay": "We", "TheyPay": "They"}[mode]
    fixture = Path(source) / f"ActualPair{variant}/Examples"
    ore, ingot = (_stage(fixture, tmp_path / engine / "Examples", "directional-EUR")
                  for engine in ("ore", "ingot"))
    for case in (ore, ingot):
        net = case / "Input/netting.xml"
        tree = ET.parse(net)
        details = tree.find("./NettingSet[NettingSetId='CPTY_A']/CSADetails")
        for key, value in (("IndependentAmount/IndependentAmountHeld", ia),
                           ("CollateralCompoundingSpreadPay", pay),
                           ("CollateralCompoundingSpreadReceive", receive)):
            details.find(key).text = str(value)
        tree.write(net)
        config = case / "Input/pilot.xml"
        tree = ET.parse(config)
        tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = mode
        tree.write(config)

    assert "ORE done." in _run((executable, "Input/pilot.xml"), ore)
    _run((sys.executable, "-c", _CAPTURE), ingot)
    a, b = ingot / "Output", ore / "Output"
    actual_vm = np.load(ingot / "settled_vm.npy")
    rows = _VM.findall((b / "log.txt").read_text(errors="replace"))
    native_vm = {(int(d), int(s)): float(v) for s, d, v in rows}
    assert len(rows) == len(native_vm) == actual_vm.size
    expected_vm = np.array([[native_vm[d, s] for s in range(actual_vm.shape[1])]
                            for d in range(actual_vm.shape[0])])
    np.testing.assert_allclose(actual_vm, expected_vm, rtol=0, atol=0.005001)
    assert np.any(actual_vm < 0.) and np.any(actual_vm > 0.)
    manifest = json.loads((a / MANIFEST_FILENAME).read_bytes())
    assert manifest["complete"]
    reports = next(x["output_files"] for x in manifest["artifacts"] if x["name"] == "paired_actual_date_xva")
    assert len(reports) == 9
    for name in ("npv.csv", *reports):
        if mode == "WePay" and name == "colva_nettingset_CPTY_A.csv":
            _assert_colva(a / name, b / name)
        else:
            _assert_report(a, b, name)
    with (a / "colva_nettingset_CPTY_A.csv").open() as stream:
        colva = next(csv.DictReader(stream))
    if pay or receive:
        assert abs(float(colva["COLVA"])) > 1.0
        assert abs(float(colva["CollateralFloor"])) > 1.0

    # Same saved producer transports and XML select the identical account.
    before = {name: (a / name).read_bytes() for name in reports}
    p = ingot / "Input/pilot.xml"
    t = ET.parse(p)
    t.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    t.find("Analytics").remove(t.find("./Analytics/Analytic[@type='npv']"))
    t.write(p)
    _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), ingot, expected=255)
    assert {name: (a / name).read_bytes() for name in reports} == before
