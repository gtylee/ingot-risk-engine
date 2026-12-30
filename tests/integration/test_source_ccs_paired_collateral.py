"""Paired ActualDate NoLag collateral versus the pinned native account trace."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME


_CAPTURE = """
from pathlib import Path
import numpy as np
import ingot.adapters.report_inputs.exposure_ccs_mpor_reports as reports
from ingot.cli import _ordinary_run_inline
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
build = reports.build_active_csa_mpor_netting_result
def capture(*args, **kwargs):
    result = build(*args, **kwargs)
    np.save(Path.cwd() / "settled_vm.npy", result.exposure.settled_collateral)
    return result
reports.build_active_csa_mpor_netting_result = capture
with _isolated_cli_calendar_worker():
    raise SystemExit(_ordinary_run_inline(Path("Input/pilot.xml"), isolated_calendar=True))
"""
_VM = re.compile(r"sample (\d+) date (\d+): MporFLow .*?: VM\s+([+-]?\d+\.\d+):")


def _stage(source: Path, examples: Path, variant: str) -> Path:
    shutil.copytree(source / "Input", examples / "Input")
    case = examples / "Case"
    shutil.copytree(source / "Case/Input", case / "Input")
    p = case / "Input/pilot.xml"
    tree = ET.parse(p)
    tree.find("./Setup/Parameter[@name='logMask']").text = "127"
    npv = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
    for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
        ET.SubElement(npv, "Parameter", name=key).text = value
    tree.write(p)

    p = case / "Input/netting.xml"
    tree = ET.parse(p)
    details = tree.find("./NettingSet[NettingSetId='CPTY_A']/CSADetails")
    if variant == "directional-EUR":
        for key, value in zip(
            ("ThresholdPay", "ThresholdReceive", "MinimumTransferAmountPay", "MinimumTransferAmountReceive"),
            ("100000", "250000", "15000", "30000"), strict=True,
        ):
            details.find(key).text = value
    if variant.endswith("USD"):
        details.find("CSACurrency").text = "USD"
        details.find("EligibleCollaterals/Currencies/Currency").text = "USD"
        details.find("Index").text = "USD-FedFunds"
        if variant == "high-MTA-USD":
            for side in ("Pay", "Receive"):
                details.find("MinimumTransferAmount" + side).text = "250000"
        sim = case / "Input/simulation_ccs.xml"
        settings = ET.parse(sim)
        for selector in ("Indices", "AggregationScenarioDataIndices"):
            ET.SubElement(settings.find(f"./Market/{selector}"), "Index").text = "USD-FedFunds"
        settings.write(sim)
    tree.write(p)
    return case


def _assert_report(ingot, ore, name):
    actual, expected = ((directory / name).read_bytes() for directory in (ingot, ore))
    if name == "rawcube.csv":
        def by_trade(data):
            header, *rows = data.splitlines()
            grouped = {}
            for line in rows:
                grouped.setdefault(line.split(b",", 1)[0], []).append(line)
            return header, grouped

        assert by_trade(actual) == by_trade(expected), name
    else:
        assert actual == expected, name


def _run(args, case, expected=0):
    result = subprocess.run(args, cwd=case, capture_output=True, text=True, timeout=120)
    assert result.returncode == expected, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("variant", ["zero-EUR", "directional-EUR", "zero-USD", "high-MTA-USD"])
def test_paired_no_lag_vm_by_path_and_reports(tmp_path, variant):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and native ORE executable")
    fixture = Path(source) / "ActualPairBoth/Examples"
    ore, ingot = (_stage(fixture, tmp_path / engine / "Examples", variant)
                  for engine in ("ore", "ingot"))
    assert "ORE done." in _run((executable, "Input/pilot.xml"), ore)
    _run((sys.executable, "-c", _CAPTURE), ingot)
    a, b = ingot / "Output", ore / "Output"
    actual_vm = np.load(ingot / "settled_vm.npy")
    rows = _VM.findall((b / "log.txt").read_text(errors="replace"))
    native_vm = {(int(d), int(s)): float(v) for s, d, v in rows}
    assert len(rows) == len(native_vm) == actual_vm.size
    expected_vm = np.array([[native_vm[d, s] for s in range(actual_vm.shape[1])]
                            for d in range(actual_vm.shape[0])])
    # ORE's trace has two decimals; no tolerance is used for published reports.
    np.testing.assert_allclose(actual_vm, expected_vm, rtol=0, atol=0.005001)
    manifest = json.loads((a / MANIFEST_FILENAME).read_bytes())
    assert manifest["complete"]
    reports = next(x["output_files"] for x in manifest["artifacts"]
                   if x["name"] == "paired_actual_date_xva")
    assert len(reports) == 9
    for name in ("npv.csv", *reports):
        _assert_report(a, b, name)

    # Confirm that replay of these same generated outputs binds the same policy.
    if variant in {"directional-EUR", "high-MTA-USD"}:
        p = ingot / "Input/pilot.xml"
        t = ET.parse(p)
        t.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
        t.find("Analytics").remove(t.find("./Analytics/Analytic[@type='npv']"))
        t.write(p)
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), ingot, expected=255)
        for name in reports:
            _assert_report(a, b, name)
