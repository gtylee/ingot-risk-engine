"""Paired ActualDate NoLag collateral versus the pinned native account trace."""
from __future__ import annotations

import json
import csv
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
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import run_active_csa_mpor_request
from ingot.adapters.scenario_inputs.active_csa_mpor_types import ActiveCsaMporRequest
from ingot.cli import _ordinary_run_inline
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
build = reports.build_active_csa_mpor_netting_result
def capture(*args, **kwargs):
    result = build(*args, **kwargs)
    typed = run_active_csa_mpor_request(ActiveCsaMporRequest(
        args[0], args[1], args[2], args[3], args[4], kwargs["maturity"], kwargs["quantile"],
        kwargs.get("calculation_type", "Symmetric"), kwargs.get("closeout_cube"),
        kwargs.get("gap_cashflows"), kwargs.get("native_credit", False), kwargs.get("opening_vm"),
        kwargs.get("opening_im", 0.0),
    ))
    np.testing.assert_array_equal(typed.exposure.stored_exposure_array, result.exposure.stored_exposure_array)
    np.testing.assert_array_equal(typed.exposure.settled_collateral_array,
                                  result.exposure.settled_collateral_array)
    assert typed.adjustments == result.adjustments
    np.save(Path.cwd() / f"settled_vm_{result.netting_set_id}.npy",
            result.exposure.settled_collateral_array)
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
    if variant in {"directional-EUR", "custom-EUR"}:
        values = (("100000", "250000", "15000", "30000") if variant == "directional-EUR"
                  else ("80000", "180000", "12000", "24000"))
        for key, value in zip(
            ("ThresholdPay", "ThresholdReceive", "MinimumTransferAmountPay", "MinimumTransferAmountReceive"),
            values, strict=True,
        ):
            details.find(key).text = value
    if variant.endswith("USD"):
        details.find("CSACurrency").text = "USD"
        details.find("EligibleCollaterals/Currencies/Currency").text = "USD"
        details.find("Index").text = "USD-FedFunds"
        if variant == "high-MTA-USD":
            for side in ("Pay", "Receive"):
                details.find("MinimumTransferAmount" + side).text = "250000"
        if variant == "custom-USD":
            details.find("MinimumTransferAmountPay").text = "175000"
            details.find("MinimumTransferAmountReceive").text = "225000"
        sim = case / "Input/simulation_ccs.xml"
        settings = ET.parse(sim)
        for selector in ("Indices", "AggregationScenarioDataIndices"):
            ET.SubElement(settings.find(f"./Market/{selector}"), "Index").text = "USD-FedFunds"
        settings.write(sim)
    tree.write(p)
    if variant == "foreign-opening-USD":
        pilot = case / "Input/pilot.xml"
        entry = ET.parse(pilot)
        xva = entry.find("./Analytics/Analytic[@type='xva']")
        ET.SubElement(xva, "Parameter", name="collateralBalancesFile").text = "opening.xml"
        entry.write(pilot)
        balances = ET.Element("CollateralBalances")
        row = ET.SubElement(balances, "CollateralBalance")
        for key, value in (("NettingSetId", "CPTY_A"), ("Currency", "USD"),
                           ("InitialMargin", "0"), ("VariationMargin", "20000")):
            ET.SubElement(row, key).text = value
        ET.ElementTree(balances).write(case / "Input/opening.xml")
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


@pytest.mark.parametrize("variant", ["zero-EUR", "directional-EUR", "zero-USD", "high-MTA-USD",
                                      "custom-EUR", "custom-USD", "foreign-opening-USD"])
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
    actual_vm = np.load(ingot / "settled_vm_CPTY_A.npy")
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
    if variant in {"directional-EUR", "high-MTA-USD", "custom-EUR", "custom-USD", "foreign-opening-USD"}:
        p = ingot / "Input/pilot.xml"
        t = ET.parse(p)
        t.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
        t.find("Analytics").remove(t.find("./Analytics/Analytic[@type='npv']"))
        t.write(p)
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), ingot, expected=255)
        for name in reports:
            _assert_report(a, b, name)


@pytest.mark.parametrize("case", ["IMZero", "IMPlus20k", "IMPlus80k", "IMMinus20k"])
def test_paired_opening_im_from_staged_native_case(tmp_path, case):
    """Compare the typed request and installed-wheel route on saved native IM inputs."""
    source = os.environ.get("INGOT_CCS_IM_NATIVE_CASES")
    if not source:
        pytest.skip("provide staged pinned-native CPTY_C opening-IM cases")
    original = Path(source) / case / "Examples"
    if not (original / "Case/Input/opening.xml").is_file():
        pytest.skip("staged pinned-native opening-IM case is incomplete")
    case_dir = tmp_path / "Examples"
    shutil.copytree(original, case_dir)
    native = original / "Case/Output"
    ingot = case_dir / "Case"
    expected_files = ("npv.csv", "xva.csv", "exposure_nettingset_CPTY_C.csv",
                      "colva_nettingset_CPTY_C.csv", "cva_sensitivity_nettingset_CPTY_C.csv")
    native_bytes = {name: (native / name).read_bytes() for name in expected_files}
    output = ingot / "Output"
    _run((sys.executable, "-c", _CAPTURE), ingot)
    # The capture builds and runs ActiveCsaMporRequest from the same resolved
    # caller-owned arguments, then asserts typed and source XML results match.
    candidate_bytes = {name: (output / name).read_bytes() for name in expected_files}
    if case == "IMZero":
        assert native_bytes["npv.csv"] == candidate_bytes["npv.csv"]
        for name in expected_files[1:]:
            left = list(csv.reader(native_bytes[name].decode().splitlines()))
            right = list(csv.reader(candidate_bytes[name].decode().splitlines()))
            assert len(left) == len(right), name
            for lrow, rrow in zip(left, right, strict=True):
                assert len(lrow) == len(rrow), name
                for x, y in zip(lrow, rrow, strict=True):
                    try:
                        assert float(x) == pytest.approx(float(y), abs=0.010001), name
                    except ValueError:
                        assert x == y, name
    else:
        for name in expected_files:
            assert native_bytes[name] == candidate_bytes[name], name

    vm = np.load(ingot / "settled_vm_CPTY_C.npy")
    log = (native / "log.txt").read_text(errors="replace")
    marker = log.index("Netting set CPTY_C,")
    rows = _VM.findall(log[marker:])
    assert len(rows) == 128
    expected_vm = {(int(d), int(s)): float(v) for s, d, v in rows}
    for (day, sample), amount in expected_vm.items():
        assert 0 <= day < vm.shape[0] and 0 <= sample < vm.shape[1]
        assert vm[day, sample] == pytest.approx(amount, abs=0.005001)

    pilot = ingot / "Input/pilot.xml"
    tree = ET.parse(pilot)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    npv = tree.find("./Analytics/Analytic[@type='npv']")
    if npv is not None:
        tree.find("Analytics").remove(npv)
    tree.write(pilot)
    replay_before = {name: (output / name).read_bytes() for name in expected_files[1:]}
    _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), ingot, expected=255)
    for name, data in replay_before.items():
        assert (output / name).read_bytes() == data, f"saved replay changed {name}"
