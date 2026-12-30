"""Multiple legal netting sets share paths, never collateral or gap flows."""
import csv
import gzip
import os
from pathlib import Path
import re
import shutil
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from tests.integration.test_source_ccs_paired_collateral import _assert_report, _run, _stage
from tests.integration.test_source_ccs_structured_csa import _enter_replay


_CAPTURE = """
from pathlib import Path
import numpy as np
import ingot.adapters.report_inputs.exposure_ccs_mpor_reports as reports
from ingot.cli import _ordinary_run_inline
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
build = reports.build_active_csa_mpor_netting_result
def capture(*args, **kwargs):
    result = build(*args, **kwargs)
    np.save(Path.cwd() / (result.netting_set_id + "_vm.npy"), result.exposure.settled_collateral)
    return result
reports.build_active_csa_mpor_netting_result = capture
with _isolated_cli_calendar_worker():
    raise SystemExit(_ordinary_run_inline(Path("Input/pilot.xml"), isolated_calendar=True))
"""
_TRACE = re.compile(r"Aggregate exposure for netting set (\S+)|sample (\d+) date (\d+): MporFLow .*?: VM\s+([+-]?\d+\.\d+):")


def _split(case, second, counterparty, active, reverse, *, directional=True):
    book = case / "Input/book.xml"
    root = ET.parse(book)
    t = root.find("./Trade[@id='Funding-Reset']/Envelope")
    t.find("NettingSetId").text = second
    t.find("CounterParty").text = counterparty
    root.write(book)
    csa = case / "Input/netting.xml"
    tree = ET.parse(csa)
    target = tree.find(f"./NettingSet[NettingSetId='{second}']")
    target.find("ActiveCSAFlag").text = "true" if active else "false"
    if active and directional:
        details = target.find("CSADetails")
        details.find("ThresholdPay").text = "100000"
        details.find("ThresholdReceive").text = "250000"
        details.find("MinimumTransferAmountPay").text = "15000"
        details.find("MinimumTransferAmountReceive").text = "30000"
    # Reverse definitions independently of the trade order.
    if reverse:
        tree.getroot()[:] = list(reversed(tree.getroot()))
    tree.write(csa)


def _coupon_reset_gap(case):
    # Original first coupons/reset fall inside this proven 2W MPOR grid.
    simulation = case / "Input/simulation_ccs.xml"
    tree = ET.parse(simulation)
    tree.find("./Parameters/Grid").text = "32,25W"
    tree.write(simulation)


def _reverse_trades(case):
    book = case / "Input/book.xml"
    tree = ET.parse(book)
    tree.getroot()[:] = list(reversed(tree.getroot()))
    tree.write(book)


def _vm_trace(out):
    nets, active = {}, None
    for match in _TRACE.finditer((out / "log.txt").read_text(errors="replace")):
        if match[1]:
            active = match[1]
            nets[active] = {}
        else:
            assert active is not None
            nets[active][int(match[3]), int(match[2])] = float(match[4])
    return nets


def _scenario_bytes(path):
    data = path.read_bytes()
    return gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data


def _repair_diagnostic_header(path, original):
    # Pinned native cube_io.cpp 277,282 consumes the header twice. Feed a
    # second header solely to diagnose the reader, never in Ingot artifacts.
    lines = original.splitlines(keepends=True)
    i = next(i for i, line in enumerate(lines) if line.startswith(b"#date,sample,key,value"))
    lines.insert(i + 1, lines[i])
    data = b"".join(lines)
    path.write_bytes(gzip.compress(data) if path.read_bytes().startswith(b"\x1f\x8b") else data)


def _compare_report(actual, expected, name, *, half_tie=False):
    """Keep the pinned compiler's four documented half-cent cells separate.

    Native ARM contracts the Basel weighted sum's multiply-add; Python's
    separate operations can fall one binary64 ULP below 347985.125. This
    is not a change to the exposure, collateral or credit calculation.
    Other platforms/compilers may match byte-for-byte without this exception.
    """
    if not half_tie or name not in {"exposure_nettingset_CPTY_C.csv", "xva.csv"}:
        return _assert_report(actual, expected, name)
    got, wanted = ((directory / name).read_bytes().splitlines(keepends=True)
                   for directory in (actual, expected))
    assert len(got) == len(wanted) and got[0] == wanted[0]
    for left, right, row in zip(got[1:], wanted[1:],
                                csv.DictReader(line.decode() for line in got), strict=True):
        if left == right:
            continue
        allowed = (name.startswith("exposure_") and row["Date"] in
                   {"2017-01-20", "2018-01-05", "2018-06-29"}
                   or name == "xva.csv" and row["#TradeId"] == "" and row["NettingSetId"] == "CPTY_C")
        old, new = b",347985.12\n", b",347985.13\n"
        assert allowed and left.endswith(old) and left[:-len(old)] + new == right, name



@pytest.mark.parametrize("payment,same_cp,active,reverse", [
    ("WePay", False, False, False),
    ("WePay", False, True, True),
    ("BothPay", False, False, False),
    ("BothPay", True, True, False),
    ("StickyDate", True, True, False),
])
def test_multiple_paired_legal_sets_native_and_replay(tmp_path, payment, same_cp, active, reverse):
    oracle = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not oracle or not executable:
        pytest.skip("provide paired source and pinned native ORE")
    source = Path(oracle) / {"BothPay": "ActualPairBoth", "WePay": "ActualPairWe",
                            "StickyDate": "StickyPairNone"}[payment] / "Examples"
    second = "CPTY_B" if same_cp else "CPTY_C"
    counterparty = "CPTY_A" if same_cp else second
    half_tie = payment == "WePay" and active and not same_cp
    native, ingot = (_stage(source, tmp_path / mode / "Examples", "zero-EUR")
                     for mode in ("native", "ingot"))
    for case in (native, ingot):
        _split(case, second, counterparty, active, reverse, directional=payment != "StickyDate")
        if payment == "WePay":
            _coupon_reset_gap(case)
    assert "ORE done." in _run((executable, "Input/pilot.xml"), native)
    _run((sys.executable, "-c", _CAPTURE), ingot)
    expected, actual = native / "Output", ingot / "Output"
    vm = _vm_trace(expected)
    assert set(vm) == {"CPTY_A", second}
    for label in vm:
        if label == second and not active:
            assert all(value == 0 for value in vm[label].values())
            assert not (ingot / f"{label}_vm.npy").exists()
            continue
        got = np.load(ingot / f"{label}_vm.npy")
        assert len(vm[label]) == got.size
        wanted = np.array([[vm[label][date, path] for path in range(got.shape[1])]
                           for date in range(got.shape[0])])
        np.testing.assert_allclose(got, wanted, rtol=0, atol=0.005001)
    if payment == "WePay":
        with (expected / "rawcube.csv").open() as stream:
            signed = {(r["NettingSet"], r["Depth"]) for r in csv.DictReader(stream)
                      if r["Depth"] in {"2", "3"} and float(r["Value"]) != 0}
        assert signed == {(label, depth) for label in vm for depth in ("2", "3")}
    names = set(p.name for p in actual.glob("*.csv"))
    assert len(names) == 13
    assert f"colva_nettingset_{second}.csv" in names
    for name in names:
        _compare_report(actual, expected, name, half_tie=half_tie)

    # Reverse definitions/trades independently and do not let a shared
    # counterparty collapse legal sets. Native reports order by legal ID.
    if same_cp or reverse:
        permutation = _stage(source, tmp_path / "permutation/Examples", "zero-EUR")
        _split(permutation, second, counterparty, active, not reverse, directional=payment != "StickyDate")
        _reverse_trades(permutation)
        if payment == "WePay":
            _coupon_reset_gap(permutation)
        _run((sys.executable, "-c", _CAPTURE), permutation)
        for name in names:
            _compare_report(permutation / "Output", expected, name, half_tie=half_tie)
        for label in vm:
            np.testing.assert_array_equal(np.load(ingot / f"{label}_vm.npy"),
                                          np.load(permutation / f"{label}_vm.npy"))
        # Verify the public CLI in addition to the worker used only to capture VM.
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), permutation)
        for name in names:
            _compare_report(permutation / "Output", expected, name, half_tie=half_tie)
    with (actual / "xva.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["NettingSetId"] for r in rows if not r["#TradeId"]] == ["CPTY_A", second]
    assert sum(bool(r["#TradeId"]) for r in rows) == 3

    # The saved artifact must retain each distinct legal agreement. Preserve
    # native's intact original, then diagnose its known reader defect rather
    # than weaken economic comparisons or imitate its dropped observation.
    scenario_path = expected / "scenariodata.csv.gz"
    original = _scenario_bytes(scenario_path)
    if payment == "WePay":
        imported = _stage(source, tmp_path / "native-import/Examples", "zero-EUR")
        _split(imported, second, counterparty, active, reverse)
        _coupon_reset_gap(imported)
        _enter_replay(imported)
        out = imported / "Output"
        out.mkdir()
        for name in ("cube.csv.gz", "scenariodata.csv.gz"):
            shutil.copyfile(expected / name, out / name)
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), imported, expected=255)
        for name in names - {"npv.csv"}:
            _compare_report(out, expected, name, half_tie=half_tie)
    _enter_replay(ingot)
    _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), ingot, expected=255)
    for name in names - {"npv.csv"}:
        _compare_report(actual, expected, name, half_tie=half_tie)
    _enter_replay(native)
    assert "ORE done." in _run((executable, "Input/pilot.xml"), native)
    def first_observation(data):
        return next(line.split(b",") for line in data.splitlines()
                    if line and not line.startswith(b"#"))
    before = first_observation(original)
    dropped = first_observation(_scenario_bytes(scenario_path))
    assert before[:3] == dropped[:3] and float(before[3]) != 0 and float(dropped[3]) == 0
    _repair_diagnostic_header(scenario_path, original)
    assert "ORE done." in _run((executable, "Input/pilot.xml"), native)
    for name in names - {"npv.csv"}:
        _compare_report(actual, expected, name, half_tie=half_tie)
