"""Fresh pinned-ORE ordinary fixed/CPI redemption parity on reduced source."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest


CASE = Path(__file__).resolve().parents[1] / "fixtures/zero_coupon_cpi/Examples"
pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison opt-in")


def _stage(root, fixing):
    shutil.copytree(CASE, root / "Examples")
    case = root / "Examples/Exposure"
    entry = case / "Input/ore_ingot_cpi_only_npv_cashflow.xml"
    tree = ET.parse(entry)
    tree.find("./Setup/Parameter[@name='fixingDataFile']").text = fixing
    tree.find("./Setup/Parameter[@name='outputPath']").text = "Output"
    tree.write(entry)
    return case, entry


def _execute(case, entry, executable=None):
    command = [str(executable)] if executable else [sys.executable, "-m", "ingot"]
    env = dict(os.environ)
    if not executable and os.environ.get("INGOT_TEST_CPI_WHEEL_SITE"):
        env["PYTHONPATH"] = os.environ["INGOT_TEST_CPI_WHEEL_SITE"]
    return subprocess.run([*command, str(entry.relative_to(case))], cwd=case,
                          capture_output=True, text=True, timeout=120, env=env)


def _rows(root, filename, keys):
    with (root / filename).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[k] for k in keys): row for row in rows}
    assert len(result) == len(rows)
    return result


@pytest.mark.parametrize("fixing", ("fixings_inflation.txt", "fixings_euhicpxt_altered.txt"))
def test_source_zero_coupon_cpi_native_redemptions_and_missing_fixing(tmp_path, fixing):
    from tests.fixtures.test_source_roots import ORE_GIT_ROOT
    exe = Path(os.environ.get("INGOT_ORE_EXECUTABLE",
                              str(ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE")))
    if not exe.is_file():
        pytest.skip("pinned ORE executable unavailable")
    candidate, entry = _stage(tmp_path / "ingot", fixing)
    native, native_entry = _stage(tmp_path / "native", fixing)
    assert entry.read_bytes() == native_entry.read_bytes()
    def input_hashes(case):
        from hashlib import sha256
        return {path.relative_to(case.parent): sha256(path.read_bytes()).hexdigest()
                for directory in (case / "Input", case.parent / "Input")
                for path in directory.rglob("*") if path.is_file()}
    hashes = input_hashes(candidate)
    assert hashes == input_hashes(native)
    reference = _execute(native, native_entry, exe)
    assert reference.returncode == 0 and "ORE done." in reference.stdout, reference.stdout + reference.stderr
    result = _execute(candidate, entry)
    assert result.returncode == 0, result.stdout + result.stderr
    assert hashes == input_hashes(candidate) == input_hashes(native)
    co, no = candidate / "Output", native / "Output"
    manifest = json.loads((co / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] and manifest["capability"] == "zero_coupon_cpi_deterministic"
    for filename, keys, tolerances in (
        ("npv.csv", ("#TradeId",), {"NPV": 1.1e-6, "NPV(Base)": 1.1e-6}),
        ("flows.csv", ("#TradeId", "LegNo", "CashflowNo"), {
            "Amount": 0.000101, "PresentValue": 3e-7, "PresentValue(Base)": 3e-7,
            "fixingValue": 1.1e-9, "DiscountFactor": 1.1e-10,
            "FXRate(Local-Base)": 1.1e-10}),
    ):
        actual, expected = (_rows(p, filename, keys) for p in (co, no))
        assert actual.keys() == expected.keys()
        assert len(actual) == (1 if filename == "npv.csv" else 2)
        for key, row in actual.items():
            target = expected[key]
            assert row.keys() == target.keys()
            for name, got in row.items():
                want = target[name]
                if got != want:
                    assert name in tolerances, (key, name, got, want)
                    assert abs(float(got) - float(want)) <= tolerances[name], (key, name, got, want)
    # Protect the previous ordinary generation when a selected fixing is absent.
    # The native source must also no longer produce the two valid redemption flows.
    for selected in (entry, native_entry):
        tree = ET.parse(selected)
        tree.find("./Setup/Parameter[@name='fixingDataFile']").text = "fixings_euhicpxt_omitted.txt"
        tree.write(selected)
    prior = {path.name: path.read_bytes() for path in co.glob("*.csv")}
    prior["ingot_original_report_manifest.json"] = (co/"ingot_original_report_manifest.json").read_bytes()
    refused = _execute(candidate, entry)
    assert refused.returncode != 0 and "base-month fixing" in refused.stdout + refused.stderr
    assert prior == {name: (co/name).read_bytes() for name in prior}
    # Fresh output directory prevents stale successful output from appearing
    # to be a native missing-fixing result.
    shutil.rmtree(no)
    failed_native = _execute(native, native_entry, exe)
    if (no / "flows.csv").is_file():
        assert not _rows(no, "flows.csv", ("#TradeId", "LegNo", "CashflowNo"))
    else:
        assert failed_native.returncode != 0 or "error" in (failed_native.stdout + failed_native.stderr).lower()
