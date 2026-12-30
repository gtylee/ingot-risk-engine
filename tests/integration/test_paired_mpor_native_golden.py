"""Ordinary CLI acceptance against compact, frozen native ORE evidence.

CI needs only the existing pinned public raw input corpus, not ORE itself.
A distinct opt-in test runs native against the same inputs to refresh-check
the immutable record. Neither route stages recorded results as input.
"""
from hashlib import file_digest, sha256
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES

_TESTS = Path(__file__).resolve().parents[1]
_FIXTURE = _TESTS / "fixtures/paired_mpor_golden"
_GOLDEN = json.loads((_TESTS / "oracle_records/paired_mpor_native.json").read_text())
_VM = re.compile(r"sample (\d+) date (\d+): MporFLow .*?: VM\s+([+-]?\d+\.\d+):")
_RAW_COORD = ("#Id", "DateIndex", "Date", "Sample", "Depth")
# Capture the actual settled collateral from normal isolated CLI execution;
# not ExpectedCollateral (which averages paths and includes a t0 display row).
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


def _copy_checked(source, target, digest):
    assert sha256(source.read_bytes()).hexdigest() == digest, source
    shutil.copyfile(source, target)


def _stage(tmp_path, case):
    source = NATIVE_EXAMPLES / "Input"
    if not source.is_dir():
        if os.environ.get("CI") or os.environ.get("INGOT_TEST_SOURCE_ROOT"):
            pytest.fail("pinned public raw input corpus unavailable")
        pytest.skip("stage public raw inputs with scripts/stage_test_sources.py")
    common = tmp_path / "Examples/Input"
    common.mkdir(parents=True)
    for name, digest in _GOLDEN["shared_inputs"].items():
        _copy_checked(source / name, common / name, digest)
    root = tmp_path / "Examples/Case"
    target = root / "Input"
    target.mkdir(parents=True)
    for name, digest in _GOLDEN["cases"][case]["input_sha256"].items():
        variant = _FIXTURE / case / name
        _copy_checked(variant if variant.exists() else _FIXTURE / "BothPay" / name,
                      target / name, digest)
    assert not (root / "Output").exists()
    return root


def _run(argv, root):
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _assert_rows(actual, expected):
    # All numeric expectations are native two-decimal report values, except
    # Time (six decimals). Permit at most one last printed unit across
    # architectures, not a relative tolerance on portfolio-sized amounts.
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert a.keys() == e.keys()
        for key, v in e.items():
            try:
                numeric = float(v)
            except ValueError:
                assert a[key] == v, key
            else:
                atol = 0.00000101 if key == "Time" else 0.01000001
                assert float(a[key]) == pytest.approx(numeric, rel=0, abs=atol), key


def _assert_reports(output, record):
    with (output / "xva.csv").open() as stream:
        _assert_rows(list(csv.DictReader(stream)), record["xva"])
    with (output / "exposure_nettingset_CPTY_A.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    _assert_rows(rows[:2], record["exposure_first_two"])
    _assert_late_exposure(rows, record["exposure_tail"])
    if "reset_raw_cells" in record:
        with (output / "rawcube.csv").open() as stream:
            _assert_reset_marks(csv.DictReader(stream), record["reset_raw_cells"])


def _assert_late_exposure(rows, expected):
    assert len(rows) == max(map(int, expected)) + 1, "profile grid length"
    for idx, witness in expected.items():
        row = rows[int(idx)]
        assert row["Date"] == witness["Date"], f"exposure row {idx} date"
        for key, value in witness.items():
            if key == "Date":
                continue
            # After maturity, no residual exposure or VM is permitted. The
            # pre-maturity report still has the one-cent printing tolerance.
            atol = 0 if float(value) == 0 and int(idx) >= 73 else 0.01000001
            assert float(row[key]) == pytest.approx(float(value), rel=0, abs=atol), (idx, key)


def _assert_reset_marks(rows, expected):
    def coord(row):
        return tuple(row[k] for k in _RAW_COORD)

    wanted = {coord(row): float(row["Value"]) for row in expected}
    assert len(wanted) == len(expected)
    seen = set()
    for row in rows:
        cell = coord(row)
        if cell not in wanted:
            continue
        assert cell not in seen, cell
        seen.add(cell)
        value = wanted[cell]
        # Native floats are stored in float32 then printed to four decimals.
        # Allow a single float32 ULP plus one last printed decimal.
        atol = float(np.spacing(np.float32(abs(value)))) + 0.0001
        assert float(row["Value"]) == pytest.approx(value, rel=0, abs=atol), cell
    assert seen == wanted.keys(), wanted.keys() - seen


def _vm_cells(record):
    # Native log indices start at zero on the first future date. Ingot's
    # settled_collateral array uses the same indexing, unlike report rows.
    return {(0, path): vm for path, vm in enumerate(record["first_future_vm"])} | {
        (int(date), 0): vm for date, vm in record["late_vm_path0"].items()
    }


def _assert_settled_vm(values, expected):
    for (date, path), amount in expected.items():
        assert values[date, path] == pytest.approx(amount, rel=0, abs=0.005001), (date, path)


def _pinned_executable(executable):
    path = Path(executable).resolve(strict=True)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    assert digest == _GOLDEN["native_binary_sha256"], (
        f"Native executable SHA-256 mismatch for the recording at {_GOLDEN['native_revision']}: "
        f"{digest}; expected {_GOLDEN['native_binary_sha256']}"
    )
    return path


@pytest.fixture(scope="module")
def pinned_native_executable():
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not executable:
        pytest.skip("optional native refresh: supply pinned ORE executable")
    return _pinned_executable(executable)


@pytest.mark.parametrize("case", _GOLDEN["cases"])
def test_paired_mpor_ordinary_cli_frozen_native(tmp_path, case):
    root = _stage(tmp_path, case)
    _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), root)
    output = root / "Output"
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    assert receipt["complete"]
    name = "paired_sticky_date_xva" if case == "StickyPairNone" else "paired_actual_date_xva"
    artifact = next(row for row in receipt["artifacts"] if row["name"] == name)
    assert len(artifact["output_files"]) == 9
    record = _GOLDEN["cases"][case]
    _assert_reports(output, record)
    if "first_future_vm" in record:
        # Independently instrument the identical ordinary isolated entry route;
        # the published CLI results above do not depend on this hook.
        _run((sys.executable, "-c", _CAPTURE), root)
        values = np.load(root / "settled_vm.npy")
        expected_vm = _vm_cells(record)
        _assert_settled_vm(values, expected_vm)
        if case == "USDHigh":
            values[23, 0] += 0.02
            with pytest.raises(AssertionError, match=r"\(23, 0\)"):
                _assert_settled_vm(values, expected_vm)

    # Discriminating negative controls in the ordinary CI route. Alter one
    # cell of the otherwise verified output without invoking either engine.
    if case == "BothPay":
        with (output / "rawcube.csv").open() as stream:
            cell = record["reset_raw_cells"][-1]
            rows = list(csv.DictReader(stream))
        row, = (r for r in rows if all(r[k] == cell[k] for k in _RAW_COORD))
        row["Value"] = str(float(row["Value"]) + 1)
        with pytest.raises(AssertionError, match="Funding-Reset"):
            _assert_reset_marks(rows, record["reset_raw_cells"])
    if case == "StickyPairNone":
        with (output / "exposure_nettingset_CPTY_A.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        rows[73]["ENE"] = "0.01"
        with pytest.raises(AssertionError, match=r"\('73', 'ENE'\)"):
            _assert_late_exposure(rows, record["exposure_tail"])


@pytest.mark.parametrize("case", _GOLDEN["cases"])
def test_paired_mpor_refresh_check_native(tmp_path, case, pinned_native_executable):
    root = _stage(tmp_path, case)
    assert "ORE done." in _run((pinned_native_executable, "Input/pilot.xml"), root)
    record = _GOLDEN["cases"][case]
    _assert_reports(root / "Output", record)
    if "first_future_vm" in record:
        expected = _vm_cells(record)
        actual = {}
        for path, date, value in _VM.findall((root / "Output/log.txt").read_text(errors="replace")):
            cell = (int(date), int(path))
            if cell in expected:
                assert cell not in actual, cell
                actual[cell] = float(value)
        assert actual == expected


def test_native_refresh_rejects_unpinned_binary(tmp_path):
    wrong_binary = tmp_path / "ore"
    wrong_binary.write_bytes(b"not the recorded ORE executable")
    with pytest.raises(AssertionError, match="Native executable SHA-256 mismatch"):
        _pinned_executable(wrong_binary)
