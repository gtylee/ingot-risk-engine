"""Ordinary CLI acceptance against compact, frozen native ORE evidence.

CI needs only the existing pinned public raw input corpus, not ORE itself.
A distinct opt-in test runs native against the same inputs to refresh-check
the immutable record. Neither route stages recorded results as input.
"""
from hashlib import sha256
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
_VM = re.compile(r"sample (\d+) date 0: MporFLow .*?: VM\s+([+-]?\d+\.\d+):")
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
    np.save(Path.cwd() / "first_vm.npy", result.exposure.settled_collateral[0])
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
        np.testing.assert_allclose(np.load(root / "first_vm.npy"), record["first_future_vm"],
                                   rtol=0, atol=0.005001)


@pytest.mark.parametrize("case", _GOLDEN["cases"])
def test_paired_mpor_refresh_check_native(tmp_path, case):
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not executable:
        pytest.skip("optional native refresh: supply pinned ORE executable")
    root = _stage(tmp_path, case)
    assert "ORE done." in _run((executable, "Input/pilot.xml"), root)
    record = _GOLDEN["cases"][case]
    _assert_reports(root / "Output", record)
    if "first_future_vm" in record:
        matches = _VM.findall((root / "Output/log.txt").read_text(errors="replace"))
        assert [int(s) for s, _ in sorted(matches)] == list(range(4))
        assert [float(v) for _, v in sorted(matches)] == record["first_future_vm"]
