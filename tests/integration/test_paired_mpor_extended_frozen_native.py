"""Recorded native multi-set, IA/spread and term-option paired witnesses.

Only raw XML and existing staged public market inputs are fed to the CLI.
Frozen output coordinates never become numerical engine inputs.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES
from tests.integration.test_paired_mpor_native_golden import (
    _GOLDEN, _copy_checked, pinned_native_executable,
)

_TESTS = Path(__file__).resolve().parents[1]
_RECORD = json.loads((_TESTS / "oracle_records/paired_mpor_extended.json").read_text())
_TRANSPORT = ("cube.csv.gz", "scenariodata.csv.gz")


def test_extended_native_record_has_same_approved_provenance():
    for key in ("native_revision", "native_binary_sha256", "public_input_revision", "shared_inputs"):
        assert _RECORD[key] == _GOLDEN[key], key


def _stage(tmp_path, record):
    source = NATIVE_EXAMPLES / "Input"
    if not source.is_dir():
        if os.environ.get("CI") or os.environ.get("INGOT_TEST_SOURCE_ROOT"):
            pytest.fail("pinned public raw input corpus unavailable")
        pytest.skip("stage pinned ORE raw inputs with scripts/stage_test_sources.py")
    common = tmp_path / "Examples/Input"
    common.mkdir(parents=True)
    for name, digest in _RECORD["shared_inputs"].items():
        _copy_checked(source / name, common / name, digest)
    case = tmp_path / "Examples/Case"
    (case / "Input").mkdir(parents=True)
    for filename, (ref, digest) in record["inputs"].items():
        _copy_checked(_TESTS / ref, case / "Input" / filename, digest)
    assert not (case / "Output").exists()
    return case


def _run(case, record, executable=None, *, expected=0):
    prefix = (str(executable),) if executable else (sys.executable, "-m", "ingot")
    result = subprocess.run((*prefix, f"Input/{record['entrypoint']}"), cwd=case,
                            capture_output=True, text=True, timeout=150)
    assert result.returncode == expected, result.stdout + result.stderr
    return result.stdout + result.stderr


def _read(path):
    with path.open() as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def _coord(row, keys):
    return tuple(row[key] for key in keys)


def _allowed_tie(case, filename, row, column, got, wanted):
    # Only the already documented ARM compiler half ties, and the single
    # cumulative spread-floor display unit; no tolerance elsewhere in these
    # financial reports. Pinned native is 347985.13 in these cells.
    if case == "multi_wepay_active" and {got, wanted} == {"347985.12", "347985.13"}:
        return (filename == "xva.csv" and column == "BaselEEPE"
                and row["#TradeId"] == "" and row["NettingSetId"] == "CPTY_C") or (
            filename == "exposure_nettingset_CPTY_C.csv"
            and column == "TimeWeightedBaselEEPE"
            and row["Date"] in {"2017-01-20", "2018-01-05", "2018-06-29"})
    return (case == "ia_spreads" and filename == "colva_nettingset_CPTY_A.csv"
            and row["Date"] == "2021-12-06" and column == "CollateralFloor"
            and {got, wanted} == {"332523.7651", "332523.7652"})


def _witness_rows(record):
    return [dict(zip(record["header"], values, strict=True)) for values in record["rows"]]


def _check_rows(case, filename, header, rows, record):
    assert header == record["header"], filename
    keys = record["keys"]
    by_key = {_coord(row, keys): row for row in rows}
    assert len(rows) == len(by_key) == record["count"], filename
    for expected in _witness_rows(record):
        key = _coord(expected, keys)
        actual = by_key[key]
        for column, wanted in expected.items():
            got = actual[column]
            if got == wanted or _allowed_tie(case, filename, expected, column, got, wanted):
                continue
            if filename in {"rawcube.csv", "netcube.csv"} and column == "Value":
                # Native stored float32 marks printed to four decimals.
                value = float(wanted)
                atol = float(np.spacing(np.float32(abs(value)))) + 0.0001 if value else 0
                assert float(got) == pytest.approx(value, abs=atol, rel=0), (filename, key, column)
                continue
            # Allow native zero spellings -0.00 and +0.00, but not a nonzero
            # economic residual and not a changed report identity.
            if got.lstrip("+-") == wanted.lstrip("+-") and wanted.lstrip("+-") in {
                    "0.00", "0.0000", "0.000000"}:
                continue
            assert got == wanted, (filename, key, column)


def _check(case, output, record, *, replay=False):
    for filename, witness in record["reports"].items():
        if replay and filename == "npv.csv":
            continue
        _check_rows(case, filename, *_read(output / filename), witness)


def _enter_replay(case, record):
    entry = case / "Input" / record["entrypoint"]
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    analytics = tree.find("Analytics")
    for name in ("npv", "cashflow"):
        node = analytics.find(f"./Analytic[@type='{name}']")
        if node is not None:
            analytics.remove(node)
    tree.write(entry)


def _assert_mutation_detected(case, output, record):
    # One real verified cell perturbed in memory in each independent family.
    if case == "multi_wepay_active":
        filename, column = "rawcube.csv", "NettingSet"
        select = lambda r: r["Depth"] == "2" and float(r["Value"]) > 0
        mutate = lambda _: "CPTY_WRONG_AGREEMENT"
    elif case == "ia_spreads":
        filename, column = "colva_nettingset_CPTY_A.csv", "COLVA"
        select = lambda r: r["Date"] != "#N/A" and abs(float(r["COLVA"])) > 1
        mutate = lambda value: str(float(value) + 1)
    elif case == "options_long":
        filename, column = "rawcube.csv", "Value"
        select = lambda r: r["#Id"] == "Options-Cap" and r["Depth"] == "2" and float(r["Value"]) > 0
        mutate = lambda value: str(-float(value))
    else:
        return
    witness = record["reports"][filename]
    selected = next(r for r in _witness_rows(witness) if select(r))
    header, rows = _read(output / filename)
    actual, = (r for r in rows if _coord(r, witness["keys"]) == _coord(selected, witness["keys"]))
    actual[column] = mutate(actual[column])
    with pytest.raises(AssertionError, match=filename):
        _check_rows(case, filename, header, rows, witness)


def _short_refusal(case, record):
    output = case / "Output"
    output.mkdir(exist_ok=True)
    previous = {"xva.csv": b"previous generation"}
    for name, data in previous.items():
        (output / name).write_bytes(data)
    diagnostic = _run(case, record, expected=255)
    assert "signed paired cap/floor requires long single-strike term optionlets" in diagnostic
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous


@pytest.mark.parametrize("case", _RECORD["cases"])
def test_extended_paired_frozen_ordinary_and_replay(tmp_path, case):
    record = _RECORD["cases"][case]
    root = _stage(tmp_path, record)
    if case == "options_short":
        _short_refusal(root, record)
        return
    _run(root, record)
    assert all(sha256((root / "Input" / filename).read_bytes()).hexdigest() == digest
               for filename, (_, digest) in record["inputs"].items())
    output = root / "Output"
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    artifact = next(a for a in receipt["artifacts"] if a["name"] in {
        "paired_actual_date_xva", "paired_sticky_date_xva"})
    assert artifact["status"] == "COMPLETE"
    assert set(record["reports"]) - {"npv.csv"} <= set(artifact["output_files"])
    _check(case, output, record)
    _assert_mutation_detected(case, output, record)

    # Replay of the same Ingot-generated cube must reproduce the independent
    # ordinary native witness. Native's own uncorrected replay drops the first
    # scenario observation in the pinned loader; it is *not* the golden.
    before = {name: (output / name).read_bytes() for name in _TRANSPORT}
    _enter_replay(root, record)
    assert "published supported raw reports" in _run(root, record, expected=255)
    assert before == {name: (output / name).read_bytes() for name in _TRANSPORT}
    _check(case, output, record, replay=True)


@pytest.mark.parametrize("case", _RECORD["cases"])
def test_extended_paired_refresh_native(tmp_path, case, pinned_native_executable):
    record = _RECORD["cases"][case]
    root = _stage(tmp_path / "native", record)
    assert "ORE done." in _run(root, record, pinned_native_executable)
    _check(case, root / "Output", record)
    if case == "options_short":
        # Native's negative short NPV nevertheless produces positive signed
        # receipts. Refusal is deliberate rather than emulating that defect.
        marks = _witness_rows(record["reports"]["rawcube.csv"])
        short = [r for r in marks if r["#Id"] == "Options-Floor"]
        assert any(r["DateIndex"] == "0" and float(r["Value"]) < 0 for r in short)
        assert any(r["Depth"] == "2" and float(r["Value"]) > 3000 for r in short)
        candidate = _stage(tmp_path / "candidate", record)
        _enter_replay(candidate, record)
        output = candidate / "Output"
        output.mkdir()
        for name in _TRANSPORT:
            shutil.copyfile(root / "Output" / name, output / name)
        prior = {p.name: p.read_bytes() for p in output.iterdir()}
        assert "signed paired cap/floor requires" in _run(candidate, record, expected=255)
        assert prior == {p.name: p.read_bytes() for p in output.iterdir()}
