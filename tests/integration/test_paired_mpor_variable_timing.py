"""Source-driven NoLag timing differential on one cash agreement versus pinned ORE."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from tests.integration.test_paired_mpor_native_golden import (
    _CAPTURE, _VM, _assert_rows, _stage, pinned_native_executable,
)


_VARIANTS = (
    ("1W", "1W", "1W", "WePay"),
    ("3W", "1W", "2W", "NonePay"),
)
_RECORD = json.loads((Path(__file__).resolve().parents[1]
                      / "oracle_records/paired_mpor_variable_timing.json").read_text())


def _variant(root: Path, lag, call, post, payment):
    directory = root / "Input"
    csa_path = directory / "netting.xml"
    csa = ET.parse(csa_path)
    terms = csa.find("./NettingSet[NettingSetId='CPTY_A']/CSADetails")
    terms.find("MarginPeriodOfRisk").text = lag
    terms.find("./MarginingFrequency/CallFrequency").text = call
    terms.find("./MarginingFrequency/PostFrequency").text = post
    csa.write(csa_path)
    model_path = directory / "simulation_ccs.xml"
    model = ET.parse(model_path)
    model.find("./Parameters/CloseOutLag").text = lag
    model.write(model_path)
    request = directory / "pilot.xml"
    tree = ET.parse(request)
    tree.find("./Setup/Parameter[@name='logMask']").text = "127"
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = payment
    tree.write(request)


def _execute(argv, root, status=0):
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=150)
    assert result.returncode == status, result.stdout + result.stderr
    return result


def _compare_reports(output, oracle, names):
    for name in names:
        actual = (output / name).read_bytes()
        expected = (oracle / name).read_bytes()
        if name == "rawcube.csv":
            assert sorted(actual.splitlines()) == sorted(expected.splitlines()), name
        else:
            assert actual == expected, name


def _compare_vm(root, expected):
    actual = np.load(root / "settled_vm.npy")
    assert len(expected) == actual.size
    for (day, path), value in expected.items():
        assert actual[day, path] == pytest.approx(value, abs=.005001, rel=0), (day, path)


def _input_hashes(root):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (root / "Input").glob("*.xml")}


def _check_frozen(output, record):
    with (output / "xva.csv").open() as stream:
        _assert_rows(list(csv.DictReader(stream)), record["xva"])
    with (output / "exposure_nettingset_CPTY_A.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == record["profile_length"]
    for row, expected in record["profile"].items():
        _assert_rows([rows[int(row)]], [expected])


def _frozen_vm(record):
    return {(int(day), path): value
            for day, values in record["vm"].items() for path, value in enumerate(values)}


def _saved_replay(root):
    entrypoint = root / "Input/pilot.xml"
    request = ET.parse(entrypoint)
    request.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    request.find("Analytics").remove(request.find("./Analytics/Analytic[@type='npv']"))
    request.write(entrypoint)


@pytest.mark.parametrize(("lag", "call", "post", "payment"), _VARIANTS)
def test_variable_paired_timing_frozen_native(tmp_path, lag, call, post, payment):
    # Runs in ordinary CI with staged pinned raw inputs, no native executable.
    root = _stage(tmp_path, "BothPay")
    _variant(root, lag, call, post, payment)
    record = _RECORD["cases"][lag]
    assert _input_hashes(root) == record["input_sha256"]
    _execute((sys.executable, "-c", _CAPTURE), root)
    _check_frozen(root / "Output", record)
    actual_vm = np.load(root / "settled_vm.npy")
    assert actual_vm.shape == (242, 4)
    for (day, path), value in _frozen_vm(record).items():
        assert actual_vm[day, path] == pytest.approx(value, abs=.005001, rel=0), (day, path)


@pytest.mark.parametrize(("lag", "call", "post", "payment"), _VARIANTS)
def test_variable_paired_timing_native_ordinary_and_replay(
    tmp_path, pinned_native_executable, lag, call, post, payment,
):
    root = _stage(tmp_path / "candidate", "BothPay")
    _variant(root, lag, call, post, payment)
    oracle = _stage(tmp_path / "native", "BothPay")
    _variant(oracle, lag, call, post, payment)
    record = _RECORD["cases"][lag]
    assert _input_hashes(root) == _input_hashes(oracle) == record["input_sha256"]
    assert "ORE done." in _execute((pinned_native_executable, "Input/pilot.xml"), oracle).stdout
    output, expected = root / "Output", oracle / "Output"
    cli = (sys.executable, "-m", "ingot", "Input/pilot.xml")
    _execute(cli, root)
    receipt_name = "ingot_original_report_manifest.json"
    receipt = json.loads((output / receipt_name).read_bytes())
    assert receipt["complete"] and f"{lag} NoLag" in receipt["scope"]
    row = next(a for a in receipt["artifacts"] if a["name"] == "paired_actual_date_xva")
    names = set(row["output_files"])
    assert len(names) == 9
    _compare_reports(output, expected, names | {"npv.csv"})
    native_vm = {(int(day), int(path)): float(value)
                 for path, day, value in _VM.findall((expected / "log.txt").read_text(errors="replace"))}
    assert len(native_vm) == 242*4
    _check_frozen(expected, record)
    assert {cell: native_vm[cell] for cell in _frozen_vm(record)} == _frozen_vm(record)
    _execute((sys.executable, "-c", _CAPTURE), root)
    _compare_vm(root, native_vm)
    transport = ("cube.csv.gz", "scenariodata.csv.gz")
    original = {name: (output / name).read_bytes() for name in transport}
    receipt = json.loads((output / receipt_name).read_bytes())
    lineage = receipt["generation_id"]
    _saved_replay(root)
    assert "published supported raw reports" in _execute(cli, root, 255).stdout
    _compare_reports(output, expected, names)
    receipt = json.loads((output / receipt_name).read_bytes())
    assert next(a for a in receipt["artifacts"] if a["name"] == "xva")["producer_generation_id"] == lineage
    assert original == {name: (output / name).read_bytes() for name in transport}
    _execute((sys.executable, "-c", _CAPTURE), root, 255)
    _compare_vm(root, native_vm)

    # Independently replay ORE-produced transport, not only the Ingot producer.
    replay = _stage(tmp_path / "native_replay", "BothPay")
    _variant(replay, lag, call, post, payment)
    _saved_replay(replay)
    (replay / "Output").mkdir()
    for name in transport:
        shutil.copyfile(expected / name, replay / "Output" / name)
    _execute(cli, replay, 255)
    _compare_reports(replay / "Output", expected, names)
    # A daily-settlement control on the identical saved marks demonstrates
    # that these fixtures actually exercise the weekly account schedule.
    csa_path = root / "Input/netting.xml"
    weekly_terms = csa_path.read_bytes()
    csa = ET.parse(csa_path)
    terms = csa.find("./NettingSet[NettingSetId='CPTY_A']/CSADetails")
    terms.find("./MarginingFrequency/CallFrequency").text = "1D"
    terms.find("./MarginingFrequency/PostFrequency").text = "1D"
    csa.write(csa_path)
    weekly_vm = np.load(root / "settled_vm.npy")
    _execute((sys.executable, "-c", _CAPTURE), root, 255)
    assert np.max(np.abs(np.load(root / "settled_vm.npy") - weekly_vm)) > 1000
    csa_path.write_bytes(weekly_terms)
    # Changing CSA MPOR alone must not reinterpret the existing paired grid.
    protected = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    csa = ET.parse(csa_path)
    csa.find("./NettingSet[NettingSetId='CPTY_A']/CSADetails/MarginPeriodOfRisk").text = "2W"
    csa.write(csa_path)
    refused = _execute(cli, root, 255)
    assert "bound paired closeout grid" in refused.stdout
    assert protected == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    print(lag, call, post, payment, len(native_vm), (expected / "xva.csv").read_text().splitlines()[1])


@pytest.mark.parametrize("calculation", ["Symmetric", "AsymmetricCVA", "AsymmetricDVA"])
def test_variable_timing_saved_unpaired_cli_fails_before_cube_read(tmp_path, calculation):
    root = _stage(tmp_path, "BothPay")
    _variant(root, "1W", "1W", "1W", "BothPay")
    _saved_replay(root)
    entrypoint = root / "Input/pilot.xml"
    request = ET.parse(entrypoint)
    request.find("./Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']").text = calculation
    request.write(entrypoint)
    model_path = root / "Input/simulation_ccs.xml"
    model = ET.parse(model_path)
    parameters = model.find("Parameters")
    parameters.remove(parameters.find("CloseOutLag"))
    model.write(model_path)

    output = root / "Output"
    output.mkdir()
    # A refusal must precede cube decoding and leave both transports and
    # pre-existing reports untouched. These bytes intentionally aren't cubes.
    prior = {"cube.csv.gz": b"protected trade cube",
             "scenariodata.csv.gz": b"protected scenario cube",
             "xva.csv": b"previous published report"}
    for name, data in prior.items():
        (output / name).write_bytes(data)
    result = _execute((sys.executable, "-m", "ingot", "Input/pilot.xml"), root, 255)
    assert "extended active CSA timing requires paired ActualDate NoLag" in result.stdout + result.stderr
    assert prior == {name: (output / name).read_bytes() for name in prior}
