"""Unchanged-input regression through the installed CLI, without a native binary."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/calibration/deferred_linear16"
_MANIFEST = "ingot_original_report_manifest.json"
_EVIDENCE = {"equity_evidence", "commodity_price_evidence", "nominal_report_lookup_evidence",
             "pricing_nominal_root_evidence", "xva_scenario_nominal_root_evidence"}


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _stage(root, expected):
    for name, digest in expected.items():
        rel = Path(name)
        source = (_FIXTURE if rel.parts[0] == "Case" else NATIVE_EXAMPLES) / rel
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        assert _hash(path) == digest, name
    return root / "Case"


def _run(cli, case):
    # The installed entry point must not accidentally import the checkout.
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run([cli, "Input/ore.xml"], cwd=case, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    output = case / "Output"
    manifest = json.loads((output / _MANIFEST).read_text())
    assert manifest["core_analytics_complete"]
    assert not any(output.joinpath(name).exists() for name in (
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
        "todaysmarketcalibration_equity_scoped.csv",
    ))
    return manifest


def _calibration(manifest):
    return tuple(row for row in manifest["artifacts"] if row["name"] == "market_calibration")


def _change(case, flag):
    entry = case / "Input/ore.xml"
    source = ET.parse(entry)
    if flag == "off":
        source.find("./Analytics/Analytic[@type='curves']/Parameter[@name='outputTodaysMarketCalibration']").text = "N"
    else:
        key, value = flag
        ET.SubElement(source.find("Setup"), "Parameter", name=key).text = value
    source.write(entry, encoding="utf-8")


def _assert_payloads(case, manifest, unchanged, filenames):
    assert sorted(manifest["report_sha256"]) == filenames
    assert manifest["report_sha256"] == unchanged
    for filename, digest in unchanged.items():
        assert _hash(case / "Output" / filename) == digest, filename


def test_unchanged_source_linear16_deferred_calibration_from_installed_wheel(tmp_path):
    cli = os.environ.get("INGOT_TEST_DEFERRED_WHEEL_CLI")
    if not cli:
        pytest.skip("run with INGOT_TEST_DEFERRED_WHEEL_CLI pointing to the installed Ingot wheel CLI")
    ref = json.loads((_FIXTURE / "oracle.json").read_text())
    raw = ref["input_sha256"]
    candidate = _stage(tmp_path / "candidate", raw)
    verified = _run(cli, candidate)
    (artifact,) = _calibration(verified)
    assert artifact["status"] == "DEFERRED" and not verified["complete"]
    objects = []
    for family in ("equity_evidence", "commodity_price_evidence"):
        evidence = artifact[family]
        assert not evidence["blockers"]
        assert evidence["source_sha256"]["calendarAdjustment"] == raw["Input/calendaradjustment.xml"]
        objects.extend(evidence["objects"])
    assert artifact["equity_evidence"]["preflight_bound_calendar"]
    observed = {obj["reference"]: {
        "wire_key": obj["wire_key"],
        "row_count": obj["row_count"],
        "rows_sha256": sha256(json.dumps(obj["rows"], separators=(",", ":")).encode()).hexdigest(),
    } for obj in objects}
    assert len(objects) == len(observed) == 5
    assert observed == ref["ordered_native_details"]
    assert {role: [obj["reference"] for obj in rows]
            for role, rows in artifact["nominal_report_lookup_evidence"]["first_reported"].items()
            } == ref["nominal_first_reported"]
    assert {p: _hash(candidate.parent / p) for p in raw} == raw

    # Same wheel, same economics: disabling only the deferred diagnostic is
    # a portable comparator for all 41 reports (no OS-specific golden cube).
    baseline = _stage(tmp_path / "disabled", raw)
    _change(baseline, "off")
    control = _run(cli, baseline)
    assert not _calibration(control)
    _assert_payloads(candidate, verified, control["report_sha256"], ref["analytic_filenames"])


@pytest.mark.parametrize("flag", [("lazyMarketBuilding", "false"), ("entireMarket", "true")])
def test_unsupported_market_modes_emit_no_deferred_evidence(tmp_path, flag):
    cli = os.environ.get("INGOT_TEST_DEFERRED_WHEEL_CLI")
    if not cli:
        pytest.skip("run with INGOT_TEST_DEFERRED_WHEEL_CLI pointing to the installed Ingot wheel CLI")
    ref = json.loads((_FIXTURE / "oracle.json").read_text())
    case = _stage(tmp_path, ref["input_sha256"])
    _change(case, flag)
    manifest = _run(cli, case)
    (calibration,) = _calibration(manifest)
    assert calibration["status"] == "DEFERRED"
    assert not _EVIDENCE.intersection(calibration)
    assert any(flag[0] in blocker for blocker in calibration["blockers"])
    assert sorted(manifest["report_sha256"]) == ref["analytic_filenames"]
