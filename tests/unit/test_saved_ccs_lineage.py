"""Ingot-produced pairs carry evidence that native raw files cannot supply."""
from hashlib import sha256
import json

import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME, MANIFEST_SCHEMA
from ingot.adapters.report_inputs.exposure_ccs_saved_lineage import read_saved_ccs_lineage
from ingot.errors import UnsupportedInputError
from ingot.reports.publication import render_generation_receipt


_FILES = {"trade.csv": b"trade cube", "scenario.csv": b"scenario cube"}
_HASHES = {name: sha256(data).hexdigest() for name, data in _FILES.items()}


def _receipt(output, files, *artifacts, capability="exposure_ccs_ordinary"):
    path = output / MANIFEST_FILENAME
    path.write_text(render_generation_receipt(
        files, manifest_name=MANIFEST_FILENAME, schema=MANIFEST_SCHEMA,
        metadata={"complete": True, "capability": capability, "artifacts": list(artifacts)},
    ))
    return json.loads(path.read_text())["generation_id"]


def _role(role, *files):
    return {"name": role, "analytic": "simulation", "status": "COMPLETE",
            "output_files": list(files)}


def test_native_pair_does_not_gain_producer_identity_after_replay(tmp_path):
    assert not read_saved_ccs_lineage(tmp_path, _HASHES).metadata
    _receipt(tmp_path, {"xva.csv": b"result"}, {"name": "xva", "analytic": "xva",
             "input_sha256": _HASHES}, capability="exposure_ccs_saved_xva")
    assert not read_saved_ccs_lineage(tmp_path, _HASHES).metadata


def test_producer_receipt_must_cover_the_joint_pair(tmp_path):
    _receipt(tmp_path, _FILES, _role("scenario_cube", "trade.csv"))
    with pytest.raises(UnsupportedInputError, match="must own both"):
        read_saved_ccs_lineage(tmp_path, _HASHES)


def test_producer_receipt_mismatch_and_reread_are_refused(tmp_path):
    generation = _receipt(tmp_path, _FILES, _role("scenario_cube", "trade.csv"),
                          _role("aggregation_scenario_data", "scenario.csv"))
    proof = read_saved_ccs_lineage(tmp_path, _HASHES)
    assert proof.metadata == {"producer_generation_id": generation}
    with pytest.raises(UnsupportedInputError, match="differs from the Ingot producer receipt"):
        read_saved_ccs_lineage(tmp_path, {**_HASHES, "scenario.csv": "0" * 64})
    path = tmp_path / MANIFEST_FILENAME
    path.write_text(path.read_text() + "\n")
    with pytest.raises(UnsupportedInputError, match="changed during aggregation"):
        proof.assert_unchanged()
    damaged = json.loads(path.read_text())
    damaged["generation_id"] = "0" * 64
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="invalid previous report generation ownership receipt"):
        read_saved_ccs_lineage(tmp_path, _HASHES)
