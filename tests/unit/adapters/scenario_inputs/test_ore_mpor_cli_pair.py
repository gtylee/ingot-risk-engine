"""Raw MPOR CLI must use a matching producer and its committed numerical artifacts."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.ore_mpor_cli_source import (
    resolve_mpor_cli_pair, verify_mpor_predecessor_receipt,
)
from ingot.adapters.scenario_inputs.ore_mpor_native_xva import marginal_exposures
from ingot.adapters.original_cli_reports import MANIFEST_FILENAME, select_original_cli_capability
from ingot.errors import UnsupportedInputError
from ingot.reports.publication import publish_report_generation

CASE = Path(__file__).resolve().parents[4] / "tests/fixtures/ore_mpor_predecessor/Examples"


def test_pair_uses_raw_contract_not_entrypoint_names(tmp_path):
    root = tmp_path / "Examples"
    shutil.copytree(CASE, root)
    folder = root / "ExposureWithCollateral/Input"
    producer = folder / "producer.xml"
    consumer = folder / "consumer.xml"
    (folder / "ore.xml").rename(producer)
    (folder / "ore_mpor.xml").rename(consumer)
    pair = resolve_mpor_cli_pair(producer)
    assert pair.is_producer and pair.consumer == consumer.resolve()
    assert select_original_cli_capability(producer) == "exposure_mpor_producer"
    assert select_original_cli_capability(consumer) == "exposure_mpor_consumer"
    pair = resolve_mpor_cli_pair(consumer)
    assert not pair.is_producer and pair.producer == producer.resolve()
    with pytest.raises(UnsupportedInputError, match="committed INGOT producer receipt"):
        verify_mpor_predecessor_receipt(pair, manifest_name=MANIFEST_FILENAME)
    lineage = pair.request.source_lineage
    out = producer.parent.parent / lineage.producer_output_path
    files = {lineage.producer_cube_file: b"cube", lineage.producer_scenario_file: b"scenario"}
    out.mkdir(parents=True)
    for name, content in files.items():
        (out / name).write_bytes(content)
    with pytest.raises(UnsupportedInputError, match="committed INGOT producer receipt"):
        verify_mpor_predecessor_receipt(pair, manifest_name=MANIFEST_FILENAME)
    metadata = {
        "complete": False, "capability": "exposure_mpor_producer",
        "source_entrypoint": str(producer.resolve()),
        "source_entrypoint_sha256": sha256(producer.read_bytes()).hexdigest(),
        "artifacts": [{
            "name": "predecessor_source_identity", "status": "COMPLETE",
            "output_files": tuple(files), "consumer_sha256": sha256(consumer.read_bytes()).hexdigest(),
            "lineage_sha256": "unit-test", "source_sha256": {"raw": "source"},
        }],
    }
    publish_report_generation(files, out, manifest_name=MANIFEST_FILENAME,
                              schema="ingot-original-cli-report-manifest-v2", metadata=metadata)
    assert verify_mpor_predecessor_receipt(pair, manifest_name=MANIFEST_FILENAME)["required_hashes"] == {
        name: sha256(content).hexdigest() for name, content in files.items()}
    (out / lineage.producer_cube_file).write_bytes(b"tampered")
    with pytest.raises(UnsupportedInputError, match="differs from committed bytes"):
        verify_mpor_predecessor_receipt(pair, manifest_name=MANIFEST_FILENAME)
    (out / lineage.producer_cube_file).write_bytes(files[lineage.producer_cube_file])
    consumer.write_bytes(consumer.read_bytes() + b"\n")
    with pytest.raises(UnsupportedInputError, match="matching complete source lineage"):
        verify_mpor_predecessor_receipt(pair, manifest_name=MANIFEST_FILENAME)


def test_signed_marginal_allocation_has_native_net_and_collateral_switch():
    values = np.array([[[20., 10., 10., 10.]], [[-10., -9., -9., -5.]]])
    collateral = np.array([[10., 0., .5, 10.]])
    signed = values.sum(axis=0) - collateral
    positive, negative = marginal_exposures(values, signed, collateral, limit=2.)
    np.testing.assert_array_equal(positive, [[0., 10., .25, 0.], [0., -9., .25, 0.]])
    np.testing.assert_array_equal(negative, [[0., 0., 0., 10.], [0., 0., 0., -5.]])
    with pytest.raises(ValueError, match="must equal"):
        marginal_exposures(values, signed + 1., collateral, limit=2.)
