"""Raw MPOR CLI must use a matching producer and its committed numerical artifacts."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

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
    # Consumer edits don't invalidate producer-owned bytes; this resolver
    # still re-parses and validates the current consumer contract.
    consumer.write_bytes(consumer.read_bytes() + b"\n")
    assert verify_mpor_predecessor_receipt(
        resolve_mpor_cli_pair(consumer), manifest_name=MANIFEST_FILENAME,
    )["required_hashes"] == {name: sha256(content).hexdigest() for name, content in files.items()}


def test_producer_can_own_artifacts_for_multiple_consumer_policies(tmp_path):
    root = tmp_path / "Examples"
    shutil.copytree(CASE, root)
    folder = root / "ExposureWithCollateral/Input"
    second = folder / "ore_threshold.xml"
    shutil.copyfile(folder / "ore_mpor.xml", second)
    threshold_csa = folder / "netting_threshold.xml"
    shutil.copyfile(folder / "netting_mpor.xml", threshold_csa)
    csa_root = ET.parse(threshold_csa).getroot()
    csa_root.find("./NettingSet/CSADetails/ThresholdReceive").text = "1000000"
    ET.ElementTree(csa_root).write(threshold_csa, encoding="utf-8", xml_declaration=True)
    consumer_root = ET.parse(second).getroot()
    xva = consumer_root.find("./Analytics/Analytic[@type='xva']")
    xva.find("./Parameter[@name='csaFile']").text = threshold_csa.name
    xva.find("./Parameter[@name='fva']").text = "Y"
    xva.find("./Parameter[@name='colva']").text = "Y"
    xva.find("./Parameter[@name='collateralFloor']").text = "Y"
    ET.ElementTree(consumer_root).write(second, encoding="utf-8", xml_declaration=True)
    producer_pair = resolve_mpor_cli_pair(folder / "ore.xml")
    assert producer_pair.is_producer
    assert producer_pair.producer.name == "ore.xml"
    consumer_pair = resolve_mpor_cli_pair(second)
    assert not consumer_pair.is_producer
    assert consumer_pair.producer == (folder / "ore.xml").resolve()
    assert consumer_pair.request.fva_requested
    assert consumer_pair.request.netting_sets[0].threshold_receive == 1_000_000


def test_public_cli_rejects_consumer_at_par_trade_policy(tmp_path):
    """The consumer guard runs after receipt verification and fails the CLI closed."""
    import json
    import os
    import subprocess
    import sys

    root = tmp_path / "Examples"
    shutil.copytree(CASE, root)
    folder = root / "ExposureWithCollateral/Input"
    producer, consumer = folder / "ore.xml", folder / "ore_mpor.xml"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[4] / "src"))
    # ORE binds Setup.inputPath and Setup.outputPath relative to the
    # launch directory, not to ore.xml. From Examples/ the specified
    # Input/ does not contain this case's portfolio or simulation XML.
    wrong_launch = subprocess.run(
        [sys.executable, "-m", "ingot", str(producer)], cwd=root,
        env=env, capture_output=True, text=True, check=False,
    )
    assert wrong_launch.returncode != 0
    assert not (root / "Output").exists()
    assert not (folder.parent / "Output").exists()
    producer_run = subprocess.run(
        [sys.executable, "-m", "ingot", str(producer)], cwd=folder.parent,
        env=env, capture_output=True, text=True, check=False,
    )
    assert producer_run.returncode == 0, producer_run.stdout + producer_run.stderr

    consumer_root = ET.parse(consumer).getroot()
    setup = consumer_root.find("./Setup")
    assert setup is not None
    node = setup.find("./Parameter[@name='useAtParCouponsTrades']")
    if node is None:
        node = ET.SubElement(setup, "Parameter", name="useAtParCouponsTrades")
    node.text = "N"
    ET.ElementTree(consumer_root).write(consumer, encoding="utf-8", xml_declaration=True)
    consumer_run = subprocess.run(
        [sys.executable, "-m", "ingot", str(consumer)], cwd=folder.parent,
        env=env, capture_output=True, text=True, check=False,
    )
    manifest = json.loads((folder.parent / "Output/nocollateral/ingot_original_report_manifest.json").read_text())
    assert consumer_run.returncode != 0
    assert not manifest["complete"]
    assert "MPOR consumer lane does not represent useAtParCouponsTrades=N" in (
        consumer_run.stdout + consumer_run.stderr
        + json.dumps(manifest.get("artifacts", []))
    )


def test_signed_marginal_allocation_has_native_net_and_collateral_switch():
    values = np.array([[[20., 10., 10., 10.]], [[-10., -9., -9., -5.]]])
    collateral = np.array([[10., 0., .5, 10.]])
    signed = values.sum(axis=0) - collateral
    positive, negative = marginal_exposures(values, signed, collateral, limit=2.)
    np.testing.assert_array_equal(positive, [[0., 10., .25, 0.], [0., -9., .25, 0.]])
    np.testing.assert_array_equal(negative, [[0., 0., 0., 10.], [0., 0., 0., -5.]])
    with pytest.raises(ValueError, match="must equal"):
        marginal_exposures(values, signed + 1., collateral, limit=2.)
