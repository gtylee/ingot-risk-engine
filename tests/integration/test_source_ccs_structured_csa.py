"""ORE differential for the compact CSA and nested ID source contract."""
import csv
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME

from tests.integration.test_source_ccs_paired_collateral import _assert_report, _run, _stage


def _nested(node, *, decoy=None):
    flat = node.find("NettingSetId")
    details = ET.SubElement(node, "NettingSetDetails")
    ET.SubElement(details, "NettingSetId").text = flat.text
    if decoy is None:
        node.remove(flat)
    else:
        flat.text = decoy
    return details


def _minimal_nested(case):
    csa = case / "Input/netting.xml"
    tree = ET.parse(csa)
    active = tree.find("./NettingSet[NettingSetId='CPTY_A']")
    details = active.find("CSADetails")
    for node in tuple(details):
        if node.tag not in {"CSACurrency", "Index", "EligibleCollaterals"}:
            details.remove(node)
    _nested(active, decoy="DECOY_DEFINITION")
    # If a reader incorrectly uses the legacy ID as a trade agreement,
    # there is a valid, distinguishable unsecured definition to pick.
    decoy = ET.SubElement(tree.getroot(), "NettingSet")
    ET.SubElement(decoy, "NettingSetId").text = "DECOY_TRADE"
    ET.SubElement(decoy, "ActiveCSAFlag").text = "false"
    tree.write(csa)

    book = case / "Input/book.xml"
    tree = ET.parse(book)
    for i, env in enumerate(tree.findall("./Trade/Envelope")):
        _nested(env, decoy="DECOY_TRADE" if i == 0 else None)
    tree.write(book)


def _enter_replay(case):
    xml = case / "Input/pilot.xml"
    tree = ET.parse(xml)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(xml)


def test_nested_minimal_active_csa_matches_native_ordinary_and_replay(tmp_path):
    root = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (root and executable):
        pytest.skip("provide the pinned paired source and native ORE binary")
    source = Path(root) / "ActualPairBoth/Examples"
    native_full, native_minimal, ingot_full, ingot_minimal = (
        _stage(source, tmp_path / name / "Examples", "zero-EUR")
        for name in ("native-full", "native-minimal", "ingot-full", "ingot-minimal")
    )
    for case in (native_minimal, ingot_minimal):
        _minimal_nested(case)
    for case in (native_full, native_minimal):
        assert "ORE done." in _run((executable, "Input/pilot.xml"), case)
    for case in (ingot_full, ingot_minimal):
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), case)
    names = {
        "npv.csv", "xva.csv", "rawcube.csv", "netcube.csv", "exposure_nettingset_CPTY_A.csv",
    }
    names.update(path.name for path in (ingot_minimal / "Output").glob("exposure_trade_*.csv"))
    names.add("colva_nettingset_CPTY_A.csv")
    assert len(names) >= 8
    for name in sorted(names):
        _assert_report(native_full / "Output", native_minimal / "Output", name)
        _assert_report(ingot_full / "Output", native_full / "Output", name)
        _assert_report(ingot_minimal / "Output", native_minimal / "Output", name)

    # Replay in both engines preserves the same business-effective agreement.
    for case in (native_full, native_minimal):
        _enter_replay(case)
        assert "ORE done." in _run((executable, "Input/pilot.xml"), case)
    for case in (ingot_full, ingot_minimal):
        _enter_replay(case)
        _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), case, expected=255)
        manifest = json.loads((case / "Output" / MANIFEST_FILENAME).read_bytes())
        receipt = next(item for item in manifest["artifacts"] if item["name"] == "xva")
        assert receipt["status"] == "COMPLETE" and "xva.csv" in receipt["output_files"]
    for name in sorted(names - {"npv.csv"}):
        _assert_report(native_full / "Output", native_minimal / "Output", name)
        _assert_report(ingot_full / "Output", ingot_minimal / "Output", name)
        if name not in {"xva.csv", "colva_nettingset_CPTY_A.csv"}:
            _assert_report(ingot_minimal / "Output", native_minimal / "Output", name)

    def xva_without_floor(case):
        with (case / "Output/xva.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            del row["CollateralFloor"]
        return rows

    # Existing native replay changes the floor calculation, independently
    # of defaulted versus explicit XML. All other XVA fields still match.
    expected = xva_without_floor(native_minimal)
    assert xva_without_floor(ingot_minimal) == expected
    assert expected[0]["CVA"] == "1540.54" and expected[0]["DVA"] == "2036.91"


@pytest.mark.parametrize("source_key", ["definition", "envelope"])
def test_ordinary_cli_rejects_qualified_legal_identity(tmp_path, source_key):
    root = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    if not root:
        pytest.skip("provide the pinned paired source")
    case = _stage(Path(root) / "ActualPairBoth/Examples", tmp_path / "Examples", "zero-EUR")
    if source_key == "definition":
        path = case / "Input/netting.xml"
        xpath = "./NettingSet[NettingSetId='CPTY_A']"
    else:
        path = case / "Input/book.xml"
        xpath = "./Trade/Envelope"
    tree = ET.parse(path)
    ET.SubElement(_nested(tree.find(xpath), decoy="CPTY_A"), "LegalEntityId").text = "BankOne"
    if source_key == "definition":
        second = ET.SubElement(tree.getroot(), "NettingSet")
        ET.SubElement(second, "NettingSetId").text = "CPTY_A"
        ET.SubElement(_nested(second, decoy="CPTY_A"), "LegalEntityId").text = "BankTwo"
        ET.SubElement(second, "ActiveCSAFlag").text = "false"
    tree.write(path)
    text = _run((sys.executable, "-m", "ingot", "Input/pilot.xml"), case, expected=255)
    assert "qualified NettingSetDetails LegalEntityId" in text
    assert not (case / "Output/xva.csv").exists()
