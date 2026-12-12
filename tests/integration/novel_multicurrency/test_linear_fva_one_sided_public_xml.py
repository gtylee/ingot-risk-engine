"""Paired native/public CLI evidence for one-sided ordinary linear funding."""
import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import original_sources, _stage, _swap, _forward, _funding, _execute, _rows, _raw_hashes

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")
FIELDS = ("FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP")
BORROW = ("FCA", "FCAexOwnSP", "FCAexAllSP")
LEND = ("FBA", "FBAexOwnSP", "FBAexAllSP")


def _case(source, dest, *, fva, side=None, bad_name=False, calculation="Symmetric"):
    template = ET.parse(source / "MarketRisk/Input/portfolio_parsensi.xml").getroot().find(
        "Trade[@id='SWAP_EUR']")
    payer = _swap(template, "FVA-IRS", "CPTY_B", "EUR", 1_000_000, .025,
                  "20160209", "20210209", pay_fixed=False)
    receiver = _swap(template, "FVA-IRS-Reverse", "CPTY_C", "EUR", 850_000, .031,
                     "20160209", "20220209", pay_fixed=True)
    fx_template = ET.parse(source / "MarketRisk/Input/portfolio_parsensi.xml").getroot().find(
        "Trade[@id='FXFWD_EURUSD_10Y']")
    fx_forward = _forward(fx_template, "FVA-FXF", "CPTY_B", ("EUR", 300_000),
                          ("USD", 330_000), "2019-05-07")
    case = _stage(source, dest, "swap", (payer, receiver, fx_forward),
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=42)
    sim = ET.parse(case / "Input/simulation.xml")
    sim.getroot().find("./Parameters/Samples").text = "8"
    sim.write(case / "Input/simulation.xml", encoding="utf-8", xml_declaration=True)
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
    for name, value in (("cva", "Y"), ("cvaName", "CPTY_B"),
                        ("fva", "Y" if fva else "N"), ("calculationType", calculation)):
        node = xva.find(f"Parameter[@name='{name}']")
        if node is None:
            node = ET.SubElement(xva, "Parameter", name=name)
        node.text = value
    if calculation == "NoLag":
        node = xva.find("Parameter[@name='mporCashFlowMode']")
        if node is None:
            node = ET.SubElement(xva, "Parameter", name="mporCashFlowMode")
        node.text = "NonePay"
    for name in ("fvaBorrowingCurve", "fvaLendingCurve"):
        node = xva.find(f"Parameter[@name='{name}']")
        if node is not None:
            xva.remove(node)
    if side in ("borrow", "lend", "both"):
        mappings = (("fvaBorrowingCurve", "BANK_EUR_BORROW"),
                    ("fvaLendingCurve", "BANK_EUR_LEND"))
        for name, alias in mappings:
            if side == "both" or name == ("fvaBorrowingCurve" if side == "borrow"
                                           else "fvaLendingCurve"):
                ET.SubElement(xva, "Parameter", name=name).text = (
                    "MISSING_FUNDING_NAME" if bad_name else alias)
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    return case


def _net_rows(case):
    return [row for (trade, _), row in _rows(case, "xva.csv", ("#TradeId", "NettingSetId")).items()
            if trade == ""]


def test_one_sided_fva_y_n_matches_native_and_keeps_absent_side_zero(original_sources, tmp_path):
    outputs = {}
    for arm, fva, side in (("off", False, None), ("borrow_y", True, "borrow"),
                           ("lend_y", True, "lend"), ("borrow_n", False, "borrow"),
                           ("lend_n", False, "lend"), ("full_y", True, "both")):
        case = _case(original_sources, tmp_path / arm, fva=fva, side=side)
        hashes = _raw_hashes(case)
        shutil.copytree(case.parent.parent, tmp_path / f"{arm}-native")
        native = tmp_path / f"{arm}-native/Examples/Case"
        expected, actual = _execute(native, native=True), _execute(case)
        assert expected.returncode == 0, expected.stdout + expected.stderr
        if side in ("borrow", "lend"):
            assert actual.returncode == 0, actual.stdout + actual.stderr
        else:
            assert actual.returncode == 0, actual.stdout + actual.stderr
        assert _raw_hashes(case) == hashes == _raw_hashes(native)
        outputs[arm] = (native, case)

    # Paired public-XML native versus INGOT for every supported output cell.
    for arm in outputs:
        native_rows, actual_rows = _net_rows(outputs[arm][0]), _net_rows(outputs[arm][1])
        assert len(native_rows) == len(actual_rows) == 2
        for native, actual in zip(native_rows, actual_rows, strict=True):
            assert native["NettingSetId"] == actual["NettingSetId"]
            assert native["CVA"] == actual["CVA"]
            assert all(native[field] == actual[field] for field in FIELDS), (arm, native, actual)

    for arm, absent, present in (("borrow_y", LEND, BORROW), ("borrow_n", LEND, BORROW),
                                 ("lend_y", BORROW, LEND), ("lend_n", BORROW, LEND)):
        for row in _net_rows(outputs[arm][0]):
            assert all(row[field] == "0.00" for field in absent), (arm, row)
        assert any(float(row[field]) != 0 for row in _net_rows(outputs[arm][0])
                   for field in present), arm
    for row in _net_rows(outputs["off"][0]):
        assert all(row[field] == "0.00" for field in FIELDS)

    # Native ORE computes a configured funding side even with fva=N; FVA=N
    # without a curve name is the exact-zero control. The full two-sided case
    # remains unchanged and preserves both nonzero sides.
    for disabled, enabled in (("borrow_n", "borrow_y"), ("lend_n", "lend_y")):
        assert [[row[f] for f in FIELDS] for row in _net_rows(outputs[disabled][0])] == [
            [row[f] for f in FIELDS] for row in _net_rows(outputs[enabled][0])]
    assert any(float(row[field]) != 0 for row in _net_rows(outputs["full_y"][0])
               for field in BORROW)
    assert any(float(row[field]) != 0 for row in _net_rows(outputs["full_y"][0])
               for field in LEND)
    for arm, fva, side in (("off", False, None), ("borrow_y", True, "borrow"),
                           ("lend_y", True, "lend"), ("borrow_n", False, "borrow"),
                           ("lend_n", False, "lend"), ("full_y", True, "both")):
        manifest = json.loads((outputs[arm][1] / "Output/ingot_original_report_manifest.json").read_text())
        scope = next(item for item in manifest["artifacts"] if item["name"] == "simulation_scope")
        expected = ["CVA", "FVA"] if fva else ["CVA"]
        assert scope["requested_adjustments"] == expected
        has_named_curve = side is not None
        expected_computed = ({"CVA", *FIELDS} if fva or has_named_curve else {"CVA"})
        assert set(scope["computed_adjustments"]) == expected_computed
        # A neutral base-discount view is internal only. The absent source name
        # is not made up or serialized as if it had been configured.
        omitted_name = ("fvaLendingCurve" if side == "borrow" else
                        "fvaBorrowingCurve" if side == "lend" else None)
        if omitted_name:
            assert omitted_name not in json.dumps(scope)


@pytest.mark.parametrize("side,fva", [("borrow", "Y"), ("lend", "N"), (None, "Y")])
def test_one_sided_fva_guards_invalid_or_incomplete_requests(original_sources, tmp_path, side, fva):
    case = _case(original_sources, tmp_path / f"guard-{side}-{fva}", fva=(fva == "Y"),
                 side=side, bad_name=(side is not None))
    result = _execute(case)
    assert result.returncode == 255
    message = result.stdout + result.stderr
    if side is None:
        assert ("requested FVA requires at least one configured funding curve "
                "(both lending and borrowing names are required outside inactive "
                "Symmetric ordinary IRS/FXF)" in message)
    else:
        assert "selected funding curve 'MISSING_FUNDING_NAME'" in message
    manifest = json.loads((case / "Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert not manifest["computed_report_files"] and not (case / "Output/xva.csv").exists()


def test_one_sided_fva_rejects_active_csa_and_nolag(original_sources, tmp_path):
    for arm, calculation, active_csa in (("nolag", "NoLag", False),
                                         ("active_csa", "Symmetric", True)):
        case = _case(original_sources, tmp_path / arm, fva=True, side="borrow",
                     calculation=calculation)
        if active_csa or calculation == "NoLag":
            netting = case / "Input/netting.xml"
            tree = ET.parse(netting)
            for net in ("CPTY_B", "CPTY_C"):
                node = tree.find(f"./NettingSet[NettingSetId='{net}']/ActiveCSAFlag")
                node.text = "true"
            tree.write(netting, encoding="utf-8", xml_declaration=True)
        result = _execute(case)
        assert result.returncode == 255
        assert "one-sided funding is supported only for inactive symmetric ordinary IRS/FXF" in (
            result.stdout + result.stderr)


def test_one_sided_fva_remains_unsupported_for_ccs_route(original_sources, tmp_path):
    case = _stage(original_sources, tmp_path / "ccs", "ccs", _funding(original_sources),
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=42)
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
    for name, value in (("cva", "Y"), ("fva", "Y"),
                        ("fvaBorrowingCurve", "BANK_EUR_BORROW")):
        node = xva.find(f"Parameter[@name='{name}']")
        if node is None:
            node = ET.SubElement(xva, "Parameter", name=name)
        node.text = value
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    result = _execute(case)
    assert result.returncode == 255
    manifest = json.loads((case / "Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert "CCS FVA requires both configured lending and borrowing curves" in json.dumps(manifest)
    assert not (case / "Output/xva.csv").exists()
